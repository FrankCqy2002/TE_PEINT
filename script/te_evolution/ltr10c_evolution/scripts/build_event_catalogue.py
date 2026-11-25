"""Sequence-difference catalogue from the observed homologous-pair record.

Event IDs denote aligned variant candidates, not proven historical mutations.
Shared variants are collapsed across grammar features and species comparisons.
"""

# Resolve dataset/result locations while keeping saved provenance unchanged.
from pathlib import Path as _TEPath
import sys as _te_sys
_TE_REPO = next(p for p in _TEPath(__file__).resolve().parents if (p / 'AGENTS.md').is_file())
if str(_TE_REPO) not in _te_sys.path:
    _te_sys.path.insert(0, str(_TE_REPO))
from src.te_evolution.paths import resolve as _te_path, pair_input as _te_input

from pathlib import Path
import csv,gzip,hashlib,itertools,json,sys
sys.dont_write_bytecode=True
from collections import Counter,defaultdict
import numpy as np
import pandas as pd
from Bio import SeqIO,Phylo
from build_pair_record import ROOT,MODEL,P53,SPECIES,score

INPUT=_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/pair_record');OUT=_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/event_catalogue')
PASS='both_motifs_spacing_in_window'
INTACT={'both_motifs_spacing_in_window','both_motifs_spacing_outside_window'}
TREE=_te_path(_TE_REPO / 'data/ltr10_primates/processed/orthology_mapping/species_guides/LTR10C_0011.nwk')


def grouped(path):
    with gzip.open(path,'rt') as stream:
        for locus,rows in itertools.groupby(csv.DictReader(stream,delimiter='\t'),lambda r:r['locus_id']):
            yield locus,list(rows)


def number(value): return None if value=='' else float(value)


def ident(kind,key):return kind+'_'+hashlib.sha256(repr(key).encode()).hexdigest()[:16]


def indel_runs(h,t):
    """Maximal pairwise gap runs, ignoring columns absent from both sequences."""
    runs=[];cols=[];direction=None
    def save():
        if cols:runs.append((direction,tuple(cols)))
    for c,(a,b) in enumerate(zip(h,t)):
        if a==b=='-':continue
        d=1 if a=='-' and b in 'ACGT' else -1 if b=='-' and a in 'ACGT' else None
        if d is not None and d==direction:cols.append(c)
        else:
            save();cols=[c] if d is not None else [];direction=d
    save();return runs


def clade_pattern(states,tree):
    """Conservative tip-pattern support; no likelihood ASR or root-state claim."""
    binary={k:v for k,v in states.items() if v in ['reference_like','alternate_like']}
    if any(v=='other_allele_or_complex' for v in states.values()):return '', '', 'unresolved_complex_alleles'
    parent={child:p for p in tree.find_clades() for child in p.clades}
    alltips={t.name for t in tree.get_terminals()}
    candidates=[]
    for derived in ['reference_like','alternate_like']:
        carriers={k for k,v in binary.items() if v==derived}
        for c in tree.find_clades():
            leaves={t.name for t in c.get_terminals()}
            if leaves!=carriers or c not in parent:continue
            p=parent[c];parentleaves={t.name for t in p.get_terminals()}
            sister=parentleaves-leaves;outgroup=alltips-parentleaves
            baseline=set(binary)-carriers
            if baseline&sister and baseline&outgroup:
                candidates.append((','.join(s for s in SPECIES if s in carriers),derived))
    if len(candidates)==1:return *candidates[0],'clade_consistent_candidate_only'
    return '', '', 'unpolarized_pattern'


def classify_species(event,seqs,qc,meta,tree):
    h=seqs['hg38'];cols=event['columns'];lo,hi=cols[0],cols[-1]
    # Independent human flanking bases on each side provide local observation bounds.
    left=[i for i in range(lo) if h[i] in 'ACGT'][-5:]
    right=[i for i in range(hi+1,len(h)) if h[i] in 'ACGT'][:5]
    records=[];states={}
    for db in SPECIES:
        if db not in seqs:
            states[db]='ortholog_unavailable';records.append(dict(event_id=event['event_id'],locus_id=event['locus_id'],assembly=db,
                event_state=states[db],aligned_allele='',chrom='',genomic_start='',genomic_end='',LTR_genomic_strand='',local_flanks_observable=0));continue
        a=seqs[db];word=''.join(a[c] for c in cols)
        flank=len(left)==len(right)==5 and all(a[c] in 'ACGT' for c in left+right)
        if not qc[db] or not flank:status='unresolved_coverage_or_flank'
        elif set(word)-set('ACGT-'):status='ambiguous_bases'
        elif event['kind']=='substitution':
            status='reference_like' if word==event['human_allele'] else 'alternate_like' if word==event['other_allele'] else 'other_allele_or_complex'
        else:
            has=all(c in 'ACGT' for c in word);empty=set(word)=={'-'}
            ref_has=event['direction']==-1
            status=('reference_like' if has==ref_has else 'alternate_like') if has or empty else 'other_allele_or_complex'
        states[db]=status
        before=sum(c!='-' for c in a[:lo]);after=sum(c!='-' for c in a[:hi+1]);r=meta[db]
        gs,ge=(int(r.genoStart)+before,int(r.genoStart)+after) if r.strand=='+' else (int(r.genoEnd)-after,int(r.genoEnd)-before)
        records.append(dict(event_id=event['event_id'],locus_id=event['locus_id'],assembly=db,event_state=status,aligned_allele=word,
                            chrom=r.genoName,genomic_start=gs,genomic_end=ge,LTR_genomic_strand=r.strand,local_flanks_observable=int(flank)))
    lineage,derived,support=clade_pattern(states,tree)
    return records,dict(pattern_support=support,candidate_derived_species=lineage,candidate_derived_state=derived,
                        informative_species=sum(s in ['reference_like','alternate_like'] for s in states.values()),
                        reference_like_species=','.join(s for s in SPECIES if states.get(s)=='reference_like'),
                        alternate_like_species=','.join(s for s in SPECIES if states.get(s)=='alternate_like'))


def output(path,fields):
    s=gzip.open(path,'wt') if str(path).endswith('.gz') else open(path,'w')
    w=csv.DictWriter(s,fieldnames=fields,delimiter='\t',lineterminator='\n');w.writeheader();return s,w


def main():
    OUT.mkdir(exist_ok=True)
    tree=Phylo.read(TREE,'newick')
    md=pd.read_csv(_te_path(_TE_REPO / 'data/ltr10_primates/processed/orthologs/copies.tsv'),sep='\t')
    meta_all={(r.locus_id,r.assembly):r for r in md.itertuples()}
    fs=pd.read_csv(_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/config/frozen_grammar/features.tsv'),sep='\t').set_index('feature_id')
    groups=pd.read_csv(_te_path(_TE_REPO / 'data/ltr10_primates/processed/orthologs/analysis_groups.tsv'),sep='\t').set_index('locus_id')
    handles=[]
    schemas={
        'event_grammar_links.tsv.gz':['event_id','locus_id','site_id','feature_id','assembly','effect_role','component','human_grammar_state','other_grammar_state',
            'grammar_window_status_differs','observed_interval_occurrence_differs','observed_distance_delta','event_distance_contribution','event_count_in_spacer','single_indel_sufficient_human_context',
            'single_indel_reversion_restores_human_window_status','motif_model','human_score','other_score','score_delta_contribution','motif_difference_count',
            'single_substitution_toggles_human_motif','single_reversion_toggles_other_motif','other_qualifying_pair_count'],
        'spacer_change_sets.tsv.gz':['change_set_id','locus_id','site_id','feature_id','assembly','event_ids','number_of_indel_tracts','human_spacing','other_spacing','net_delta',
            'grammar_window_status_differs','sole_indel_explanation','human_grammar_state','other_grammar_state'],
        'motif_change_sets.tsv.gz':['change_set_id','locus_id','site_id','feature_id','assembly','motif_role','motif_model','event_ids','number_of_substitutions',
            'human_score','other_score','threshold','human_pass','other_pass','sum_score_contributions','single_substitution_toggles_count'],
        'alternative_pair_cases.tsv.gz':['locus_id','feature_id','assembly','focal_site_id','positive_endpoint','alternative_endpoint','focal_other_state',
            'interpretation','alternative_site_ids','number_of_alternatives','identical_footprint_alternative_count'],
        'event_species_states.tsv.gz':['event_id','locus_id','assembly','event_state','aligned_allele','chrom','genomic_start','genomic_end','LTR_genomic_strand','local_flanks_observable']}
    writers={}
    for name,fields in schemas.items():
        h,w=output(_te_path(_TE_REPO / 'te_evolution/results/event_catalogue' / (name)),fields);handles.append(h);writers[name]=w
    ew=writers['event_grammar_links.tsv.gz'];spw=writers['spacer_change_sets.tsv.gz'];mw=writers['motif_change_sets.tsv.gz'];aw=writers['alternative_pair_cases.tsv.gz'];vw=writers['event_species_states.tsv.gz']
    totals=Counter();summaries=[];per_locus=[];feature_events=defaultdict(set);event_type_counts=Counter()
    iterators=[grouped(_te_path(_TE_REPO / 'te_evolution/results/pair_record' / (x))) for x in ['sites.tsv.gz','states.tsv.gz','human_comparisons.tsv.gz']]
    for i,((locus,site_rows),(locus2,state_rows),(locus3,comparisons)) in enumerate(zip(*iterators)):
        assert locus==locus2==locus3
        sites={r['site_id']:{**r,'pc':tuple(map(int,r['p53_alignment_columns'].split(','))),'tc':tuple(map(int,r['partner_alignment_columns'].split(',')))} for r in site_rows}
        state={(r['site_id'],r['assembly']):r for r in state_rows}
        seqs={r.id:str(r.seq).upper() for r in SeqIO.parse(_te_path(_TE_REPO / 'data/ltr10_primates/processed/orthologs/alignments' / (f'{locus}.fa')),'fasta')}
        qc={r['assembly']:int(r['human_pairwise_QC']) for r in state_rows}
        observed=defaultdict(list)
        for r in state_rows:
            if r['observed_seed_pair']=='1':observed[r['feature_id'],r['assembly']].append(r['site_id'])
        meta={db:meta_all[locus,db] for db in seqs}
        runs={db:indel_runs(seqs['hg38'],s) for db,s in seqs.items() if db!='hg38'}
        events={};local=Counter()
        def get_event(kind,columns,db,direction=0,other=''):
            human=''.join(seqs['hg38'][c] for c in columns)
            key=(locus,kind,columns,direction,other if kind=='substitution' else '')
            eid=ident('EV',key)
            if eid not in events:
                events[eid]=dict(event_id=eid,locus_id=locus,kind=kind,columns=columns,direction=direction,human_allele=human,
                    other_allele=other if kind=='substitution' else ('-'*len(columns) if direction==-1 else 'present_sequence'),
                    features=set(),sites=set(),species=set(),window_features=set(),copy_features=set(),sole_window_features=set(),motif_toggle_features=set(),links=0)
            return events[eid]
        def write_link(event,common,**kwargs):
            row={k:'' for k in schemas['event_grammar_links.tsv.gz']};row.update(common);row.update(kwargs);row['event_id']=event['event_id'];ew.writerow(row)
            event['features'].add(common['feature_id']);event['sites'].add(common['site_id']);event['species'].add(common['assembly']);event['links']+=1
            feature_events[common['feature_id']].add(event['event_id']);totals['event_grammar_links']+=1
            if common['grammar_window_status_differs']:event['window_features'].add(common['feature_id'])
            if common['observed_interval_occurrence_differs']==1:event['copy_features'].add(common['feature_id'])
        for c in comparisons:
            totals['comparisons_examined']+=1
            if c['comparison_QC']!='1':totals['comparisons_QC_excluded']+=1;continue
            sid=c['site_id'];db=c['assembly'];site=sites[sid];h=state[sid,'hg38'];t=state[sid,db];fid=c['feature_id']
            hs,ts=h['grammar_state'],t['grammar_state'];unresolved=hs.startswith('unresolved') or ts.startswith('unresolved')
            window_diff=(hs==PASS)!=(ts==PASS)
            hocc=bool(observed[fid,'hg38']);tocc=bool(observed[fid,db])
            occdiff='' if ((not hocc and set(seqs['hg38'])-set('ACGT-')) or (not tocc and set(seqs[db])-set('ACGT-'))) else int(hocc!=tocc)
            common=dict(locus_id=locus,site_id=sid,feature_id=fid,assembly=db,human_grammar_state=hs,other_grammar_state=ts,
                observed_interval_occurrence_differs=occdiff,
                grammar_window_status_differs=int(window_diff),observed_distance_delta=c['spacing_delta_other_minus_human'],other_qualifying_pair_count=t['other_qualifying_pair_count'])
            # Alternatives remain observed endpoint evidence, never an inferred rescue history.
            if (hs==PASS)!=(ts==PASS):
                missing_db=db if hs==PASS else 'hg38';positive_db='hg38' if hs==PASS else db
                alternatives=[s for s in observed[fid,missing_db] if s!=sid]
                if alternatives:
                    identical=sum(sites[s]['pc']==site['pc'] and sites[s]['tc']==site['tc'] and sites[s]['p53_strand_LTR']==site['p53_strand_LTR'] for s in alternatives)
                    assert identical==0
                    aw.writerow(dict(locus_id=locus,feature_id=fid,assembly=db,focal_site_id=sid,positive_endpoint=positive_db,alternative_endpoint=missing_db,
                        focal_other_state=ts if missing_db==db else hs,interpretation='focal_unresolved_alternative_present' if unresolved else 'different_observed_pair_supports_occurrence',
                        alternative_site_ids=','.join(alternatives),number_of_alternatives=len(alternatives),identical_footprint_alternative_count=identical))
                    totals['alternative_cases_unresolved' if unresolved else 'alternative_cases_callable']+=1
            if unresolved:totals['comparisons_footprint_or_spacer_unresolved']+=1;continue
            # Spacing-only comparisons: both corresponding motifs survive in both endpoints.
            if hs in INTACT and ts in INTACT:
                hd,td=float(h['signed_spacing_bp']),float(t['signed_spacing_bp']);delta=td-hd
                if delta:
                    pc,tc=site['pc'],site['tc'];lo=min(pc[-1],tc[-1])+1;hi=max(pc[0],tc[0]);assert lo<hi
                    relevant=[(d,cols) for d,cols in runs[db] if any(lo<=x<hi for x in cols)]
                    assert all(all(lo<=x<hi for x in cols) for d,cols in relevant),'Gap tract touches intact footprint'
                    sign=1 if hd>0 else -1
                    assert sign*sum(d*len(cols) for d,cols in relevant)==delta,(sid,db,delta,relevant)
                    eventids=[];lower,upper=float(site['spacing_min']),float(site['spacing_max'])
                    human_in=lower<=hd<=upper;other_in=lower<=td<=upper
                    for d,cols in relevant:
                        event=get_event('indel_tract',cols,db,direction=d);eventids.append(event['event_id']);contribution=sign*d*len(cols)
                        single=(lower<=hd+contribution<=upper)!=human_in
                        reversion=(lower<=td-contribution<=upper)==human_in
                        write_link(event,common,effect_role='spacer',component='indel',event_distance_contribution=contribution,event_count_in_spacer=len(relevant),
                            single_indel_sufficient_human_context=int(single),single_indel_reversion_restores_human_window_status=int(reversion))
                        if window_diff and len(relevant)==1:event['sole_window_features'].add(fid)
                    spw.writerow(dict(change_set_id=ident('SP',(sid,db)),locus_id=locus,site_id=sid,feature_id=fid,assembly=db,event_ids=','.join(eventids),
                        number_of_indel_tracts=len(eventids),human_spacing=hd,other_spacing=td,net_delta=delta,grammar_window_status_differs=int(window_diff),
                        sole_indel_explanation=int(len(eventids)==1),human_grammar_state=hs,other_grammar_state=ts))
                    totals['spacing_changes']+=1;local['spacing_changes']+=1
                    if window_diff:totals['spacing_window_crossings']+=1
                    if len(eventids)==1:totals['single_tract_spacing_changes']+=1
            # At least one endpoint has this grammar. Decompose motif threshold differences.
            if window_diff:
                for role,model,cols in [('p53',P53,site['pc']),('partner',site['partner_model'],site['tc'])]:
                    hp,tp=int(h[role+'_pass']),int(t[role+'_pass'])
                    if hp==tp:continue
                    human_score=float(h[role+'_score']);other_score=float(t[role+'_score']);threshold=MODEL[model]['threshold'];strand=site['p53_strand_LTR']
                    a=''.join(seqs['hg38'][col] for col in cols);b=''.join(seqs[db][col] for col in cols)
                    differences=[(j,col) for j,col in enumerate(cols) if a[j]!=b[j]]
                    assert differences and set(a+b)<=set('ACGT')
                    contributions=[];ids=[];toggles=0
                    for j,col in differences:
                        event=get_event('substitution',(col,),db,other=b[j]);ids.append(event['event_id'])
                        swapped=a[:j]+b[j]+a[j+1:];v=score(swapped,model,strand)-human_score
                        single=int((human_score+v>threshold)!=bool(hp));reverse=int((other_score-v>threshold)!=bool(tp));toggles+=single
                        contributions.append(v)
                        write_link(event,common,effect_role=role,component='substitution',motif_model=model,human_score=human_score,other_score=other_score,
                            score_delta_contribution=v,motif_difference_count=len(differences),single_substitution_toggles_human_motif=single,single_reversion_toggles_other_motif=reverse)
                        if single:event['motif_toggle_features'].add(fid)
                    assert abs(human_score+sum(contributions)-other_score)<1e-7,(sid,db,role)
                    mw.writerow(dict(change_set_id=ident('MO',(sid,db,role)),locus_id=locus,site_id=sid,feature_id=fid,assembly=db,motif_role=role,motif_model=model,
                        event_ids=','.join(ids),number_of_substitutions=len(ids),human_score=human_score,other_score=other_score,threshold=threshold,human_pass=hp,other_pass=tp,
                        sum_score_contributions=sum(contributions),single_substitution_toggles_count=toggles))
                    totals['motif_threshold_changes']+=1;local['motif_threshold_changes']+=1
                    if toggles:totals['motif_changes_with_single_base_toggle']+=1
        # Overlapping candidates are grouped; distinct tracts are not automatically independent mutations.
        for kind in ['indel_tract','substitution']:
            cluster=[];end=-1
            def close_cluster():
                if cluster:
                    cid=ident('CL',(locus,kind,tuple(sorted(e['event_id'] for e in cluster))))
                    for e in cluster:e['overlap_cluster_id']=cid;e['overlap_cluster_candidates']=len(cluster)
            for event in sorted((e for e in events.values() if e['kind']==kind),key=lambda e:(e['columns'][0],e['columns'][-1])):
                if event['columns'][0]>=end:close_cluster();cluster=[];end=-1
                cluster.append(event);end=max(end,event['columns'][-1]+1)
            close_cluster()
        for event in events.values():
            speciesrows,pattern=classify_species(event,seqs,qc,meta,tree)
            for row in speciesrows:vw.writerow(row)
            human=next(r for r in speciesrows if r['assembly']=='hg38')
            features=sorted(event['features']);columns=event['columns']
            record=dict(event_id=event['event_id'],locus_id=locus,event_type=event['kind'],alignment_start=columns[0],alignment_end=columns[-1]+1,
                alignment_columns=','.join(map(str,columns)),variant_columns=len(columns),human_allele_LTR=event['human_allele'],alternate_allele_LTR=event['other_allele'],
                change_relative_to_human='base_substitution' if event['kind']=='substitution' else 'insertion' if event['direction']==1 else 'deletion',
                human_chrom=human['chrom'],human_genomic_start=human['genomic_start'],human_genomic_end=human['genomic_end'],human_LTR_strand=human['LTR_genomic_strand'],
                genomic_block=groups.loc[locus,'block'],known_proviral_pair=site_rows[0]['known_proviral_pair'],
                overlap_cluster_id=event['overlap_cluster_id'],overlap_cluster_candidates=event['overlap_cluster_candidates'],
                linked_features=len(features),linked_motif_families=fs.loc[features,'motif_family'].nunique(),linked_sites=len(event['sites']),
                linked_species_comparisons=len(event['species']),feature_species_site_links=event['links'],
                features_with_grammar_status_difference=len(event['window_features']),features_with_sole_indel_window_crossing=len(event['sole_window_features']),
                features_with_observed_interval_occurrence_difference=len(event['copy_features']),
                features_with_single_substitution_threshold_toggle=len(event['motif_toggle_features']),feature_ids=','.join(features),
                comparison_species=','.join(s for s in SPECIES if s in event['species']),**pattern)
            summaries.append(record);event_type_counts[event['kind']]+=1
        per_locus.append(dict(local,locus_id=locus,variant_candidates=len(events)));totals['loci_processed']+=1
        if (i+1)%25==0:print(json.dumps(dict(totals)),flush=True)
    for handle in handles:handle.close()
    seen={r['locus_id'] for r in per_locus}
    for locus in groups.index:
        if locus not in seen:per_locus.append(dict(locus_id=locus,variant_candidates=0,spacing_changes=0,motif_threshold_changes=0))
    e=pd.DataFrame(summaries);e.to_csv(_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/event_catalogue/events.tsv'),sep='\t',index=False)
    pd.DataFrame(per_locus).fillna(0).to_csv(_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/event_catalogue/locus_summary.tsv'),sep='\t',index=False)
    feature_rows=[]
    for fid,evs in feature_events.items():
        sub=e[e.event_id.isin(evs)]
        feature_rows.append(dict(feature_id=fid,linked_variant_candidates=len(evs),linked_loci=sub.locus_id.nunique(),indel_candidates=int(sub.event_type.eq('indel_tract').sum()),
                                 substitution_candidates=int(sub.event_type.eq('substitution').sum())))
    pd.DataFrame(feature_rows).to_csv(_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/event_catalogue/feature_event_summary.tsv'),sep='\t',index=False)
    totals.update(unique_variant_candidates=len(e),unique_indel_tract_candidates=int(e.event_type.eq('indel_tract').sum()),
                  unique_substitution_allele_candidates=int(e.event_type.eq('substitution').sum()),overlap_clusters=e.overlap_cluster_id.nunique(),
                  loci_with_linked_variants=e.locus_id.nunique(),features_with_linked_variants=len(feature_events),
                  indel_candidates_linked_to_multiple_features=int((e.event_type.eq('indel_tract')&e.linked_features.gt(1)).sum()),
                  clade_consistent_candidates=int(e.pattern_support.eq('clade_consistent_candidate_only').sum()))
    totals['cohort_loci']=len(groups);totals['loci_without_observed_seed_pair']=len(groups)-len(seen)
    result=dict(totals);result['interpretation']='Aligned variant candidates and observed endpoint consequences, not independent historical mutations or selection tests'
    result['tree_sha256']=hashlib.sha256(TREE.read_bytes()).hexdigest()
    result['input_hashes']={str(p.relative_to(_TE_REPO)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/pair_record/sites.tsv.gz'),_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/pair_record/states.tsv.gz'),_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/pair_record/human_comparisons.tsv.gz'),_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/config/frozen_grammar/motif_models.json')]}
    (_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/event_catalogue/summary.json')).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
