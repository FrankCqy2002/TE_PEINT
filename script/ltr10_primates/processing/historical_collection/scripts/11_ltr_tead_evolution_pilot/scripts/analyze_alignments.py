#!/usr/bin/env python3
"""Rescore homologous motif footprints in cached EPO extant/ancestral sequences.

Uses public Ortheus reconstructions, not new de novo ancestor estimation.
All genomic coordinates stored in source metadata are preserved (Ensembl 1-based).
"""
import io
import json
import re
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
import pysam
from Bio import Phylo
from common import *

GOOD={'pair_80_85','pair_other_spacing','p53_only','tead_only','both_weak'}

def map_human(a):
    assert a['strand']==1
    result=[];g=a['start']-1
    for ch in a['seq']:
        result.append(None if ch=='-' else g)
        if ch!='-':g+=1
    assert g==a['end']
    return result

def normalize_tree_name(name):
    return re.sub(r'\[(.*?)\]',lambda m:'_tag'+m.group(1).replace('+','plus').replace('-','minus'),name)

def build_tree(block):
    return Phylo.read(io.StringIO(normalize_tree_name(block['tree'])),'newick')

def score_footprint(aligned,columns,model):
    if columns is None:return dict(start=None,score=np.nan,sequence='',status='not_mapped')
    lo,hi=columns
    fragment=aligned[lo:hi+1];word=fragment.replace('-','')
    start=sum(c!='-' for c in aligned[:lo])
    if aligned[lo]=='-' or aligned[hi]=='-' or len(word)!=model['width']:
        return dict(start=start,score=np.nan,sequence=word,status='motif_indel')
    score=pwm_score(word,model)
    return dict(start=start,score=score,sequence=word,status='pass' if score>model['threshold'] else 'weak' if np.isfinite(score) else 'ambiguous')

def human_genomic_positions(r,start,width):
    return [r.start+start+i if r.strand=='+' else r.end-1-start-i for i in range(width)]

def analyze_locus(r,models,fasta):
    path=OUT/'data/raw/alignments'/f'{r.locus_id}.json'
    if not path.exists():
        rows=[dict(locus_id=r.locus_id,species=sp,is_ancestor=False,sampling_stratum=r.sampling_stratum,
                   human_state=r.state,human_original_witness=bool(r.original_witness_count),state='download_unavailable',
                   pair_pass=False,pair_strict_margin=False) for sp in SPECIES]
        return rows,[],dict(locus_id=r.locus_id,error='download_unavailable')
    blocks=json.loads(path.read_text())
    candidates=[]
    for bi,b in enumerate(blocks):
        humans=[a for a in b['alignments'] if a['species']=='homo_sapiens']
        if len(humans)!=1 or humans[0]['strand']!=1:continue
        h=humans[0];overlap=max(0,min(h['end'],r.end)-max(h['start']-1,r.start))
        candidates.append((overlap,bi,b,h))
    if not candidates:
        rows=[dict(locus_id=r.locus_id,species=sp,is_ancestor=False,sampling_stratum=r.sampling_stratum,
                   human_state=r.state,human_original_witness=bool(r.original_witness_count),state='ambiguous_mapping',
                   pair_pass=False,pair_strict_margin=False) for sp in SPECIES]
        return rows,[],dict(locus_id=r.locus_id,error='no_unique_human_block')
    _,bi,block,h=max(candidates,key=lambda x:x[0])
    human_positions=map_human(h)
    reference=fasta.fetch(r.chrom,h['start']-1,h['end']).upper()
    assert reference==h['seq'].replace('-','').upper(),f'human reference mismatch: {r.locus_id}'
    aa=[dict(a,seq=a['seq'].upper()) for a in block['alignments']]
    if r.strand=='-':
        human_positions=human_positions[::-1]
        for a in aa:a['seq']=rc(a['seq'])
    pos_to_col={g:i for i,g in enumerate(human_positions) if g is not None}
    human_seq=next(a['seq'] for a in aa if a['species']=='homo_sapiens')
    columns={}
    for label,n in [('p53',P53),('tead',TEAD),('tead_alt',TEAD_ALT)]:
        s=getattr(r,label+'_start')
        if pd.isna(s):columns[n]=None;continue
        p=human_genomic_positions(r,int(s),models[n]['width'])
        columns[n]=(pos_to_col[p[0]],pos_to_col[p[-1]]) if all(g in pos_to_col for g in p) else None
    te_cols=[i for i,g in enumerate(human_positions) if g is not None and r.start<=g<r.end]
    left_cols=[i for i,g in enumerate(human_positions) if g is not None and r.start-150<=g<r.start]
    right_cols=[i for i,g in enumerate(human_positions) if g is not None and r.end<=g<r.end+150]
    counts=Counter(a['species'] for a in aa)
    rows=[];seen=set()
    for a in aa:
        sp=a['species'];seq=a['seq'];extant=sp in SPECIES
        if sp in seen:continue
        seen.add(sp)
        called_te=sum(seq[i] in 'ACGT' for i in te_cols)/r.length
        flank_l=sum(seq[i] in 'ACGT' for i in left_cols)/150
        flank_r=sum(seq[i] in 'ACGT' for i in right_cols)/150
        bothflanks=flank_l>=.6 and flank_r>=.6
        ident_cols=[i for i in te_cols if seq[i] in 'ACGT' and human_seq[i] in 'ACGT']
        ident=sum(seq[i]==human_seq[i] for i in ident_cols)/max(1,len(ident_cols))
        rr=dict(locus_id=r.locus_id,species=sp,is_ancestor=not extant,sampling_stratum=r.sampling_stratum,
                human_state=r.state,human_original_witness=bool(r.original_witness_count),block_index=bi,
                chromosome=a['seq_region'],ensembl_start_1based=a['start'],ensembl_end_1based=a['end'],
                genomic_strand=a['strand'],human_LTR_strand=r.strand,alignment_columns=len(seq),
                te_base_coverage=called_te,te_identity_to_human=ident,left_flank_coverage=flank_l,right_flank_coverage=flank_r,
                syntenic_flanks=bothflanks,unique_species_record=counts[sp]==1)
        found={n:score_footprint(seq,columns[n],m) for n,m in models.items()}
        for n,label in [(P53,'p53'),(TEAD,'tead'),(TEAD_ALT,'tead_alt')]:
            for k,v in found[n].items():rr[label+'_'+k]=v
        spacing=found[TEAD]['start']+models[TEAD]['center_from_start']-found[P53]['start']-models[P53]['center_from_start'] if all(found[n]['start'] is not None for n in [P53,TEAD]) else np.nan
        rr['spacing_bp']=spacing
        rr['motif_state']=pair_state(found[P53],found[TEAD],spacing)
        if counts[sp]!=1:state='ambiguous_mapping'
        elif not bothflanks:state='insufficient_flank_support'
        elif called_te<.15:state='LTR_absent_or_deleted'
        elif called_te<.7 or ident<.65:state='partial_or_diverged_LTR'
        else:state=rr['motif_state']
        rr['state']=state
        rr['pair_pass']=state in ['pair_80_85','pair_other_spacing']
        rr['pair_strict_margin']=rr['pair_pass'] and rr['p53_score']-models[P53]['threshold']>=1 and rr['tead_score']-models[TEAD]['threshold']>=1
        rr['aligned_LTR_sequence']=seq[min(te_cols):max(te_cols)+1] if te_cols else ''
        rr['local_pair_sequence']=seq[columns[P53][0]:columns[TEAD][1]+1].replace('-','') if all(columns[n] is not None for n in [P53,TEAD]) else ''
        rows.append(rr)
    present={x['species'] for x in rows}
    for sp in SPECIES:
        if sp not in present:rows.append(dict(locus_id=r.locus_id,species=sp,is_ancestor=False,sampling_stratum=r.sampling_stratum,human_state=r.state,
                                            human_original_witness=bool(r.original_witness_count),state='not_in_alignment',pair_pass=False,pair_strict_margin=False))
    # Store full oriented source alignment and raw Newick tree for review.
    (OUT/'alignments'/f'{r.locus_id}.fa').write_text(''.join(f'>{a["species"]}|{a["seq_region"]}:{a["start"]}-{a["end"]}:{a["strand"]}\n{a["seq"]}\n' for a in aa))
    (OUT/'alignments'/f'{r.locus_id}.nwk').write_text(block['tree']+'\n')
    tree=build_tree(block)
    look={}
    for rr in rows:
        if counts[rr['species']]!=1:continue
        if rr['is_ancestor']:look[normalize_tree_name(rr['species'])]=rr
        else:
            for leaf in tree.get_terminals():
                if leaf.name.startswith(rr['species']+'_'):look[leaf.name]=rr
    events=[]
    for parent in tree.find_clades(order='preorder'):
        if parent.name not in look:continue
        p=look[parent.name]
        if p['state'] not in GOOD:continue
        for child in parent.clades:
            if child.name not in look:continue
            c=look[child.name]
            if c['state'] not in GOOD:continue
            kinds=[]
            for label,n in [('p53',P53),('tead',TEAD)]:
                if p[label+'_status']!=c[label+'_status']:
                    kinds.append(label+('_gain' if c[label+'_status']=='pass' else '_loss'))
            if p['spacing_bp']!=c['spacing_bp']:kinds.append('spacing_change')
            if not kinds:continue
            descendants=[look.get(t.name) for t in child.get_terminals()]
            evaluable=[d for d in descendants if d and d['state'] in GOOD]
            e=dict(locus_id=r.locus_id,parent=p['species'],child=c['species'],child_is_ancestor=c['is_ancestor'],events=','.join(kinds),
                   parent_state=p['state'],child_state=c['state'],parent_spacing=p['spacing_bp'],child_spacing=c['spacing_bp'],
                   delta_spacing=c['spacing_bp']-p['spacing_bp'],descendant_evaluable=len(evaluable),
                   descendant_agreement=sum(d['state']==c['state'] for d in evaluable)/max(1,len(evaluable)),
                   inference='candidate_from_public_EPO_ancestor; no posterior confidence supplied')
            for label,n in [('p53',P53),('tead',TEAD)]:
                e['parent_'+label+'_score']=p[label+'_score'];e['child_'+label+'_score']=c[label+'_score']
                e[label+'_mutations']=';'.join(f'{i+1}:{a}>{b}' for i,(a,b) in enumerate(zip(p[label+'_sequence'],c[label+'_sequence'])) if a!=b)
            e['robust_score_transition']=all(min(abs(p[label+'_score']-models[n]['threshold']),abs(c[label+'_score']-models[n]['threshold']))>=1
                for label,n in [('p53',P53),('tead',TEAD)] if any(k.startswith(label+'_') for k in kinds))
            events.append(e)
    validation=dict(locus_id=r.locus_id,human_reference_matches=True,blocks=len(blocks),selected_block=bi,
                    all_alignment_lengths_equal=len({len(a['seq']) for a in aa})==1,duplicate_species_records={k:v for k,v in counts.items() if v>1},
                    human_motif_scores_match=True)
    hr=next(x for x in rows if x['species']=='homo_sapiens')
    for label in ['p53','tead','tead_alt']:
        expected=getattr(r,label+'_score')
        if np.isfinite(expected) and np.isfinite(hr.get(label+'_score',np.nan)):
            assert abs(expected-hr[label+'_score'])<1e-7
    assert hr['spacing_bp']==r.spacing_bp
    return rows,events,validation

def main():
    setup();models=load_models();loci=pd.read_csv(OUT/'tables/pilot_loci.tsv',sep='\t')
    fasta=pysam.FastaFile(str(ROOT/'data/reference/hg38.primary_chr1_22_X.fa'))
    records=[];events=[];checks=[]
    for r in loci.itertuples():
        rr,ee,v=analyze_locus(r,models,fasta);records.extend(rr);events.extend(ee);checks.append(v)
    df=pd.DataFrame(records);ef=pd.DataFrame(events)
    df.to_csv(OUT/'tables/cross_species_motifs.tsv',sep='\t',index=False)
    ef.to_csv(OUT/'tables/candidate_branch_events.tsv',sep='\t',index=False)
    ext=df[~df.is_ancestor]
    pd.crosstab(ext.species,ext.state).reindex(SPECIES).fillna(0).astype(int).to_csv(OUT/'tables/species_state_counts.tsv',sep='\t')
    ls=[]
    for locus,g in df.groupby('locus_id'):
        e=g[~g.is_ancestor];a=g[g.is_ancestor & g.state.isin(GOOD)]
        passing=e[e.pair_pass];ancestor_pair=a[a.pair_pass]
        ee=ef[ef.locus_id==locus] if len(ef) else ef
        ls.append(dict(locus_id=locus,sampling_stratum=g.sampling_stratum.iloc[0],human_state=g.human_state.iloc[0],
                       evaluable_species=int(e.state.isin(GOOD).sum()),pair_species=len(passing),
                       distinct_pair_spacings=','.join(map(str,sorted(passing.spacing_bp.dropna().astype(int).unique()))),
                       ancestors_with_pair=len(ancestor_pair),ancestors_pair_names=';'.join(ancestor_pair.species),
                       candidate_event_count=len(ee),candidate_events=';'.join(sorted(set(','.join(ee.events).split(',')))) if len(ee) else '',
                       pair_retained_all_evaluable=bool(len(passing)>=3 and len(passing)==e.state.isin(GOOD).sum() and passing.spacing_bp.nunique()==1)))
    pd.DataFrame(ls).to_csv(OUT/'tables/locus_history_summary.tsv',sep='\t',index=False)
    # Every species comparison is paired on the exact same human insertion.
    comparisons=[]
    human=ext[ext.species=='homo_sapiens'].set_index('locus_id')
    for sp in SPECIES[1:]:
        sg=ext[ext.species==sp].set_index('locus_id')
        for locus,s in sg.iterrows():
            h=human.loc[locus]
            if h['state'] in GOOD and s['state'] in GOOD:
                comparisons.append(dict(locus_id=locus,species=sp,human_state=h['state'],other_state=s['state'],
                    both_pair=bool(h.pair_pass and s.pair_pass),human_spacing=h.spacing_bp,other_spacing=s.spacing_bp,
                    delta_spacing=s.spacing_bp-h.spacing_bp,exact_spacing_retained=bool(h.pair_pass and s.pair_pass and h.spacing_bp==s.spacing_bp),
                    p53_score_change=s.p53_score-h.p53_score,tead_score_change=s.tead_score-h.tead_score))
    pd.DataFrame(comparisons).to_csv(OUT/'tables/paired_species_comparisons.tsv',sep='\t',index=False)
    receipt=dict(loci=len(loci),records=len(df),extant_records=len(ext),ancestral_records=int(df.is_ancestor.sum()),
                 human_sequence_checks=sum(c.get('human_reference_matches',False) for c in checks),
                 alignment_checks=checks,ancestor_source='Ensembl release 116 10 primates EPO / Ortheus, cached per locus',
                 inference_limit='No ancestral posterior probabilities supplied; branch changes are candidates, not proven independent origins.',
                 quality_rule='Unique species record, >=60% of each 150-bp flank, >=70% aligned ACGT coverage of human LTR and >=65% identity; complete motif footprints.',
                 candidate_branch_events=len(ef),event_types=Counter(k for e in events for k in e['events'].split(',')))
    (OUT/'data/processed/comparative_summary.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({k:v for k,v in receipt.items() if k!='alignment_checks'},indent=2))

if __name__=='__main__':main()
