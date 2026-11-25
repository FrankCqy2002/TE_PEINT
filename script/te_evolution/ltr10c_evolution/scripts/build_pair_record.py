"""Observed homologous motif-pair records; no ancestral or selection inference.

Pair identity requires identical aligned footprint columns, feature and p53
orientation. All passing pairs in any sampled ortholog seed sites. Footprint
indels remain unresolved rather than being mistaken for motif substitutions.
"""

# Resolve dataset/result locations while keeping saved provenance unchanged.
from pathlib import Path as _TEPath
import sys as _te_sys
_TE_REPO = next(p for p in _TEPath(__file__).resolve().parents if (p / 'AGENTS.md').is_file())
if str(_TE_REPO) not in _te_sys.path:
    _te_sys.path.insert(0, str(_TE_REPO))
from src.te_evolution.paths import resolve as _te_path, pair_input as _te_input

from pathlib import Path
import argparse, csv, gzip, hashlib, json, os, sys
sys.dont_write_bytecode = True
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np
import pandas as pd
from Bio import SeqIO
import MOODS.scan

ROOT = _TE_REPO
OUT = _te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/pair_record')
P53 = 'P53.H14CORE.0.P.B'
SPECIES = ['hg38','panTro6','panPan2','gorGor4','ponAbe3','nomLeu3','rheMac10','macFas5','papAnu4','chlSab2','calJac4']
MODEL = json.loads((_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/config/frozen_grammar/motif_models.json')).read_text())
for model in MODEL.values(): model['pwm'] = np.asarray(model['pwm'])


def rc(seq): return seq.translate(str.maketrans('ACGTN','TGCAN'))[::-1]


def score(word, name, strand):
    if strand == '-': word = rc(word)
    m = MODEL[name]
    if len(word) != m['width'] or set(word) - set('ACGT'): return None
    return float(m['pwm'][['ACGT'.index(c) for c in word], np.arange(len(word))].sum())


def encode_alignment(seq):
    cols = np.flatnonzero(np.asarray(list(seq)) != '-')
    return dict(aligned=seq, seq=seq.replace('-',''), cols=cols,
                before=np.r_[0,np.cumsum(np.asarray(list(seq)) != '-')],
                first=int(cols[0]), last=int(cols[-1]))


def project(a, columns, name, strand):
    lo, hi = columns[0], columns[-1]
    raw = a['aligned'][lo:hi+1]
    word = raw.replace('-','')
    start, end = int(a['before'][lo]), int(a['before'][hi+1])
    if lo < a['first'] or hi > a['last']:
        status = 'terminal_unobservable'
    elif set(word) - set('ACGT'):
        status = 'ambiguous_bases'
    elif tuple(lo + i for i,c in enumerate(raw) if c != '-') != columns:
        status = 'footprint_indel_ambiguous'
    else:
        status = 'intact'
    value = score(word, name, strand) if status == 'intact' else None
    return dict(status=status, start=start, end=end, word=word,
                score=value, passed=None if value is None else int(value > MODEL[name]['threshold']))


def center(hit, name, strand):
    m = MODEL[name]
    return hit['start'] + (m['center'] if strand == '+' else m['width']-1-m['center'])


def genomic(hit, meta):
    if meta.strand == '+': return int(meta.genoStart)+hit['start'], int(meta.genoStart)+hit['end']
    return int(meta.genoEnd)-hit['end'], int(meta.genoEnd)-hit['start']


def writer(path, fields):
    stream = gzip.open(path,'wt') if str(path).endswith('.gz') else open(path,'w')
    w = csv.DictWriter(stream, fieldnames=fields, delimiter='\t', lineterminator='\n', extrasaction='raise')
    w.writeheader()
    return stream, w


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--limit',type=int);args=parser.parse_args()
    out = OUT if args.limit is None else _te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/pair_record_smoke')
    out.mkdir(parents=True,exist_ok=True)
    f = pd.read_csv(_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/config/frozen_grammar/features.tsv'),sep='\t')
    features = list(f.itertuples()); byname={n:list(g.itertuples()) for n,g in f.groupby('motif_name')}
    groups=pd.read_csv(_te_path(_TE_REPO / 'data/ltr10_primates/processed/orthologs/analysis_groups.tsv'),sep='\t')
    if args.limit: groups=groups.head(args.limit)
    md=pd.read_csv(_te_path(_TE_REPO / 'data/ltr10_primates/processed/orthologs/copies.tsv'),sep='\t')
    lookup={(r.locus_id,r.assembly):r for r in md.itertuples()}
    prov={}
    for r in pd.read_csv(_te_path(_TE_REPO / 'data/ltr10_primates/processed/orthologs/known_proviral_pairs.tsv'),sep='\t').itertuples():
        prov[r.left_locus]=r.pair_id;prov[r.right_locus]=r.pair_id
    names=sorted(set(f.motif_name)|{P53})
    scan=MOODS.scan.Scanner(7)
    scan.set_motifs([MODEL[n]['pwm'].tolist() for n in names],[.25]*4,[MODEL[n]['threshold'] for n in names])
    sitefields=['site_id','locus_id','feature_id','partner_model','p53_strand_LTR','partner_strand_LTR','block','known_proviral_pair',
                'p53_alignment_columns','partner_alignment_columns','seed_species','seed_species_count','overlapping_site_count',
                'p53_threshold','partner_threshold','spacing_min','spacing_max']
    statefields=['site_id','locus_id','feature_id','assembly','interval_id','orthology_evidence','annotation_name','block','known_proviral_pair',
                 'chrom','LTR_genomic_strand','p53_genomic_strand','partner_genomic_strand','p53_start_LTR','p53_end_LTR','partner_start_LTR','partner_end_LTR',
                 'p53_genomic_start','p53_genomic_end','partner_genomic_start','partner_genomic_end',
                 'p53_word_LTR','partner_word_LTR','p53_footprint_status','partner_footprint_status','p53_score','partner_score','p53_pass','partner_pass',
                 'signed_spacing_bp','spacing_in_window','spacer_status','grammar_state','observed_seed_pair',
                 'other_qualifying_pair_count','human_alignment_identity','human_aligned_acgt','human_pairwise_QC']
    compfields=['site_id','locus_id','feature_id','assembly','block','human_state','other_state','observed_comparison',
                'human_spacing','other_spacing','spacing_delta_other_minus_human','spacer_net_length_change','p53_substitutions','partner_substitutions',
                'spacer_insertion_columns','spacer_deletion_columns','comparison_QC','other_alternative_qualifying_pairs']
    occfields=['locus_id','assembly','feature_id','ortholog_available','sequence_length','ambiguous_bases','observed_pair_count','observed_occurrence',
               'homologous_sites_evaluated','fully_callable_sites','unresolved_sites','intact_motif_pairs','pairs_in_window']
    handles=[]
    for name,fields in [('sites.tsv.gz',sitefields),('states.tsv.gz',statefields),('human_comparisons.tsv.gz',compfields),('locus_feature_inventory.tsv.gz',occfields)]:
        stream,w=writer(out/name,fields);handles.append(stream)
        if name.startswith('sites'):sw=w
        elif name.startswith('states'):tw=w
        elif name.startswith('human_'):cw=w
        else:ow=w
    availability=[];counts=dict(loci=0,sequences=0,features=len(f),sites=0,state_rows=0,comparison_rows=0,direct_scan_score_checks=0)
    for gi,g in enumerate(groups.itertuples()):
        seqs={r.id:str(r.seq).upper() for r in SeqIO.parse(_te_path(_TE_REPO / 'data/ltr10_primates/processed/orthologs/alignments' / (f'{g.locus_id}.fa')),'fasta')}
        assert 'hg38' in seqs and 'panTro6' in seqs
        assert len({len(s) for s in seqs.values()})==1
        al={db:encode_alignment(s) for db,s in seqs.items()}
        for db,a in al.items():
            meta=lookup[g.locus_id,db];assert len(a['seq'])==int(meta.length)==int(meta.genoEnd-meta.genoStart)
        sites={};observed={db:{ff.feature_id:0 for ff in features} for db in seqs}
        for db,a in al.items():
            for strand in ['+','-']:
                s=a['seq'] if strand=='+' else rc(a['seq'])
                hit={}
                for n,found in zip(names,scan.scan(s)):
                    m=MODEL[n];vals=[]
                    for h in found:
                        if h.pos<0 or h.pos+m['width']>len(s) or h.score<=m['threshold']:continue
                        word=s[h.pos:h.pos+m['width']]
                        if set(word)-set('ACGT'):continue
                        vals.append((int(h.pos),float(h.score)))
                    hit[n]=vals
                for ps,pv in hit[P53]:
                    pstart=ps if strand=='+' else len(s)-ps-MODEL[P53]['width']
                    pc=tuple(int(c) for c in a['cols'][pstart:pstart+MODEL[P53]['width']])
                    for n,fs in byname.items():
                        m=MODEL[n]
                        for ts,tv in hit[n]:
                            distance=ts+m['center']-ps-MODEL[P53]['center']
                            for ff in fs:
                                if not ff.scoring_start_bp<=distance<=ff.scoring_end_bp:continue
                                tstart=ts if strand=='+' else len(s)-ts-m['width']
                                tc=tuple(int(c) for c in a['cols'][tstart:tstart+m['width']])
                                key=(ff.feature_id,strand,pc,tc)
                                if key not in sites:sites[key]=dict(f=ff,seed=set())
                                sites[key]['seed'].add(db);observed[db][ff.feature_id]+=1
                                if counts['direct_scan_score_checks']<10000:
                                    assert abs(score(a['seq'][pstart:pstart+MODEL[P53]['width']],P53,strand)-pv)<1e-6
                                    assert abs(score(a['seq'][tstart:tstart+m['width']],n,strand)-tv)<1e-6
                                    counts['direct_scan_score_checks']+=1
        # Overlap flags describe alternative candidates, not proof of homology.
        byfeature={}
        for key in sites:byfeature.setdefault((key[0],key[1]),[]).append(key)
        tally={(db,ff.feature_id):dict(homologous_sites_evaluated=0,fully_callable_sites=0,unresolved_sites=0,intact_motif_pairs=0,pairs_in_window=0) for db in seqs for ff in features}
        qc={}
        for db,a in al.items():
            hh=seqs['hg38'];tt=a['aligned'];valid=[(x,y) for x,y in zip(hh,tt) if x in 'ACGT' and y in 'ACGT']
            n=len(valid);identity=sum(x==y for x,y in valid)/n if n else 0
            passed=n>=200 and n/len(al['hg38']['seq'])>=.6 and n/len(a['seq'])>=.6 and identity>=.65
            qc[db]=(n,identity,passed)
        for key,data in sorted(sites.items()):
            fid,strand,pc,tc=key;ff=data['f'];n=ff.motif_name
            sid=g.locus_id+'_'+hashlib.sha256(repr(key).encode()).hexdigest()[:16]
            partnerstrand=strand if not n.endswith('_RC') else ('-' if strand=='+' else '+')
            overlap=sum(k!=key and max(pc[0],k[2][0])<=min(pc[-1],k[2][-1]) and max(tc[0],k[3][0])<=min(tc[-1],k[3][-1]) for k in byfeature[fid,strand])
            sw.writerow(dict(site_id=sid,locus_id=g.locus_id,feature_id=fid,partner_model=n,p53_strand_LTR=strand,partner_strand_LTR=partnerstrand,
                block=g.block,known_proviral_pair=prov.get(g.locus_id,''),p53_alignment_columns=','.join(map(str,pc)),partner_alignment_columns=','.join(map(str,tc)),
                seed_species=','.join(db for db in SPECIES if db in data['seed']),seed_species_count=len(data['seed']),overlapping_site_count=overlap,
                p53_threshold=MODEL[P53]['threshold'],partner_threshold=MODEL[n]['threshold'],spacing_min=ff.scoring_start_bp,spacing_max=ff.scoring_end_bp))
            rows={};hits={}
            lo=min(pc[0],tc[0]);hi=max(pc[-1],tc[-1])
            spacerlo=min(pc[-1],tc[-1])+1;spacerhi=max(pc[0],tc[0])
            for db,a in al.items():
                meta=lookup[g.locus_id,db];p=project(a,pc,P53,strand);t=project(a,tc,n,strand);hits[db]=(p,t)
                intact=p['status']==t['status']=='intact'
                d=(center(t,n,strand)-center(p,P53,strand))*(1 if strand=='+' else -1) if intact else None
                inside=None if d is None else int(ff.scoring_start_bp<=d<=ff.scoring_end_bp)
                spacer=a['aligned'][spacerlo:spacerhi].replace('-','') if spacerhi>spacerlo else ''
                spstatus='overlapping_motifs' if spacerhi<=spacerlo else 'ambiguous_bases' if set(spacer)-set('ACGT') else 'callable'
                if not intact:state='unresolved_footprint'
                elif spstatus=='ambiguous_bases':state='unresolved_spacer'
                elif not p['passed'] and not t['passed']:state='both_motifs_below_threshold'
                elif not p['passed']:state='p53_below_threshold'
                elif not t['passed']:state='partner_below_threshold'
                elif inside:state='both_motifs_spacing_in_window'
                else:state='both_motifs_spacing_outside_window'
                gs,ge=genomic(p,meta);ts,te=genomic(t,meta)
                pg=strand if meta.strand=='+' else ('-' if strand=='+' else '+')
                tg=partnerstrand if meta.strand=='+' else ('-' if partnerstrand=='+' else '+')
                qualifies=int(db in data['seed'])
                # Ambiguous spacer can coexist with observed motif hits; strict record remains unresolved.
                if qualifies:assert intact and p['passed'] and t['passed'] and inside
                row=dict(site_id=sid,locus_id=g.locus_id,feature_id=fid,assembly=db,interval_id=meta.interval_id,
                    orthology_evidence=meta.orthology_evidence,annotation_name=meta.repName,block=g.block,known_proviral_pair=prov.get(g.locus_id,''),
                    chrom=meta.genoName,LTR_genomic_strand=meta.strand,p53_genomic_strand=pg,partner_genomic_strand=tg,
                    p53_start_LTR=p['start'],p53_end_LTR=p['end'],partner_start_LTR=t['start'],partner_end_LTR=t['end'],
                    p53_genomic_start=gs,p53_genomic_end=ge,partner_genomic_start=ts,partner_genomic_end=te,
                    p53_word_LTR=p['word'],partner_word_LTR=t['word'],p53_footprint_status=p['status'],partner_footprint_status=t['status'],
                    p53_score=p['score'],partner_score=t['score'],p53_pass=p['passed'],partner_pass=t['passed'],signed_spacing_bp=d,spacing_in_window=inside,
                    spacer_status=spstatus,grammar_state=state,observed_seed_pair=qualifies,other_qualifying_pair_count=observed[db][fid]-qualifies,
                    human_alignment_identity=round(qc[db][1],6),human_aligned_acgt=qc[db][0],human_pairwise_QC=int(qc[db][2]))
                rows[db]=row;tw.writerow(row);counts['state_rows']+=1
                tt=tally[db,fid];tt['homologous_sites_evaluated']+=1
                tt['unresolved_sites']+=int(state.startswith('unresolved'))
                tt['fully_callable_sites']+=int(not state.startswith('unresolved'))
                tt['intact_motif_pairs']+=int(intact and p['passed']==1 and t['passed']==1)
                tt['pairs_in_window']+=int(state=='both_motifs_spacing_in_window')
            h=rows['hg38'];hp,ht=hits['hg38']
            for db,r in rows.items():
                if db=='hg38':continue
                unresolved=h['grammar_state'].startswith('unresolved') or r['grammar_state'].startswith('unresolved')
                hh=h['grammar_state']=='both_motifs_spacing_in_window';rr=r['grammar_state']=='both_motifs_spacing_in_window'
                cmp='unresolved' if unresolved else 'both_in_window' if hh and rr else 'human_only_in_window' if hh else 'other_only_in_window' if rr else 'neither_in_window'
                p,t=hits[db];delta=None if h['signed_spacing_bp'] is None or r['signed_spacing_bp'] is None else r['signed_spacing_bp']-h['signed_spacing_bp']
                aa=seqs['hg38'][spacerlo:spacerhi];bb=seqs[db][spacerlo:spacerhi]
                indels=not unresolved and spacerhi>spacerlo
                ins=sum(x=='-' and y!='-' for x,y in zip(aa,bb)) if indels else None
                dels=sum(x!='-' and y=='-' for x,y in zip(aa,bb)) if indels else None
                ps=sum(x!=y for x,y in zip(hp['word'],p['word'])) if hp['status']==p['status']=='intact' else None
                ts=sum(x!=y for x,y in zip(ht['word'],t['word'])) if ht['status']==t['status']=='intact' else None
                cw.writerow(dict(site_id=sid,locus_id=g.locus_id,feature_id=fid,assembly=db,block=g.block,human_state=h['grammar_state'],other_state=r['grammar_state'],
                    observed_comparison=cmp,human_spacing=h['signed_spacing_bp'],other_spacing=r['signed_spacing_bp'],spacing_delta_other_minus_human=delta,
                    spacer_net_length_change=None if ins is None else ins-dels,p53_substitutions=ps,partner_substitutions=ts,
                    spacer_insertion_columns=ins,spacer_deletion_columns=dels,comparison_QC=int(qc[db][2]),other_alternative_qualifying_pairs=r['other_qualifying_pair_count']))
                counts['comparison_rows']+=1
            counts['sites']+=1
        for db in SPECIES:
            available=db in seqs
            availability.append(dict(locus_id=g.locus_id,assembly=db,ortholog_available=int(available),sequence_length=len(al[db]['seq']) if available else None,
                                     reason='collected_ortholog' if available else 'ortholog_not_available_not_a_biological_absence'))
            if not available:continue
            for ff in features:
                bad=sum(c not in 'ACGT' for c in al[db]['seq'])
                number=observed[db][ff.feature_id]
                ow.writerow(dict(locus_id=g.locus_id,assembly=db,feature_id=ff.feature_id,ortholog_available=1,sequence_length=len(al[db]['seq']),ambiguous_bases=bad,
                    observed_pair_count=number,observed_occurrence=1 if number else '' if bad else 0,**tally[db,ff.feature_id]))
        counts['loci']+=1;counts['sequences']+=len(seqs)
        if (gi+1)%10==0:print(json.dumps(counts),flush=True)
    for stream in handles:stream.close()
    pd.DataFrame(availability).to_csv(out/'locus_species_availability.tsv',sep='\t',index=False)
    counts.update(pair_identity='feature, p53 orientation, exact aligned footprint-column vectors',
                  ascertainment='union of observed passing grammar pairs across available species; descriptive only',
                  inference='no ancestral direction, preferential-retention test or functional claim',
                  absent_species='recorded in locus_species_availability.tsv; not fabricated as absent grammar states')
    (out/'summary.json').write_text(json.dumps(counts,indent=2)+'\n')
    print(json.dumps(counts,indent=2),flush=True)


if __name__=='__main__':main()
