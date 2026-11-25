#!/usr/bin/env python3
"""Survey every local hg38 LTR10C interval; select a reproducible stratified pilot."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/ltr_tead_mpl')
import gzip
import hashlib
import json
import sys
from collections import Counter
import numpy as np
import pandas as pd
import pysam
import torch
from Bio import SeqIO
from common import *

def main():
    setup()
    checkpoint=torch.load(ROOT/'data/reference/hocomoco14/motifs_with_rc_aligned.pt',weights_only=False,map_location='cpu')
    annotation={x['name']:x for x in map(json.loads,(ROOT/'data/reference/hocomoco14/data/hocomoco/H14CORE_annotation.jsonl').open())}
    models={}
    for name in [P53,TEAD,TEAD_ALT]:
        w=checkpoint['motif_kernels'][checkpoint['motif_names'].index(name)].detach().cpu().numpy().astype(np.float32)
        active=np.flatnonzero(np.any(w!=0,axis=1));first,last=int(active[0]),int(active[-1])
        models[name]=dict(name=name,pwm=w[first:last+1].T.astype(float).tolist(),width=last-first+1,
                          center_from_start=15-first,threshold=max(0.,float(annotation[name]['standard_thresholds']['0.001'])),
                          official_threshold=float(annotation[name]['standard_thresholds']['0.001']))
    (OUT/'data/processed/pwm_models.json').write_text(json.dumps(models,indent=2)+'\n');models=load_models()
    with gzip.open(ROOT/'data/reference/repeatmasker/Dfam-current-RepeatMasker.lib.gz','rt') as f:
        library={r.id.split('#')[0]:str(r.seq).upper() for r in SeqIO.parse(f,'fasta')}
    cons=library['LTR10C'];(OUT/'data/processed/LTR10C_consensus.fa').write_text('>LTR10C\n'+cons+'\n')
    consensus_rows=[]
    for name in ['LTR10A','LTR10B','LTR10B1','LTR10B2','LTR10C','LTR10D','LTR10E','LTR10F','LTR10G']:
        seq=library[name];mp,identity=align_to_consensus(cons,seq);r=dict(subfamily=name,length=len(seq),identity_to_LTR10C=identity)
        found={n:mapped_motif(seq,mp,MODEL_STARTS[n],m) for n,m in models.items()}
        for n,label in [(P53,'p53'),(TEAD,'tead'),(TEAD_ALT,'tead_alt')]:
            for k,v in found[n].items():r[label+'_'+k]=v
        r['spacing']=found[TEAD]['start']+models[TEAD]['center_from_start']-found[P53]['start']-models[P53]['center_from_start'] if all(found[n]['start'] is not None for n in [P53,TEAD]) else np.nan
        consensus_rows.append(r)
    pd.DataFrame(consensus_rows).to_csv(OUT/'tables/related_consensus_motifs.tsv',sep='\t',index=False)
    source=BASE/'unified_module_features'
    witnesses=pd.read_csv(source/'te_consensus_exploration/genomic_supporting_region_witnesses.tsv.gz',sep='\t')
    witnesses=witnesses[(witnesses.feature_id=='U00832')&witnesses.compatible_subfamilies.str.split(',').apply(lambda x:'LTR10C' in x)]
    witnesses.to_csv(OUT/'tables/original_U00832_LTR10C_witnesses.tsv',sep='\t',index=False)
    witness_by_chr={c:g for c,g in witnesses.groupby('chrom')}
    intervals=[]
    with gzip.open(ROOT/'data/reference/repeatmasker/hg38_ucsc_rmsk_primary.bed.gz','rt') as f:
        for l in f:
            x=l.strip().split('\t')
            if x[3]=='LTR10C':intervals.append(x)
    fasta=pysam.FastaFile(str(ROOT/'data/reference/hg38.primary_chr1_22_X.fa'))
    rows=[];sequences={};mappings={}
    for i,x in enumerate(intervals):
        chrom,start,end,name,cl,fam,strand=x[:7];start,end=int(start),int(end)
        locus=f'{chrom}_{start}_{end}';seq=fasta.fetch(chrom,start,end).upper()
        if strand=='-':seq=rc(seq)
        sequences[locus]=seq;mp,identity=align_to_consensus(cons,seq);mappings[locus]=mp
        r=dict(locus_id=locus,chrom=chrom,start=start,end=end,strand=strand,length=len(seq),repeat_name=name,
               consensus_aligned_bases=len(mp),consensus_identity=identity,repeat_divergence_per_mille=int(x[8]))
        found={n:mapped_motif(seq,mp,MODEL_STARTS[n],m) for n,m in models.items()}
        for n,label in [(P53,'p53'),(TEAD,'tead'),(TEAD_ALT,'tead_alt')]:
            for k,v in found[n].items():r[label+'_'+k]=v
        spacing=found[TEAD]['start']+models[TEAD]['center_from_start']-found[P53]['start']-models[P53]['center_from_start'] if all(found[n]['start'] is not None for n in [P53,TEAD]) else np.nan
        r['spacing_bp']=spacing;r['state']=pair_state(found[P53],found[TEAD],spacing)
        candidates=witness_by_chr.get(chrom,pd.DataFrame(columns=witnesses.columns))
        hits=candidates[(candidates.p53_center_genomic>=start)&(candidates.p53_center_genomic<end)]
        r['original_witness_count']=len(hits);r['original_region_ids']=','.join(hits.region_id)
        r['original_modules']=','.join(sorted(set(','.join(hits.passing_member_modules).split(','))-set([''])))
        center=found[P53]['start']+models[P53]['center_from_start'] if found[P53]['start'] is not None else None
        r['canonical_p53_genomic_center']=start+center if center is not None and strand=='+' else end-1-center if center is not None else np.nan
        r['original_anchor_matches_canonical']=bool(len(hits) and (hits.p53_center_genomic==r['canonical_p53_genomic_center']).any())
        # Both complete motif footprints must map before entering comparative sampling.
        r['pilot_eligible']=len(seq)>=400 and identity>=.70 and all(found[n]['status'] in ['pass','weak'] for n in [P53,TEAD])
        # Search all passing p53 and TEAD hits in each oriented LTR as a separate descriptive check.
        ps=scores(seq,models[P53]);ts=scores(seq,models[TEAD]);ph=np.flatnonzero(ps>models[P53]['threshold']);th=np.flatnonzero(ts>models[TEAD]['threshold'])
        pairds=th[:,None]+models[TEAD]['center_from_start']-ph[None,:]-models[P53]['center_from_start']
        r['any_pair_80_85']=bool(((pairds>=80)&(pairds<=85)).any());r['p53_hit_count']=len(ph);r['tead_hit_count']=len(th)
        rows.append(r)
    df=pd.DataFrame(rows)
    # Flag nearby same-strand annotation fragments; do not silently count a merged insertion.
    df['nearby_same_strand_fragment']=False
    for (chrom,strand),g in df.groupby(['chrom','strand']):
        g=g.sort_values('start')
        for a,b in zip(g.itertuples(),list(g.itertuples())[1:]):
            if b.start-a.end<200:df.loc[[a.Index,b.Index],'nearby_same_strand_fragment']=True
    df['pilot_eligible'] &= ~df.nearby_same_strand_fragment
    def stratum(r):
        if r.state=='pair_80_85':return 'pair_observed' if r.original_witness_count else 'pair_other_copy'
        return r.state
    df['sampling_stratum']=df.apply(stratum,axis=1)
    df.to_csv(OUT/'tables/human_LTR10C_copies.tsv',sep='\t',index=False)
    (OUT/'data/processed/human_LTR10C.fa').write_text(''.join(f'>{k}\n{v}\n' for k,v in sequences.items()))
    (OUT/'data/processed/consensus_to_human_maps.json').write_text(json.dumps(mappings)+'\n')
    rng=np.random.default_rng(2358);selected=[]
    # Up to 96 loci; allocation fixed by human state, never comparative result.
    limits={'pair_observed':24,'pair_other_copy':24,'p53_only':16,'tead_only':16,'both_weak':8,'pair_other_spacing':8}
    for group,n in limits.items():
        candidates=df[df.pilot_eligible & df.sampling_stratum.eq(group)]
        if len(candidates):selected.extend(rng.choice(candidates.index,size=min(n,len(candidates)),replace=False).tolist())
    pilot=df.loc[selected].sort_values(['sampling_stratum','chrom','start']).copy()
    pilot['stratum_population']=pilot.sampling_stratum.map(df[df.pilot_eligible].sampling_stratum.value_counts())
    pilot['stratum_sample_size']=pilot.sampling_stratum.map(pilot.sampling_stratum.value_counts())
    pilot.to_csv(OUT/'tables/pilot_loci.tsv',sep='\t',index=False)
    summary=dict(feature_id='U00832',motif=TEAD,interval=[80,85],consensus_spacing=82,
                 annotated_intervals=len(df),pilot_eligible=int(df.pilot_eligible.sum()),pilot_loci=len(pilot),
                 human_states=df.state.value_counts().to_dict(),pilot_strata=pilot.sampling_stratum.value_counts().to_dict(),
                 original_witness_regions=len(witnesses),original_witness_intervals=int((df.original_witness_count>0).sum()),
                 nearby_fragment_intervals=int(df.nearby_same_strand_fragment.sum()),seed=2358,
                 limitations=['Intervals are RepeatMasker annotations; no full provirus reconstruction. Nearby fragments excluded from pilot.',
                              'Survey is hg38 chr1-22/X only; human reference sequence, not population fixation.',
                              'Comparative pilot is stratified; unweighted percentages are not subfamily population estimates.'])
    (OUT/'data/processed/human_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
