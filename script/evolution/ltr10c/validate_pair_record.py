"""Validate coordinates, positive calls, old TEAD results and input provenance."""

# Resolve dataset/result locations while keeping saved provenance unchanged.
from pathlib import Path as _TEPath
import sys as _te_sys
_TE_REPO = next(p for p in _TEPath(__file__).resolve().parents if (p / 'AGENTS.md').is_file())
if str(_TE_REPO) not in _te_sys.path:
    _te_sys.path.insert(0, str(_TE_REPO))
from src.te_evolution.paths import resolve as _te_path, pair_input as _te_input

from pathlib import Path
import hashlib,json,sys
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
from Bio import SeqIO
from build_pair_record import ROOT,OUT,MODEL,P53,encode_alignment,project,score,rc


def source(old,new):
    p=_te_path(_TE_REPO / '.' / (old))
    return p if p.exists() else _te_path(_TE_REPO / 'te_evolution' / (new))


def main():
    checks={}
    md=pd.read_csv(_te_path(_TE_REPO / 'data/ltr10_primates/processed/orthologs/copies.tsv'),sep='\t')
    groups=pd.read_csv(_te_path(_TE_REPO / 'data/ltr10_primates/processed/orthologs/groups.tsv'),sep='\t')
    assert len(groups)==375 and (groups.human_length>250).all()
    checks['375_human_gt250_with_chimp']=True
    data={}
    for r in groups.itertuples():
        a={x.id:str(x.seq).upper() for x in SeqIO.parse(_te_path(_TE_REPO / 'data/ltr10_primates/processed/orthologs/alignments' / (f'{r.locus_id}.fa')),'fasta')}
        assert 'hg38' in a and 'panTro6' in a
        for db,s in a.items():data[r.locus_id,db]=s.replace('-','')
    checks['2588_aligned_sequences']=len(data)==2588
    # Independent comparison with the pre-existing all-copy occurrence calls.
    oldmd=pd.read_csv(source('25_ltr10c_grammar_states/tables/copy_metadata.tsv','data/ltr10c_occurrence/tables/copy_metadata.tsv'),sep='\t')
    oldf=pd.read_csv(source('25_ltr10c_grammar_states/tables/features.tsv','data/grammar_catalogue/features.tsv'),sep='\t')
    old=np.load(source('25_ltr10c_grammar_states/matrix.npz','data/ltr10c_occurrence/matrix.npz'))['any_anchor']
    copyidx={x:i for i,x in enumerate(oldmd.copy_id)};featureidx={x:i for i,x in enumerate(oldf.feature_id)}
    idx={(r.locus_id,r.assembly):copyidx[r.interval_id] for r in md.itertuples() if r.interval_id in copyidx}
    cells=0;common=set()
    for chunk in pd.read_csv(_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/pair_record/locus_feature_inventory.tsv.gz'),sep='\t',chunksize=100000):
        rows=np.array([idx.get((l,d),-1) for l,d in zip(chunk.locus_id,chunk.assembly)])
        cols=np.array([featureidx[x] for x in chunk.feature_id]);valid=rows>=0
        observed=chunk.observed_occurrence.fillna(-1).to_numpy(dtype=int)
        assert np.array_equal(observed[valid],old[rows[valid],cols[valid]])
        cells+=int(valid.sum());common.update(rows[valid])
    checks['existing_occurrence_matrix_exact_match']=True
    # Footprint projection edge cases; an indel must not silently become motif loss.
    s='ACGT'*25;cols=tuple(range(10,31))
    assert project(encode_alignment(s),cols,P53,'+')['status']=='intact'
    for strand in ['+','-']:
        p=project(encode_alignment(s),cols,P53,strand)
        word=s[10:31] if strand=='+' else rc(s[10:31])
        direct=sum(MODEL[P53]['pwm']['ACGT'.index(c),j] for j,c in enumerate(word))
        assert abs(p['score']-direct)<1e-9
    assert project(encode_alignment(s[:20]+'-'+s[21:]),cols,P53,'+')['status']=='footprint_indel_ambiguous'
    assert project(encode_alignment('-'*12+s[12:]),cols,P53,'+')['status']=='terminal_unobservable'
    assert project(encode_alignment(s[:20]+'N'+s[21:]),cols,P53,'+')['status']=='ambiguous_bases'
    checks['both_strands_indel_truncation_and_ambiguity']=True
    sites=pd.read_csv(_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/pair_record/sites.tsv.gz'),sep='\t')
    assert sites.site_id.is_unique
    sidx=sites.set_index('site_id');tead=[];states=0;seedchecks=0;genomechecks=0
    meta={(r.locus_id,r.assembly):r for r in md.itertuples()}
    for chunk in pd.read_csv(_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/pair_record/states.tsv.gz'),sep='\t',chunksize=50000,low_memory=False):
        assert chunk.site_id.isin(sidx.index).all()
        assert chunk[['site_id','assembly']].duplicated().sum()==0
        for r in chunk.sample(min(100,len(chunk)),random_state=2358).itertuples():
            seq=data[r.locus_id,r.assembly];m=meta[r.locus_id,r.assembly];n=sidx.loc[r.site_id,'partner_model'];strand=sidx.loc[r.site_id,'p53_strand_LTR']
            for prefix,model in [('p53',P53),('partner',n)]:
                start,end=getattr(r,prefix+'_start_LTR'),getattr(r,prefix+'_end_LTR')
                assert 0<=start<=end<=len(seq)
                expected=(int(m.genoStart)+start,int(m.genoStart)+end) if m.strand=='+' else (int(m.genoEnd)-end,int(m.genoEnd)-start)
                assert expected==(getattr(r,prefix+'_genomic_start'),getattr(r,prefix+'_genomic_end'))
                if getattr(r,prefix+'_footprint_status')=='intact':
                    assert abs(score(seq[start:end],model,strand)-getattr(r,prefix+'_score'))<1e-8
                genomechecks+=1
        pos=chunk[chunk.observed_seed_pair.eq(1)]
        assert (pos.p53_pass.eq(1)&pos.partner_pass.eq(1)&pos.spacing_in_window.eq(1)).all()
        bad=chunk.grammar_state.str.startswith('unresolved')
        assert chunk.loc[chunk.grammar_state.eq('both_motifs_spacing_in_window'),'spacing_in_window'].eq(1).all()
        seedchecks+=len(pos);states+=len(chunk)
        tead.append(chunk[chunk.feature_id.eq('U00832')])
    checks['site_identity_seed_calls_and_coordinate_samples']=True
    t=pd.concat(tead).merge(sites[['site_id','p53_strand_LTR']],on='site_id',validate='many_to_one')
    st={(r.site_id,r.assembly):r for r in t.itertuples()}
    seeds={}
    for r in t[t.observed_seed_pair.eq(1)].itertuples():
        key=(r.locus_id,r.assembly,r.p53_strand_LTR,r.p53_start_LTR,r.partner_start_LTR)
        assert key not in seeds;seeds[key]=r.site_id
    oldret=pd.read_csv(_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/inputs/previous_TEAD_spacing_retention.tsv'),sep='\t')
    n=0;differences=[]
    for r in oldret.itertuples():
        src,dst=r.contrast.split('__');sid=seeds[(r.locus_id,src,r.strand,r.p53_start,r.tead_start)];a=st[sid,src];b=st[sid,dst]
        if r.both_motifs_retained:
            assert b.p53_pass==b.partner_pass==1
            assert a.signed_spacing_bp==r.source_distance and b.signed_spacing_bp==r.target_distance
            assert b.spacing_in_window==r.retained
            n+=1
        elif b.grammar_state=='both_motifs_spacing_in_window':differences.append((r.locus_id,r.contrast))
    assert not differences
    checks['prior_TEAD_conditional_spacing_exact_match']=True
    checks['all_summary_counts_match']=len(sites)==json.loads((_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/pair_record/summary.json')).read_text())['sites'] and states==json.loads((_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/pair_record/summary.json')).read_text())['state_rows']
    hashes=[]
    for p in sorted((_te_path(_TE_REPO / 'data/ltr10_primates/processed/orthologs/alignments')).glob('*.fa'))+list((_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/config/frozen_grammar')).glob('*')):
        if p.is_file():hashes.append(dict(path=str(p.relative_to(_TE_REPO)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    pd.DataFrame(hashes).to_csv(_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/pair_record/input_hashes.tsv'),sep='\t',index=False)
    result=dict(passed=all(checks.values()),checks=checks,old_occurrence_copies_compared=len(common),old_occurrence_cells_compared=cells,
                prior_TEAD_conditional_rows_reproduced=n,all_seed_positive_rows_checked=seedchecks,coordinate_and_score_samples_checked=genomechecks,
                qualification='Technical and descriptive validation; not validation of orthology at every locus, evolutionary direction, or selection.')
    (_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/pair_record/validation.json')).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
