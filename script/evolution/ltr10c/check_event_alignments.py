"""Independent local pairwise alignment sensitivity for indel candidates.

Uses two affine-gap scoring schemes and reports placement ambiguity explicitly.
This is a sensitivity check on the same assemblies, not independent sequence data.
"""

# Resolve dataset/result locations while keeping saved provenance unchanged.
from pathlib import Path as _TEPath
import sys as _te_sys
_TE_REPO = next(p for p in _TEPath(__file__).resolve().parents if (p / 'AGENTS.md').is_file())
if str(_TE_REPO) not in _te_sys.path:
    _te_sys.path.insert(0, str(_TE_REPO))
from src.te_evolution.paths import resolve as _te_path, pair_input as _te_input

from pathlib import Path
import json,sys
sys.dont_write_bytecode=True
import pandas as pd
from Bio import SeqIO,Align
from build_event_catalogue import ROOT,OUT


def gaps_and_pairs(alignment):
    coord=alignment.coordinates;gaps=[];pairs=[]
    for k in range(coord.shape[1]-1):
        x0,y0=int(coord[0,k]),int(coord[1,k]);x1,y1=int(coord[0,k+1]),int(coord[1,k+1])
        if x1>x0 and y1==y0:gaps.append((-1,tuple(range(x0,x1)),y0))
        elif y1>y0 and x1==x0:gaps.append((1,tuple(range(y0,y1)),x0))
        else:
            assert x1-x0==y1-y0
            pairs.extend((x0+j,y0+j) for j in range(x1-x0))
    return gaps,set(pairs)


def main():
    events=pd.read_csv(_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/event_catalogue/events.tsv'),sep='\t',keep_default_na=False).set_index('event_id')
    links=pd.read_csv(_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/event_catalogue/event_grammar_links.tsv.gz'),sep='\t',usecols=['event_id','assembly','effect_role','feature_id','single_substitution_toggles_human_motif'])
    selected=set(events[events.event_type.eq('indel_tract')].index)
    # Add illustrative high-impact and TEAD-partner substitution candidates.
    sub=events[events.event_type.eq('substitution')].sort_values('features_with_single_substitution_threshold_toggle',ascending=False)
    selected.update(sub.head(3).index)
    tead=links[links.feature_id.eq('U00832')&links.effect_role.eq('partner')&links.single_substitution_toggles_human_motif.eq(1)]
    selected.update(tead.event_id.drop_duplicates().head(5))
    targets=links[links.event_id.isin(selected)][['event_id','assembly']].drop_duplicates()
    allseq={};records=[];limit=100
    for j,r in enumerate(targets.itertuples()):
        e=events.loc[r.event_id];locus=e.locus_id
        if locus not in allseq:allseq[locus]={s.id:str(s.seq).upper() for s in SeqIO.parse(_te_path(_TE_REPO / 'data/ltr10_primates/processed/orthologs/alignments' / (f'{locus}.fa')),'fasta')}
        h=allseq[locus]['hg38'];t=allseq[locus][r.assembly];cols=list(map(int,e.alignment_columns.split(',')))
        left=[c for c in range(cols[0]) if h[c] in 'ACGT' and t[c] in 'ACGT'][-40:]
        right=[c for c in range(cols[-1]+1,len(h)) if h[c] in 'ACGT' and t[c] in 'ACGT'][:40]
        base=dict(event_id=r.event_id,locus_id=locus,assembly=r.assembly,event_type=e.event_type,variant_columns=e.variant_columns)
        if len(left)<15 or len(right)<15:
            records.append(dict(base,status='insufficient_shared_flanks'));continue
        lo,hi=left[0],right[-1]+1;hs=h[lo:hi].replace('-','');ts=t[lo:hi].replace('-','')
        if set(hs+ts)-set('ACGT'):
            records.append(dict(base,status='ambiguous_local_sequence'));continue
        beforeh={c:sum(x!='-' for x in h[lo:c]) for c in cols}
        beforet={c:sum(x!='-' for x in t[lo:c]) for c in cols}
        expected=tuple(beforeh[c] for c in cols) if e.change_relative_to_human=='deletion' else tuple(beforet[c] for c in cols)
        direction=-1 if e.change_relative_to_human=='deletion' else 1
        for scheme,opening,extension in [('moderate_gap',-5,-.5),('stronger_gap',-8,-1)]:
            aligner=Align.PairwiseAligner();aligner.mode='global';aligner.match_score=2;aligner.mismatch_score=-3
            aligner.open_gap_score=opening;aligner.extend_gap_score=extension
            result=aligner.align(hs,ts)
            try:noptimal=len(result)
            except OverflowError:noptimal=limit+1
            exact=[];near=[]
            for k,a in enumerate(result):
                if k>=limit:break
                gaps,pairs=gaps_and_pairs(a)
                if e.event_type=='substitution':
                    found=(beforeh[cols[0]],beforet[cols[0]]) in pairs;exact.append(found);near.append(found)
                else:
                    exact.append(any(d==direction and positions==expected for d,positions,_ in gaps))
                    near.append(any(d==direction and len(positions)==len(expected) and abs(positions[0]-expected[0])<=10 for d,positions,_ in gaps))
            all_exact=all(exact) and noptimal<=limit;all_near=all(near) and noptimal<=limit
            status='exact_placement_stable' if all_exact else 'length_supported_placement_ambiguous' if all_near else 'not_consistently_supported'
            records.append(dict(base,scoring_scheme=scheme,status=status,window_alignment_start=lo,window_alignment_end=hi,human_window_length=len(hs),other_window_length=len(ts),
                optimal_alignments=noptimal,alignments_examined=len(exact),optimal_set_truncated=int(noptimal>limit),
                exact_support_count=sum(exact),nearby_length_support_count=sum(near),all_optima_exact=int(all_exact),all_optima_nearby_length=int(all_near)))
        if (j+1)%500==0:print('Local alignment contrasts',j+1,'/',len(targets),flush=True)
    d=pd.DataFrame(records);d.to_csv(_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/event_catalogue/local_alignment_sensitivity.tsv'),sep='\t',index=False)
    combined=[]
    for (eid,db),g in d.groupby(['event_id','assembly']):
        if len(g)!=2:status=g.status.iloc[0]
        elif g.status.eq('exact_placement_stable').all():status='exact_in_both_schemes'
        elif g.status.isin(['exact_placement_stable','length_supported_placement_ambiguous']).all():status='length_in_both_schemes_placement_uncertain'
        else:status='alignment_sensitive'
        combined.append(dict(event_id=eid,assembly=db,local_alignment_support=status))
    z=pd.DataFrame(combined);z.to_csv(_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/event_catalogue/local_alignment_summary.tsv'),sep='\t',index=False)
    result=dict(event_candidates_checked=len(selected),event_species_contrasts=len(z),status_counts=z.local_alignment_support.value_counts().to_dict(),
                interpretation='Independent alignment algorithm and two scoring schemes on the same sequence data; no validation of assembly accuracy or ancestral polarity.')
    (_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/event_catalogue/local_alignment_summary.json')).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
