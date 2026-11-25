"""Readable descriptive summaries of the homologous pair record; no p-values."""

# Resolve dataset/result locations while keeping saved provenance unchanged.
from pathlib import Path as _TEPath
import sys as _te_sys
_TE_REPO = next(p for p in _TEPath(__file__).resolve().parents if (p / 'AGENTS.md').is_file())
if str(_TE_REPO) not in _te_sys.path:
    _te_sys.path.insert(0, str(_TE_REPO))
from src.te_evolution.paths import resolve as _te_path, pair_input as _te_input

from pathlib import Path
import json,os,sys
sys.dont_write_bytecode=True
ROOT=_TE_REPO;OUT=_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/pair_record')
os.environ.setdefault('MPLCONFIGDIR','/tmp/te_evolution_mpl')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap,BoundaryNorm
from matplotlib.patches import Patch

SPECIES=['hg38','panTro6','panPan2','gorGor4','ponAbe3','nomLeu3','rheMac10','macFas5','papAnu4','chlSab2','calJac4']
LABELS=['Human','Chimp','Bonobo','Gorilla','Orangutan','Gibbon','Rhesus','Crab-eating\nmacaque','Baboon','Vervet','Marmoset']
STATES=['both_motifs_spacing_in_window','both_motifs_spacing_outside_window','partner_below_threshold','p53_below_threshold','both_motifs_below_threshold','unresolved_footprint','unresolved_spacer','alignment_QC_failed','ortholog_unavailable']


def main():
    features=pd.read_csv(_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/config/frozen_grammar/features.tsv'),sep='\t')
    sites=pd.read_csv(_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/pair_record/sites.tsv.gz'),sep='\t')
    frames=[];columns=['site_id','locus_id','feature_id','assembly','p53_score','partner_score','p53_start_LTR','signed_spacing_bp','grammar_state','human_pairwise_QC','other_qualifying_pair_count','p53_footprint_status','partner_footprint_status']
    for d in pd.read_csv(_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/pair_record/states.tsv.gz'),sep='\t',usecols=columns,chunksize=100000):frames.append(d)
    states=pd.concat(frames,ignore_index=True)
    human=states[states.assembly.eq('hg38')&states.grammar_state.eq('both_motifs_spacing_in_window')]
    selected=human.sort_values(['p53_score','partner_score','p53_start_LTR','site_id'],ascending=[False,False,True,True]).drop_duplicates(['locus_id','feature_id'])
    selected[['site_id','locus_id','feature_id','p53_score','partner_score','signed_spacing_bp']].to_csv(_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/pair_record/human_representative_pairs.tsv.gz'),sep='\t',index=False)
    small=states[states.site_id.isin(selected.site_id)].copy()
    small.loc[~small.human_pairwise_QC.eq(1),'grammar_state']='alignment_QC_failed'
    alternative=small[~small.assembly.eq('hg38') & ~small.grammar_state.eq('both_motifs_spacing_in_window') & small.other_qualifying_pair_count.gt(0)].copy()
    alternative['interpretation']=np.where(alternative.grammar_state.isin(['both_motifs_spacing_outside_window','partner_below_threshold','p53_below_threshold','both_motifs_below_threshold']),
        'different_observed_pair_supports_occurrence','focal_pair_unresolved_alternative_present')
    alternative.to_csv(_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/pair_record/alternative_pair_cases.tsv.gz'),sep='\t',index=False)
    hist=small.groupby(['feature_id','assembly','grammar_state']).size().unstack(fill_value=0).reindex(columns=STATES,fill_value=0)
    denominators=selected.groupby('feature_id').size()
    records=[]
    for f in features.itertuples():
        total=int(denominators.get(f.feature_id,0))
        for db in SPECIES[1:]:
            row=hist.loc[(f.feature_id,db)].to_dict() if (f.feature_id,db) in hist.index else {s:0 for s in STATES}
            row['ortholog_unavailable']=total-int(sum(row.values()))
            records.append(dict(feature_id=f.feature_id,assembly=db,human_positive_loci=total,**row))
    hist=pd.DataFrame(records);hist.to_csv(_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/pair_record/human_anchored_state_counts.tsv'),sep='\t',index=False)
    summary=features[['feature_id','motif_name','representative_gene_symbol','orientation','scoring_start_bp','scoring_end_bp']].copy()
    for column,values in [('observed_homologous_pair_records',sites.groupby('feature_id').size()),('loci_with_any_species_seed',sites.groupby('feature_id').locus_id.nunique()),('human_positive_loci',denominators)]:summary[column]=summary.feature_id.map(values).fillna(0).astype(int)
    summary.to_csv(_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/pair_record/feature_summary.tsv'),sep='\t',index=False)
    # All states, including uncertainty, remain visible in the focal TEAD display.
    focal=small[small.feature_id.eq('U00832')].copy()
    focal.to_csv(_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/pair_record/TEAD_human_anchored_pairs.tsv.gz'),sep='\t',index=False)
    chosen=[];why=[]
    broad=focal[focal.grammar_state.eq('both_motifs_spacing_in_window')].groupby('site_id').assembly.nunique().sort_values(ascending=False)
    if len(broad):chosen.append(broad.index[0]);why.append('Shared architecture')
    for status,label in [('both_motifs_spacing_outside_window','Spacing differs'),('partner_below_threshold','TEAD score differs'),('unresolved_footprint','Footprint uncertain')]:
        candidates=focal[focal.grammar_state.eq(status)&~focal.site_id.isin(chosen)].sort_values(['locus_id','assembly'])
        if len(candidates):chosen.append(candidates.site_id.iloc[0]);why.append(label)
    example=states[states.site_id.isin(chosen)].copy();example['display_reason']=example.site_id.map(dict(zip(chosen,why)))
    example.to_csv(_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/pair_record/example_pairs.tsv'),sep='\t',index=False)
    detail=[];comparisons=[]
    for chunk in pd.read_csv(_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/pair_record/states.tsv.gz'),sep='\t',chunksize=100000,low_memory=False):detail.append(chunk[chunk.site_id.isin(chosen)])
    pd.concat(detail).merge(example[['site_id','display_reason']].drop_duplicates(),on='site_id').to_csv(_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/pair_record/example_locus_details.tsv'),sep='\t',index=False)
    for chunk in pd.read_csv(_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/pair_record/human_comparisons.tsv.gz'),sep='\t',chunksize=100000):comparisons.append(chunk[chunk.site_id.isin(chosen)])
    pd.concat(comparisons).to_csv(_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/pair_record/example_comparisons.tsv'),sep='\t',index=False)
    colors=['#31855b','#e7a032','#c65b65','#8558a5','#6a4181','#bbc1c8','#bbc1c8','#e3e5e8','#f2f3f5']
    matrix=np.full((len(chosen),len(SPECIES)),8);labels=np.full(matrix.shape,'NA',dtype=object)
    for i,sid in enumerate(chosen):
        for j,db in enumerate(SPECIES):
            a=focal[focal.site_id.eq(sid)&focal.assembly.eq(db)]
            if not len(a):continue
            r=a.iloc[0];matrix[i,j]=STATES.index(r.grammar_state)
            labels[i,j]=str(int(r.signed_spacing_bp)) if r.grammar_state.startswith('both_motifs_spacing_') else 'TEAD−' if r.grammar_state=='partner_below_threshold' else 'p53−' if r.grammar_state=='p53_below_threshold' else 'both−' if r.grammar_state=='both_motifs_below_threshold' else 'QC?' if r.grammar_state=='alignment_QC_failed' else '?'
    figs=_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/figures');figs.mkdir(exist_ok=True)
    fig,ax=plt.subplots(figsize=(13,4.4));ax.imshow(matrix,cmap=ListedColormap(colors),norm=BoundaryNorm(np.arange(-.5,9.5),9),aspect='auto')
    for i in range(len(chosen)):
        for j in range(len(SPECIES)):ax.text(j,i,labels[i,j],ha='center',va='center',fontsize=10,color='white' if matrix[i,j] in [0,2,3,4] else '#222')
    loc=sites.set_index('site_id').locus_id
    ax.set_yticks(range(len(chosen)),[loc[s]+'\n'+w for s,w in zip(chosen,why)],fontsize=9)
    ax.set_xticks(range(len(SPECIES)),LABELS,fontsize=9,rotation=30,ha='right')
    ax.set_title('Following the same p53–TEAD pair at an orthologous locus',loc='left',pad=16,fontsize=14)
    ax.set_xticks(np.arange(-.5,len(SPECIES)),minor=True);ax.set_yticks(np.arange(-.5,len(chosen)),minor=True);ax.grid(which='minor',color='white',linewidth=2);ax.tick_params(which='minor',bottom=False,left=False)
    fig.text(.02,.02,'Numbers: signed motif-center spacing (bp). Target window: 80–85 bp. “−”: below motif-score threshold.\n?: uncertain footprint/spacer; NA: ortholog unavailable. Selected examples illustrate states; they do not establish gains, losses or selection.',fontsize=9)
    fig.subplots_adjust(left=.20,right=.99,bottom=.30,top=.84)
    for suffix in ['png','pdf']:fig.savefig(figs/f'pair_record_examples.{suffix}',dpi=180)
    plt.close(fig)
    result=dict(features_scanned=len(features),features_with_observed_pair=int(summary.observed_homologous_pair_records.gt(0).sum()),
                features_without_observed_pair=int(summary.observed_homologous_pair_records.eq(0).sum()),
                feature_locus_human_representatives=len(selected),TEAD_human_positive_loci=int(denominators.get('U00832',0)),
                representative_rule='Highest human p53 score, then partner score, then p53 start and stable site ID; one pair per locus/feature for display only',
                full_record_keeps_all_pairs=True,selection_tests_performed=False)
    (_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/pair_record/descriptive_summary.json')).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2));print(hist[hist.feature_id.eq('U00832')].to_string(index=False))


if __name__=='__main__':main()
