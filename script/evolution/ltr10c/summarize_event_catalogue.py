"""Curated sequence-event examples, pair-alignment sensitivity and figures."""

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
os.environ.setdefault('MPLCONFIGDIR','/tmp/te_evolution_mpl')
import numpy as np
import pandas as pd
from Bio import SeqIO,Align
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from build_event_catalogue import ROOT,OUT,INPUT
from build_pair_record import MODEL,P53
from check_event_alignments import gaps_and_pairs

EXAMPLES=[('spacer','EV_2a13bbcc22059fad','LTR10C_0038_5dca4d808ffb7364','panPan2'),
          ('anchor','EV_85d0f0be12ea67ce',None,'ponAbe3'),
          ('alternative_A','EV_3daca6c98b09444e','LTR10C_0077_8aa9ea0298a86b20','panTro6'),
          ('alternative_B','EV_3daca6c98b09444e','LTR10C_0077_0a69f44c7fbb5a04','panTro6')]


def check_pair(site,seqs,db):
    pc=list(map(int,site.p53_alignment_columns.split(',')));tc=list(map(int,site.partner_alignment_columns.split(',')));cols=sorted(set(pc+tc))
    h,t=seqs['hg38'],seqs[db]
    assert all(h[c] in 'ACGT' and t[c] in 'ACGT' for c in cols)
    left=[c for c in range(cols[0]) if h[c] in 'ACGT' and t[c] in 'ACGT'][-20:]
    right=[c for c in range(cols[-1]+1,len(h)) if h[c] in 'ACGT' and t[c] in 'ACGT'][:20]
    lo,hi=(left[0] if left else cols[0]),(right[-1]+1 if right else cols[-1]+1)
    hs=h[lo:hi].replace('-','');ts=t[lo:hi].replace('-','')
    required={(sum(x!='-' for x in h[lo:c]),sum(x!='-' for x in t[lo:c])) for c in cols}
    records=[]
    for scheme,opening,extension in [('moderate_gap',-5,-.5),('stronger_gap',-8,-1)]:
        aligner=Align.PairwiseAligner();aligner.mode='global';aligner.match_score=2;aligner.mismatch_score=-3;aligner.open_gap_score=opening;aligner.extend_gap_score=extension
        result=aligner.align(hs,ts)
        try:n=len(result)
        except OverflowError:n=101
        supported=[]
        for k,al in enumerate(result):
            if k>=100:break
            _,pairs=gaps_and_pairs(al);supported.append(required<=pairs)
        records.append(dict(site_id=site.name,assembly=db,scoring_scheme=scheme,optimal_alignments=n,examined=len(supported),
                            full_footprint_mapping_supported=sum(supported),all_optima_preserve_both_footprints=int(all(supported) and n<=100),
                            local_alignment_start=lo,local_alignment_end=hi))
    return records


def main():
    events=pd.read_csv(_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/event_catalogue/events.tsv'),sep='\t',keep_default_na=False).set_index('event_id')
    links=pd.read_csv(_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/event_catalogue/event_grammar_links.tsv.gz'),sep='\t',low_memory=False)
    sites=pd.read_csv(_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/pair_record/sites.tsv.gz'),sep='\t').set_index('site_id')
    examples=[]
    for name,eid,sid,db in EXAMPLES:
        if sid is None:sid=links[links.event_id.eq(eid)&links.effect_role.eq('p53')].site_id.iloc[0]
        examples.append((name,eid,sid,db))
    ids={s for _,_,s,_ in examples};frames=[]
    for d in pd.read_csv(_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/pair_record/states.tsv.gz'),sep='\t',chunksize=100000,low_memory=False):frames.append(d[d.site_id.isin(ids)])
    states=pd.concat(frames);states.to_csv(_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/event_catalogue/example_pair_states.tsv'),sep='\t',index=False)
    alignments={};checks=[];witnesses=[]
    for name,eid,sid,db in examples:
        event=events.loc[eid];site=sites.loc[sid];locus=site.locus_id
        if locus not in alignments:alignments[locus]={r.id:str(r.seq).upper() for r in SeqIO.parse(_te_path(_TE_REPO / 'data/ltr10_primates/processed/orthologs/alignments' / (f'{locus}.fa')),'fasta')}
        checks.extend(check_pair(site,alignments[locus],db))
        pc=list(map(int,site.p53_alignment_columns.split(',')));tc=list(map(int,site.partner_alignment_columns.split(',')))
        cols=list(map(int,event.alignment_columns.split(',')));lo=max(0,min(pc+tc+cols)-10);hi=min(len(alignments[locus]['hg38']),max(pc+tc+cols)+11)
        for species,seq in alignments[locus].items():
            witnesses.append(dict(example=name,event_id=eid,site_id=sid,locus_id=locus,assembly=species,alignment_start=lo,alignment_end=hi,
                                  aligned_sequence=seq[lo:hi],event_columns=event.alignment_columns,p53_columns=site.p53_alignment_columns,partner_columns=site.partner_alignment_columns))
    check=pd.DataFrame(checks);check.to_csv(_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/event_catalogue/example_pair_alignment_checks.tsv'),sep='\t',index=False)
    pd.DataFrame(witnesses).to_csv(_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/event_catalogue/example_alignment_witnesses.tsv'),sep='\t',index=False)
    # Do not quietly label a placement-sensitive motif correspondence as confirmed.
    assert check.all_optima_preserve_both_footprints.eq(1).all(), 'An example requires additional alignment review'
    local=pd.read_csv(_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/event_catalogue/local_alignment_summary.tsv'),sep='\t')
    annotation=[]
    for eid,event in events.iterrows():
        subset=local[local.event_id.eq(eid)]
        annotation.append(dict(event_id=eid,contrasts_checked=len(subset),exact_in_both_schemes=int(subset.local_alignment_support.eq('exact_in_both_schemes').sum()),
                               length_supported_placement_uncertain=int(subset.local_alignment_support.eq('length_in_both_schemes_placement_uncertain').sum()),
                               alignment_sensitive=int(subset.local_alignment_support.eq('alignment_sensitive').sum()),
                               insufficient_flanks=int(subset.local_alignment_support.eq('insufficient_shared_flanks').sum())))
    annotations=pd.DataFrame(annotation)
    # Keep alignment-quality flags in the main catalogue rather than a duplicate table.
    drop=[c for c in annotations.columns if c!='event_id']
    events.reset_index().drop(columns=drop,errors='ignore').merge(annotations,on='event_id',validate='one_to_one').to_csv(_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/event_catalogue/events.tsv'),sep='\t',index=False)
    obsolete=_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/event_catalogue/event_alignment_annotations.tsv')
    if obsolete.exists():obsolete.unlink()
    indels=events[events.event_type.eq('indel_tract')].copy()
    distribution=indels.linked_features.describe(percentiles=[.25,.5,.75,.9,.95]).to_dict()
    examplesummary=[]
    for name,eid,sid,db in examples:
        ev=events.loc[eid];l=links[links.event_id.eq(eid)]
        sole=l[l.component.eq('indel')&l.event_count_in_spacer.eq(1)&l.grammar_window_status_differs.eq(1)]
        examplesummary.append(dict(example=name,event_id=eid,locus_id=ev.locus_id,site_id=sid,comparison=db,linked_features=ev.linked_features,
            sole_indel_window_crossing_features=sole.feature_id.nunique(),sole_indel_crossing_with_observed_interval_difference=sole[sole.observed_interval_occurrence_differs.eq(1)].feature_id.nunique(),
            single_substitution_toggle_features=ev.features_with_single_substitution_threshold_toggle,
            observed_interval_difference_features=ev.features_with_observed_interval_occurrence_difference))
    pd.DataFrame(examplesummary).to_csv(_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/event_catalogue/example_summary.tsv'),sep='\t',index=False)
    # Main figure: three concrete mechanisms, using the actual observed distances/scores.
    fig,axes=plt.subplots(3,1,figsize=(12,11),gridspec_kw={'height_ratios':[1,1,1.1]})
    green='#267653';orange='#db8c28';blue='#496fa5';red='#b34552';gray='#5f6870'
    a=axes[0]
    a.axvspan(80,85,color=green,alpha=.14)
    pair=states[states.site_id.eq(examples[0][2])].set_index('assembly')
    for y,(db,label) in enumerate([('hg38','Human'),('panPan2','Bonobo')]):
        d=pair.loc[db,'signed_spacing_bp'];a.plot([0,d],[1-y,1-y],color=gray,lw=2);a.scatter([0],[1-y],marker='s',s=170,color=blue,zorder=3)
        a.scatter([d],[1-y],s=170,color=green if 80<=d<=85 else orange,zorder=3)
        a.text(d+3,1-y,f'{d:.0f} bp',va='center',fontsize=11);a.text(-5,1-y,label,ha='right',va='center',fontsize=11)
    a.text(0,1.38,'p53',ha='center',color=blue);a.text(82,1.38,'TEAD',ha='center',color=green)
    a.set_title('A  LTR10C_0038: the same motifs, a four-base spacer difference',loc='left',weight='bold')
    a.text(106,.65,'136 features have a linked spacing difference\n84 cross a window with this sole spacer indel\n59 of those also differ in interval-level occurrence',fontsize=10,va='center')
    a.text(0,-.65,'Both motif correspondences are stable under local realignment.\nThe four-base gap length is supported; its exact position within the repeat is ambiguous.',fontsize=9,color=gray)
    a.set_xlim(-14,220);a.set_ylim(-.9,1.8);a.axis('off')
    b=axes[1];sid=examples[1][2];pair=states[states.site_id.eq(sid)].set_index('assembly');ev=events.loc[examples[1][1]]
    h=pair.loc['hg38'];o=pair.loc['ponAbe3'];w1=h.p53_word_LTR;w2=o.p53_word_LTR
    changed=[i for i,(x,y) in enumerate(zip(w1,w2)) if x!=y];assert len(changed)==1
    for y,(label,word,value) in enumerate([('Human',w1,h.p53_score),('Orangutan',w2,o.p53_score)]):
        b.text(-1,1-y,label,ha='right',va='center',fontsize=11)
        for j,c in enumerate(word):b.text(j,1-y,c,ha='center',va='center',fontfamily='monospace',fontsize=13,color=red if j in changed else '#222',weight='bold' if j in changed else 'normal')
        b.text(23,1-y,f'p53 score {value:.3f}',va='center',color=green if value>MODEL[P53]['threshold'] else red,fontsize=11)
    b.text(31,.55,f'Threshold: {MODEL[P53]["threshold"]:.3f}\n250 features share this anchor change\n240 also differ in interval-level occurrence',va='center',fontsize=10)
    b.text(0,-.65,'One A/G substitution changes the p53 score; this is a motif-anchor effect, not evidence of 250 independent spacing changes.',fontsize=9,color=gray)
    b.set_title('B  LTR10C_0131: one substitution changes a shared p53 anchor',loc='left',weight='bold');b.set_xlim(-5,53);b.set_ylim(-.9,1.8);b.axis('off')
    c=axes[2];c.axvspan(80,85,color=green,alpha=.14)
    for sid,color,label in [(examples[2][2],blue,'Pair A'),(examples[3][2],orange,'Pair B')]:
        z=states[states.site_id.eq(sid)].set_index('assembly');hd=z.loc['hg38','signed_spacing_bp'];td=z.loc['panTro6','signed_spacing_bp']
        c.plot([hd,td],[1,0],color=color,lw=2);c.scatter([hd,td],[1,0],color=color,s=130,zorder=3)
        c.text(hd,1.19,f'{label}: {hd:.0f}',ha='center',color=color,fontsize=11);c.text(td,-.25,f'{label}: {td:.0f}',ha='center',color=color,fontsize=11)
    c.text(69,1,'Human',ha='right',va='center',fontsize=11);c.text(69,0,'Chimp',ha='right',va='center',fontsize=11)
    c.text(98,.55,'Pair A: 83 → 91 bp\nPair B: 74 → 82 bp\nAny-pair grammar: present in both',fontsize=11,va='center')
    c.text(72,-.68,'The same eight-base length difference shifts both pairs. Different pairs supply the qualifying 80–85 bp pattern.',fontsize=9,color=gray)
    c.set_title('C  LTR10C_0077: a binary occurrence call conceals a change of pair',loc='left',weight='bold');c.set_xlim(65,133);c.set_ylim(-.9,1.8);c.axis('off')
    fig.suptitle('Sequence events explain many correlated grammar differences',x=.05,ha='left',fontsize=16,weight='bold')
    fig.text(.05,.015,'Feature counts refer to the existing motif-model/spacing catalogue, not independent TF functions.\nThese are observed sequence explanations and endpoint comparisons; functional effects and evolutionary direction are not established.',fontsize=9,color=gray)
    fig.subplots_adjust(left=.12,right=.98,top=.92,bottom=.08,hspace=.43)
    figures=_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/figures')
    for ext in ['png','pdf']:fig.savefig(figures/f'sequence_event_examples.{ext}',dpi=180)
    plt.close(fig)
    # Compact distribution plot makes the redundant-feature issue visible across all loci.
    fig,ax=plt.subplots(figsize=(8,4.5));ax.hist(indels.linked_features,bins=np.arange(0,171,10),color=blue,edgecolor='white')
    ax.set_xlabel('Catalogue features linked to one aligned indel candidate');ax.set_ylabel('Indel candidates')
    ax.set_title('One aligned indel often changes several grammar measurements',loc='left')
    ax.text(.98,.95,f'{len(indels):,} indel candidates\n{int(indels.linked_features.gt(1).sum()):,} linked to >1 feature',transform=ax.transAxes,ha='right',va='top')
    ax.spines[['top','right']].set_visible(False);fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(figures/f'event_feature_multiplicity.{ext}',dpi=180)
    plt.close(fig)
    result=dict(indel_feature_multiplicity=distribution,example_full_pair_alignment_checks=len(check),all_example_footprints_stable=True,
                interpretation='Examples selected to explain mechanisms, not to estimate prevalence or preferential retention.')
    (_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/event_catalogue/example_validation.json')).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
