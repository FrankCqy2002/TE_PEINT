"""Check physical allele witnesses, score decomposition and alternative-pair IDs."""

# Resolve dataset/result locations while keeping saved provenance unchanged.
from pathlib import Path as _TEPath
import sys as _te_sys
_TE_REPO = next(p for p in _TEPath(__file__).resolve().parents if (p / 'AGENTS.md').is_file())
if str(_TE_REPO) not in _te_sys.path:
    _te_sys.path.insert(0, str(_TE_REPO))
from src.te_evolution.paths import resolve as _te_path, pair_input as _te_input

from pathlib import Path
import json,hashlib,sys
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
from Bio import SeqIO
from build_event_catalogue import OUT,INPUT,ROOT,indel_runs,clade_pattern,TREE
from build_pair_record import score,MODEL,P53
from Bio import Phylo


def main():
    checks={}
    e=pd.read_csv(_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/event_catalogue/events.tsv'),sep='\t',keep_default_na=False)
    links=pd.read_csv(_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/event_catalogue/event_grammar_links.tsv.gz'),sep='\t',low_memory=False)
    spacers=pd.read_csv(_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/event_catalogue/spacer_change_sets.tsv.gz'),sep='\t')
    motifs=pd.read_csv(_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/event_catalogue/motif_change_sets.tsv.gz'),sep='\t')
    sites=pd.read_csv(_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/pair_record/sites.tsv.gz'),sep='\t').set_index('site_id')
    assert e.event_id.is_unique and links.event_id.isin(e.event_id).all()
    assert e[['locus_id','event_type','alignment_columns','alternate_allele_LTR']].duplicated().sum()==0
    checks['unique_candidate_keys_and_valid_links']=True
    for r in pd.read_csv(_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/pair_record/input_hashes.tsv'),sep='\t').itertuples():
        assert hashlib.sha256((_te_input(r.path)).read_bytes()).hexdigest()==r.sha256,r.path
    checks['record_inputs_unchanged']=True
    # Independent inspection of every linked physical allele per event and species.
    alignment={}
    for locus in e.locus_id.unique():alignment[locus]={r.id:str(r.seq).upper() for r in SeqIO.parse(_te_path(_TE_REPO / 'data/ltr10_primates/processed/orthologs/alignments' / (f'{locus}.fa')),'fasta')}
    event=e.set_index('event_id');n=0
    for r in links[['event_id','assembly']].drop_duplicates().itertuples():
        v=event.loc[r.event_id];cols=list(map(int,v.alignment_columns.split(',')));a=alignment[v.locus_id]
        h=''.join(a['hg38'][i] for i in cols);t=''.join(a[r.assembly][i] for i in cols)
        assert h==v.human_allele_LTR
        if v.event_type=='substitution':assert t==v.alternate_allele_LTR and h!=t and h+t in [x+y for x in 'ACGT' for y in 'ACGT' if x!=y]
        elif v.change_relative_to_human=='deletion':assert set(h)<=set('ACGT') and set(t)=={'-'}
        else:assert set(h)=={'-'} and set(t)<=set('ACGT')
        n+=1
    checks['all_event_species_alleles_match_alignment']=True
    # Reconcile every spacing difference using the linked event contributions.
    sl=links[links.component.eq('indel')]
    sums=sl.groupby(['site_id','assembly']).event_distance_contribution.sum()
    counts=sl.groupby(['site_id','assembly']).size()
    for r in spacers.itertuples():
        key=(r.site_id,r.assembly)
        assert sums.loc[key]==r.net_delta==r.other_spacing-r.human_spacing
        assert counts.loc[key]==r.number_of_indel_tracts==len(r.event_ids.split(','))
        f=sites.loc[r.site_id];changed=(f.spacing_min<=r.human_spacing<=f.spacing_max)!=(f.spacing_min<=r.other_spacing<=f.spacing_max)
        assert int(changed)==r.grammar_window_status_differs
    checks['every_spacing_change_reconstructed_from_gap_tracts']=True
    # All motif-score changes must be reconstructed by their per-base contributions.
    ml=links[links.component.eq('substitution')]
    sums=ml.groupby(['site_id','assembly','effect_role']).score_delta_contribution.sum()
    for r in motifs.itertuples():
        v=sums.loc[(r.site_id,r.assembly,r.motif_role)]
        assert abs(v-(r.other_score-r.human_score))<1e-7
        assert int(r.human_score>r.threshold)==r.human_pass
        assert int(r.other_score>r.threshold)==r.other_pass and r.human_pass!=r.other_pass
    samplechecks=0
    for r in ml.sample(min(2000,len(ml)),random_state=2358).itertuples():
        s=sites.loc[r.site_id];v=event.loc[r.event_id];cols=list(map(int,s.p53_alignment_columns.split(',') if r.effect_role=='p53' else s.partner_alignment_columns.split(',')))
        a=alignment[r.locus_id];h=''.join(a['hg38'][i] for i in cols);t=''.join(a[r.assembly][i] for i in cols);pos=cols.index(v.alignment_start)
        swapped=h[:pos]+t[pos]+h[pos+1:];rev=t[:pos]+h[pos]+t[pos+1:]
        hs=score(h,r.motif_model,s.p53_strand_LTR);ts=score(t,r.motif_model,s.p53_strand_LTR)
        sw=score(swapped,r.motif_model,s.p53_strand_LTR);rv=score(rev,r.motif_model,s.p53_strand_LTR);thr=MODEL[r.motif_model]['threshold']
        assert abs(sw-hs-r.score_delta_contribution)<1e-7
        assert int((sw>thr)!=(hs>thr))==r.single_substitution_toggles_human_motif
        assert int((rv>thr)!=(ts>thr))==r.single_reversion_toggles_other_motif
        samplechecks+=1
    checks['motif_decomposition_and_counterfactual_rescoring']=True
    positives=set()
    for d in pd.read_csv(_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/pair_record/states.tsv.gz'),sep='\t',usecols=['site_id','assembly','observed_seed_pair'],chunksize=100000):
        positives.update(zip(d.loc[d.observed_seed_pair.eq(1),'site_id'],d.loc[d.observed_seed_pair.eq(1),'assembly']))
    ac=0
    for d in pd.read_csv(_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/event_catalogue/alternative_pair_cases.tsv.gz'),sep='\t',chunksize=10000):
        for r in d.itertuples():
            ids=r.alternative_site_ids.split(',');assert r.focal_site_id not in ids
            assert len(ids)==r.number_of_alternatives and r.identical_footprint_alternative_count==0
            for sid in ids:
                assert (sid,r.alternative_endpoint) in positives
                assert sites.loc[sid,'feature_id']==r.feature_id and sites.loc[sid,'locus_id']==r.locus_id
            ac+=1
    checks['alternative_pairs_have_explicit_positive_witnesses']=True
    # Regression cases: double-gap columns do not split a pairwise run; no forced root polarity.
    assert indel_runs('AC--GT','A---GT')==[(-1,(1,))]
    assert indel_runs('AC-GT','A---T')==[(-1,(1,3))]
    tree=Phylo.read(TREE,'newick');tips=[t.name for t in tree.get_terminals()]
    states={s:'reference_like' for s in tips};states['panPan2']='alternate_like'
    assert clade_pattern(states,tree)==('panPan2','alternate_like','clade_consistent_candidate_only')
    basal={s:('alternate_like' if s in ['rheMac10','macFas5','papAnu4','chlSab2'] else 'reference_like') for s in tips}
    assert clade_pattern(basal,tree)[2]=='unpolarized_pattern'
    checks['gap_run_and_conservative_polarity_regressions']=True
    counts=links.groupby('event_id').agg(linked_features=('feature_id','nunique'),linked_sites=('site_id','nunique'),feature_species_site_links=('site_id','size'))
    for c in counts.columns:assert (e.set_index('event_id')[c].sort_index()==counts[c].sort_index()).all()
    orig=pd.read_csv(_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/pair_record/human_comparisons.tsv.gz'),sep='\t',usecols=['human_state','other_state','spacing_delta_other_minus_human','comparison_QC'])
    expected=orig.comparison_QC.eq(1)&orig.human_state.str.startswith('both_motifs_spacing_')&orig.other_state.str.startswith('both_motifs_spacing_')&orig.spacing_delta_other_minus_human.notna()&orig.spacing_delta_other_minus_human.ne(0)
    assert expected.sum()==len(spacers)
    assert len(pd.read_csv(_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/event_catalogue/locus_summary.tsv'),sep='\t'))==375
    checks['source_denominators_and_deduplicated_counts']=True
    result=dict(passed=all(checks.values()),checks=checks,event_species_allele_checks=n,spacing_change_sets_checked=len(spacers),
                motif_threshold_change_sets_checked=len(motifs),single_substitution_counterfactuals_rescored=samplechecks,
                alternative_pair_cases_checked=ac,interpretation='Validation of observed sequence explanations, not proof of branch history or selective retention.')
    (_te_path(_TE_REPO / 'src/te_evolution/ltr10c_evolution/results/event_catalogue/validation.json')).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
