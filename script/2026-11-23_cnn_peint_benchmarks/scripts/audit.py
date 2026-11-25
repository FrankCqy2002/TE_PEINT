"""Independent arithmetic, population, and provenance audit of the saved benchmark."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import yaml

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]


def read(path):
    with Path(path).open() as handle:
        return list(csv.DictReader(handle,delimiter='\t'))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def main():
    output = HERE/'results'
    cfg = yaml.safe_load((HERE/'config/benchmark.yaml').read_text())
    receipt = json.loads((output/'receipt.json').read_text())
    summary = json.loads((output/'summary.json').read_text())
    refinement = json.loads((output/'refinement_receipt.json').read_text())
    assert summary['figure_config_sha256'] == digest(HERE/'config/figure.yaml')
    assert summary['main_panel_a']['include_termination']
    assert summary['main_panel_a']['include_all_target_DNA_bases']
    assert not summary['main_panel_a']['condition_on_target_length']
    assert summary['refinement_receipt_sha256'] == digest(output/'refinement_receipt.json')
    assert refinement['output_sha256'] == digest(output/'refined_distance_estimates.tsv')
    assert receipt['fingerprint']['config'] == digest(HERE/'config/benchmark.yaml')
    assert receipt['fingerprint']['script'] == digest(HERE/'scripts/benchmark.py')
    for key in ('alignment','tips','baseline_fit','baseline_scores'):
        assert digest(REPO/cfg[key]) == receipt['fingerprint'][key]
    assert refinement['script_sha256'] == digest(HERE/'scripts/refine.py')
    assert refinement['config_sha256'] == digest(HERE/'config/refinement.yaml')
    for path,sha in receipt['model']['source_hashes'].items():
        assert digest(REPO/path) == sha
    for path,sha in receipt['model']['input_hashes'].items():
        assert digest(REPO/path) == sha
    assert digest(REPO/cfg['evolution_checkpoint']) == receipt['model']['checkpoint_sha256']
    rows = read(output/'observed_scores.tsv')
    estimates = read(output/'refined_distance_estimates.tsv')
    frozen = read(REPO/'data/ltr10_evolution/processed/2026-11-16_branch_split/test_pairs.tsv')
    by_pair = {}
    for i,(r,f) in enumerate(zip(rows,frozen)):
        assert int(r['row_index']) == i
        for key in ('pair_id','direction','source_id','target_id'):
            assert r[key] == f[key]
        assert int(r['shared_bases']) == int(f['shared_known_bases'])
        n,matches,mismatches = [int(r[k]) for k in ('shared_bases','shared_matches','shared_mismatches')]
        assert matches+mismatches == n <= int(r['target_length'])
        d = float(r['distance'])
        assert d == float(f['distance'])
        psame = .25+.75*math.exp(-4*d/3)
        pdiff = -.25*math.expm1(-4*d/3)
        expected = matches*math.log(psame) + (mismatches*math.log(pdiff) if mismatches else 0.)
        assert abs(expected-float(r['jc69_shared_log_probability'])) < 1e-9
        assert abs(float(r['uniform_shared_log_probability'])+n*math.log(4)) < 1e-9
        assert float(r['cnn_shared_log_probability']) <= float(r['cnn_shared_DNA_conditioned_log_probability'])+1e-9
        assert -float(r['cnn_shared_log_probability']) <= float(r['cnn_joint_nll'])+1e-9
        by_pair.setdefault(r['pair_id'],[]).append(r)
    assert len(rows)==len(frozen)==3012 and len(estimates)==len(by_pair)==1506
    # The revised main panel must contain every directed target base and the
    # complete sequence score, including termination, for both comparators.
    panel = read(output/'figure2a_complete_sequence_bins.tsv')
    assert {r['model'] for r in panel} == {'CNN','JC69 + indels'}
    for model,key in [('CNN','cnn'),('JC69 + indels','classical_indel')]:
        selected = [r for r in panel if r['model']==model]
        bases = sum(int(r['scored_bases']) for r in selected)
        assert bases==summary['total_target_DNA_bases']==1428288
        assert sum(int(r['unordered_pairs']) for r in selected)==1506
        bits = -sum(float(r['total_log_probability']) for r in selected)/math.log(2)
        assert abs(bits/bases-summary['joint_bpb'][key]) < 1e-12
        for r in selected:
            expected = -float(r['total_log_probability'])/int(r['scored_bases'])/math.log(2)
            assert abs(expected-float(r['bits_per_base'])) < 1e-12
            assert float(r['bits_ci_low'])<=float(r['bits_ci_high'])
    for r in estimates:
        pair = by_pair[r['pair_id']]
        assert len(pair)==2 and {int(p['direction']) for p in pair}=={0,1}
        assert pair[0]['source_id']==pair[1]['target_id'] and pair[0]['target_id']==pair[1]['source_id']
        assert pair[0]['shared_bases']==pair[1]['shared_bases']
        assert 0 <= float(r['cnn_distance']) <= receipt['search_upper_bound']
    reference = np.array([float(r['tree_distance']) for r in estimates])
    predicted = np.array([float(r['cnn_distance']) for r in estimates])
    assert max(float(r['cnn_joint_nll_at_estimate'])-float(r['cnn_joint_nll_at_tree']) for r in estimates) < .001
    assert abs(float(np.corrcoef(reference,predicted)[0,1])-summary['distance_recovery']['pearson_r']) < 1e-12
    assert abs(float(np.abs(reference-predicted).mean())-summary['distance_recovery']['mean_absolute_error']) < 1e-12
    frozen_pairs = {r['pair_id']:r for r in frozen}
    report = dict(status='passed',directed_rows=3012,unordered_pairs=1506,
        primary_full_sequence_panel_verified=True,
        shared_site_classical_scores_recomputed_for_all_rows=True,
        all_model_source_and_data_hashes_unchanged=True,
        identical_observed_crop_pairs=sum(frozen_pairs[r['pair_id']]['identical_observed_regions']=='True' for r in estimates),
        identical_crops_with_positive_tree_distance=sum(frozen_pairs[r['pair_id']]['identical_observed_regions']=='True'
            and float(r['tree_distance'])>0 for r in estimates),
        optimized_minus_reference_NLL_max=max(float(r['cnn_joint_nll_at_estimate'])-float(r['cnn_joint_nll_at_tree']) for r in estimates),
        summary_sha256=digest(output/'summary.json'),script_sha256=digest(__file__),
        figure_sha256={p.name:digest(p) for p in (HERE/'figures').glob('*') if p.suffix in ('.png','.pdf')})
    (output/'audit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
