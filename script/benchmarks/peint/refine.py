"""Refine every distance estimate from its saved global-grid bracket.

The tree distance is used only in a final numerical consistency check, never
to choose, initialize, seed, or constrain any optimized estimate.
"""
from __future__ import annotations

import json
import time
import numpy as np
import torch
import yaml
from benchmark import Benchmark, CachedPairScorer, HERE, REPO, sha256, read_tsv, write_tsv, write_json


@torch.inference_mode()
def main():
    started = time.monotonic()
    config_path = HERE/'config/refinement.yaml'
    settings = yaml.safe_load(config_path.read_text())
    bench = Benchmark(REPO/settings['base_config'])
    base = json.loads((bench.output/'receipt.json').read_text())
    for name,expected in base['output_hashes'].items():
        assert sha256(bench.output/name) == expected
    estimates = read_tsv(bench.output/'distance_estimates.tsv')
    saved = np.load(bench.output/'distance_curves.npz')
    assert saved['pair_ids'].tolist() == [r['pair_id'] for r in estimates]
    grid,curves = saved['grid'],saved['curves']
    batch = bench.settings['inference']['batch_pairs']
    changes = []
    for start in range(0,len(estimates),batch):
        group = estimates[start:start+batch]
        indices = [int(row[k]) for row in group for k in ('forward_row','reverse_row')]
        pairs = [bench.pairs[i] for i in indices]
        double = max(max(len(p.source),len(p.target)) for p in pairs) > bench.train_max_length
        bench.predictor.model.to(dtype=torch.float64 if double else torch.float32)
        scorer = CachedPairScorer(bench.predictor,pairs)
        coarse = curves[start:start+len(group)]
        best = coarse.argmin(1)
        left,right = grid[np.maximum(best-1,0)],grid[np.minimum(best+1,len(grid)-1)]
        for _ in range(settings['rounds']):
            candidates = np.linspace(left,right,settings['points_per_round']).T
            nll = np.stack([scorer.pair_nll(candidates[:,j]) for j in range(candidates.shape[1])],axis=1)
            best = nll.argmin(1)
            estimate = candidates[np.arange(len(group)),best]
            selected = nll[np.arange(len(group)),best]
            left = candidates[np.arange(len(group)),np.maximum(best-1,0)]
            right = candidates[np.arange(len(group)),np.minimum(best+1,candidates.shape[1]-1)]
        for j,row in enumerate(group):
            previous = float(row['cnn_distance'])
            changes.append(abs(previous-float(estimate[j])))
            row['cnn_distance'] = float(estimate[j])
            row['cnn_joint_nll_at_estimate'] = float(selected[j])
            row['final_bracket_width'] = float(right[j]-left[j])
            row['at_search_lower_bound'] = bool(estimate[j]==0)
            row['at_search_upper_bound'] = bool(estimate[j]==bench.upper)
            row['outside_training_range'] = bool(estimate[j]>bench.train_distances.max())
        del scorer
        if start % (batch*25)==0:
            print(json.dumps(dict(completed=start+len(group),pairs=len(estimates))),flush=True)
    worst = max(float(r['cnn_joint_nll_at_estimate'])-float(r['cnn_joint_nll_at_tree']) for r in estimates)
    assert worst < .001, f'Refined optimum worse than observed reference distance: {worst}'
    bench.data.verify_unchanged()
    output = bench.output/'refined_distance_estimates.tsv'
    write_tsv(output,estimates)
    report = dict(status='complete',pairs=len(estimates),config=settings,
        script_sha256=sha256(__file__),config_sha256=sha256(config_path),
        base_receipt_sha256=sha256(bench.output/'receipt.json'),output_sha256=sha256(output),
        maximum_distance_change=float(max(changes)),median_distance_change=float(np.median(changes)),
        maximum_refined_minus_reference_NLL=worst,
        maximum_final_bracket_width=max(float(r['final_bracket_width']) for r in estimates),
        wall_seconds=time.monotonic()-started)
    write_json(bench.output/'refinement_receipt.json',report)
    print(json.dumps(report,indent=2),flush=True)


if __name__ == '__main__':
    main()
