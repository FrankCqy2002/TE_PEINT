"""Measure branch-test difficulty without fitting or inspecting model outputs."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

import edlib
import numpy as np
from Bio import Phylo

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO/'tests/2026-11-14_ltr10_fragment_model/scripts'))
from common import Config, import_file, read_tsv, reverse_complement, save_json, sha256, write_tsv
TreeIndex = import_file('diagnostic_tree_index', REPO/'tests/2026-11-14_ltr10_joint_phylogeny/scripts/audit.py').TreeIndex


class NearestSequenceSearch:
    """Exact nearest training string for a full observed query, in either strand.

Edlib HW aligns the entire query to a substring of the target. Each mismatch,
insertion, or deletion costs one. Score = 1 - minimum_edit_distance/query_length.
This is NOT BLAST percent identity and does not reward tiny local matches.
The current best score is a safe bound, not a heuristic candidate screen.
"""

    def __init__(self, references):
        self.references = [(cid, seq, reverse_complement(seq)) for cid, seq in sorted(references)]
        self.exact = {}
        for cid, forward, reverse in self.references:
            self.exact.setdefault(forward, (cid, '+'))
            self.exact.setdefault(reverse, (cid, '-'))

    def search(self, query):
        cid, sequence = query
        if sequence in self.exact:
            best_id, strand = self.exact[sequence]
            best = 0
        else:
            best, best_id, strand = len(sequence), None, None
            for target_id, forward, reverse in self.references:
                for orientation, target in [('+', forward), ('-', reverse)]:
                    distance = edlib.align(sequence, target, mode='HW', task='distance', k=best)['editDistance']
                    if distance >= 0 and (best_id is None or distance < best):
                        best, best_id, strand = distance, target_id, orientation
            assert best_id is not None
        return {'copy_id': cid, 'nearest_training_copy_id': best_id, 'training_orientation': strand,
                'query_length': len(sequence), 'minimum_edit_distance': best,
                'query_normalized_edit_similarity': 1-best/len(sequence)}


def describe(values):
    values = np.asarray(values, dtype=float)
    return {'n': len(values), 'min': float(values.min()), 'p05': float(np.quantile(values, .05)),
            'p25': float(np.quantile(values, .25)), 'median': float(np.median(values)),
            'p75': float(np.quantile(values, .75)), 'p95': float(np.quantile(values, .95)),
            'max': float(values.max()), 'mean': float(values.mean())}


class DifficultyAudit:
    """Separate unfamiliar sequences from large within-pair evolutionary changes."""

    def __init__(self, config):
        self.config, self.output = config, config.output
        self.results = config.path_for('results')
        self.results.mkdir(parents=True, exist_ok=True)
        self.copies = {r['copy_id']: r for r in config.copies()}
        self.splits = read_tsv(self.output/'splits.tsv')
        self.rows = {fold: read_tsv(self.output/f'{fold}_pairs.tsv') for fold in ['train', 'validation', 'test']}

    def run(self):
        frozen = json.loads((self.output/'split_receipt.json').read_text())
        for path, digest in {**frozen['input_sha256'], **frozen['output_sha256']}.items():
            assert sha256(REPO/path) == digest, path
        training = sorted({r[key] for r in self.rows['train'] for key in ['source_id', 'target_id']})
        test = {r['copy_id'] for r in self.splits if r['outer_fold'] == 'test'}
        validation = {r['target_id'] for r in self.rows['validation']}
        eligible_test = {r['target_id'] for r in self.rows['test']}
        query_ids = sorted(test | validation)
        search = NearestSequenceSearch([(cid, self.copies[cid]['sequence']) for cid in training])
        started = time.monotonic()
        # Fork shares the read-only reference strings. Only six worker processes
        # are permitted; no GPU, sequence model, or external service is used.
        with mp.get_context('fork').Pool(self.config.values['processing']['threads']) as pool:
            nearest = []
            queries = [(cid, self.copies[cid]['sequence']) for cid in query_ids]
            for i, row in enumerate(pool.imap(search.search, queries, chunksize=8), 1):
                row['query_population'] = 'test' if row['copy_id'] in test else 'validation_target'
                row['eligible_test_target'] = row['copy_id'] in eligible_test
                row['species'] = self.copies[row['copy_id']]['species']
                row['subfamily'] = self.copies[row['copy_id']]['subfamily']
                nearest.append(row)
                if i % 250 == 0:
                    print(f'Compared {i}/{len(queries)} queries to {len(training)} training copies ({time.monotonic()-started:.1f}s).', flush=True)
        write_tsv(self.results/'nearest_training_sequence.tsv', nearest)
        nearest_by_id = {r['copy_id']: r for r in nearest}
        summary = {'no_model_results_used': True, 'optimizer_training_reference_copies': len(training),
                   'similarity_definition': '1 - global-query/local-target minimum unit edit distance / full observed query length; both strands',
                   'similarity_search': 'exhaustive, exact, all optimizer-training source and target copies',
                   'similarity_runtime_seconds': time.monotonic()-started, 'nearest_training_similarity': {},
                   'within_pair': {}, 'test_outside_training_range': {}}
        for population, ids in [('all_test_copies', test), ('eligible_test_targets', eligible_test), ('validation_targets', validation)]:
            vals = np.array([nearest_by_id[cid]['query_normalized_edit_similarity'] for cid in ids])
            summary['nearest_training_similarity'][population] = {**describe(vals),
                'exact_match_count': int((vals == 1).sum()), 'similarity_ge95_count': int((vals >= .95-1e-12).sum()),
                'similarity_ge90_count': int((vals >= .90-1e-12).sum())}
        metrics = ['distance', 'target_length', 'shared_known_bases', 'aligned_identity', 'internal_gap_bases']
        for metric in metrics:
            summary['within_pair'][metric] = {}
            for fold, rows in self.rows.items():
                vals = [float(r[metric]) for r in rows]
                weights = [float(r['evaluation_weight']) for r in rows]
                summary['within_pair'][metric][fold] = {**describe(vals), 'species_group_weighted_mean': float(np.dot(vals, weights))}
            train_vals = np.array([float(r[metric]) for r in self.rows['train']])
            test_vals = np.array([float(r[metric]) for r in self.rows['test']])
            low, high = np.quantile(train_vals, [.05, .95])
            summary['test_outside_training_range'][metric] = {
                'below_train_min_fraction': float(np.mean(test_vals < train_vals.min())),
                'above_train_max_fraction': float(np.mean(test_vals > train_vals.max())),
                'outside_train_p05_p95_fraction': float(np.mean((test_vals < low) | (test_vals > high)))}
        # Freeze distance bins using training labels only, for later stratified
        # model reporting. Values outside the train range remain explicit bins.
        train_d = np.array([float(r['distance']) for r in self.rows['train']])
        boundaries = np.unique(np.quantile(train_d, self.config.values['processing']['distance_quantiles_for_diagnostics']))
        save_json(self.output/'distance_bins.json', {'source': 'training_pair_distances_only', 'boundaries': boundaries.tolist(),
                   'rule': 'below minimum; left-closed internal bins; final bin includes maximum; above maximum'})
        bin_rows = []
        for fold, rows in self.rows.items():
            for row in rows:
                d = float(row['distance'])
                which = -1 if d < boundaries[0] else len(boundaries)-1 if d > boundaries[-1] else min(len(boundaries)-2, np.searchsorted(boundaries, d, side='right')-1)
                bin_rows.append({'fold': fold, 'pair_id': row['pair_id'], 'direction': row['direction'], 'distance': d, 'train_quantile_bin': int(which)})
        write_tsv(self.results/'distance_bin_membership.tsv', bin_rows)
        # Exact tree distance to the nearest optimizer-training tip by a
        # multi-source shortest-path traversal on the undirected weighted tree.
        self.nearest_tree_distances(training, test, summary)
        testweights = {r['target_id']: float(r['evaluation_weight']) for r in self.rows['test']}
        summary['nearest_training_similarity']['eligible_test_targets']['species_group_weighted_mean'] = sum(testweights[cid]*nearest_by_id[cid]['query_normalized_edit_similarity'] for cid in eligible_test)
        save_json(self.results/'difficulty_summary.json', summary)
        self.plot(nearest, summary)
        inputs = {str(self.output/'split_receipt.json'): sha256(self.output/'split_receipt.json'),
                  str(self.config.path): sha256(self.config.path)}
        outputs = [p for p in self.results.iterdir() if p.is_file() and p.name != 'diagnostic_receipt.json'] + [self.output/'distance_bins.json']
        save_json(self.results/'diagnostic_receipt.json', {'input_sha256': inputs, 'script_sha256': sha256(__file__),
                   'output_sha256': {str(p.relative_to(REPO)): sha256(p) for p in outputs}, 'command': [sys.executable, *sys.argv]})
        print(json.dumps(summary['nearest_training_similarity'], indent=2), flush=True)

    def nearest_tree_distances(self, training, test, summary):
        import heapq
        import itertools
        index = TreeIndex(Phylo.read(self.config.path_for('tree')/'selected_tree.nwk', 'newick'))
        meta = read_tsv(self.config.path_for('tree')/'tips.tsv')
        copy_tip = {r['copy_id']: r['tip'] for r in meta}
        adjacency = {node: [] for node in index.bits}
        for node, parent in index.parent.items():
            adjacency[node].append((parent, node.branch_length))
            adjacency[parent].append((node, node.branch_length))
        distances, owner, queue, serial = {}, {}, [], itertools.count()
        for cid in training:
            node = index.tips[copy_tip[cid]]
            distances[node], owner[node] = 0., cid
            heapq.heappush(queue, (0., next(serial), node))
        while queue:
            d, _, node = heapq.heappop(queue)
            if d != distances[node]:
                continue
            for neighbor, length in adjacency[node]:
                candidate = d + length
                if candidate < distances.get(neighbor, float('inf')):
                    distances[neighbor], owner[neighbor] = candidate, owner[node]
                    heapq.heappush(queue, (candidate, next(serial), neighbor))
        rows = [{'copy_id': cid, 'nearest_training_tree_copy_id': owner[index.tips[copy_tip[cid]]],
                 'tree_distance_to_training': distances[index.tips[copy_tip[cid]]]} for cid in sorted(test)]
        write_tsv(self.results/'nearest_training_tree.tsv', rows)
        summary['test_tree_distance_to_training'] = describe([r['tree_distance_to_training'] for r in rows])

    def plot(self, nearest, summary):
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        colors = {'train': '#2563a6', 'validation': '#df962b', 'test': '#b34057'}
        for ax, metric, label in zip(axes.flat[:3], ['distance', 'aligned_identity', 'target_length'],
                                      ['Within-pair tree distance (substitutions/base)', 'Identity at jointly observed aligned bases', 'Observed target-region length (bases)']):
            for fold, rows in self.rows.items():
                vals = np.sort([float(r[metric]) for r in rows])
                ax.plot(vals, np.arange(1, len(vals)+1)/len(vals), label=fold, color=colors[fold])
            ax.set(xlabel=label, ylabel='Fraction of directed examples')
            ax.grid(alpha=.2)
        axes[0, 0].legend(frameon=False)
        ax = axes[1, 1]
        for population, label, color in [('test', 'all test copies', colors['test']), ('validation_target', 'validation targets', colors['validation'])]:
            vals = np.sort([r['query_normalized_edit_similarity'] for r in nearest if r['query_population'] == population])
            ax.plot(vals, np.arange(1, len(vals)+1)/len(vals), color=color, label=label)
        ax.set(xlabel='Nearest-training similarity (1 − edits / query length)', ylabel='Fraction of sequences')
        ax.legend(frameon=False)
        ax.grid(alpha=.2)
        fig.suptitle('LTR10 branch holdout: sequence novelty and prediction difficulty\nDescriptive distributions; no model has been fitted to this split', fontsize=13)
        fig.tight_layout()
        for ext in ['png', 'pdf']:
            fig.savefig(self.results/f'test_difficulty.{ext}', dpi=180)
        plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    DifficultyAudit(Config(args.config)).run()
