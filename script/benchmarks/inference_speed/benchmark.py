"""Measure full substitution maps, comparing every cell to saved double precision.

This is a numerical/runtime experiment, not a new biological screen. Frozen
inputs, weights, target prefixes, distances and mutation definitions are reused.
All modes use the same vectorized accumulation. Timings include the reference
prediction, transfers and reductions; setup, warmup, QC and file writing are
excluded. Precision modes are candidates, not automatically accepted settings.
"""
from pathlib import Path
import csv
import json
import math
import sys
import time

import numpy as np
import torch
import yaml

EXPERIMENT = Path(__file__).resolve().parents[1]
REPO = EXPERIMENT.parents[1]
sys.path.insert(0, str(REPO / 'tests/2026-11-20_p53_categorical_jacobian/scripts'))
from run_pilot import FrozenEvolutionPredictor, sha256, write_json


class SpeedBenchmark:
    """Compare exact enumeration implementations without editing trained code."""

    def __init__(self):
        self.config_path = EXPERIMENT / 'config/benchmark.yaml'
        self.config = yaml.safe_load(self.config_path.read_text())
        self.settings = yaml.safe_load((REPO / self.config['pilot_config']).read_text())
        torch.set_num_threads(self.config['cpu_threads'])
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        self.predictor = FrozenEvolutionPredictor(self.settings)
        records = [json.loads(line) for line in (REPO / self.settings['selection']).read_text().splitlines()]
        records.sort(key=lambda r: (len(r['source']), r['sample_id']))
        self.records = [records[0], records[len(records) // 2], records[-1]]
        self.output = EXPERIMENT / 'results/benchmark.json'
        self.receipt = dict(status='running', config=self.config,
                            config_sha256=sha256(self.config_path), script_sha256=sha256(__file__),
                            provenance=self.predictor.receipt, rows=[],
                            samples=[r['sample_id'] for r in self.records])

    def configure(self, mode):
        self.predictor.model.to(dtype=torch.float64 if mode['precision'] == 'float64' else torch.float32)
        use_fused = mode['attention'] == 'default'
        torch.backends.cuda.enable_flash_sdp(use_fused)
        torch.backends.cuda.enable_mem_efficient_sdp(use_fused)
        torch.backends.cuda.enable_cudnn_sdp(use_fused)
        torch.backends.cuda.enable_math_sdp(True)

    def score(self, record, batch_size, positions):
        """Return the same J and signed support, optionally for source columns only."""
        original = self.predictor.tokens(record['source'])
        target, distance = record['target'], record['distance']
        m = len(target)
        labels = self.predictor.tokens(target).numpy()
        variants = [(j, a) for j in positions for a in range(4) if a != original[j]]
        torch.cuda.synchronize()
        started = time.perf_counter()
        reference = self.predictor.predict(original[None], target, distance)[0].double().numpy()
        p0 = np.exp(reference)
        j_mutants = np.empty((len(variants), m + 1), dtype=np.float64)
        s_mutants = np.empty((len(variants), m), dtype=np.float64)
        for offset in range(0, len(variants), batch_size):
            chunk = variants[offset:offset + batch_size]
            mutants = original[None].repeat(len(chunk), 1)
            rows = torch.arange(len(chunk))
            columns = torch.tensor([v[0] for v in chunk])
            mutants[rows, columns] = torch.tensor([v[1] for v in chunk])
            # Reductions in float64 isolate forward-pass precision differences.
            logs = self.predictor.predict(mutants, target, distance).double().numpy()
            j_mutants[offset:offset + len(chunk)] = np.linalg.norm(np.exp(logs) - p0[None], axis=-1)
            s_mutants[offset:offset + len(chunk)] = (
                reference[np.arange(m), labels][None] - logs[:, np.arange(m), labels]) / math.log(2)
        j_map = j_mutants.reshape(len(positions), 3, m + 1).mean(axis=1).T[:m]
        s_map = s_mutants.reshape(len(positions), 3, m).mean(axis=1).T
        torch.cuda.synchronize()
        return j_map, s_map, p0, time.perf_counter() - started

    @staticmethod
    def errors(actual, expected):
        delta = np.abs(actual - expected)
        return dict(max_abs=float(delta.max()), mean_abs=float(delta.mean()),
                    p99_abs=float(np.quantile(delta, .99)),
                    correlation=float(np.corrcoef(actual.ravel(), expected.ravel())[0, 1]))

    def run(self):
        for mode in self.config['modes']:
            self.configure(mode)
            for record in self.records:
                self.predictor.verify_selection(record)
                n = len(record['source'])
                original = self.predictor.tokens(record['source'])
                # Warm both singleton-reference and actual batch kernels.
                for size in (1, mode['batch']):
                    self.predictor.predict(original[None].repeat(size, 1), record['target'], record['distance'])
                torch.cuda.reset_peak_memory_stats()
                j_map, s_map, p0, seconds = self.score(record, mode['batch'], list(range(n)))
                path = REPO / self.config['reference_maps'] / f"{record['sample_id']}.npz"
                with np.load(path) as saved:
                    p53 = slice(record['source_p53']['start'], record['source_p53']['end'])
                    row = dict(mode=mode['name'], sample=record['sample_id'], source_length=n,
                               target_length=len(record['target']), mutations=3*n, seconds=seconds,
                               peak_memory_mib=torch.cuda.max_memory_allocated()/1024**2,
                               J=self.errors(j_map, saved['sensitivity']),
                               signed_bits=self.errors(s_map, saved['signed_observed_bits']),
                               p53_J=self.errors(j_map[:, p53].mean(axis=1), saved['p53_effect_profile']),
                               p53_signed=self.errors(s_map[:, p53].mean(axis=1), saved['p53_signed_profile']),
                               reference_probability_max_abs=float(np.abs(p0-saved['base_probabilities']).max()),
                               reference_map_sha256=sha256(path))
                    # A targeted run tests that selecting source columns preserves
                    # their values; it cannot provide the non-p53 background.
                    j_small, s_small, _, small_seconds = self.score(
                        record, mode['batch'], list(range(p53.start, p53.stop)))
                    row.update(p53_only_seconds=small_seconds, p53_only_mutations=3*(p53.stop-p53.start),
                               targeted_vs_full_J=self.errors(j_small, j_map[:, p53]),
                               targeted_vs_full_signed=self.errors(s_small, s_map[:, p53]))
                self.receipt['rows'].append(row)
                write_json(self.output, self.receipt)
                print(json.dumps(row), flush=True)
        # Exact row/base counts; old-rate extrapolation is a rough estimate,
        # because runtime depends on both lengths and GPU load.
        old_path = REPO / 'tests/2026-11-22_p53_aggregation_pilot/results/inference_summary.json'
        old = json.loads(old_path.read_text())
        rate = old['total_map_seconds'] / old['total_mutations']
        counts = {}
        for fold in ('train', 'validation', 'test'):
            path = REPO / f'data/ltr10_evolution/processed/2026-11-16_branch_split/{fold}_pairs.tsv'
            with path.open() as handle:
                rows = list(csv.DictReader(handle, delimiter='\t'))
            bases = sum(int(r['source_end'])-int(r['source_start']) for r in rows)
            counts[fold] = dict(directed_pairs=len(rows), source_bases=bases, substitutions=3*bases,
                                old_rate_estimated_hours=3*bases*rate/3600)
        self.predictor.data.verify_unchanged()
        self.receipt.update(status='completed', manifest_counts=counts,
                            old_seconds_per_mutant_including_QC=rate,
                            gpu=torch.cuda.get_device_name())
        write_json(self.output, self.receipt)


if __name__ == '__main__':
    SpeedBenchmark().run()
