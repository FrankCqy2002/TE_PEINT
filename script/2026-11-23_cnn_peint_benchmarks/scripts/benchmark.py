"""Frozen-model adaptation of PEINT Figure 2a/b, with auditable per-pair outputs.

No training module is executed. The existing strict model loader validates all
checkpoint, configuration and frozen-dataset hashes before inference begins.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import importlib.util
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]
ADAPTER = REPO / 'tests/2026-11-20_p53_categorical_jacobian/scripts/run_pilot.py'
spec = importlib.util.spec_from_file_location('peint_benchmark_frozen_adapter', ADAPTER)
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)
FrozenEvolutionPredictor, sha256 = adapter.FrozenEvolutionPredictor, adapter.sha256
PAD, BOS, END = adapter.PAD, adapter.BOS, adapter.END


def write_json(path, value):
    """Atomic writes are confined to this new exploration's output directory."""
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def write_tsv(path, rows):
    with Path(path).open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter='\t')
        writer.writeheader()
        writer.writerows(rows)


def read_tsv(path):
    with Path(path).open() as handle:
        return list(csv.DictReader(handle, delimiter='\t'))


class SharedAlignment:
    """Map frozen crop coordinates onto the existing alignment without realigning."""

    def __init__(self, settings, data):
        tips = read_tsv(REPO / settings['tips'])
        tip_to_copy = {r['tip']: r['copy_id'] for r in tips}
        wanted = {p.source_id for p in data.folds['test'].pairs}
        self.aligned = {}
        name, parts = None, []

        def accept():
            if name in tip_to_copy and tip_to_copy[name] in wanted:
                cid = tip_to_copy[name]
                sequence = ''.join(parts).upper()
                assert sequence.replace('-', '') == data.copies[cid], cid
                a = np.frombuffer(sequence.encode(), dtype='S1')
                self.aligned[cid] = (a, np.cumsum(a != b'-') - 1)

        with (REPO / settings['alignment']).open() as handle:
            for line in handle:
                if line.startswith('>'):
                    accept()
                    name, parts = line[1:].strip().split()[0], []
                else:
                    parts.append(line.strip())
            accept()
        assert set(self.aligned) == wanted

    def shared(self, pair, row):
        x, xi = self.aligned[pair.source_id]
        y, yi = self.aligned[pair.target_id]
        mask = ((x != b'-') & (y != b'-')
                & (xi >= int(row['source_start'])) & (xi < int(row['source_end']))
                & (yi >= int(row['target_start'])) & (yi < int(row['target_end'])))
        positions = yi[mask] - int(row['target_start'])
        matches = int((x[mask] == y[mask]).sum())
        assert len(positions) == int(row['shared_known_bases'])
        assert len(positions) >= 150
        return positions, matches


class CachedPairScorer:
    """Cache only distance-independent source memories and target embeddings.

    The decoder remains the unmodified trained decoder. Each candidate distance
    recomputes all distance-dependent states; there is no approximate feature
    truncation or prefix sharing across different distances.
    """

    def __init__(self, predictor, pairs):
        self.p = predictor
        self.pairs = pairs
        device = predictor.device
        self.source = torch.full((len(pairs), max(len(p.source) for p in pairs)), PAD, device=device)
        self.inputs = torch.full((len(pairs), max(len(p.target) for p in pairs) + 1), PAD, device=device)
        self.labels = torch.full_like(self.inputs, PAD)
        self.lengths = np.array([len(p.target) for p in pairs])
        for i, pair in enumerate(pairs):
            x, y = predictor.tokens(pair.source).to(device), predictor.tokens(pair.target).to(device)
            self.source[i, :len(x)] = x
            self.inputs[i, 0] = BOS
            self.inputs[i, 1:len(y)+1] = y
            self.labels[i, :len(y)] = y
            self.labels[i, len(y)] = END
        self.memories, self.source_valid = predictor.model.encode(
            self.source, torch.zeros_like(self.source, dtype=torch.bool))
        self.embeddings, self.target_valid = predictor.model.target_embeddings(self.inputs)

    def log_probabilities(self, distances):
        d = torch.as_tensor(distances, dtype=torch.float32, device=self.p.device)
        if d.ndim == 0:
            d = d.repeat(len(self.pairs))
        assert d.shape == (len(self.pairs),)
        m = self.p.model
        h = self.embeddings + m.distance_embedding(d).to(self.embeddings.dtype)[:, None]
        for layer, memory in zip(m.decoders, self.memories):
            h = layer(h, self.target_valid, memory, self.source_valid)
        return m.backbone.head_logits(m.target_norm(h), allowed_tokens=slice(0, 5)).log_softmax(-1)

    def nll(self, distances):
        q = self.log_probabilities(distances)
        selected = q.gather(-1, self.labels.clamp_max(END)[..., None]).squeeze(-1)
        return -(selected * (self.labels != PAD)).double().sum(-1).cpu().numpy()

    def pair_nll(self, distances):
        d = np.asarray(distances)
        values = self.nll(np.repeat(d, 2) if d.ndim else d)
        return values.reshape(-1, 2).sum(1)


class Benchmark:
    """Score every original test cherry with predeclared rules and no refitting."""

    def __init__(self, path, pilot=False):
        self.path, self.pilot = Path(path), pilot
        self.settings = yaml.safe_load(self.path.read_text())
        s = self.settings['inference']
        torch.manual_seed(s['seed'])
        torch.set_num_threads(s['cpu_threads'])
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        self.predictor = FrozenEvolutionPredictor(self.settings)
        self.data = self.predictor.data
        self.output = REPO / self.settings['output']
        if pilot:
            self.output = self.output / 'pilot'
        self.output.mkdir(parents=True, exist_ok=True)
        self.started = time.monotonic()
        self.train_distances = np.array([p.distance for p in self.data.folds['train'].pairs])
        self.train_max_length = max(max(len(p.source),len(p.target)) for p in self.data.folds['train'].pairs)
        search = self.settings['distance_search']
        self.upper = search['upper_bound_training_max_multiplier'] * self.train_distances.max()
        self.grid = np.r_[0., np.geomspace(search['minimum_positive'], self.upper,
                                          search['positive_grid_points'])]
        self.pairs = self.data.folds['test'].pairs
        self.rows = self.data.rows['test']
        grouped = {}
        for i, p in enumerate(self.pairs):
            grouped.setdefault(p.pair_id, []).append(i)
        self.cherries = []
        for indices in grouped.values():
            indices.sort(key=lambda i: self.pairs[i].direction)
            assert len(indices) == 2
            a, b = [self.pairs[i] for i in indices]
            assert (a.source, a.target, a.distance) == (b.target, b.source, b.distance)
            self.cherries.append(indices)
        self.cherries.sort(key=lambda inds: (max(len(self.pairs[i].source) for i in inds),
                                             self.pairs[inds[0]].pair_id))
        # Representative examples and dense-check rows are fixed before scoring.
        ordered = sorted(self.cherries, key=lambda ix: (self.pairs[ix[0]].distance, self.pairs[ix[0]].pair_id))
        ranks = [int((len(ordered)-1)*q) for q in (.25, .5, .9)]
        self.examples = [self.pairs[ordered[i][0]].pair_id for i in ranks]
        ncheck = search['dense_check_pairs']
        self.check_ids = {self.pairs[ordered[int(i)][0]].pair_id
                          for i in np.linspace(0, len(ordered)-1, ncheck)}
        if pilot:
            # Small timing pilot includes short, median, and the longest targets.
            indices = np.linspace(0, len(self.cherries)-1, 16).astype(int)
            self.cherries = [self.cherries[i] for i in indices]
            self.check_ids = {self.pairs[self.cherries[0][0]].pair_id}
        self.alignment = SharedAlignment(self.settings, self.data)
        self.shared = {i: self.alignment.shared(p, r) for i, (p, r) in enumerate(zip(self.pairs, self.rows))}
        self.fingerprint = {
            'script': sha256(__file__), 'config': sha256(self.path), 'loader': sha256(ADAPTER),
            **{k: sha256(REPO / self.settings[k]) for k in ('alignment', 'tips', 'baseline_fit', 'baseline_scores')},
            'checkpoint': self.predictor.receipt['checkpoint_sha256']}

    def check(self, scorer):
        """Cached vs ordinary model, padding/batching, and reverse-pair identities."""
        distances = [p.distance for p in scorer.pairs]
        cached = scorer.log_probabilities(distances)
        batch = {'source': scorer.source, 'target_inputs': scorer.inputs,
                 'distance': torch.tensor(distances, device=self.predictor.device)}
        out = self.predictor.model(batch, mask_source=False)
        assert out['source_logits'] is None and not out['hidden'].any()
        direct = out['target_logits'].log_softmax(-1)
        error = float((cached.exp()-direct.exp()).abs().max())
        single_error, sequence_nll_error, double_error = 0., 0., 0.
        for i in (0, len(scorer.pairs)-1):
            p = scorer.pairs[i]
            single = self.predictor.predict(self.predictor.tokens(p.source)[None], p.target, p.distance)
            q = cached[i, :len(p.target)+1].cpu()
            single_error = max(single_error, float((q.exp()-single[0].exp()).abs().max()))
            labels = scorer.labels[i, :len(p.target)+1].cpu()
            ix = torch.arange(len(labels))
            sequence_nll_error = max(sequence_nll_error,
                float((q[ix,labels].double()-single[0,ix,labels].double()).sum().abs()))
        # Validate the actual scored likelihood against double precision too.
        # Float32 GEMM/attention reductions can differ with padding and batch
        # shape; the error budget is tiny relative to a sequence's total NLL.
        model = self.predictor.model
        previous_dtype = next(model.parameters()).dtype
        model.double()
        p = scorer.pairs[-1]
        reference = self.predictor.predict(self.predictor.tokens(p.source)[None], p.target, p.distance)[0]
        model.to(dtype=previous_dtype)
        q = cached[-1,:len(p.target)+1].cpu()
        labels = scorer.labels[-1,:len(p.target)+1].cpu()
        ix = torch.arange(len(labels))
        double_error = float((q.exp().double()-reference.exp()).abs().max())
        double_nll_error = float((q[ix,labels].double()-reference[ix,labels]).sum().abs())
        if max(error, single_error, double_error) > 1e-4 or max(sequence_nll_error,double_nll_error) > .01:
            raise AssertionError((error, single_error, sequence_nll_error, double_error, double_nll_error))
        return {'cached_vs_full_max_probability_error': error,
                'batch_vs_single_max_probability_error': single_error,
                'batch_vs_single_sequence_nll_error':sequence_nll_error,
                'float32_vs_float64_max_probability_error':double_error,
                'float32_vs_float64_sequence_nll_error':double_nll_error}

    def score_observed(self, scorer, indices):
        """Shared-site scores and complete-sequence scores use identical forward passes."""
        distances = np.array([p.distance for p in scorer.pairs])
        q = scorer.log_probabilities(distances).cpu().numpy().astype(np.float64)
        fixed = scorer.nll(float(np.median(self.train_distances)))
        zero = scorer.nll(0.)
        rows = []
        for j, i in enumerate(indices):
            p = self.pairs[i]
            labels = np.array(['ACGT'.index(b) for b in p.target] + [END])
            positions, matches = self.shared[i]
            selected = q[j, np.arange(len(labels)), labels]
            dna_mass_log = np.log(np.exp(q[j, positions, :4]).sum(-1))
            same = .25 + .75 * math.exp(-4*p.distance/3)
            different = -.25 * math.expm1(-4*p.distance/3)
            mismatches = len(positions) - matches
            assert p.distance > 0 or mismatches == 0
            jc_ll = matches * math.log(same) + (mismatches * math.log(different) if mismatches else 0.)
            rows.append(dict(row_index=i, pair_id=p.pair_id, direction=p.direction,
                source_id=p.source_id, target_id=p.target_id, distance=p.distance,
                source_length=len(p.source), target_length=len(p.target),
                source_subfamily=self.rows[i]['source_subfamily'], shared_bases=len(positions),
                shared_matches=matches, shared_mismatches=mismatches,
                cnn_shared_log_probability=float(selected[positions].sum()),
                cnn_shared_DNA_conditioned_log_probability=float((selected[positions]-dna_mass_log).sum()),
                jc69_shared_log_probability=jc_ll, uniform_shared_log_probability=-len(positions)*math.log(4),
                cnn_joint_nll=float(-selected.sum()), cnn_fixed_distance_joint_nll=float(fixed[j]),
                cnn_zero_distance_joint_nll=float(zero[j]), end_nll=float(-selected[-1])))
        return rows

    def search(self, scorer):
        """Common global grid, then bracket refinement; never initialize from tree d."""
        curves = np.stack([scorer.pair_nll(float(d)) for d in self.grid], axis=1)
        best = curves.argmin(1)
        estimate, nll = self.grid[best].copy(), curves[np.arange(len(best)), best].copy()
        left, right = self.grid[np.maximum(best-1, 0)], self.grid[np.minimum(best+1, len(self.grid)-1)]
        settings = self.settings['distance_search']
        for _ in range(settings['local_refinement_rounds']):
            candidates = np.linspace(left, right, settings['local_refinement_points']).T
            fine = np.stack([scorer.pair_nll(candidates[:, j]) for j in range(candidates.shape[1])], axis=1)
            best = fine.argmin(1)
            estimate, nll = candidates[np.arange(len(best)), best], fine[np.arange(len(best)), best]
            left = candidates[np.arange(len(best)), np.maximum(best-1, 0)]
            right = candidates[np.arange(len(best)), np.minimum(best+1, candidates.shape[1]-1)]
        return estimate, nll, curves, right-left

    @torch.inference_mode()
    def run(self):
        all_rows, all_estimates, all_curves, numerical = [], [], [], []
        chunk_dir = self.output / 'chunks'
        chunk_dir.mkdir(exist_ok=True)
        batch = self.settings['inference']['batch_pairs']
        for start in range(0, len(self.cherries), batch):
            group = self.cherries[start:start+batch]
            indices = [i for pair in group for i in pair]
            ids = [self.pairs[ix[0]].pair_id for ix in group]
            stem = chunk_dir / f'{start:05d}'
            meta_path, array_path = stem.with_suffix('.json'), stem.with_suffix('.npz')
            if meta_path.exists() and array_path.exists():
                meta = json.loads(meta_path.read_text())
                if meta['fingerprint'] != self.fingerprint or meta['pair_ids'] != ids or meta['array_sha256'] != sha256(array_path):
                    raise ValueError(f'Changed checkpoint/input/code in cached chunk {start}')
                curves = np.load(array_path)['curves']
            else:
                begin = time.monotonic()
                use_double = (self.settings['inference']['float64_beyond_training_max_length']
                    and max(max(len(self.pairs[i].source),len(self.pairs[i].target)) for i in indices) > self.train_max_length)
                self.predictor.model.to(dtype=torch.float64 if use_double else torch.float32)
                scorer = CachedPairScorer(self.predictor, [self.pairs[i] for i in indices])
                checks = self.check(scorer) if start == 0 or use_double or start+batch >= len(self.cherries) else {}
                scored = self.score_observed(scorer, indices)
                d, nll, curves, widths = self.search(scorer)
                estimated = []
                for j, ix in enumerate(group):
                    pair = self.pairs[ix[0]]
                    matches = self.shared[ix[0]][1]
                    shared = len(self.shared[ix[0]][0])
                    mismatch = 1 - matches/shared
                    jc_mle = -.75*math.log1p(-4*mismatch/3) if mismatch < .75 else self.upper
                    estimated.append(dict(pair_id=pair.pair_id, forward_row=ix[0], reverse_row=ix[1],
                        tree_distance=pair.distance, cnn_distance=float(d[j]),
                        cnn_joint_nll_at_estimate=float(nll[j]),
                        cnn_joint_nll_at_tree=scored[2*j]['cnn_joint_nll']+scored[2*j+1]['cnn_joint_nll'],
                        jc69_aligned_distance=jc_mle, source_length=len(pair.source), target_length=len(pair.target),
                        source_subfamily=self.rows[ix[0]]['source_subfamily'],
                        shared_bases=shared, mismatches=shared-matches,
                        at_search_lower_bound=bool(d[j] == 0), at_search_upper_bound=bool(d[j] == self.upper),
                        outside_training_range=bool(d[j] > self.train_distances.max()),
                        final_bracket_width=float(widths[j])))
                np.savez_compressed(array_path, grid=self.grid, curves=curves)
                meta = dict(fingerprint=self.fingerprint, pair_ids=ids, scores=scored, estimates=estimated,
                            checks=checks, precision='float64' if use_double else 'float32',
                            seconds=time.monotonic()-begin, array_sha256=sha256(array_path))
                write_json(meta_path, meta)
                del scorer
            all_rows.extend(meta['scores'])
            all_estimates.extend(meta['estimates'])
            all_curves.extend(curves)
            if meta['checks']:
                numerical.append(meta['checks'])
            elapsed = time.monotonic()-self.started
            print(json.dumps(dict(event='progress', completed_pairs=len(all_estimates), total_pairs=len(self.cherries),
                                  elapsed_seconds=round(elapsed, 2), chunk_seconds=round(meta['seconds'], 2))), flush=True)
        all_rows.sort(key=lambda r: r['row_index'])
        write_tsv(self.output/'observed_scores.tsv', all_rows)
        write_tsv(self.output/'distance_estimates.tsv', all_estimates)
        np.savez_compressed(self.output/'distance_curves.npz', grid=self.grid, curves=np.array(all_curves),
                            pair_ids=np.array([r['pair_id'] for r in all_estimates]))
        # Audit global-grid resolution on a prespecified, distance-spanning panel.
        dense_grid = np.r_[0., np.geomspace(self.settings['distance_search']['minimum_positive'], self.upper,
                            self.settings['distance_search']['dense_check_positive_grid_points'])]
        dense_checks = []
        chosen = [r for r in all_estimates if r['pair_id'] in self.check_ids]
        self.predictor.model.float()
        for start in range(0, len(chosen), batch):
            group = chosen[start:start+batch]
            indices = [int(r[k]) for r in group for k in ('forward_row', 'reverse_row')]
            scorer = CachedPairScorer(self.predictor, [self.pairs[i] for i in indices])
            dense = np.stack([scorer.pair_nll(float(d)) for d in dense_grid], axis=1)
            for j, row in enumerate(group):
                k = int(dense[j].argmin())
                difference = row['cnn_joint_nll_at_estimate'] - float(dense[j, k])
                # A denser global scan should not discover a materially better basin.
                if difference > .01:
                    raise AssertionError(f'Dense scan found a better optimum: {row["pair_id"]}, {difference}')
                dense_checks.append(dict(pair_id=row['pair_id'], dense_distance=float(dense_grid[k]),
                    refined_distance=row['cnn_distance'], refined_minus_dense_NLL=difference))
            del scorer
        self.data.verify_unchanged()
        for path, digest in self.predictor.receipt['source_hashes'].items():
            assert sha256(REPO/path) == digest
        assert sha256(REPO/self.settings['evolution_checkpoint']) == self.fingerprint['checkpoint']
        nll = math.fsum(r['cnn_joint_nll'] for r in all_rows)
        bases = sum(r['target_length'] for r in all_rows)
        elapsed = time.monotonic()-self.started
        receipt = dict(status='complete', pilot=self.pilot, timestamp_utc=datetime.now(timezone.utc).isoformat(),
            model=self.predictor.receipt, fingerprint=self.fingerprint,
            directed_rows=len(all_rows), unordered_pairs=len(all_estimates), target_bases=bases,
            cnn_joint_bpb=nll/math.log(2)/bases,
            fixed_distance_joint_bpb=sum(r['cnn_fixed_distance_joint_nll'] for r in all_rows)/math.log(2)/bases,
            zero_distance_joint_bpb=sum(r['cnn_zero_distance_joint_nll'] for r in all_rows)/math.log(2)/bases,
            shared_scored_bases=sum(r['shared_bases'] for r in all_rows),
            search_grid=self.grid.tolist(), search_upper_bound=float(self.upper),
            training_max_distance=float(self.train_distances.max()), example_pair_ids=self.examples,
            training_max_sequence_length=self.train_max_length,
            precision_policy='float32; float64 for batches with sequences longer than training maximum',
            float64_directed_rows=sum(len(json.loads(p.read_text())['scores']) for p in chunk_dir.glob('*.json')
                                     if json.loads(p.read_text())['precision']=='float64'),
            dense_grid_checks=dense_checks, numerical_checks=numerical,
            wall_seconds=elapsed, peak_gpu_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
            estimated_full_scoring_minutes=(sum(json.loads(p.read_text())['seconds'] for p in chunk_dir.glob('*.json'))
                /len(all_estimates)*1506/60),
            output_hashes={name:sha256(self.output/name) for name in
                          ('observed_scores.tsv','distance_estimates.tsv','distance_curves.npz')})
        write_json(self.output/'receipt.json', receipt)
        print(json.dumps({k:receipt[k] for k in ('status','directed_rows','unordered_pairs','cnn_joint_bpb',
                                             'wall_seconds','estimated_full_scoring_minutes')}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(HERE/'config/benchmark.yaml'))
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    Benchmark(args.config, args.pilot).run()
