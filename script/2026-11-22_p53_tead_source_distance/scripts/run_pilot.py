"""Source-only, fixed-reference p53/TEAD distance-response pilot.

For every source variant z, score P(Y_i=b | z,d,Y_<i=ORIGINAL x_<i).
There is no paired target, generation, marginal motif-retention calculation,
or model training. Cached source memories are reused across all distances.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
import yaml

EXPERIMENT = Path(__file__).resolve().parents[1]
REPO = EXPERIMENT.parents[1]
ADAPTER = REPO / 'tests/2026-11-20_p53_categorical_jacobian/scripts/run_pilot.py'
sys.path.insert(0, str(ADAPTER.parent))
from run_pilot import FrozenEvolutionPredictor, BOS, sha256, write_json


def oriented_weights(pwm, strand):
    """Return [native sequence position, A/C/G/T] PWM weights.

    Only the readout is reverse-complemented. Source inputs and reference
    prefixes ALWAYS retain their native TE orientation and causal order.
    """
    pwm = np.asarray(pwm, dtype=np.float64)
    if pwm.ndim != 2 or pwm.shape[0] != 4 or strand not in ('+', '-'):
        raise ValueError('Expected a 4 x motif-width PWM and a valid strand')
    return pwm.T if strand == '+' else pwm[::-1, ::-1].T


def motif_readouts(probabilities, weights, original_word):
    """Compute local PWM compatibility and original-word likelihood diagnostics.

    Four-letter normalization conditions each NEXT token on being DNA. It is
    not conditioning on survival of the whole motif, nor marginalizing earlier
    mutated letters. The five-way probabilities remain saved without changes.
    """
    q = np.asarray(probabilities, dtype=np.float64)
    if q.shape[-2:] != (len(original_word), 5):
        raise ValueError('Probability dimensions do not match the scored word')
    if not np.isfinite(q).all() or np.any(q < 0) or not np.allclose(q.sum(-1), 1, atol=1e-12, rtol=0):
        raise ValueError('Invalid five-way probabilities')
    dna = q[..., :4]
    mass = dna.sum(-1, keepdims=True)
    if np.any(mass <= 0):
        raise ValueError('Cannot condition on a zero-probability DNA outcome')
    conditional = dna / mass
    score = np.sum(conditional * np.asarray(weights), axis=(-2, -1))
    labels = np.array(['ACGT'.index(b) for b in original_word])
    observed = np.take_along_axis(q, np.broadcast_to(labels, q.shape[:-1])[..., None], axis=-1)[..., 0]
    if np.any(observed <= 0):
        raise ValueError('Observed-letter probability underflowed')
    return {'score': score, 'observed_word_bpb': -np.log2(observed).mean(-1),
            'end_mean': q[..., 4].mean(-1), 'end_max': q[..., 4].max(-1)}


def make_variants(record, p53_pwm):
    """Enumerate reference, every p53 substitution, and optional mirror controls.

    This edits ONLY the source encoder input. Decoder reference construction is
    separate and always uses record['source'], never one of these variants.
    """
    original = record['source']
    tokens = torch.tensor(['ACGT'.index(b) for b in original], dtype=torch.long)
    p53 = record['source_p53']
    p53_weights = oriented_weights(p53_pwm, p53['strand'])
    rows, groups, positions, alts, deltas = [tokens.clone()], [0], [-1], [-1], [0.0]
    for group, interval in ((1, p53), (2, record.get('control_window'))):
        if interval is None:
            continue
        for position in range(interval['start'], interval['end']):
            previous = int(tokens[position])
            for alternative in range(4):
                if alternative == previous:
                    continue
                mutant = tokens.clone()
                mutant[position] = alternative
                rows.append(mutant)
                groups.append(group)
                positions.append(position)
                alts.append(alternative)
                delta = 0.0 if group == 2 else float(
                    p53_weights[position-p53['start'], alternative]
                    - p53_weights[position-p53['start'], previous])
                deltas.append(delta)
    return torch.stack(rows), {
        'variant_group': np.asarray(groups), 'variant_position': np.asarray(positions),
        'variant_alt': np.asarray(alts), 'p53_pwm_delta': np.asarray(deltas)}


def reference_tokens(original, end):
    """Minimal causal reference needed to score native positions [0, end)."""
    if not 0 < end <= len(original):
        raise ValueError('Reference end lies outside the observed source')
    return torch.tensor([BOS] + ['ACGT'.index(b) for b in original[:end-1]], dtype=torch.long)


class CachedReferenceScorer(FrozenEvolutionPredictor):
    """Expose the frozen encoder and unchanged decoder with exact score checks."""

    def verify_source(self, record):
        fold, index = record['fold'], record['origin_row_index']
        pair = self.data.folds[fold].pairs[index]
        raw = self.data.rows[fold][index]
        if pair.source != record['source'] or pair.source_id != record['source_id']:
            raise ValueError('Selected source differs from its frozen source row')
        for key in ('source_start', 'source_end'):
            if int(raw[key]) != record[key]:
                raise ValueError(f'Changed source crop: {key}')

    @torch.inference_mode()
    def encode(self, variants):
        sources = variants.to(self.device)
        return self.model.encode(sources, torch.zeros_like(sources, dtype=torch.bool))

    @torch.inference_mode()
    def prepare_reference(self, original, end):
        inputs = reference_tokens(original, end).to(self.device)[None]
        return self.model.target_embeddings(inputs)

    @torch.inference_mode()
    def decode(self, memories, source_valid, reference, distance, start, end):
        batch = source_valid.shape[0]
        embedding, valid = reference
        d = torch.full((batch,), distance, device=self.device, dtype=torch.float32)
        h = embedding.expand(batch, -1, -1) + self.model.distance_embedding(d).to(embedding.dtype)[:, None]
        valid = valid.expand(batch, -1)
        for layer, memory in zip(self.model.decoders, memories):
            h = layer(h, valid, memory, source_valid)
        # LayerNorm and the native frozen head are positionwise: only read out
        # the focal motif, avoiding redundant head calculations for the prefix.
        h = self.model.target_norm(h[:, start:end])
        logits = self.model.backbone.head_logits(h, allowed_tokens=slice(0, 5))
        q = logits.softmax(-1)
        if not torch.isfinite(q).all():
            raise FloatingPointError('Nonfinite focal probabilities')
        return q.cpu().numpy()


class SourceDistancePilot:
    """Validate, score and save one resumable source at a time."""

    def __init__(self, config_path):
        self.path = Path(config_path)
        self.settings = yaml.safe_load(self.path.read_text())
        inf = self.settings['inference']
        if inf['precision'] != 'float64' or inf['attention_backend'] != 'math' or inf['allow_tf32']:
            raise ValueError('This pilot is fixed to double precision and math attention')
        torch.manual_seed(inf['seed'])
        torch.set_num_threads(inf['cpu_threads'])
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        self.predictor = CachedReferenceScorer(self.settings)
        self.output = REPO / self.settings['output']
        self.maps = self.output / 'maps'
        self.maps.mkdir(parents=True, exist_ok=True)
        self.distances = np.array(self.settings['distances']['values'], dtype=np.float64)
        self.motifs_path = REPO / self.settings['motif_models']
        self.motifs = json.loads(self.motifs_path.read_text())
        self.selection_path = REPO / self.settings['selection']
        self.records = [json.loads(line) for line in self.selection_path.read_text().splitlines()]
        self.fingerprint = dict(script_sha256=sha256(__file__), adapter_sha256=sha256(ADAPTER),
                                config_sha256=sha256(self.path), selection_sha256=sha256(self.selection_path),
                                motifs_sha256=sha256(self.motifs_path),
                                checkpoint_sha256=self.predictor.receipt['checkpoint_sha256'])
        self.started = time.monotonic()

    def check_budget(self):
        if time.monotonic() - self.started > self.settings['inference']['maximum_wall_seconds']:
            raise TimeoutError('Pilot reached its configured 30-minute scoring budget')

    def numerical_checks(self, record, variants, reference):
        """Check cache/truncation/readout against ordinary complete forward passes.

        Each source is checked at both distance extremes, for the original and
        distinct representative perturbations, including full batch/single
        agreement, reference-repeat, padding and target-future invariance.
        """
        p, hit = self.predictor, record['source_tead']
        a, b = hit['start'], hit['end']
        indices = sorted(set([0, 1, min(32, len(variants)-1), len(variants)-1]))
        chosen = variants[indices]
        memories, valid = p.encode(chosen)
        errors = []
        for d in (self.distances[0], self.distances[-1]):
            cached = p.decode(memories, valid, reference, float(d), a, b)
            direct = p.predict(chosen, record['source'], float(d)).exp().numpy()[:, a:b]
            errors.append(float(np.max(np.abs(cached-direct))))
        single = p.predict(variants[:1], record['source'], float(self.distances[0])).exp().numpy()[:, a:b]
        repeated = p.decode(*p.encode(variants[:1]), reference, float(self.distances[0]), a, b)
        padded = p.predict(variants[:1], record['source'], float(self.distances[0]), trailing_padding=7).exp().numpy()[:, a:b]
        errors.extend([float(np.max(np.abs(single-repeated))), float(np.max(np.abs(single-padded)))])
        # A future target mutation cannot affect any already-scored motif row.
        future = record['source']
        future_position = b-1
        base = future[future_position]
        future = future[:future_position] + 'ACGT'[('ACGT'.index(base)+1)%4] + future[future_position+1:]
        changed = p.predict(variants[:1], future, float(self.distances[0])).exp().numpy()[:, a:b]
        errors.append(float(np.max(np.abs(changed-single))))
        tol = self.settings['checks']['maximum_probability_difference']
        if max(errors) > tol:
            raise AssertionError(f'Cached/fixed-reference numerical check failed: {errors}')
        return dict(passed=True, maximum_abs_probability_difference=max(errors),
                    all_comparison_errors=errors, checked_variant_indices=indices,
                    decoder_reference_sha256=hashlib.sha256(record['source'].encode()).hexdigest())

    def score_source(self, record):
        self.predictor.verify_source(record)
        sid = record['sample_id']
        path, meta_path = self.maps / f'{sid}.npz', self.maps / f'{sid}.json'
        if path.exists() and meta_path.exists():
            meta = json.loads(meta_path.read_text())
            if meta['fingerprint'] != self.fingerprint or meta['array_sha256'] != sha256(path):
                raise ValueError(f'Cannot reuse changed cached analysis: {sid}')
            print(json.dumps(dict(event='reuse', sample_id=sid)), flush=True)
            return meta
        started = time.monotonic()
        hit, p53 = record['source_tead'], record['source_p53']
        pwm = self.motifs[hit['model']]['pwm']
        variants, arrays = make_variants(record, self.motifs[p53['model']]['pwm'])
        reference = self.predictor.prepare_reference(record['source'], hit['end'])
        checks = self.numerical_checks(record, variants, reference)
        q = np.empty((len(variants), len(self.distances), hit['end']-hit['start'], 5), dtype=np.float64)
        batch = self.settings['inference']['batch_size']
        print(json.dumps(dict(event='source_start', sample_id=sid, fold=record['fold'],
                              length=len(record['source']), variants=len(variants))), flush=True)
        for offset in range(0, len(variants), batch):
            self.check_budget()
            chunk = variants[offset:offset+batch]
            memories, valid = self.predictor.encode(chunk)
            for index, distance in enumerate(self.distances):
                q[offset:offset+len(chunk), index] = self.predictor.decode(
                    memories, valid, reference, float(distance), hit['start'], hit['end'])
            del memories, valid
        # Verify the production-sized batch too, at both d extremes.
        direct_indices = sorted(set((0, min(batch-1, len(variants)-1), len(variants)-1)))
        production_errors = []
        for di in (0, len(self.distances)-1):
            singles = np.concatenate([self.predictor.predict(variants[k:k+1], record['source'],
                float(self.distances[di])).exp().numpy()[:, hit['start']:hit['end']] for k in direct_indices])
            production_errors.append(float(np.max(np.abs(q[direct_indices, di]-singles))))
        if max(production_errors) > self.settings['checks']['maximum_probability_difference']:
            raise AssertionError('Production batch differs from direct singleton predictions')
        checks['production_batch_vs_single_max_abs_probability'] = max(production_errors)
        weights = oriented_weights(pwm, hit['strand'])
        word = record['source'][hit['start']:hit['end']]
        readouts = motif_readouts(q, weights, word)
        np.savez_compressed(path, distances=self.distances, q_tead=q, **arrays, **readouts)
        result = dict(record, numerical_checks=checks, variant_count=len(variants),
                      evaluation_count=len(variants)*len(self.distances),
                      p53_score_lowering_count=int(np.sum((arrays['variant_group']==1)&(arrays['p53_pwm_delta']<0))),
                      fingerprint=self.fingerprint, array_sha256=sha256(path),
                      seconds=time.monotonic()-started)
        write_json(meta_path, result)
        print(json.dumps(dict(event='source_complete', sample_id=sid, seconds=result['seconds'],
                              score_first=float(readouts['score'][0, 0]), score_last=float(readouts['score'][0, -1]))), flush=True)
        return result

    def write_curves(self, records):
        rows = []
        for record in records:
            with np.load(self.maps / f"{record['sample_id']}.npz") as z:
                g, delta, scores = z['variant_group'], z['p53_pwm_delta'], z['score']
                masks = {'p53_lowering': (g==1)&(delta<0), 'p53_nonlowering': (g==1)&(delta>=0), 'control': g==2}
                for di, distance in enumerate(z['distances']):
                    row = {key: record[key] for key in ('sample_id','fold','source_subfamily','spacing_bp','relative_strand')}
                    row.update(distance=float(distance), score=float(scores[0,di]),
                               score_change_from_first=float(scores[0,di]-scores[0,0]),
                               observed_word_bpb=float(z['observed_word_bpb'][0,di]),
                               end_mean=float(z['end_mean'][0,di]), end_max=float(z['end_max'][0,di]))
                    for name, mask in masks.items():
                        row[name+'_count'] = int(mask.sum())
                        row[name+'_effect'] = float(scores[0,di]-scores[mask,di].mean()) if mask.any() else ''
                    rows.append(row)
        if rows:
            with (self.output/'curves.tsv').open('w') as f:
                writer=csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t')
                writer.writeheader(); writer.writerows(rows)

    def run(self, limit=None):
        records = self.records if limit is None else self.records[:limit]
        summary = dict(status='running', analysis='source_only_fixed_original_reference',
                       started_utc=datetime.now(timezone.utc).isoformat(),
                       settings=self.settings, provenance=self.predictor.receipt,
                       fingerprint=self.fingerprint, samples=[])
        for record in records:
            self.check_budget()
            summary['samples'].append(self.score_source(record))
            summary['wall_seconds'] = time.monotonic()-self.started
            write_json(self.output/'inference_summary.json', summary)
        self.predictor.data.verify_unchanged()
        self.write_curves(summary['samples'])
        summary.update(status='completed' if limit is None else 'initial_timing_check',
                       finished_utc=datetime.now(timezone.utc).isoformat(),
                       total_evaluations=sum(r['evaluation_count'] for r in summary['samples']),
                       total_scoring_seconds=sum(r['seconds'] for r in summary['samples']),
                       wall_seconds=time.monotonic()-self.started,
                       peak_gpu_memory_mib=torch.cuda.max_memory_allocated()/1024**2)
        write_json(self.output/'inference_summary.json', summary)
        print(json.dumps(dict(event='completed', status=summary['status'],
                              sources=len(records), seconds=summary['wall_seconds'])), flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=EXPERIMENT/'config/pilot.yaml')
    parser.add_argument('--limit', type=int, default=None)
    args=parser.parse_args()
    SourceDistancePilot(args.config).run(args.limit)
