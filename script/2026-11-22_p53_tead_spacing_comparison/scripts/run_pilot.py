"""Score native spacing features against each unchanged source's own reference.

Same-source comparisons share the complete source, p53 anchor and distance.
No motif edits, relocation or observed paired target is used. Full-source
probabilities are saved so every feature readout can be reconstructed.
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
import yaml

EXPERIMENT = Path(__file__).resolve().parents[1]
REPO = EXPERIMENT.parents[1]
ADAPTER = REPO / 'tests/2026-11-22_p53_tead_source_distance/scripts/run_pilot.py'
spec = importlib.util.spec_from_file_location('source_distance_readout', ADAPTER)
base = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = base
spec.loader.exec_module(base)


class SpacingComparisonPilot:
    """Reuse verified encoder caching and produce common-scale feature scores."""

    def __init__(self, config_path):
        self.path = Path(config_path)
        self.config = yaml.safe_load(self.path.read_text())
        base_path = REPO / self.config['base_settings']
        self.settings = yaml.safe_load(base_path.read_text())
        self.settings['inference'].update(self.config['inference'])
        torch.set_num_threads(self.settings['inference']['cpu_threads'])
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        self.predictor = base.CachedReferenceScorer(self.settings)
        selection = REPO / self.config['selection']
        self.records = [json.loads(line) for line in selection.read_text().splitlines()]
        self.output = REPO / self.config['output']
        self.maps = self.output / 'maps'
        self.maps.mkdir(parents=True, exist_ok=True)
        self.distances = np.asarray(self.settings['distances']['values'])
        models = REPO / self.settings['motif_models']
        self.models = json.loads(models.read_text())
        self.fingerprint = {key: base.sha256(path) for key, path in {
            'script_sha256': __file__, 'source_readout_sha256': ADAPTER,
            'config_sha256': self.path, 'base_config_sha256': base_path,
            'selection_sha256': selection, 'motifs_sha256': models}.items()}
        self.fingerprint['checkpoint_sha256'] = self.predictor.receipt['checkpoint_sha256']
        self.started = time.monotonic()

    def score_source(self, record):
        self.predictor.verify_source(record)
        start = time.monotonic()
        x = record['source']
        n = len(x)
        tokens = self.predictor.tokens(x)[None]
        memories, valid = self.predictor.encode(tokens)
        reference = self.predictor.prepare_reference(x, n)
        q = np.stack([self.predictor.decode(memories, valid, reference, float(d), 0, n)[0]
                      for d in self.distances])
        errors = []
        # Two complete-model comparisons per source validate caching, target
        # prefix truncation by one terminal input, and all positional readouts.
        for di in (0, len(self.distances)-1):
            ordinary = self.predictor.predict(tokens, x, float(self.distances[di])).exp().numpy()[0, :n]
            errors.append(float(np.max(np.abs(ordinary-q[di]))))
        if max(errors) > 1e-8 or not np.allclose(q.sum(-1), 1, atol=1e-12, rtol=0):
            raise AssertionError('Cached self-reference probabilities failed validation')
        path = self.maps / f"{record['sample_id']}.npz"
        np.savez_compressed(path, distances=self.distances, q_reference=q)
        feature_rows = []
        for feature in record['features']:
            a, b = feature['start'], feature['end']
            word = x[a:b]
            weights = base.oriented_weights(self.models[feature['model']]['pwm'], feature['strand'])
            native_score = float(sum(weights[i, 'ACGT'.index(letter)] for i, letter in enumerate(word)))
            if abs(native_score-feature['score']) > 1e-8:
                raise AssertionError('Frozen motif score/strand does not reproduce')
            readout = base.motif_readouts(q[:, a:b], weights, word)
            for di, d in enumerate(self.distances):
                feature_rows.append(dict(sample_id=record['sample_id'], fold=record['fold'],
                    source_group=record['source_group'], source_species=record['source_species'],
                    source_subfamily=record['source_subfamily'], feature_name=feature['name'],
                    motif_model=feature['model'], motif_width=b-a, spacing_bp=feature['spacing_bp'],
                    distance=float(d), word_bpb=float(readout['observed_word_bpb'][di]),
                    bpb_change_from_first=float(readout['observed_word_bpb'][di]-readout['observed_word_bpb'][0]),
                    score=float(readout['score'][di]), raw_word_score=native_score,
                    end_mean=float(readout['end_mean'][di]), end_max=float(readout['end_max'][di]),
                    motif_gc_fraction=sum(v in 'GC' for v in word)/len(word),
                    motif_cpg_count=word.count('CG'), distance_to_nearest_source_edge=min(a, n-b)))
        meta = dict(record, fingerprint=self.fingerprint, array_sha256=base.sha256(path),
                    numerical_checks={'passed': True, 'maximum_abs_probability_difference': max(errors)},
                    seconds=time.monotonic()-start, evaluation_count=len(self.distances))
        base.write_json(path.with_suffix('.json'), meta)
        print(json.dumps(dict(event='source_complete', sample_id=record['sample_id'],
                              seconds=meta['seconds'], features=len(record['features']))), flush=True)
        return meta, feature_rows

    def run(self):
        summary = dict(status='running', started_utc=datetime.now(timezone.utc).isoformat(),
                       config=self.config, provenance=self.predictor.receipt,
                       fingerprint=self.fingerprint, samples=[])
        rows = []
        for record in self.records:
            if time.monotonic()-self.started > self.config['inference']['maximum_wall_seconds']:
                raise TimeoutError('Configured pilot runtime exhausted')
            meta, feature_rows = self.score_source(record)
            rows.extend(feature_rows)
            summary['samples'].append(meta)
            base.write_json(self.output/'inference_summary.json', summary)
        with (self.output/'feature_curves.tsv').open('w') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter='\t')
            writer.writeheader()
            writer.writerows(rows)
        self.predictor.data.verify_unchanged()
        summary.update(status='completed', finished_utc=datetime.now(timezone.utc).isoformat(),
                       total_evaluations=sum(s['evaluation_count'] for s in summary['samples']),
                       total_scoring_seconds=sum(s['seconds'] for s in summary['samples']),
                       wall_seconds=time.monotonic()-self.started,
                       peak_gpu_memory_mib=torch.cuda.max_memory_allocated()/1024**2)
        base.write_json(self.output/'inference_summary.json', summary)
        print(json.dumps(dict(event='completed', sources=len(self.records), seconds=summary['wall_seconds'])), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=EXPERIMENT/'config/pilot.yaml')
    args = parser.parse_args()
    SpacingComparisonPilot(args.config).run()
