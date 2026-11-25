"""Score matched p53-negative controls with condition-specific self references.

The original and two-base-swap conditions all use their OWN sequence as source
and reference. Thus an edited-out p53 site is not silently supplied through the
decoder reference. This differs deliberately from the preceding source-only
perturbation pilot, which kept its original reference for every perturbation.
"""
from __future__ import annotations

import argparse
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
SOURCE_SCRIPT = REPO / 'tests/2026-11-22_p53_tead_source_distance/scripts/run_pilot.py'
spec = importlib.util.spec_from_file_location('source_distance_readout', SOURCE_SCRIPT)
source_pilot = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = source_pilot
spec.loader.exec_module(source_pilot)


class NegativeControlPilot:
    """Reuse the verified frozen model, readout and exact caching interface."""

    def __init__(self, config_path):
        self.config_path = Path(config_path)
        self.config = yaml.safe_load(self.config_path.read_text())
        self.base_path = REPO / self.config['base_settings']
        self.settings = yaml.safe_load(self.base_path.read_text())
        self.settings['inference'].update(self.config['inference'])
        torch.set_num_threads(self.settings['inference']['cpu_threads'])
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        self.predictor = source_pilot.CachedReferenceScorer(self.settings)
        self.selection = REPO / self.config['selection']
        self.records = [json.loads(line) for line in self.selection.read_text().splitlines()]
        self.output = REPO / self.config['output']
        self.maps = self.output / 'maps'
        self.maps.mkdir(parents=True, exist_ok=True)
        self.distances = np.asarray(self.settings['distances']['values'])
        self.models_path = REPO / self.settings['motif_models']
        self.models = json.loads(self.models_path.read_text())
        self.fingerprint = {name: source_pilot.sha256(path) for name,path in {
            'script_sha256': __file__, 'source_readout_script_sha256': SOURCE_SCRIPT,
            'config_sha256': self.config_path, 'base_config_sha256': self.base_path,
            'selection_sha256': self.selection, 'motifs_sha256': self.models_path}.items()}
        self.fingerprint['checkpoint_sha256'] = self.predictor.receipt['checkpoint_sha256']
        self.start = time.monotonic()

    @torch.inference_mode()
    def prepare_reference_batch(self, conditions, end):
        """Each batch row carries its own edited prefix, in the same row order."""
        inputs = torch.stack([source_pilot.reference_tokens(c['sequence'], end) for c in conditions])
        return self.predictor.model.target_embeddings(inputs.to(self.predictor.device))

    def run_source(self, record):
        self.predictor.verify_source(record)
        started = time.monotonic()
        hit = record['source_tead']
        conditions = record['conditions']
        if conditions[0]['kind'] != 'wild_type' or conditions[0]['sequence'] != record['source']:
            raise ValueError('First condition must be the unchanged original source')
        a,b = hit['start'],hit['end']
        word = record['source'][a:b]
        if any(c['sequence'][a:b] != word for c in conditions):
            raise ValueError('The negative control must preserve focal TEAD DNA')
        variants = torch.stack([self.predictor.tokens(c['sequence']) for c in conditions])
        memories, valid = self.predictor.encode(variants)
        reference = self.prepare_reference_batch(conditions,b)
        q = np.empty((len(conditions),len(self.distances),b-a,5),dtype=np.float64)
        max_error = 0.0
        for di,d in enumerate(self.distances):
            q[:,di] = self.predictor.decode(memories,valid,reference,float(d),a,b)
            # Independently run the original full model for EVERY condition;
            # this catches accidentally reusing WT prefixes for edited rows.
            for ci,c in enumerate(conditions):
                full = self.predictor.predict(variants[ci:ci+1],c['sequence'],float(d)).exp().numpy()[0,a:b]
                max_error = max(max_error,float(np.max(np.abs(full-q[ci,di]))))
        if max_error > self.config['checks']['maximum_probability_difference']:
            raise AssertionError('Cached condition-specific reference differs from ordinary inference')
        original_path = REPO/self.config['source_pilot']/'results/maps'/f"{record['sample_id']}.npz"
        with np.load(original_path) as old:
            if not np.array_equal(old['distances'],self.distances):
                raise ValueError('Original distance grid changed')
            baseline_error = float(np.max(np.abs(q[0]-old['q_tead'][0])))
        if baseline_error > self.config['checks']['maximum_probability_difference']:
            raise AssertionError('WT result differs from the accepted source pilot')
        weights = source_pilot.oriented_weights(self.models[hit['model']]['pwm'],hit['strand'])
        readouts = source_pilot.motif_readouts(q,weights,word)
        path = self.maps/f"{record['sample_id']}.npz"
        np.savez_compressed(path,distances=self.distances,q_tead=q,
                            condition_kind=np.asarray([c['kind'] for c in conditions]),
                            condition_id=np.asarray([c['condition_id'] for c in conditions]),
                            replicate=np.asarray([c['replicate'] for c in conditions]), **readouts)
        meta=dict(record, fingerprint=self.fingerprint, array_sha256=source_pilot.sha256(path),
                  original_reference_map_sha256=source_pilot.sha256(original_path),
                  numerical_checks={'passed':True,'all_condition_full_forward_max_abs_probability':max_error,
                                    'original_WT_map_max_abs_probability':baseline_error},
                  evaluation_count=len(conditions)*len(self.distances),
                  seconds=time.monotonic()-started,
                  decoder_references='Each condition uses its own sequence; no intact WT p53 is supplied to negative rows')
        source_pilot.write_json(path.with_suffix('.json'),meta)
        print(json.dumps(dict(event='source_complete',sample_id=record['sample_id'],
                              conditions=len(conditions),seconds=meta['seconds'],max_error=max_error)),flush=True)
        return meta

    def run(self):
        summary=dict(status='running',started_utc=datetime.now(timezone.utc).isoformat(),
                     config=self.config,provenance=self.predictor.receipt,fingerprint=self.fingerprint,samples=[])
        for record in self.records:
            if time.monotonic()-self.start > self.config['inference']['maximum_wall_seconds']:
                raise TimeoutError('Negative-control pilot exceeded its configured runtime')
            summary['samples'].append(self.run_source(record))
            source_pilot.write_json(self.output/'inference_summary.json',summary)
        self.predictor.data.verify_unchanged()
        summary.update(status='completed',finished_utc=datetime.now(timezone.utc).isoformat(),
                       total_evaluations=sum(r['evaluation_count'] for r in summary['samples']),
                       total_scoring_seconds=sum(r['seconds'] for r in summary['samples']),
                       wall_seconds=time.monotonic()-self.start,
                       peak_gpu_memory_mib=torch.cuda.max_memory_allocated()/1024**2)
        source_pilot.write_json(self.output/'inference_summary.json',summary)
        print(json.dumps(dict(event='completed',sources=len(self.records),seconds=summary['wall_seconds'])),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=EXPERIMENT/'config/controls.yaml')
    args=parser.parse_args()
    NegativeControlPilot(args.config).run()
