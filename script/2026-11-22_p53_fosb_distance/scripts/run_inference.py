#!/usr/bin/env python3
"""Score every selected FOSB source over the fixed evolutionary-distance grid.

For each original source x, evaluate q_i(b;d)=P(b|x,d,x_<i). The source is
encoded once and reused at all distances. No target from a training pair,
mutation sampling, source editing, or optimization enters this calculation.
Each saved probability array retains the original A/C/G/T/END normalization.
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

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
ADAPTER = ROOT / "tests/2026-11-22_p53_tead_source_distance/scripts/run_pilot.py"
SPEC = importlib.util.spec_from_file_location("fosb_source_distance_adapter", ADAPTER)
base = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = base
SPEC.loader.exec_module(base)


class FOSBDistanceInference:
    """Provenance-checked, resumable inference with full-forward equivalence."""

    def __init__(self, config_path: Path) -> None:
        self.started = time.monotonic()
        self.config_path = config_path.resolve()
        self.settings = yaml.safe_load(self.config_path.read_text())
        inf = self.settings["inference"]
        assert inf["device"] == "cuda" and inf["precision"] == "float64"
        assert inf["attention_backend"] == "math" and not inf["allow_tf32"]
        assert not inf["random_masking"] and not inf["generation"]
        torch.manual_seed(inf["seed"])
        torch.set_num_threads(inf["cpu_threads"])
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        self.predictor = base.CachedReferenceScorer(self.settings)
        torch.cuda.reset_peak_memory_stats()
        self.output = ROOT / self.settings["output"]
        self.maps = self.output / "maps"
        self.maps.mkdir(parents=True, exist_ok=True)
        manifest = ROOT / self.settings["selection"]
        self.records = [json.loads(line) for line in manifest.read_text().splitlines()]
        assert self.records and len({r["sample_id"] for r in self.records}) == len(self.records)
        assert len({r["source"] for r in self.records}) == len(self.records)
        self.distances = np.asarray(self.settings["distances"]["values"], dtype=np.float64)
        assert (self.distances > 0).all() and (np.diff(self.distances) > 0).all()
        models_path = ROOT / self.settings["motif_models"]
        self.models = json.loads(models_path.read_text())
        self.fingerprint = {key: base.sha256(path) for key, path in {
            "script_sha256": Path(__file__), "adapter_sha256": ADAPTER,
            "config_sha256": self.config_path, "selection_sha256": manifest,
            "motifs_sha256": models_path,
            "current_features_sha256": ROOT / self.settings["current_features"],
            "predictor_adapter_sha256": ROOT / "tests/2026-11-20_p53_categorical_jacobian/scripts/run_pilot.py",
        }.items()}
        self.fingerprint["checkpoint_sha256"] = self.predictor.receipt["checkpoint_sha256"]
        print(json.dumps(dict(event="loaded", sources=len(self.records),
            distances=self.distances.tolist(), gpu=self.predictor.receipt["gpu"],
            checkpoint_epoch=self.predictor.receipt["checkpoint_epochs"])), flush=True)

    def feature_rows(self, record: dict, q: np.ndarray) -> list[dict]:
        """Read out every motif instance without changing the native input order."""
        source = record["source"]
        rows = []
        for feature in record["features"]:
            a, b = feature["start"], feature["end"]
            assert 0 <= a < b <= len(source)
            word = source[a:b]
            weights = base.oriented_weights(self.models[feature["model"]]["pwm"], feature["strand"])
            assert weights.shape == (b-a, 4)
            raw_score = float(sum(weights[i, "ACGT".index(letter)] for i, letter in enumerate(word)))
            if abs(raw_score-feature["score"]) > 1e-8:
                raise AssertionError("Selected motif score does not reproduce in native coordinates")
            readout = base.motif_readouts(q[:, a:b], weights, word)
            for di, distance in enumerate(self.distances):
                rows.append(dict(sample_id=record["sample_id"], fold=record["fold"],
                    exposure_stratum=record["exposure_stratum"],
                    aggregation_group=record["aggregation_group"],
                    source_group=record["source_group"], source_species=record["source_species"],
                    source_subfamily=record["source_subfamily"],
                    feature_name=feature["name"], role=feature["role"], anchor_id=feature["anchor_id"],
                    motif_model=feature["model"], motif_width=b-a, spacing_bp=feature["spacing_bp"],
                    distance=float(distance), word_bpb=float(readout["observed_word_bpb"][di]),
                    bpb_change_from_first=float(readout["observed_word_bpb"][di]-readout["observed_word_bpb"][0]),
                    score=float(readout["score"][di]), raw_word_score=raw_score,
                    end_mean=float(readout["end_mean"][di]), end_max=float(readout["end_max"][di]),
                    motif_gc_fraction=sum(c in "GC" for c in word)/len(word),
                    motif_cpg_count=word.count("CG"), distance_to_nearest_source_edge=min(a, len(source)-b)))
        return rows

    def score_source(self, record: dict) -> tuple[dict, list[dict]]:
        self.predictor.verify_source(record)
        path = self.maps / f"{record['sample_id']}.npz"
        metadata_path = path.with_suffix(".json")
        if metadata_path.exists():
            # Never reuse an array from a different model, panel, or protocol.
            metadata = json.loads(metadata_path.read_text())
            if metadata["fingerprint"] != self.fingerprint or metadata["array_sha256"] != base.sha256(path):
                raise ValueError(f"Existing result provenance differs: {path}")
            for key in record:
                assert metadata[key] == record[key], key
            with np.load(path, allow_pickle=False) as arrays:
                np.testing.assert_array_equal(arrays["distances"], self.distances)
                q = arrays["q_reference"]
            return dict(sample_id=record["sample_id"], reused=True, seconds=metadata["seconds"],
                numerical_checks=metadata["numerical_checks"], array_sha256=metadata["array_sha256"]), self.feature_rows(record, q)

        start = time.monotonic()
        source = record["source"]
        n = len(source)
        tokens = self.predictor.tokens(source)[None]
        memories, source_valid = self.predictor.encode(tokens)
        reference = self.predictor.prepare_reference(source, n)
        q = np.stack([self.predictor.decode(memories, source_valid, reference, float(d), 0, n)[0]
                      for d in self.distances])
        if q.shape != (len(self.distances), n, 5) or not np.isfinite(q).all():
            raise AssertionError("Invalid source probability array")
        if not np.allclose(q.sum(axis=-1), 1, atol=1e-12, rtol=0):
            raise AssertionError("Five-way probabilities fail normalization")
        errors = []
        for di in (0, len(self.distances)-1):
            ordinary = self.predictor.predict(tokens, source, float(self.distances[di])).exp().numpy()[0, :n]
            errors.append(float(np.max(np.abs(ordinary-q[di]))))
        if max(errors) > 1e-8:
            raise AssertionError("Encoder caching/causal reference differs from full model")
        np.savez_compressed(path, distances=self.distances, q_reference=q)
        checks = dict(passed=True, full_forward_distance_indices=[0, len(self.distances)-1],
                      maximum_abs_probability_difference=max(errors), normalized=True)
        metadata = dict(record, fingerprint=self.fingerprint, array_sha256=base.sha256(path),
                        numerical_checks=checks, seconds=time.monotonic()-start,
                        evaluation_count=len(self.distances))
        base.write_json(metadata_path, metadata)
        return dict(sample_id=record["sample_id"], reused=False, seconds=metadata["seconds"],
                    numerical_checks=checks, array_sha256=metadata["array_sha256"]), self.feature_rows(record, q)

    def run(self) -> None:
        summary = dict(status="running", started_utc=datetime.now(timezone.utc).isoformat(),
            config=self.settings, provenance=self.predictor.receipt,
            fingerprint=self.fingerprint, samples=[])
        rows = []
        last_progress = time.monotonic()
        for i, record in enumerate(self.records, 1):
            if time.monotonic()-self.started > self.settings["inference"]["maximum_wall_seconds"]:
                base.write_json(self.output/"inference_summary.json", dict(summary, status="time_limit"))
                raise TimeoutError("Thirty-minute pilot budget reached; completed sources are resumable")
            metadata, feature_rows = self.score_source(record)
            summary["samples"].append(metadata)
            rows.extend(feature_rows)
            if i == 8 or i == len(self.records) or time.monotonic()-last_progress > 15:
                elapsed = time.monotonic()-self.started
                print(json.dumps(dict(event="progress", completed=i, total=len(self.records),
                    elapsed_seconds=elapsed, approximate_total_seconds=elapsed/i*len(self.records))), flush=True)
                base.write_json(self.output/"inference_summary.json", summary)
                last_progress = time.monotonic()
        with (self.output/"feature_curves.tsv").open("w") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        self.predictor.data.verify_unchanged()
        for key, path in [("selection_sha256", ROOT/self.settings["selection"]),
                          ("motifs_sha256", ROOT/self.settings["motif_models"]),
                          ("config_sha256", self.config_path)]:
            assert base.sha256(path) == self.fingerprint[key], f"Input changed during inference: {key}"
        summary.update(status="completed", finished_utc=datetime.now(timezone.utc).isoformat(),
            unique_sources=len(self.records), total_evaluations=len(self.records)*len(self.distances),
            feature_distance_rows=len(rows), total_scoring_seconds=sum(s["seconds"] for s in summary["samples"]),
            wall_seconds=time.monotonic()-self.started,
            reused_sources=sum(s["reused"] for s in summary["samples"]),
            maximum_full_forward_probability_error=max(s["numerical_checks"]["maximum_abs_probability_difference"] for s in summary["samples"]),
            peak_gpu_memory_mib=torch.cuda.max_memory_allocated()/2**20,
            feature_curves_sha256=base.sha256(self.output/"feature_curves.tsv"))
        base.write_json(self.output/"inference_summary.json", summary)
        print(json.dumps({k:summary[k] for k in ["status", "unique_sources", "total_evaluations",
            "total_scoring_seconds", "wall_seconds", "peak_gpu_memory_mib"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE/"config/pilot.yaml")
    FOSBDistanceInference(parser.parse_args().config).run()
