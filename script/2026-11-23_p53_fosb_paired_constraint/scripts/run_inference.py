#!/usr/bin/env python3
"""Paired, full-endpoint mutation likelihoods from the frozen evolution model.

Every edited source context z is held fixed while scoring z and its 33 FOSB
single-base target mutants. Each target is decoded against ITS OWN causal
prefix, including its edited p53 state. The source is encoded only once per
context, and those memories are reused across all targets and distances.

The output is an exact endpoint log-likelihood contrast, not a substitution
rate, freely evolving motif-retention probability, or estimate of selection.
END refers to the end of the observed segment, as in the trained model.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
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
ROOT = HERE.parents[1]
ADAPTER = ROOT / "tests/2026-11-22_p53_tead_source_distance/scripts/run_pilot.py"
SPEC = importlib.util.spec_from_file_location("paired_endpoint_source_adapter", ADAPTER)
base = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = base
SPEC.loader.exec_module(base)
END, BOS = 4, 6
LN2 = math.log(2)


def sequence_hash(sequence: str) -> str:
    return hashlib.sha256(sequence.encode()).hexdigest()


class EndpointScorer(base.CachedReferenceScorer):
    """Reuse only the encoder; always rebuild a candidate's true target prefix."""

    @torch.inference_mode()
    def prepare_targets(self, targets: list[str]) -> tuple:
        lengths = {len(target) for target in targets}
        if len(lengths) != 1 or not targets:
            raise ValueError("A context must contain equal-length nonempty candidate targets")
        dna = torch.stack([self.tokens(target) for target in targets]).to(self.device)
        if dna.shape[1] == 0:
            raise ValueError("Empty observed endpoint")
        inputs = torch.cat((dna.new_full((len(targets), 1), BOS), dna), dim=1)
        labels = torch.cat((dna, dna.new_full((len(targets), 1), END)), dim=1)
        embeddings, valid = self.model.target_embeddings(inputs)
        # START + the candidate's complete DNA predicts DNA + one final END.
        assert torch.equal(inputs[:, 1:], labels[:, :-1])
        return inputs, labels, embeddings, valid

    @torch.inference_mode()
    def cached_log_probs(self, memories, source_valid, prepared, distance, indices):
        """Batched candidate decoder without redundant source computations."""
        _, _, embeddings, valid = prepared
        h, valid = embeddings[indices], valid[indices]
        batch = h.shape[0]
        d = torch.full((batch,), float(distance), device=self.device, dtype=torch.float32)
        h = h + self.model.distance_embedding(d).to(h.dtype)[:, None]
        source_mask = source_valid.expand(batch, -1)
        for layer, memory in zip(self.model.decoders, memories):
            h = layer(h, valid, memory.expand(batch, -1, -1), source_mask)
        logits = self.model.backbone.head_logits(self.model.target_norm(h), allowed_tokens=slice(0, 5))
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Nonfinite endpoint logits")
        log_probs = logits.log_softmax(-1)
        if not torch.allclose(log_probs.exp().sum(-1), torch.ones_like(log_probs[..., 0]), atol=1e-12, rtol=0):
            raise AssertionError("Five-way endpoint probabilities do not sum to one")
        return log_probs

    @torch.inference_mode()
    def ordinary_log_probs(self, source_tokens, prepared, distance, indices):
        """Independent ordinary full model call, including encoder and own prefixes."""
        inputs = prepared[0][indices]
        count = inputs.shape[0]
        batch = dict(source=source_tokens.to(self.device).expand(count, -1), target_inputs=inputs,
                     distance=torch.full((count,), float(distance), device=self.device, dtype=torch.float32))
        result = self.model(batch, mask_source=False)
        if result["source_logits"] is not None or result["hidden"].any():
            raise AssertionError("Inference accidentally enabled source masking or auxiliary reconstruction")
        return result["target_logits"].log_softmax(-1)


class PairedEndpointPilot:
    """Provenance-checked, resumable paired inference and numerical validation."""

    def __init__(self, config_path: Path):
        self.started = time.monotonic()
        self.config_path = config_path.resolve()
        self.settings = yaml.safe_load(self.config_path.read_text())
        inf = self.settings["inference"]
        if (inf["device"] != "cuda" or inf["precision"] != "float64"
                or inf["attention_backend"] != "math" or inf["allow_tf32"]):
            raise ValueError("This pilot requires CUDA, float64, math attention and no TF32")
        if inf.get("random_masking", False) or inf.get("generation", False):
            raise ValueError("This analysis neither masks sources nor generates descendants")
        torch.manual_seed(inf["seed"])
        torch.set_num_threads(inf["cpu_threads"])
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        self.predictor = EndpointScorer(self.settings)
        self.batch_size = int(inf["batch_size"])
        if self.batch_size < 1:
            raise ValueError("Positive batch_size required")
        self.tolerance = float(self.settings.get("checks", {}).get("maximum_probability_difference", 1e-8))
        self.log_tolerance = float(self.settings.get("checks", {}).get("maximum_log_probability_difference", 1e-8))
        self.output = ROOT / self.settings["output"]
        self.maps = self.output / "endpoint_scores"
        self.maps.mkdir(parents=True, exist_ok=True)
        self.selection = ROOT / self.settings["selection"]
        self.records = [json.loads(line) for line in self.selection.read_text().splitlines() if line.strip()]
        if not self.records or len({r["sample_id"] for r in self.records}) != len(self.records):
            raise ValueError("Expected a nonempty panel with unique sample IDs")
        self.distances = np.asarray(self.settings["distances"]["values"], dtype=np.float64)
        if not np.isfinite(self.distances).all() or np.any(self.distances <= 0) or np.any(np.diff(self.distances) <= 0):
            raise ValueError("Distance grid must contain increasing finite positive distances")
        self.fingerprint_paths = {
            "script_sha256": Path(__file__), "adapter_sha256": ADAPTER,
            "predictor_adapter_sha256": ROOT / "tests/2026-11-20_p53_categorical_jacobian/scripts/run_pilot.py",
            "config_sha256": self.config_path, "selection_sha256": self.selection,
            "motifs_sha256": ROOT / self.settings["motif_models"],
            "preparation_script_sha256": HERE / "scripts/prepare_panel.py",
        }
        self.fingerprint = {key: base.sha256(path) for key, path in self.fingerprint_paths.items()}
        self.fingerprint["checkpoint_sha256"] = self.predictor.receipt["checkpoint_sha256"]
        self.fingerprint["pretraining_sha256"] = self.predictor.receipt["pretraining_sha256"]
        torch.cuda.reset_peak_memory_stats()
        print(json.dumps(dict(event="loaded", backgrounds=len(self.records),
            contexts=sum(len(r["contexts"]) for r in self.records), distances=self.distances.tolist(),
            gpu=self.predictor.receipt["gpu"], checkpoint_epoch=self.predictor.receipt["checkpoint_epochs"])), flush=True)

    def check_budget(self):
        if time.monotonic() - self.started > self.settings["inference"]["maximum_wall_seconds"]:
            raise TimeoutError("Pilot scoring budget exceeded; finished contexts are resumable")

    @staticmethod
    def targets(context: dict) -> list[str]:
        """Validate and construct exact single-SNP endpoints without touching source."""
        source = context["source"]
        if set(source) - set("ACGT"):
            raise ValueError("Context source must contain only observed DNA")
        a, b = context["motif_start"], context["motif_end"]
        if not 0 <= a < b <= len(source) or b - a != 11:
            raise ValueError("Expected an in-bounds 11-base FOSB site")
        mutations = context["mutations"]
        if len(mutations) != 33 or len({m["mutation_id"] for m in mutations}) != 33:
            raise ValueError("Expected exactly the 33 distinct FOSB single-base alternatives")
        observed = set()
        targets = [source]
        for mutation in mutations:
            pos, ref, alt = mutation["position"], mutation["ref"], mutation["alt"]
            if not a <= pos < b or source[pos] != ref or alt not in "ACGT" or alt == ref:
                raise ValueError(f"Invalid target mutation: {mutation}")
            observed.add((pos, alt))
            target = source[:pos] + alt + source[pos+1:]
            if len(target) != len(source) or [i for i, (x, y) in enumerate(zip(source, target)) if x != y] != [pos]:
                raise AssertionError("Candidate is not exactly the designated single-base target mutation")
            targets.append(target)
        expected = {(i, alt) for i in range(a, b) for alt in "ACGT" if alt != source[i]}
        if observed != expected:
            raise ValueError("Missing or duplicated target mutation")
        return targets

    @torch.inference_mode()
    def numerical_checks(self, context, tokens, prepared, memories, valid):
        """Check own-prefix decoding, full-forward equivalence and batch invariance."""
        p = self.predictor
        chosen = [0, 1, len(context["mutations"])]
        probability_errors, log_errors, causal_errors, null_errors = [], [], [], []
        for distance in self.distances[[0, -1]]:
            cached = p.cached_log_probs(memories, valid, prepared, distance, chosen)
            ordinary = p.ordinary_log_probs(tokens, prepared, distance, chosen)
            probability_errors.append(float((cached.exp()-ordinary.exp()).abs().max()))
            log_errors.append(float((cached-ordinary).abs().max()))
            single = p.cached_log_probs(memories, valid, prepared, distance, [1])
            probability_errors.append(float((single.exp()-cached[1:2].exp()).abs().max()))
            log_errors.append(float((single-cached[1:2]).abs().max()))
            repeated = p.cached_log_probs(memories, valid, prepared, distance, [0, 0])
            probability_errors.append(float((repeated.exp()-cached[0:1].exp()).abs().max()))
            log_errors.append(float((repeated-cached[0:1]).abs().max()))
            # The letter at position j enters the input only at j+1. Hence
            # probabilities THROUGH j must agree; later probabilities may differ.
            for batch_index, candidate_index in enumerate(chosen[1:], 1):
                pos = context["mutations"][candidate_index-1]["position"]
                causal_errors.append(float((cached[batch_index, :pos+1].exp()-cached[0, :pos+1].exp()).abs().max()))
            ref_labels = prepared[1][0]
            repeated_observed = repeated.gather(-1, ref_labels[None, :, None].expand(2, -1, -1)).squeeze(-1)
            null_contrast = float((repeated_observed[0].sum()-repeated_observed[1].sum()).abs()/LN2)
            null_errors.append(null_contrast)
            if null_contrast > self.log_tolerance:
                raise AssertionError("Identical endpoint comparison is not zero")
        # Exercise the production batch size, not just the three check targets.
        production_indices = list(range(min(self.batch_size, len(context["mutations"])+1)))
        production = p.cached_log_probs(memories, valid, prepared, self.distances[-1], production_indices)
        single = p.cached_log_probs(memories, valid, prepared, self.distances[-1], production_indices[-1:])
        probability_errors.append(float((production[-1:].exp()-single.exp()).abs().max()))
        log_errors.append(float((production[-1:]-single).abs().max()))
        # Independently reconstruct a mutant string and use the inherited model
        # interface, which builds its own START+DNA prefix rather than `prepared`.
        mutation = context["mutations"][0]
        pos, source = mutation["position"], context["source"]
        independent_target = source[:pos] + mutation["alt"] + source[pos+1:]
        independent = p.predict(tokens, independent_target, float(self.distances[-1])).to(p.device)
        candidate_one = p.cached_log_probs(memories, valid, prepared, self.distances[-1], [1])
        probability_errors.append(float((independent.exp()-candidate_one.exp()).abs().max()))
        log_errors.append(float((independent-candidate_one).abs().max()))
        max_probability = max(probability_errors + causal_errors)
        max_log = max(log_errors)
        if max_probability > self.tolerance or max_log > self.log_tolerance:
            raise AssertionError(f"Cached own-prefix check failed: probability={max_probability}, log={max_log}")
        return dict(passed=True, maximum_abs_probability_difference=max_probability,
            maximum_abs_log_probability_difference=max_log, maximum_causal_probability_difference=max(causal_errors),
            null_contrast_bits=max(null_errors), full_forward_candidate_indices=chosen,
            full_forward_distance_indices=[0, len(self.distances)-1],
            production_batch_size_checked=len(production_indices), independent_target_string_checked=True,
            own_candidate_prefixes=True, source_fixed_across_targets=True)

    def score_context(self, record, context):
        self.check_budget()
        start = time.monotonic()
        filename = f"{record['sample_id']}__{context['context_id']}"
        if any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in filename):
            raise ValueError("Unsafe sample/context ID")
        array_path, metadata_path = self.maps / f"{filename}.npz", self.maps / f"{filename}.json"
        candidates = self.targets(context)
        candidate_hashes = [sequence_hash(target) for target in candidates]
        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text())
            if (metadata["fingerprint"] != self.fingerprint or metadata["context"] != context
                    or metadata["sample_id"] != record["sample_id"]
                    or metadata["candidate_hashes"] != candidate_hashes
                    or metadata["array_sha256"] != base.sha256(array_path)):
                raise ValueError(f"Cannot reuse changed context or inference protocol: {filename}")
            with np.load(array_path, allow_pickle=False) as arrays:
                saved = {key: arrays[key] for key in arrays.files}
            np.testing.assert_array_equal(saved["distances"], self.distances)
            return dict(metadata, reused=True), self.rows(record, context, saved)

        tokens = self.predictor.tokens(context["source"])[None]
        memories, source_valid = self.predictor.encode(tokens)
        prepared = self.predictor.prepare_targets(candidates)
        checks = self.numerical_checks(context, tokens, prepared, memories, source_valid)
        # Store only scalar candidate likelihoods, not huge decoder state arrays.
        # Positionwise observed scores live briefly in RAM for exact decomposition.
        selected = np.empty((len(self.distances), len(candidates), len(context["source"])+1), dtype=np.float64)
        for di, distance in enumerate(self.distances):
            self.check_budget()
            for begin in range(0, len(candidates), self.batch_size):
                indices = list(range(begin, min(begin+self.batch_size, len(candidates))))
                log_probs = self.predictor.cached_log_probs(memories, source_valid, prepared, distance, indices)
                labels = prepared[1][indices]
                selected[di, indices] = (log_probs.gather(-1, labels[..., None]).squeeze(-1)/LN2).cpu().numpy()
        if not np.isfinite(selected).all() or (selected > 1e-12).any():
            raise FloatingPointError("Invalid candidate log probabilities")
        dna = selected[:, :, :-1].sum(-1)
        end = selected[:, :, -1]
        total = dna + end
        np.testing.assert_allclose(total, selected.sum(-1), atol=1e-10, rtol=1e-13)
        local = np.stack([selected[:, 0, mutation["position"]] - selected[:, i+1, mutation["position"]]
                          for i, mutation in enumerate(context["mutations"])], axis=1)
        # Identical prefix contributions cancel; the remainder is downstream DNA.
        downstream = dna[:, :1] - dna[:, 1:] - local
        for i, mutation in enumerate(context["mutations"]):
            pos = mutation["position"]
            np.testing.assert_allclose(selected[:, 0, :pos], selected[:, i+1, :pos], atol=1e-9, rtol=0)
            direct_downstream = (selected[:, 0, pos+1:-1]-selected[:, i+1, pos+1:-1]).sum(-1)
            np.testing.assert_allclose(downstream[:, i], direct_downstream, atol=1e-9, rtol=0)
        arrays = dict(distances=self.distances, total_log2p=total, dna_log2p=dna, end_log2p=end,
                      mutated_base_penalty_bits=local, downstream_dna_penalty_bits=downstream)
        np.savez_compressed(array_path, **arrays)
        metadata = dict(sample_id=record["sample_id"], context=context, fingerprint=self.fingerprint,
            candidate_hashes=candidate_hashes, candidate_count=len(candidates),
            numerical_checks=checks, seconds=time.monotonic()-start, evaluations=len(candidates)*len(self.distances),
            array_sha256=base.sha256(array_path), production_source_encoding_count=1,
            validation_full_forward_source_rows=7,
            source_sequence_sha256=sequence_hash(context["source"]))
        base.write_json(metadata_path, metadata)
        return dict(metadata, reused=False), self.rows(record, context, arrays)

    def rows(self, record, context, arrays):
        rows = []
        for mi, mutation in enumerate(context["mutations"], 1):
            for di, distance in enumerate(self.distances):
                total, dna, end = (arrays[key][di] for key in ("total_log2p", "dna_log2p", "end_log2p"))
                row = {key: record.get(key, "") for key in (
                    "sample_id", "panel_id", "source_id", "source_group", "source_species",
                    "source_subfamily", "exposure_stratum", "fold")}
                row.update({key: context[key] for key in ("context_id", "geometry", "spacing_bp", "p53_state")})
                row.update({key: mutation.get(key, mutation["position"]-context["motif_start"] if key == "relative_position" else "")
                            for key in ("mutation_id", "relative_position", "position", "ref", "alt", "pwm_delta", "mutation_class")})
                row.update(distance=float(distance), reference_log2p=float(total[0]), mutant_log2p=float(total[mi]),
                    penalty_bits=float(total[0]-total[mi]), reference_dna_log2p=float(dna[0]), mutant_dna_log2p=float(dna[mi]),
                    dna_penalty_bits=float(dna[0]-dna[mi]), reference_end_log2p=float(end[0]), mutant_end_log2p=float(end[mi]),
                    end_penalty_bits=float(end[0]-end[mi]),
                    mutated_base_penalty_bits=float(arrays["mutated_base_penalty_bits"][di, mi-1]),
                    downstream_dna_penalty_bits=float(arrays["downstream_dna_penalty_bits"][di, mi-1]))
                rows.append(row)
        return rows

    def run(self):
        summary_path = self.output / "inference_summary.json"
        summary = dict(status="running", started_utc=datetime.now(timezone.utc).isoformat(),
            config=self.settings, provenance=self.predictor.receipt, fingerprint=self.fingerprint, contexts=[])
        all_rows, contexts_total = [], sum(len(record["contexts"]) for record in self.records)
        try:
            for record in self.records:
                self.predictor.verify_source(record)
                ids = [context["context_id"] for context in record["contexts"]]
                if not ids or len(set(ids)) != len(ids):
                    raise ValueError("Context IDs must be nonempty and unique within a background")
                for context in record["contexts"]:
                    if len(context["source"]) != len(record["source"]):
                        raise ValueError("Context edit changed observed segment length")
                    metadata, rows = self.score_context(record, context)
                    all_rows.extend(rows)
                    summary["contexts"].append({key: metadata[key] for key in (
                        "sample_id", "seconds", "evaluations", "array_sha256", "numerical_checks", "reused")}
                        | {"context_id": context["context_id"]})
                    elapsed = time.monotonic()-self.started
                    print(json.dumps(dict(event="context_complete", sample_id=record["sample_id"],
                        context_id=context["context_id"], completed=len(summary["contexts"]), total=contexts_total,
                        elapsed_seconds=elapsed, seconds=metadata["seconds"], reused=metadata["reused"])), flush=True)
                    base.write_json(summary_path, summary)
        except Exception as error:
            summary.update(status="interrupted_or_failed", error_type=type(error).__name__, error=str(error),
                           wall_seconds=time.monotonic()-self.started)
            base.write_json(summary_path, summary)
            raise

        scores_path = self.output / "per_mutation_scores.tsv"
        with scores_path.open("w") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(all_rows[0]), delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(all_rows)
        self.predictor.data.verify_unchanged()
        for key, path in self.fingerprint_paths.items():
            if base.sha256(path) != self.fingerprint[key]:
                raise AssertionError(f"Input or code changed during inference: {key}")
        for key, path in (("checkpoint_sha256", self.settings["evolution_checkpoint"]),
                          ("pretraining_sha256", self.settings["pretraining_checkpoint"])):
            if base.sha256(ROOT/path) != self.fingerprint[key]:
                raise AssertionError(f"Frozen weights changed during inference: {key}")
        summary.update(status="completed", finished_utc=datetime.now(timezone.utc).isoformat(),
            backgrounds=len(self.records), context_count=contexts_total, mutation_distance_rows=len(all_rows),
            total_candidate_distance_evaluations=sum(row["evaluations"] for row in summary["contexts"]),
            reused_contexts=sum(row["reused"] for row in summary["contexts"]),
            wall_seconds=time.monotonic()-self.started,
            total_context_seconds=sum(row["seconds"] for row in summary["contexts"]),
            maximum_probability_error=max(row["numerical_checks"]["maximum_abs_probability_difference"] for row in summary["contexts"]),
            maximum_log_probability_error=max(row["numerical_checks"]["maximum_abs_log_probability_difference"] for row in summary["contexts"]),
            peak_gpu_memory_mib=torch.cuda.max_memory_allocated()/2**20,
            scores_sha256=base.sha256(scores_path))
        base.write_json(summary_path, summary)
        print(json.dumps({key: summary[key] for key in (
            "status", "backgrounds", "context_count", "total_candidate_distance_evaluations", "wall_seconds",
            "maximum_probability_error", "peak_gpu_memory_mib")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE/"config/pilot.yaml")
    PairedEndpointPilot(parser.parse_args().config).run()
