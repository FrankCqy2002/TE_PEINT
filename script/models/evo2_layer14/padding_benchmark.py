"""Compare true-length and right-padded Evo 2 on identical development inputs."""
from __future__ import annotations

import json
import math
import time

import numpy as np
import torch
from torch.nn import functional as F

import bootstrap
from bootstrap import EXPERIMENT
from common import Deadline, import_file, save_json, sha256, write_tsv
from dataset import BalancedSampler, BranchDataset
from training import setup

encoder = import_file("evo2_padding_encoder", EXPERIMENT / "model/evo2_encoder.py")


class PaddingBenchmark:
    """Keep sequence selection and masks fixed while changing execution only.

    Feature differences describe numerical changes, not biological accuracy.
    Original Evo 2 next-base scores give an additional output-level regression
    check. A separately matched DNA-decoder pilot tests the actual paired task.
    """

    def __init__(self, config):
        self.config = config
        self.deadline = Deadline()

    @staticmethod
    def feature_difference(reference, candidate):
        reference, candidate = reference.float(), candidate.float()
        difference = reference - candidate
        token_relative = difference.square().mean(-1).sqrt() / reference.square().mean(-1).sqrt().clamp(min=1e-8)
        return {
            "relative_rms": float(difference.square().sum().sqrt() / reference.square().sum().sqrt().clamp(min=1e-8)),
            "mean_position_cosine": float(F.cosine_similarity(reference, candidate, dim=-1).mean()),
            "position_relative_rms_p95": float(torch.quantile(token_relative, 0.95)),
            "last_32_relative_rms": float(difference[-32:].square().sum().sqrt() / reference[-32:].square().sum().sqrt().clamp(min=1e-8)),
        }

    @torch.no_grad()
    def native_scores(self, features, source, hidden, mode):
        """Score real next bases only; never score a transition into padding."""
        ids = features.token_ids(source, hidden)
        lengths = (source != 4).sum(1)
        groups = ([(torch.arange(len(source), device=source.device), int(lengths.max()))]
                  if mode == "batch_right" else
                  [(torch.nonzero(lengths == n, as_tuple=True)[0], n) for n in lengths.unique().tolist()])
        scores = {}
        for indices, length in groups:
            with torch.autocast("cuda", enabled=False):
                logits, _ = features.runtime.model(ids[indices, :length])
            for offset, index in enumerate(indices.tolist()):
                n = int(lengths[index]) - 1
                target = features.letter_ids[source[index, 1:n + 1]]
                selected = logits[offset, :n].float()
                nll = F.cross_entropy(selected, target, reduction="sum") / math.log(2)
                predicted = selected.argmax(-1)
                scores[index] = {"bases": n, "nll_bits": float(nll),
                                 "correct": int((predicted == target).sum()),
                                 "predicted": predicted.cpu()}
        return scores

    def run(self):
        started = time.monotonic()
        config, settings = self.config, self.config.values["padding_benchmark"]
        paths = [*EXPERIMENT.glob("scripts/*.py"), *EXPERIMENT.glob("model/*.py"), config.path]
        source_hashes = {str(p): sha256(p) for p in paths}
        setup(config, settings["seed"])
        dataset = BranchDataset(config)
        features = encoder.FrozenEvo2Features(config.values["model"]["evo2"], config.path_for("checkpoint")).cuda()
        sampler = BalancedSampler(dataset, settings["seed"], config.values["train"]["batch_size"],
                                  config.values["train"]["length_bucket_size"])
        batches = [("balanced", sampler.next()) for _ in range(settings["balanced_batches"])]
        ordered = sorted(range(len(dataset.examples["train"])), key=lambda i: len(dataset.examples["train"][i].source))
        # Stress the length extremes, including duplicate examples, without
        # consulting test sequences or selecting inputs by model performance.
        batches += [("length_quantiles", [ordered[i] for i in [0, len(ordered)//3, 2*len(ordered)//3, -1]]),
                    ("short_with_long", [ordered[0], ordered[1], ordered[-2], ordered[-1]]),
                    ("longest", ordered[-4:])]
        generator = torch.Generator(device="cuda").manual_seed(settings["seed"])
        rows, times, native_rows = [], [], []
        plan = []
        first = dataset.batch("train", batches[0][1], "cuda")["source"]
        for mode in ["true_length", "batch_right"]:
            features.padding_mode = mode
            features(first, torch.zeros_like(first, dtype=torch.bool))

        for batch_index, (kind, indices) in enumerate(batches):
            self.deadline.check()
            source = dataset.batch("train", indices, "cuda")["source"]
            lengths = (source != 4).sum(1).tolist()
            hidden = ((torch.rand(source.shape, device="cuda", generator=generator) < 0.15) & (source != 4)
                      if batch_index % 2 else torch.zeros_like(source, dtype=torch.bool))
            plan.append({"kind": kind, "train_indices": indices, "lengths": lengths,
                         "masked": bool(hidden.any())})
            outputs = {}
            # Alternate execution order to limit cache/order bias in the timings.
            modes = ["true_length", "batch_right"][::1 if batch_index % 2 == 0 else -1]
            for mode in modes:
                features.padding_mode = mode
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                tick = time.monotonic()
                outputs[mode] = features(source, hidden)
                torch.cuda.synchronize()
                seconds = time.monotonic() - tick
                times.append({"batch": batch_index, "kind": kind, "mode": mode,
                              "seconds": seconds, "source_bases": sum(lengths),
                              "pad_bases": source.numel() - sum(lengths),
                              "peak_gpu_allocated_gib": torch.cuda.max_memory_allocated() / 2**30})
                assert not outputs[mode][source == 4].any(), "Padding features entered downstream input"
            for i, n in enumerate(lengths):
                rows.append({"batch": batch_index, "kind": kind, "train_index": indices[i],
                             "source_length": n, "padded_length": max(lengths),
                             "masked": bool(hidden.any()),
                             **self.feature_difference(outputs["true_length"][i, :n], outputs["batch_right"][i, :n])})

            if batch_index < settings["native_score_batches"] or kind != "balanced":
                native = {mode: self.native_scores(features, source, hidden, mode)
                          for mode in ["true_length", "batch_right"]}
                for i in range(len(indices)):
                    old, new = native["true_length"][i], native["batch_right"][i]
                    native_rows.append({"batch": batch_index, "kind": kind, "train_index": indices[i],
                                        "masked": bool(hidden.any()), "bases": old["bases"],
                                        "true_length_nll_bits": old["nll_bits"], "batch_right_nll_bits": new["nll_bits"],
                                        "true_length_correct": old["correct"], "batch_right_correct": new["correct"],
                                        "argmax_agreement_count": int((old["predicted"] == new["predicted"]).sum())})
            if kind == "short_with_long":
                features.padding_mode = "batch_right"
                redundant = F.pad(source, (0, 64), value=4)
                padded_mask = F.pad(hidden, (0, 64), value=False)
                assert torch.equal(outputs["batch_right"], features(redundant, padded_mask)[:, :source.shape[1]])
                changed = source.clone()
                changed[hidden] = (changed[hidden] + 1) % 4
                assert torch.equal(outputs["batch_right"], features(changed, hidden)), "Hidden letter identity leaked"
            if (batch_index + 1) % 8 == 0:
                print(json.dumps({"padding_comparison_batches": batch_index + 1, "total": len(batches)}), flush=True)

        totals = {mode: sum(r["seconds"] for r in times if r["kind"] == "balanced" and r["mode"] == mode)
                  for mode in ["true_length", "batch_right"]}
        n = sum(r["bases"] for r in native_rows)
        old_bits = sum(r["true_length_nll_bits"] for r in native_rows) / n
        new_bits = sum(r["batch_right_nll_bits"] for r in native_rows) / n
        passed = abs(new_bits - old_bits) <= settings["native_mean_loss_absolute_tolerance_bits"]
        result = {"status": "passed" if passed else "failed", "test_used": False,
                  "elapsed_seconds": time.monotonic() - started, "settings": settings,
                  "input_sha256": dataset.hashes, "source_sha256": source_hashes,
                  "batch_plan": plan, "balanced_encoding_seconds": totals,
                  "balanced_encoder_speedup": totals["true_length"] / totals["batch_right"],
                  "mean_feature_relative_rms": float(np.mean([r["relative_rms"] for r in rows])),
                  "maximum_sequence_feature_relative_rms": max(r["relative_rms"] for r in rows),
                  "mean_position_cosine": float(np.mean([r["mean_position_cosine"] for r in rows])),
                  "native_scored_bases": n, "native_true_length_bits_per_base": old_bits,
                  "native_batch_right_bits_per_base": new_bits,
                  "native_bits_per_base_change": new_bits - old_bits,
                  "native_argmax_agreement": sum(r["argmax_agreement_count"] for r in native_rows) / n,
                  "native_true_length_accuracy": sum(r["true_length_correct"] for r in native_rows) / n,
                  "native_batch_right_accuracy": sum(r["batch_right_correct"] for r in native_rows) / n,
                  "padding_features_zero": True, "hidden_identity_invariance": True,
                  "redundant_padding_invariance": True,
                  "conclusion_scope": "Execution regression check on development DNA; paired-prediction pilot still required."}
        if source_hashes != {str(p): sha256(p) for p in paths}:
            raise RuntimeError("Implementation changed during padding benchmark")
        write_tsv(config.results / "padding_feature_differences.tsv", rows)
        write_tsv(config.results / "padding_timings.tsv", times)
        write_tsv(config.results / "padding_native_scores.tsv", native_rows)
        save_json(config.results / "padding_benchmark.json", result)
        if not passed:
            raise AssertionError(f"Native next-base regression exceeds tolerance: {new_bits - old_bits}")
        return result
