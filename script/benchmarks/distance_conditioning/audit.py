"""Trace distance numerically and measure mask sensitivity without fitting.

The large frozen encoder runs once per source-mask condition. All decoder
distance sweeps then reuse those exact source memories, avoiding redundant
Evo 2 forwards and ensuring source features do not vary with distance.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
OLD = REPO / "tests/2026-11-18_ltr10_evo2_layer14"
sys.path.insert(0, str(OLD / "scripts"))
import bootstrap
from common import Config, import_file, save_json, sha256, write_tsv
from dataset import BranchDataset, Weighting
from training import setup

network = import_file("distance_audit_evo_model", OLD / "model/network.py")


class FixedFeatures(nn.Module):
    """Current-batch features only; never registered as trainable parameters."""
    feature_width = 4096

    def forward(self, source, hidden):
        return self.value


class DistanceAudit:
    def __init__(self):
        self.settings = yaml.safe_load((ROOT / "config/audit.yaml").read_text())
        self.config = Config(REPO / self.settings["source_config"])
        self.data = BranchDataset(self.config)
        self.output = ROOT / "results"
        self.started = time.monotonic()
        self.records, self.stage_records, self.feature_records = [], [], []

    def deadline(self):
        if time.monotonic() - self.started > 60 * self.settings["maximum_minutes"]:
            raise TimeoutError("Read-only conditioning audit exceeded its time budget")

    def static(self, model):
        values = np.array([r["distance"] for r in self.data.rows["train"]])
        d = torch.tensor(np.quantile(values, [0, .1, .5, .9, 1]), dtype=torch.float32)
        zero = model.distance_embedding(torch.zeros_like(d))
        embedding = model.distance_embedding(d)
        delta = embedding - zero
        covariance = np.cov(np.column_stack([values, [1 - r["aligned_identity"] for r in self.data.rows["train"]]]), rowvar=False)
        result = {"distance_dtype": str(d.dtype), "distance_encoding_width": model.width,
            "frequencies": {"min": float(model.distance_frequencies.min()), "max": float(model.distance_frequencies.max())},
            "training_distance_quantiles": dict(zip(["min", "p10", "median", "p90", "max"], d.tolist())),
            "distance_encoding_delta_from_zero": [{"distance": float(value), "max_absolute": float(diff.abs().max()),
                "rms": float(diff.square().mean().sqrt()), "relative_norm": float(diff.norm() / ref.norm())}
                for value, diff, ref in zip(d, delta, zero)],
            "fraction_train_distance_below_005": float((values < .005).mean()),
            "fraction_train_distance_below_0001": float((values < .0001).mean()),
            "correlation_distance_aligned_mismatch": float(covariance[0, 1] / np.sqrt(covariance[0, 0] * covariance[1, 1])),
            "distance_specific_trainable_parameters": [n for n, p in model.named_parameters() if "distance" in n],
            "conditioning": "add_same_fixed_vector_to_every_decoder_position_once_before_two_decoder_blocks"}
        save_json(self.output / "static_distance.json", result)
        print(json.dumps({"phase": "static", **result}), flush=True)
        return result

    @staticmethod
    def rms(value):
        return value.float().square().mean().sqrt()

    def stages(self, model, batch, name, precision):
        target = batch["target"]
        valid = target != 4
        previous = F.one_hot(target.clamp(max=3), 4).float() * valid[..., None]
        letters = model.target_letters(F.pad(previous[:, :-1], (0, 0, 1, 0)))
        letters[:, 0] += model.start
        length = model.length(torch.log1p(valid.sum(1).float())[:, None])[:, None]
        e = model.distance_embedding(batch["distance"])[:, None]
        e0 = model.distance_embedding(torch.zeros_like(batch["distance"]))[:, None]
        state, state0 = letters + length + e, letters + length + e0
        normal, normal0 = model.decoders[0].norm1(state), model.decoders[0].norm1(state0)
        projections = [("decoder_input", state, state0), ("after_first_layernorm", normal, normal0)]
        for label in ["q", "k", "v"]:
            module = getattr(model.decoders[0].self_attn, label)
            projections.append(("first_self_attention_" + label, module(normal), module(normal0)))
        for label, current, zero in projections:
            a, b = current[valid].float(), zero[valid].float()
            self.stage_records.append({"model": name, "precision": precision, "stage": label,
                "elements": a.numel(), "relative_rms_change": float(self.rms(a-b) / self.rms(b)),
                "rms_change": float(self.rms(a-b)), "exactly_equal_fraction": float((a == b).float().mean()),
                "dtype": str(current.dtype)})
        self.stage_records.append({"model": name, "precision": precision, "stage": "input_components",
            "elements": int(valid.sum()), "relative_rms_change": float(self.rms(e-e0)/self.rms(state[valid])),
            "rms_change": float(self.rms(e-e0)), "exactly_equal_fraction": 0.0,
            "dtype": f"letters={letters.dtype},length={length.dtype},distance={e.dtype}",
            "letter_rms": float(self.rms(letters[valid])), "length_rms": float(self.rms(length)),
            "constant_distance_rms": float(self.rms(e0))})

    def record(self, logits, reference, target, ids, name, mask_rate, precision, condition):
        sums, lengths, _ = network.PredictionLoss.target_rows(logits, target)
        probs, ref = logits.float().softmax(-1), reference.float().softmax(-1)
        tv = (probs-ref).abs().sum(-1)/2
        flips = logits.argmax(-1) != reference.argmax(-1)
        for j, idx in enumerate(ids):
            n = int(lengths[j])
            self.records.append({**self.data.rows["validation"][idx], "row_index": idx,
                "model": name, "mask_rate": mask_rate, "precision": precision, "condition": condition,
                "bits_per_base": float(sums[j]/lengths[j]/math.log(2)),
                "mean_prediction_total_variation": float(tv[j, :n].mean()),
                "argmax_change_fraction": float(flips[j, :n].float().mean())})

    def feature_change(self, clean, masked, source, hidden, rate):
        # Only positions whose actual letter is unchanged contribute here.
        selected = (source != 4) & ~hidden
        a, b = clean[selected].float(), masked[selected].float()
        cosine = F.cosine_similarity(a, b, dim=-1)
        self.feature_records.append({"mask_rate": rate, "unmasked_positions": len(a),
            "mean_cosine_at_unmasked_positions": float(cosine.mean()),
            "fraction_cosine_below_09": float((cosine < .9).float().mean()),
            "relative_rms_change": float(self.rms(a-b)/self.rms(a))})

    def gradient_check(self, model, batch, memories, valid):
        # Differentiate only distance in FP32, using fixed source memories.
        # No optimizer, .backward(), or model weight updates are involved.
        with torch.enable_grad(), torch.autocast("cuda", enabled=False):
            distance = batch["distance"].detach().clone().requires_grad_(True)
            logits = model.decode(batch["target"], [m.detach().float() for m in memories], valid, distance)
            sums, lengths, _ = network.PredictionLoss.target_rows(logits, batch["target"])
            loss = (sums/lengths/math.log(2)).sum()
            gradient = torch.autograd.grad(loss, distance)[0]
            assert torch.isfinite(gradient).all()
        return {"distances": distance.detach().tolist(), "d_bits_per_base_d_distance": gradient.tolist(),
                "nonzero": bool(gradient.abs().max() > 0)}

    @torch.no_grad()
    def run(self):
        setup(self.config, 17)
        shared = FixedFeatures()
        models, checkpoint_hashes = {}, {}
        for name, path in self.settings["checkpoints"].items():
            checkpoint_hashes[name] = sha256(REPO/path)
            saved = torch.load(REPO/path, map_location="cpu", weights_only=False)
            model = network.EvoObservedDNAModel(self.config.values["model"], self.config.path_for("checkpoint"), width=256, features=shared)
            model.load_state_dict(saved["state_dict"], strict=True)
            models[name] = model.cuda().eval()
        static = self.static(models["original"].cpu())
        models["original"].cuda()
        backbone = network.encoder.FrozenEvo2Features(self.config.values["model"]["evo2"], self.config.path_for("checkpoint")).cuda()
        rng = np.random.default_rng(self.settings["selection_seed"])
        indices = sorted(rng.choice(len(self.data.rows["validation"]), self.settings["pairs"], replace=False).tolist())
        save_json(self.output/"selection.json", {"fold": "validation", "indices": indices, "test_used": False, "selection_before_predictions": True})
        generator = torch.Generator(device="cuda").manual_seed(self.settings["mask_seed"])
        gradients = {}
        for batch_number, ids in enumerate(self.data.evaluation_batches("validation", self.settings["batch_size"], indices)):
            self.deadline()
            batch = self.data.batch("validation", ids, "cuda")
            uniform = torch.rand(batch["source"].shape, device="cuda", generator=generator)
            clean = backbone(batch["source"], torch.zeros_like(batch["source"], dtype=torch.bool))
            for rate in self.settings["mask_rates"]:
                hidden = (uniform < rate) & (batch["source"] != 4)
                value = clean if rate == 0 else backbone(batch["source"], hidden)
                if rate:
                    self.feature_change(clean, value, batch["source"], hidden, rate)
                shared.value = value
                for name, model in models.items():
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        memories, valid, _ = model.encode(batch, hidden)
                    precisions = self.settings["precision_comparison"] if rate == 0 else ["bfloat16"]
                    for precision in precisions:
                        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=precision == "bfloat16"):
                            reference = model.decode(batch["target"], memories, valid, batch["distance"])
                            self.record(reference, reference, batch["target"], ids, name, rate, precision, "observed")
                            if rate in [0, .15]:
                                for distance in self.settings["distance_grid"]:
                                    logits = model.decode(batch["target"], memories, valid, torch.full_like(batch["distance"], distance))
                                    self.record(logits, reference, batch["target"], ids, name, rate, precision, f"constant_{distance}")
                                shuffled = batch["distance"].roll(1)
                                logits = model.decode(batch["target"], memories, valid, shuffled)
                                self.record(logits, reference, batch["target"], ids, name, rate, precision, "permuted_within_batch")
                            if rate == 0:
                                self.stages(model, batch, name, precision)
                    if rate == 0 and batch_number == 0:
                        n = self.settings["gradient_pairs"]
                        small = {k: v[:n] for k,v in batch.items()}
                        gradients[name] = self.gradient_check(model, small, [m[:n] for m in memories], valid[:n])
            print(json.dumps({"phase": "inference", "batches_complete": batch_number+1}), flush=True)
        summary = []
        keys = ["model", "mask_rate", "precision", "condition"]
        for group in sorted({tuple(r[k] for k in keys) for r in self.records}):
            rows = [r for r in self.records if tuple(r[k] for k in keys) == group]
            weights = Weighting.weights(rows)
            summary.append(dict(zip(keys, group)) | {"pairs": len(rows)} | {
                k: sum(w*r[k] for w,r in zip(weights,rows)) for k in ["bits_per_base", "mean_prediction_total_variation", "argmax_change_fraction"]})
        assert all(len(rows) == self.settings["pairs"] for rows in [[r for r in self.records if tuple(r[k] for k in keys) == g] for g in {tuple(r[k] for k in keys) for r in self.records}])
        write_tsv(self.output/"distance_sweep.tsv", self.records)
        save_json(self.output/"summary.json", summary)
        save_json(self.output/"stage_trace.json", self.stage_records)
        save_json(self.output/"mask_feature_change.json", self.feature_records)
        save_json(self.output/"distance_gradients.json", gradients)
        assert checkpoint_hashes == {name: sha256(REPO/path) for name,path in self.settings["checkpoints"].items()}
        assert all(p.grad is None for model in models.values() for p in model.parameters())
        result = {"status": "passed", "elapsed_seconds": time.monotonic()-self.started,
            "settings": self.settings, "checkpoint_sha256": checkpoint_hashes, "input_sha256": self.data.hashes,
            "train_weights": False, "test_used": False, "weights_unchanged": True,
            "gradient_path_nonzero": {name:v["nonzero"] for name,v in gradients.items()},
            "source_sha256": {str(p):sha256(p) for p in [Path(__file__),ROOT/"config/audit.yaml",OLD/"model/network.py",OLD/"model/evo2_encoder.py",REPO/"tests/2026-11-17_ltr10_constraint_model/model/network.py"]}}
        save_json(self.output/"receipt.json", result)
        return result


if __name__ == "__main__":
    print(json.dumps(DistanceAudit().run(), indent=2))
