"""One matched shuffled epoch to isolate source corruption and auxiliary loss.

Every arm starts from the same stopped best-validation weights and fresh AdamW.
Clean and freshly masked frozen features are computed once per shared batch,
then reused across arms. No clean features ever stand in for masked features.
This is a bounded diagnostic, not a convergence run or a test-selected model.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import time

import numpy as np
import torch
from torch import nn

from context import ROOT, REPO, OLD, SHUFFLED, Config, BranchDataset, Weighting, import_file, save_json, sha256, write_tsv
from common import tracker
from online_check import require_online
from training import setup

network = import_file("controlled_evo_network", OLD / "model/network.py")
sampling = import_file("controlled_shuffled_sampler", SHUFFLED / "scripts/sampling.py")


class SharedBatchFeatures(nn.Module):
    """Serve only the exact clean/masked tensors for the current shared batch."""
    feature_width = 4096

    def bind(self, source, hidden, clean, masked):
        self.source, self.hidden, self.clean, self.masked = source, hidden, clean, masked

    def forward(self, source, hidden):
        if not torch.equal(source, self.source):
            raise ValueError("Attempt to reuse features for a different source")
        if not hidden.any():
            return self.clean
        if not torch.equal(hidden, self.hidden):
            raise ValueError("Attempt to reuse features for a different mask")
        return self.masked


class ControlledTrial:
    def __init__(self):
        self.config = Config(ROOT / "config/controlled_trial.yaml")
        self.settings = self.config.values["controlled_trial"]
        self.data = BranchDataset(self.config)
        self.started = time.monotonic()
        self.output = self.config.results / "controlled_trial"
        self.output.mkdir(exist_ok=True)

    def deadline(self):
        if time.monotonic() - self.started > self.settings["maximum_minutes"] * 60:
            raise TimeoutError("Controlled diagnostic exceeded its 25-minute limit")

    @staticmethod
    def digest(features):
        h = hashlib.sha256()
        for name, p in features.named_parameters():
            h.update(name.encode())
            h.update(p.detach().flatten()[:64].float().cpu().numpy().tobytes())
        return h.hexdigest()

    @torch.no_grad()
    def evaluate(self, backbone, models, shared, indices):
        rows = {name: [] for name in models}
        for model in models.values():
            model.eval()
        for ids in self.data.evaluation_batches("validation", 16, indices):
            self.deadline()
            batch = self.data.batch("validation", ids, "cuda")
            hidden = torch.zeros_like(batch["source"], dtype=torch.bool)
            clean = backbone(batch["source"], hidden)
            shared.bind(batch["source"], hidden, clean, clean)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                for name, model in models.items():
                    _, logits, _ = model(batch, hidden=hidden)
                    nll, lengths, _ = network.PredictionLoss.target_rows(logits, batch["target"])
                    hits = ((logits.argmax(-1) == batch["target"]) & (batch["target"] != 4)).sum(1)
                    for idx, value, length, hit in zip(ids, nll, lengths, hits):
                        rows[name].append({**self.data.rows["validation"][idx], "bits_per_base": float(value / length / math.log(2)),
                                           "base_accuracy": float(hit / length)})
        summary = {}
        for name, values in rows.items():
            weights = Weighting.weights(values)
            summary[name] = {"pairs": len(values), "balanced_bits_per_base": sum(w * r["bits_per_base"] for w, r in zip(weights, values)),
                             "uniform_pair_bits_per_base": float(np.mean([r["bits_per_base"] for r in values])),
                             "balanced_accuracy": sum(w * r["base_accuracy"] for w, r in zip(weights, values))}
        return rows, summary

    def run(self):
        config = self.config
        setup(config, 17)
        log = tracker(config)
        require_online(log)
        checkpoint = REPO / config.values["diagnosis"]["checkpoint"]
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        shared = SharedBatchFeatures()
        models = {name: network.EvoObservedDNAModel(config.values["model"], config.path_for("checkpoint"),
                                                  width=saved["width"], features=shared).cuda()
                  for name in self.settings["arms"]}
        for model in models.values():
            model.load_state_dict(saved["state_dict"], strict=True)
        optimizers = {name: torch.optim.AdamW(model.parameters(), lr=config.values["train"]["learning_rate"],
                                             weight_decay=config.values["train"]["weight_decay"])
                      for name, model in models.items()}
        sampler = sampling.ShuffledSampler(self.data, 17, 16)
        backbone = network.encoder.FrozenEvo2Features(config.values["model"]["evo2"], config.path_for("checkpoint")).cuda()
        assert not any(p.requires_grad for p in backbone.parameters())
        frozen_before = self.digest(backbone)
        validation = json.loads((config.results / "selected_rows.json").read_text())["indices"]["validation"]
        run = log.start("ordinary-shuffle-masking-controlled-epoch", {"settings": config.values,
                        "initial_checkpoint_sha256": sha256(checkpoint), "input_sha256": self.data.hashes, "test_used": False})
        mask_rng = torch.Generator(device="cuda").manual_seed(self.settings["mask_generator_seed"])
        try:
            _, initial = self.evaluate(backbone, models, shared, validation)
            assert max(v["balanced_bits_per_base"] for v in initial.values()) - min(v["balanced_bits_per_base"] for v in initial.values()) < 1e-7
            save_json(self.output / "initial.json", initial)
            print(json.dumps({"phase": "initial_validation", "scores": initial}), flush=True)
            torch.manual_seed(self.settings["dropout_seed"])
            steps = math.ceil(len(self.data.rows["train"]) / 16) * self.settings["epochs"]
            trace, total_bases = [], 0
            start = time.monotonic()
            for step in range(1, steps + 1):
                self.deadline()
                ids = sampler.next()
                batch = self.data.batch("train", ids, "cuda")
                valid = batch["source"] != 4
                hidden = (torch.rand(valid.shape, device="cuda", generator=mask_rng) < .15) & valid
                empty = torch.zeros_like(hidden)
                # Both frozen forwards are reused across all three small models.
                clean = backbone(batch["source"], empty)
                masked = backbone(batch["source"], hidden)
                shared.bind(batch["source"], hidden, clean, masked)
                rng_cpu, rng_cuda = torch.get_rng_state(), torch.cuda.get_rng_state()
                for name, model in models.items():
                    model.train()
                    torch.set_rng_state(rng_cpu)
                    torch.cuda.set_rng_state(rng_cuda)
                    optimizer = optimizers[name]
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        if name == "masked_target_plus_mlm":
                            outputs = model(batch, hidden=hidden)
                        elif name == "clean_target_plus_mlm":
                            _, target, _ = model(batch, hidden=empty)
                            _, _, source = model.encode(batch, hidden)
                            outputs = source, target, hidden
                        else:
                            outputs = model(batch, hidden=empty)
                        loss, metrics = network.PredictionLoss.joint(outputs, batch)
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite controlled-trial loss")
                    loss.backward()
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                    optimizer.step()
                    trace.append({"step": step, "arm": name, "batch_size": len(ids), "loss": float(loss.detach()),
                                  "target_ce": float(metrics["target_ce"].detach()),
                                  "source_mlm_ce": float(metrics["source_mlm_ce"].detach()), "gradient_norm": float(norm)})
                total_bases += int((batch["target"] != 4).sum())
                if step % 64 == 0 or step == steps:
                    status = {"step": step, "steps_planned": steps, "unique_training_pairs": int((sampler.counts > 0).sum()),
                              "target_bases_per_arm": total_bases, "elapsed_training_seconds": time.monotonic() - start}
                    print(json.dumps(status), flush=True)
                    save_json(self.output / "progress.json", status)
                    log.log({"trial/" + k: v for k, v in status.items()}, step=step)
            training_seconds = time.monotonic() - start
            assert (sampler.counts == self.settings["epochs"]).all()
            final_rows, final = self.evaluate(backbone, models, shared, validation)
            assert frozen_before == self.digest(backbone)
            assert all(p.grad is None for p in backbone.parameters())
            for name, model in models.items():
                torch.save({"state_dict": model.state_dict(), "config": config.values, "arm": name}, self.output / f"{name}.pt")
                write_tsv(self.output / f"{name}_validation.tsv", final_rows[name])
            write_tsv(self.output / "training.tsv", trace)
            np.save(self.output / "training_draw_counts.npy", sampler.counts)
            result = {"status": "passed", "initial": initial, "final": final, "steps_per_arm": steps,
                      "each_training_pair_seen_exactly_once": bool((sampler.counts == 1).all()),
                      "target_bases_per_arm": total_bases, "training_seconds": training_seconds,
                      "elapsed_seconds": time.monotonic() - self.started, "frozen_unchanged": True,
                      "test_used": False, "run_url": run.url, "settings": self.settings,
                      "initial_checkpoint_sha256": sha256(checkpoint), "input_sha256": self.data.hashes,
                      "sampler_sha256": sha256(SHUFFLED / "scripts/sampling.py")}
            save_json(self.output / "receipt.json", result)
            log.log({f"validation/{arm}/{key}": value for arm, values in final.items() for key, value in values.items()}, step=steps + 1)
            return result
        finally:
            log.finish()


if __name__ == "__main__":
    print(json.dumps(ControlledTrial().run(), indent=2))
