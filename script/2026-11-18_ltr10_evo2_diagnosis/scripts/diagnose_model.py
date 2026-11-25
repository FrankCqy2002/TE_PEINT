"""Bounded checkpoint diagnosis; fit only small, training-only letter probes.

Source interventions reuse already computed memories wherever possible. Probe
features are cached because this diagnostic uses clean, fixed inputs, unlike
the production objective with freshly masked sources on every training draw.
"""
from __future__ import annotations

import copy
import json
import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from context import ROOT, REPO, OLD, configuration, BranchDataset, Weighting, import_file, save_json, sha256, write_tsv
from common import tracker
from training import setup
from online_check import require_online

network = import_file("diagnosis_evo_network", OLD / "model/network.py")


class ModelDiagnosis:
    def __init__(self):
        self.config = configuration()
        self.settings = self.config.values["diagnosis"]
        self.data = BranchDataset(self.config)
        self.started = time.monotonic()
        self.cache = {}
        self.attention_rows = []

    def deadline(self):
        if time.monotonic() - self.started > self.settings["maximum_minutes"] * 60:
            raise TimeoutError("Bounded diagnostic reached its configured time limit")

    def select(self):
        # Freeze indices before any model predictions are inspected.
        rng = np.random.default_rng(self.settings["subset_seed"])
        selected = {fold: sorted(rng.choice(len(rows), self.settings["pairs_per_fold"], replace=False).tolist())
                    for fold, rows in self.data.rows.items()}
        save_json(self.config.results / "selected_rows.json", {"indices": selected, "seed": self.settings["subset_seed"],
                  "selection_uses_model_scores": False, "input_sha256": self.data.hashes})
        return selected

    @staticmethod
    def summarize(rows):
        weights = Weighting.weights(rows)
        return {"pairs": len(rows), "balanced_bits_per_base": float(sum(w * r["bits_per_base"] for w, r in zip(weights, rows))),
                "uniform_bits_per_base": float(np.mean([r["bits_per_base"] for r in rows])),
                "balanced_accuracy": float(sum(w * r["base_accuracy"] for w, r in zip(weights, rows)))}

    def scores(self, logits, target, fold, indices, condition):
        sums, lengths, per_base = network.PredictionLoss.target_rows(logits, target)
        hits = ((logits.argmax(-1) == target) & (target != 4)).sum(1)
        return [{**self.data.rows[fold][idx], "condition": condition,
                 "scored_bases": int(length), "negative_log_probability": float(nll),
                 "bits_per_base": float(nll / length / math.log(2)), "base_accuracy": float(hit / length)}
                for idx, nll, length, hit in zip(indices, sums, lengths, hits)]

    def attention_hook(self, fold, indices, layer_index):
        # For diagnosis only: reconstruct attention before dropout from the
        # exact Q/K projections and RoPE used by the already trained model.
        def hook(module, args):
            query, memory, valid = args
            b, ly, width = query.shape
            def heads(x):
                return x.view(b, -1, module.heads, module.dim).transpose(1, 2)
            q = module.rotate(heads(module.q(query))).float()
            k = module.rotate(heads(module.k(memory))).float()
            score = q @ k.transpose(-1, -2) / math.sqrt(module.dim)
            score.masked_fill_(~valid[:, None, None, :], float("-inf"))
            attention = score.softmax(-1).mean(1)
            for j, idx in enumerate(indices):
                self.data.base_categories(fold, idx)  # Verify and load frozen MSA.
                row = self.data.rows[fold][idx]
                xcol = self.data._aligned_columns[row["source_id"]]
                ycol = self.data._aligned_columns[row["target_id"]][row["target_start"]:row["target_end"]]
                positions = np.searchsorted(xcol, ycol)
                safe = positions.clip(max=len(xcol) - 1)
                shared = (positions < len(xcol)) & (xcol[safe] == ycol)
                columns = torch.as_tensor(np.flatnonzero(shared), device=query.device)
                expected = torch.as_tensor(positions[shared], device=query.device)
                chosen = attention[j, columns]
                top = chosen.argmax(-1)
                mass = chosen.gather(1, expected[:, None]).squeeze(1)
                self.attention_rows.append({"fold": fold, "row_index": idx, "layer": layer_index,
                    "shared_bases": len(expected), "mean_mass_on_aligned_source": float(mass.mean()),
                    "top1_exact_alignment": float((top == expected).float().mean()),
                    "top1_within_two_bases": float(((top - expected).abs() <= 2).float().mean()),
                    "uniform_attention_reference": 1 / len(xcol)})
        return hook

    @torch.no_grad()
    def evaluate(self, model, selected):
        all_scores, summaries = [], {}
        rng = np.random.default_rng(self.settings["subset_seed"] + 1)
        for fold, indices in selected.items():
            cached = {k: [] for k in ["raw", "adapter", "memory", "letters"]}
            fold_scores = []
            for batch_number, ids in enumerate(self.data.evaluation_batches(fold, 16, indices)):
                self.deadline()
                batch = self.data.batch(fold, ids, "cuda")
                hidden = torch.zeros_like(batch["source"], dtype=torch.bool)
                captured = {}
                handle = model.features.register_forward_hook(lambda module, args, output: captured.update(raw=output))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    memories, valid, source_logits = model.encode(batch, hidden)
                    adapter = model.adapter(captured["raw"])
                    handles = []
                    if batch_number * 16 < self.settings["attention_pairs_per_fold"]:
                        handles = [block.cross_attn.register_forward_pre_hook(self.attention_hook(fold, ids, i))
                                   for i, block in enumerate(model.decoders)]
                    try:
                        clean = model.decode(batch["target"], memories, valid, batch["distance"])
                    finally:
                        for h in handles:
                            h.remove()
                    fold_scores += self.scores(clean, batch["target"], fold, ids, "clean_source")
                    # Intervention changes source content only. Target prefix,
                    # length and distance stay exactly as in the clean scoring.
                    for name, mem, src_valid, distance in [
                        ("wrong_source", [m.roll(1, 0) for m in memories], valid.roll(1, 0), batch["distance"]),
                        ("zero_source_memory", [torch.zeros_like(m) for m in memories], valid, batch["distance"]),
                        ("zero_distance", memories, valid, torch.zeros_like(batch["distance"]))]:
                        logits = model.decode(batch["target"], mem, src_valid, distance)
                        fold_scores += self.scores(logits, batch["target"], fold, ids, name)
                    # Perfect-copy challenge uses the actual observed source
                    # interval as target; no new DNA or alignment is supplied.
                    targets = [self.data.encode(self.data.examples[fold][idx].baseline_source) for idx in ids]
                    copy_target = nn.utils.rnn.pad_sequence(targets, batch_first=True, padding_value=4).cuda()
                    copied = model.decode(copy_target, memories, valid, torch.zeros_like(batch["distance"]))
                    fold_scores += self.scores(copied, copy_target, fold, ids, "exact_copy_zero_distance")
                handle.remove()
                # Cache a fixed random set of observed positions per sequence.
                for j, idx in enumerate(ids):
                    n = len(self.data.examples[fold][idx].source)
                    pos = torch.tensor(rng.choice(n, min(n, self.settings["probe_bases_per_sequence"]), replace=False), device="cuda")
                    for name, tensor in [("raw", captured["raw"]), ("adapter", adapter), ("memory", memories[-1]), ("letters", batch["source"])]:
                        cached[name].append(tensor[j, pos].cpu())
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    masked_outputs = model(batch, mask_source=True)
                    fold_scores += self.scores(masked_outputs[1], batch["target"], fold, ids, "masked_source_15pct")
            self.cache[fold] = {k: torch.cat(v) for k, v in cached.items()}
            summaries[fold] = {name: self.summarize([r for r in fold_scores if r["condition"] == name])
                               for name in sorted({r["condition"] for r in fold_scores})}
            all_scores += fold_scores
            print(json.dumps({"phase": "checkpoint_interventions", "fold": fold, "summary": summaries[fold]}), flush=True)
            save_json(self.config.results / "checkpoint_interventions.json", summaries)
        write_tsv(self.config.results / "checkpoint_interventions.tsv", all_scores)
        write_tsv(self.config.results / "attention.tsv", self.attention_rows)
        return summaries

    def probe(self, feature_name, log):
        # Separate linear classifiers ask whether the current source letter can
        # be read from each representation. They do not improve the DNA model.
        train = self.cache["train"][feature_name].float().cuda()
        mean = train.mean(0)
        scale = train.std(0).clamp(min=1e-4)
        features = {fold: ((cache[feature_name].float().cuda() - mean) / scale).clamp(-20, 20)
                    for fold, cache in self.cache.items()}
        labels = {fold: cache["letters"].cuda() for fold, cache in self.cache.items()}
        torch.manual_seed(17)
        head = nn.Linear(train.shape[1], 4).cuda()
        optimizer = torch.optim.AdamW(head.parameters(), lr=self.settings["probe_learning_rate"], weight_decay=.01)
        loader = DataLoader(TensorDataset(features["train"], labels["train"]),
                            batch_size=self.settings["probe_batch_size"], shuffle=True,
                            generator=torch.Generator().manual_seed(17), num_workers=0)
        history, best, best_state = [], float("inf"), None
        for epoch in range(1, self.settings["probe_epochs"] + 1):
            self.deadline()
            for x, y in loader:
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(head(x), y)
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                val = F.cross_entropy(head(features["validation"]), labels["validation"]).item() / math.log(2)
            history.append({"epoch": epoch, "validation_bits_per_base": val})
            if val < best:
                best, best_state = val, copy.deepcopy(head.state_dict())
        head.load_state_dict(best_state)
        summary = {}
        with torch.no_grad():
            for fold in features:
                logits = head(features[fold])
                summary[fold] = {"bases": len(labels[fold]),
                    "bits_per_base": F.cross_entropy(logits, labels[fold]).item() / math.log(2),
                    "accuracy": (logits.argmax(-1) == labels[fold]).float().mean().item()}
        result = {"feature": feature_name, "selection": "minimum_validation_loss_only", "history": history, "scores": summary,
                  "training_sampler": "torch_DataLoader_shuffle_True_drop_last_False", "test_used_for_fitting": False}
        save_json(self.config.results / f"letter_probe_{feature_name}.json", result)
        log.log({f"letter_probe/{feature_name}/{fold}/{key}": value for fold, metrics in summary.items() for key, value in metrics.items()},
                step=["raw", "adapter", "memory"].index(feature_name) + 1)
        print(json.dumps({"phase": "letter_probe", "feature": feature_name, "scores": summary}), flush=True)
        return result

    def run(self):
        self.config.results.mkdir(parents=True, exist_ok=True)
        selected = self.select()
        setup(self.config, 17)
        log = tracker(self.config)
        require_online(log)
        log.start("stopped-block14-diagnosis", {"purpose": "posthoc_failure_diagnosis", "settings": self.config.values})
        checkpoint = REPO / self.settings["checkpoint"]
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model = network.EvoObservedDNAModel(self.config.values["model"], self.config.path_for("checkpoint"), width=saved["width"]).cuda()
        missing, unexpected = model.load_state_dict(saved["state_dict"], strict=False)
        assert not unexpected and all(k.startswith("features.") for k in missing)
        model.eval()
        digest = sha256(checkpoint)
        try:
            interventions = self.evaluate(model, selected)
            probes = {name: self.probe(name, log) for name in ["raw", "adapter", "memory"]}
            assert sha256(checkpoint) == digest
            result = {"status": "passed", "checkpoint_sha256": digest, "checkpoint_step": saved["step"],
                      "input_sha256": self.data.hashes, "interventions": interventions,
                      "letter_probes": {k: v["scores"] for k, v in probes.items()},
                      "elapsed_seconds": time.monotonic() - self.started, "run_url": log.run.url,
                      "test_use": self.settings["test_use"], "checkpoint_unchanged": True}
            save_json(self.config.results / "model_diagnosis.json", result)
            return result
        finally:
            log.finish()


if __name__ == "__main__":
    print(json.dumps(ModelDiagnosis().run(), indent=2))
