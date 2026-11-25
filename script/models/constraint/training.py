"""Timed pilot, matched training, clean validation, and fixed-test prediction."""
from __future__ import annotations

from collections import defaultdict
import gc
import json
import math
import platform
import time

import numpy as np
import torch

from common import EXPERIMENT, Config, Deadline, import_file, save_json, sha256, tracker, write_tsv
from dataset import BranchDataset, BalancedSampler, Weighting

network = import_file("ltr17_network", EXPERIMENT / "model/network.py")


def setup(config, seed):
    torch.set_num_threads(config.values["train"]["cpu_threads"])
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; CPU training fallback is disabled")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("Configured BF16 is unsupported on this GPU")
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True


def make_model(config, width, variant, seed):
    setup(config, seed)
    return network.ObservedDNAModel(config.values["model"], config.path_for("checkpoint"), width, variant, seed).cuda()


def autocast():
    return torch.autocast("cuda", dtype=torch.bfloat16)


class Evaluator:
    """All checkpoints see the same observed target bases and per-fold weights."""
    def __init__(self, config, dataset):
        self.config, self.dataset = config, dataset
        self.deadline = Deadline()

    @torch.no_grad()
    def score(self, model, fold, indices=None):
        model.eval()
        output = {}
        for batch_indices in self.dataset.evaluation_batches(fold, self.config.values["train"]["batch_size"], indices):
            self.deadline.check()
            batch = self.dataset.batch(fold, batch_indices, "cuda")
            with autocast():
                _, logits, _ = model(batch, mask_source=False)
            sums, lengths, base_loss = network.PredictionLoss.target_rows(logits, batch["target"])
            correct = ((logits.argmax(-1) == batch["target"]) & (batch["target"] != 4)).sum(1)
            for offset, (i, nll, length, accuracy) in enumerate(zip(batch_indices, sums.tolist(), lengths.tolist(), correct.tolist())):
                output[i] = {**self.dataset.rows[fold][i], "negative_log_probability": nll,
                             "bits_per_base": nll / (length * math.log(2)), "correct_bases": accuracy,
                             "base_accuracy": accuracy / length}
                if fold == "test":
                    categories = self.dataset.base_categories(fold, i)
                    errors = base_loss[offset, :length].cpu().numpy()
                    hits = (logits[offset, :length].argmax(-1) == batch["target"][offset, :length]).cpu().numpy()
                    for category, label in enumerate(["unchanged", "different_aligned", "target_insertion"]):
                        selected = categories == category
                        output[i][label + "_bases"] = int(selected.sum())
                        output[i][label + "_nll"] = float(errors[selected].sum())
                        output[i][label + "_correct"] = int(hits[selected].sum())
        rows = [output[i] for i in sorted(output)]
        weights = Weighting.weights(rows)
        total_bases = sum(r["target_length"] for r in rows)
        summary = {"pairs": len(rows), "target_bases": total_bases,
                   "balanced_bits_per_base": sum(w * r["bits_per_base"] for w, r in zip(weights, rows)),
                   "token_weighted_bits_per_base": sum(r["negative_log_probability"] for r in rows) / (total_bases * math.log(2)),
                   "balanced_base_accuracy": sum(w * r["base_accuracy"] for w, r in zip(weights, rows))}
        if fold == "test":
            for label in ["unchanged", "different_aligned", "target_insertion"]:
                count = sum(w * r[label + "_bases"] / r["target_length"] for w, r in zip(weights, rows))
                summary[label + "_base_fraction"] = count
                summary[label + "_bits_per_base"] = sum(w * r[label + "_nll"] / r["target_length"] for w, r in zip(weights, rows)) / count / math.log(2) if count else None
                summary[label + "_accuracy"] = sum(w * r[label + "_correct"] / r["target_length"] for w, r in zip(weights, rows)) / count if count else None
        return rows, summary


class Trainer:
    def __init__(self, config, dataset):
        self.config, self.dataset = config, dataset
        self.settings = config.values["train"]
        self.evaluator = Evaluator(config, dataset)
        self.deadline = Deadline()

    def optimizer(self, model):
        return torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=self.settings["learning_rate"], weight_decay=self.settings["weight_decay"])

    def step(self, model, optimizer, batch):
        self.deadline.check()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with autocast():
            loss, metrics = network.PredictionLoss.joint(model(batch, mask_source=True), batch)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), self.settings["clip_norm"], error_if_nonfinite=True)
        optimizer.step()
        return {k: float(v.detach()) for k, v in metrics.items()} | {"loss": float(loss.detach()), "gradient_norm": float(norm), "target_bases": int((batch["target"] != 4).sum())}

    def train(self, name, width, variant, token_budget):
        """Fresh run, common processed-base allowance, validation-only selection."""
        output = self.config.results / "runs" / name
        receipt_path = output / "receipt.json"
        if receipt_path.exists():
            old = json.loads(receipt_path.read_text())
            if old.get("status") == "complete":
                return old
            raise RuntimeError(f"Partial run requires explicit recovery, not overwrite: {name}")
        output.mkdir(parents=True, exist_ok=True)
        checkpoint = self.config.path_for("checkpoints") / f"{name}.pt"
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        seed = self.settings["seed"]
        model = make_model(self.config, width, variant, seed)
        optimizer = self.optimizer(model)
        sampler = BalancedSampler(self.dataset, seed, self.settings["batch_size"], self.settings["length_bucket_size"])
        log = tracker(self.config)
        log.require_verified()
        run_config = {"name": name, "width": width, "variant": variant, "seed": seed,
                      "target_token_budget": token_budget, "parameter_counts": model.parameter_counts(),
                      "input_sha256": self.dataset.hashes, "settings": self.config.values}
        run = log.start(name, run_config)
        run_url = run.url
        start = time.monotonic()
        tokens, steps, stale = 0, 0, 0
        best, best_step = float("inf"), 0
        interval = min(self.settings["validation_interval_tokens"], token_budget)
        next_validation = interval
        history = []
        save_json(receipt_path, {"status": "running", "run_url": run_url, **run_config})
        try:
            with (output / "training.jsonl").open("w") as trace:
                while tokens < token_budget:
                    batch = self.dataset.batch("train", sampler.next(), "cuda")
                    metrics = self.step(model, optimizer, batch)
                    tokens += metrics["target_bases"]
                    steps += 1
                    if steps == 1 or steps % 25 == 0:
                        item = {"step": steps, "target_bases_seen": tokens, "elapsed_seconds": time.monotonic() - start, **metrics}
                        trace.write(json.dumps(item) + "\n")
                        trace.flush()
                        log.log({f"train/{k}": v for k, v in item.items()}, step=steps)
                    if tokens >= next_validation or tokens >= token_budget:
                        rows, summary = self.evaluator.score(model, "validation")
                        item = {"step": steps, "target_bases_seen": tokens, **summary}
                        history.append(item)
                        score = summary["balanced_bits_per_base"]
                        if score < best:
                            best, best_step, stale = score, steps, 0
                            # Frozen weights remain referenced by the pinned H5;
                            # only trainable model state needs checkpoint storage.
                            state = {k: v.detach().cpu() for k, v in model.state_dict().items() if not k.startswith("features.")}
                            temporary = checkpoint.with_suffix(".tmp")
                            torch.save({"state_dict": state, "width": width, "variant": variant, "seed": seed,
                                        "step": steps, "target_bases_seen": tokens, "validation": summary,
                                        "checkpoint_sha256": sha256(self.config.path_for("checkpoint")),
                                        "config": self.config.values}, temporary)
                            temporary.replace(checkpoint)
                            write_tsv(output / "best_validation_scores.tsv", rows)
                        else:
                            stale += 1
                        save_json(output / "validation_history.json", history)
                        log.log({f"validation/{k}": v for k, v in summary.items()} | {"best_validation_bits_per_base": best}, step=steps)
                        print(json.dumps({"run": name, "tokens": tokens, "validation_bits": score, "best": best, "elapsed_seconds": time.monotonic() - start}), flush=True)
                        next_validation += interval
                        if stale >= self.settings["early_stopping_validations"]:
                            break
            result = {"status": "complete", **run_config, "run_url": run_url,
                      "target_bases_seen": tokens, "steps": steps, "elapsed_seconds": time.monotonic() - start,
                      "best_validation_bits_per_base": best, "best_step": best_step,
                      "stop_reason": "validation_patience" if stale >= self.settings["early_stopping_validations"] else "token_ceiling",
                      "convergence_established": False, "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
                      "unique_training_rows_used": int((sampler.counts > 0).sum()),
                      "maximum_row_repeats": int(sampler.counts.max())}
            np.save(output / "training_draw_counts.npy", sampler.counts)
            save_json(receipt_path, result)
            log.run.summary.update({"status": "complete", "best_validation_bits_per_base": best, "elapsed_seconds": result["elapsed_seconds"]})
            return result
        finally:
            log.finish()
            del model, optimizer
            gc.collect()
            torch.cuda.empty_cache()


class Pilot:
    """Disposable real-data training and timing. These weights are never reused."""
    def __init__(self, config, dataset):
        self.config, self.dataset = config, dataset

    def run(self):
        from checks import ImplementationChecks
        settings = self.config.values["pilot"]
        log = tracker(self.config)
        preflight = log.preflight()
        if not preflight["online_verified"]:
            raise RuntimeError("Online W&B preflight failed; no training started")
        setup(self.config, self.config.values["train"]["seed"])
        checks = ImplementationChecks(self.config).run("cuda")
        log.start("pilot-disposable", {"purpose": "implementation_learning_and_runtime", "settings": self.config.values})
        results = []
        trainer = Trainer(self.config, self.dataset)
        rng = np.random.default_rng(17)
        validation_indices = rng.choice(len(self.dataset.rows["validation"]), min(settings["validation_pairs"], len(self.dataset.rows["validation"])), replace=False).tolist()
        try:
            for width in self.config.values["model"]["widths"]:
                model = make_model(self.config, width, "full", 17)
                optimizer = trainer.optimizer(model)
                sampler = BalancedSampler(self.dataset, 17, self.config.values["train"]["batch_size"])
                _, initial = trainer.evaluator.score(model, "validation", validation_indices)
                torch.cuda.reset_peak_memory_stats()
                trace, tokens = [], 0
                torch.cuda.synchronize()
                start = time.monotonic()
                for step in range(settings["steps_per_width"]):
                    metrics = trainer.step(model, optimizer, self.dataset.batch("train", sampler.next(), "cuda"))
                    trace.append(metrics)
                    tokens += metrics["target_bases"]
                    if (step + 1) % 16 == 0:
                        log.log({f"pilot_{width}/{k}": v for k, v in metrics.items()}, step=len(results) * settings["steps_per_width"] + step)
                torch.cuda.synchronize()
                elapsed = time.monotonic() - start
                eval_start = time.monotonic()
                _, final = trainer.evaluator.score(model, "validation", validation_indices)
                eval_seconds = time.monotonic() - eval_start
                if not final["balanced_bits_per_base"] < initial["balanced_bits_per_base"]:
                    raise RuntimeError("Pilot failed to improve held-out diagnostic likelihood")
                result = {"width": width, "parameter_counts": model.parameter_counts(),
                          "steps": settings["steps_per_width"], "target_bases_seen": tokens,
                          "training_seconds": elapsed, "target_bases_per_second": tokens / elapsed,
                          "validation_subset_seconds": eval_seconds, "validation_subset_pairs": len(validation_indices),
                          "initial_validation_bits": initial["balanced_bits_per_base"], "final_validation_bits": final["balanced_bits_per_base"],
                          "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                          "initial_target_ce": float(np.mean([m["target_ce"] for m in trace[:16]])),
                          "final_target_ce": float(np.mean([m["target_ce"] for m in trace[-16:]]))}
                results.append(result)
                save_json(self.config.results / "pilot_progress.json", results)
                print(json.dumps(result), flush=True)
                del model, optimizer
                gc.collect()
                torch.cuda.empty_cache()
            # Verify that the model can learn a tiny fixed real batch. This is a
            # software/optimization check, not biological evidence or tuning.
            model = make_model(self.config, 128, "full", 17)
            optimizer = trainer.optimizer(model)
            batch = self.dataset.batch("train", [0, 1, 2, 3], "cuda")
            losses = []
            for _ in range(settings["overfit_steps"]):
                losses.append(trainer.step(model, optimizer, batch)["target_ce"])
            ratio = float(np.mean(losses[-16:]) / np.mean(losses[:16]))
            if ratio >= 0.85:
                raise RuntimeError(f"Tiny-batch learning check failed: final/initial CE={ratio}")
            result = {"status": "passed", "widths": results, "tiny_batch_final_over_initial_target_ce": ratio,
                      "software_checks": checks, "wandb": preflight,
                      "gpu": torch.cuda.get_device_name(), "torch_version": torch.__version__, "python_version": platform.python_version(),
                      "disposable_weights": True, "test_set_scored": False}
            save_json(self.config.results / "pilot.json", result)
            return result
        finally:
            log.finish()


def load_model(config, checkpoint):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if sha256(config.path_for("checkpoint")) != saved["checkpoint_sha256"]:
        raise ValueError("Frozen Borzoi checkpoint changed")
    model = make_model(config, saved["width"], saved["variant"], saved["seed"])
    missing, unexpected = model.load_state_dict(saved["state_dict"], strict=False)
    if unexpected or any(not key.startswith("features.") for key in missing):
        raise ValueError("Checkpoint does not match model architecture")
    return model.eval(), saved


class NeuralBenchmark:
    def __init__(self, config, dataset):
        self.config, self.dataset = config, dataset

    def select_width(self, screen_budget):
        trainer = Trainer(self.config, self.dataset)
        runs = [trainer.train(f"width_screen_{width}", width, "full", screen_budget) for width in self.config.values["model"]["widths"]]
        # Ties favor the smaller model. Test scores never enter this decision.
        selected = min(runs, key=lambda r: (r["best_validation_bits_per_base"], r["width"]))
        result = {"width": selected["width"], "criterion": "lowest_clean_balanced_validation_bits_per_base", "runs": runs, "test_used": False}
        save_json(self.config.results / "width_selection.json", result)
        return result

    def fit(self, budget):
        selection = self.select_width(budget["width_screen_tokens"])
        width = selection["width"]
        trainer = Trainer(self.config, self.dataset)
        runs = [trainer.train(variant, width, variant, budget["tokens_per_full_run"]) for variant in network.ObservedDNAModel.variants]
        save_json(self.config.results / "neural_training.json", {"runs": runs, "width": width})
        return runs

    def score(self):
        runs = json.loads((self.config.results / "neural_training.json").read_text())["runs"]
        evaluator = Evaluator(self.config, self.dataset)
        summaries = []
        for run in runs:
            model, _ = load_model(self.config, run["checkpoint"])
            rows, summary = evaluator.score(model, "test")
            write_tsv(self.config.results / "benchmark" / f'{run["variant"]}_test_scores.tsv', rows)
            summary = {"model": run["variant"], **summary, "width": run["width"], "seed": run["seed"], "checkpoint_sha256": run["checkpoint_sha256"]}
            summaries.append(summary)
            save_json(self.config.results / "benchmark/neural_summary.json", summaries)
            del model
            gc.collect()
            torch.cuda.empty_cache()
        return summaries
