"""Train-only fit and fixed-test likelihood for a normalized JC69/indel model."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing
import time

import numpy as np
from scipy.optimize import minimize

from common import REPO, Deadline, import_file, save_json, tracker, write_tsv
from dataset import Weighting

Transducer = import_file("ltr17_baseline_model", REPO / "tests/2026-11-14_ltr10_fragment_model/model/baseline.py").ObservedLengthTransducer


def score_task(task):
    source, target, distance, rates = task
    Deadline().check()
    value = -Transducer(*rates).log_probability(source, target, distance)
    return value


class ClassicalBenchmark:
    """A descriptive comparator, NOT an independent neutral mutation background."""
    def __init__(self, config, dataset):
        self.config, self.dataset = config, dataset
        self.settings = config.values["baseline"]

    def run(self):
        output = self.config.results / "baseline"
        output.mkdir(parents=True, exist_ok=True)
        log = tracker(self.config)
        log.require_verified()
        log.start("classical-training-fit", {"settings": self.settings, "input_sha256": self.dataset.hashes})
        start = time.monotonic()
        rng = np.random.default_rng(self.config.values["train"]["seed"])
        indices = rng.choice(len(self.dataset.rows["train"]), self.settings["fit_pairs"], replace=True, p=self.dataset.weights["train"])
        examples = [self.dataset.examples["train"][i] for i in indices]
        trace = []
        best = [float("inf"), None]
        context = multiprocessing.get_context("spawn")
        try:
            with ProcessPoolExecutor(self.settings["workers"], mp_context=context) as pool:
                def objective(log_rates):
                    Deadline().check()
                    rates = np.exp(log_rates).tolist()
                    tasks = [(e.baseline_source, e.target, e.distance, rates) for e in examples]
                    values = list(pool.map(score_task, tasks, chunksize=4))
                    score = float(np.mean([v / len(e.target) / math.log(2) for v, e in zip(values, examples)]))
                    if not np.isfinite(score):
                        raise FloatingPointError("Nonfinite classical likelihood")
                    if score < best[0]:
                        best[:] = [score, rates]
                    trace.append({"evaluation": len(trace), "mean_training_bits": score, "insertion_rate": rates[0], "deletion_rate": rates[1]})
                    log.log(trace[-1], step=len(trace))
                    if len(trace) % 10 == 0:
                        save_json(output / "fit_progress.json", trace)
                        print(json.dumps(trace[-1]), flush=True)
                    return score
                bounds = [tuple(np.log(self.settings["rate_bounds"]))] * 2
                fit = minimize(objective, np.log(self.settings["initial_rates"]), method="L-BFGS-B", bounds=bounds,
                               options={"maxiter": self.settings["maxiter"], "ftol": self.settings["ftol"], "eps": self.settings["finite_difference_step"]})
                rates = best[1]
                fit_receipt = {"rates": rates, "optimizer_success": bool(fit.success), "optimizer_message": str(fit.message),
                               "iterations": int(fit.nit), "evaluations": len(trace), "training_pairs_sampled": len(indices),
                               "training_row_indices": indices.tolist(), "best_training_bits_per_base": best[0],
                               "selected_best_actual_objective_evaluation": True,
                               "neutral_background": False, "input_sha256": self.dataset.hashes,
                               "fit_seconds": time.monotonic() - start, "run_url": log.run.url}
                save_json(output / "fit.json", fit_receipt)
                save_json(output / "trace.json", trace)
                rows = self.dataset.rows["test"]
                tasks = [(e.baseline_source, e.target, e.distance, rates) for e in self.dataset.examples["test"]]
                values = list(pool.map(score_task, tasks, chunksize=4))
                scored = [{**row, "negative_log_probability": nll, "bits_per_base": nll / row["target_length"] / math.log(2)} for row, nll in zip(rows, values)]
                summary = {"model": "classical", "pairs": len(rows), "target_bases": sum(r["target_length"] for r in rows),
                           "balanced_bits_per_base": Weighting.mean(scored),
                           "token_weighted_bits_per_base": sum(values) / sum(r["target_length"] for r in rows) / math.log(2),
                           "fit": fit_receipt, "elapsed_seconds": time.monotonic() - start}
                write_tsv(self.config.results / "benchmark/classical_test_scores.tsv", scored)
                save_json(self.config.results / "benchmark/classical_summary.json", summary)
                return summary
        finally:
            log.finish()
