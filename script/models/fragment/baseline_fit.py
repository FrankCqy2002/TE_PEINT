"""Fit and score the normalized comparator using training data only.

The two positive indel rates minimize the same per-known-base conditional NLL
on a fixed weighted draw of training pairs. Exact dynamic programming sums all
alignments. This is not an alignment-score surrogate. Processes perform CPU
scoring without inheriting a CUDA context (spawn, not fork).
"""

from __future__ import annotations

import json
import math
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import yaml
from common import EXPERIMENT, import_file, save_json, sha256
from scipy.optimize import minimize

baseline = import_file("ltr_fragment_fit_transducer", EXPERIMENT / "model/baseline.py")
_FIT_EXAMPLES = None


def initialize_fit(examples):
    global _FIT_EXAMPLES
    _FIT_EXAMPLES = examples


def score_fit_chunk(task):
    log_rates, indices, pi = task
    model = baseline.ObservedLengthTransducer(*np.exp(log_rates), pi=pi)
    return [
        -model.log_probability(*_FIT_EXAMPLES[i])
        / (len(_FIT_EXAMPLES[i][1]) * math.log(2))
        for i in indices
    ]


def score_example(task):
    insertion, deletion, pi, source, target, distance = task
    model = baseline.ObservedLengthTransducer(insertion, deletion, pi)
    return model.log_probability(source, target, distance)


class BaselineFitter:
    """Freeze a training-only fit and expose its sampling and optimizer limits."""

    def __init__(self, config, deadline):
        self.config, self.deadline = config, deadline
        self.path = EXPERIMENT / "config/baseline.yaml"
        self.settings = yaml.safe_load(self.path.read_text())
        self.output = config.path_for("results") / "baseline"
        self.output.mkdir(exist_ok=True, parents=True)

    def fit(self, dataset):
        signature = {
            "training_manifest_sha256": sha256(self.config.output / "train_pairs.tsv"),
            "baseline_config_sha256": sha256(self.path),
            "baseline_code_sha256": sha256(EXPERIMENT / "model/baseline.py"),
            "fit_code_sha256": sha256(__file__),
            "sample_size": self.config.values["train"]["baseline_fit_pairs"],
            "maxiter": self.config.values["train"]["baseline_fit_maxiter"],
            "seed": self.config.values["processing"]["seed"],
        }
        result_path = self.output / "fit.json"
        if result_path.exists():
            old = json.loads(result_path.read_text())
            if old.get("status") == "passed" and old["signature"] == signature:
                return old
            raise RuntimeError("Existing baseline fit has different provenance")
        eligible = np.array(
            [
                i
                for i, e in enumerate(dataset.examples)
                if "N" not in e.source + e.target
            ]
        )
        weights = dataset.weights[eligible]
        weights = weights / weights.sum()
        rng = np.random.default_rng(signature["seed"])
        selected = rng.choice(
            eligible, signature["sample_size"], replace=True, p=weights
        )
        examples = [
            (
                dataset.examples[i].baseline_source,
                dataset.examples[i].target,
                dataset.examples[i].distance,
            )
            for i in selected
        ]
        selected_rows = [dataset.rows[i] for i in selected]
        save_json(
            self.output / "fit_pairs.json",
            [
                {
                    "pair_id": r["pair_id"],
                    "direction": r["direction"],
                    "source_id": r["source_id"],
                    "target_id": r["target_id"],
                    "fold": "train",
                }
                for r in selected_rows
            ],
        )
        workers = self.config.values["processing"]["threads"]
        chunks = [
            part.tolist() for part in np.array_split(np.arange(len(examples)), workers)
        ]
        trace = []
        start = time.monotonic()
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=initialize_fit,
            initargs=(examples,),
        ) as pool:

            def objective(log_rates):
                self.deadline.check()
                tasks = [
                    (log_rates, part, self.settings["insertion_base_frequencies"])
                    for part in chunks
                ]
                scores = [
                    score
                    for chunk in pool.map(score_fit_chunk, tasks)
                    for score in chunk
                ]
                value = float(np.mean(scores))
                if not np.isfinite(value):
                    raise FloatingPointError("Baseline likelihood is not finite")
                trace.append(
                    {
                        "evaluation": len(trace),
                        "insertion_rate": float(np.exp(log_rates[0])),
                        "deletion_rate": float(np.exp(log_rates[1])),
                        "training_bits_per_base": value,
                        "elapsed_seconds": time.monotonic() - start,
                    }
                )
                save_json(self.output / "fit_trace.json", trace)
                if len(trace) % 10 == 0:
                    print(json.dumps({"baseline_fit": trace[-1]}), flush=True)
                return value

            initial = np.log(
                [
                    self.settings["initial_insertion_rate"],
                    self.settings["initial_deletion_rate"],
                ]
            )
            bounds = [
                (
                    math.log(self.settings["rate_lower_bound"]),
                    math.log(self.settings["rate_upper_bound"]),
                )
            ] * 2
            result = minimize(
                objective,
                initial,
                method=self.settings["optimizer"],
                bounds=bounds,
                options={
                    "maxiter": signature["maxiter"],
                    "ftol": self.settings["optimizer_ftol"],
                    "eps": self.settings["finite_difference_step"],
                },
            )
        # If a finite-difference line search stops, retain the best actually
        # evaluated training point and report the optimizer status honestly.
        best = min(trace, key=lambda r: r["training_bits_per_base"])
        value = {
            "status": "passed",
            "signature": signature,
            "settings": self.settings,
            "insertion_rate": best["insertion_rate"],
            "deletion_rate": best["deletion_rate"],
            "pi": self.settings["insertion_base_frequencies"],
            "initial_training_bits_per_base": trace[0]["training_bits_per_base"],
            "best_training_bits_per_base": best["training_bits_per_base"],
            "optimizer_success": bool(result.success),
            "optimizer_message": str(result.message),
            "optimizer_iterations": int(result.nit),
            "function_evaluations": len(trace),
            "rate_at_numerical_bound": any(
                abs(math.log(best[key]) - bound) < 1e-6
                for key in ["insertion_rate", "deletion_rate"]
                for bound in bounds[0]
            ),
            "unique_training_pairs": len(
                {(r["pair_id"], r["direction"]) for r in selected_rows}
            ),
            "elapsed_seconds": time.monotonic() - start,
            "test_or_validation_used_for_fit": False,
            "rates_are_calibrated_biological_estimates": False,
        }
        save_json(result_path, value)
        return value

    def score(self, dataset, fit):
        tasks = (
            (
                fit["insertion_rate"],
                fit["deletion_rate"],
                fit["pi"],
                e.baseline_source,
                e.target,
                e.distance,
            )
            for e in dataset.examples
        )
        rows = []
        with ProcessPoolExecutor(
            max_workers=self.config.values["processing"]["threads"],
            mp_context=multiprocessing.get_context("spawn"),
        ) as pool:
            for index, logp in enumerate(pool.map(score_example, tasks, chunksize=32)):
                if index % 128 == 0:
                    self.deadline.check()
                if not np.isfinite(logp) or logp > 1e-8:
                    raise FloatingPointError(
                        "Invalid held-out normalized baseline score"
                    )
                n = dataset.rows[index]["target_known_bases"]
                rows.append(
                    dict(
                        dataset.rows[index],
                        nll_nats=-logp,
                        scored_known_bases=n,
                        bits_per_base=-logp / (n * math.log(2)),
                    )
                )
                if (index + 1) % 5000 == 0:
                    print(
                        json.dumps(
                            {"baseline_test_scored": index + 1, "total": len(dataset)}
                        ),
                        flush=True,
                    )
        return rows
