"""Score the diagnostic validation subset with the already fitted comparator."""
from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing

from context import REPO, configuration, BranchDataset, Weighting, save_json, write_tsv
from classical import score_task


class ValidationComparator:
    def run(self):
        config = configuration()
        data = BranchDataset(config)
        indices = json.loads((config.results / "selected_rows.json").read_text())["indices"]["validation"]
        fit = json.loads((REPO / "tests/2026-11-17_ltr10_constraint_model/results/baseline/fit.json").read_text())
        assert fit["input_sha256"] == data.hashes
        examples = [data.examples["validation"][i] for i in indices]
        tasks = [(e.baseline_source, e.target, e.distance, fit["rates"]) for e in examples]
        with ProcessPoolExecutor(4, mp_context=multiprocessing.get_context("spawn")) as pool:
            nll = list(pool.map(score_task, tasks, chunksize=8))
        rows = [{**data.rows["validation"][i], "negative_log_probability": value,
                 "bits_per_base": value / len(e.target) / math.log(2)} for i, e, value in zip(indices, examples, nll)]
        result = {"pairs": len(rows), "balanced_bits_per_base": Weighting.mean(rows),
                  "uniform_pair_bits_per_base": sum(r["bits_per_base"] for r in rows) / len(rows),
                  "refitted": False, "fit_data": "original_256_training_draws", "rates": fit["rates"]}
        save_json(config.results / "validation_baseline.json", result)
        write_tsv(config.results / "validation_baseline.tsv", rows)
        return result


if __name__ == "__main__":
    print(json.dumps(ValidationComparator().run(), indent=2))
