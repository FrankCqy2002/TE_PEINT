"""Audit exact scoring inputs and measure actual exposure without refitting."""
from collections import Counter
import csv
import json
import math

import numpy as np
from context import ROOT, REPO, OLD, SHUFFLED, configuration, BranchDataset, save_json, import_file


class DataAudit:
    @staticmethod
    def distribution(values):
        return {str(q): float(np.quantile(values, q)) for q in [0, .1, .5, .9, 1]}

    def run(self):
        config = configuration()
        data = BranchDataset(config)
        counts = np.load(OLD / "results/convergence/runs/full/training_draw_counts.npy")
        classical = list(csv.DictReader((REPO / "tests/2026-11-17_ltr10_constraint_model/results/benchmark/classical_test_scores.tsv").open(), delimiter="\t"))
        neural = list(csv.DictReader((OLD / "results/convergence/runs/full/test_reporting/step_000012744/pair_scores.tsv").open(), delimiter="\t"))
        fields = [k for k in classical[0] if k not in ["negative_log_probability", "bits_per_base"]]
        assert len(classical) == len(neural) == len(data.rows["test"])
        assert all(all(a[k] == b[k] for k in fields) for a, b in zip(classical, neural))
        scores = {}
        for name, rows in [("classical", classical), ("Evo2_epoch20", neural)]:
            loss = np.array([float(r["bits_per_base"]) for r in rows])
            scores[name] = {"balanced_bits_per_base": float(loss @ data.weights["test"]),
                            "uniform_pair_bits_per_base": float(loss.mean()),
                            "token_weighted_bits_per_base": sum(float(r["negative_log_probability"]) for r in rows) / sum(int(r["target_length"]) for r in rows) / math.log(2)}
        folds = {}
        for fold, rows in data.rows.items():
            folds[fold] = {"pairs": len(rows),
                           "subfamilies": dict(Counter(r["target_subfamily"] for r in rows)),
                           "species": dict(Counter(r["target_species"] for r in rows)),
                           "distance_quantiles": self.distribution([r["distance"] for r in rows]),
                           "identity_quantiles": self.distribution([r["aligned_identity"] for r in rows]),
                           "target_length_quantiles": self.distribution([r["target_length"] for r in rows])}
        p = data.weights["train"]
        # Audit the actual next-run sampler, including its retained short batch.
        sampler_module = import_file("diagnostic_shuffled_sampler", SHUFFLED / "scripts/sampling.py")
        sampler = sampler_module.ShuffledSampler(data, 17, 16)
        batches = [sampler.next() for _ in range(math.ceil(len(p) / 16))]
        assert sorted(i for batch in batches for i in batch) == list(range(len(p)))
        assert (sampler.counts == 1).all() and len(batches[-1]) == 3
        result = {"status": "passed", "same_test_metadata_every_row": True,
                  "test_scores": scores, "folds": folds,
                  "old_sampler": {"actual_draws_including_interrupted_batch": int(counts.sum()),
                                  "unique_rows": int((counts > 0).sum()), "rows": len(counts),
                                  "draw_count_quantiles": self.distribution(counts),
                                  "probability_relative_to_uniform": self.distribution(p * len(p)),
                                  "effective_number_of_rows_from_weights": float(1 / (p @ p))},
                  "ordinary_shuffle": {"each_row_once": True, "batches": len(batches), "last_batch": len(batches[-1])},
                  "input_sha256": data.hashes}
        save_json(config.results / "data_audit.json", result)
        return result


if __name__ == "__main__":
    print(json.dumps(DataAudit().run(), indent=2))
