"""Check completed artifacts and accounting; do not run biological analyses."""
from __future__ import annotations

import json
import math
from pathlib import Path
import time

import numpy as np

from common import Config, REPO, read_tsv, save_json, sha256
from dataset import BranchDataset


class OutputAudit:
    """Verify manifests, likelihood arithmetic, matched draws and saved maps."""
    def __init__(self, config):
        self.config, self.root = config, config.results

    def run(self):
        dataset = BranchDataset(self.config)
        manifest = dataset.rows["test"]
        neural = json.loads((self.root / "benchmark/neural_summary.json").read_text())
        classical = json.loads((self.root / "benchmark/classical_summary.json").read_text())
        fields = ["pair_id", "direction", "fold", "source_id", "target_id", "source_start", "source_end", "target_start", "target_end", "target_length"]
        for summary in [classical, *neural]:
            rows = read_tsv(self.root / "benchmark" / f'{summary["model"]}_test_scores.tsv')
            assert len(rows) == len(manifest) == summary["pairs"]
            for expected, row in zip(manifest, rows):
                assert all(str(expected[key]) == row[key] for key in fields)
                assert expected["distance"] == float(row["distance"])
                nll, length = float(row["negative_log_probability"]), int(row["target_length"])
                assert math.isfinite(nll) and nll >= 0
                assert abs(nll / length / math.log(2) - float(row["bits_per_base"])) < 1e-10
                if summary["model"] != "classical":
                    labels = ["unchanged", "different_aligned", "target_insertion"]
                    assert sum(int(row[label + "_bases"]) for label in labels) == length
                    assert abs(sum(float(row[label + "_nll"]) for label in labels) - nll) < 0.001
            recomputed = sum(w * float(r["bits_per_base"]) for w, r in zip(dataset.weights["test"], rows))
            assert abs(recomputed - summary["balanced_bits_per_base"]) < 1e-10
        runs = json.loads((self.root / "neural_training.json").read_text())["runs"]
        counts = []
        lengths = np.array([r["target_length"] for r in dataset.rows["train"]])
        for run in runs:
            assert run["status"] == "complete"
            assert sha256(run["checkpoint"]) == run["checkpoint_sha256"]
            draws = np.load(self.root / "runs" / run["name"] / "training_draw_counts.npy")
            assert int(draws @ lengths) == run["target_bases_seen"]
            assert run["target_bases_seen"] <= run["target_token_budget"] + int(lengths.max()) * self.config.values["train"]["batch_size"]
            counts.append(draws)
        assert all(np.array_equal(counts[0], value) for value in counts[1:])
        mutation_root = self.root / "mutations"
        mutations = json.loads((mutation_root / "receipt.json").read_text())
        panel = read_tsv(self.root / "mutation_panel.tsv")
        panel_ids = {int(row["test_row_index"]) for row in panel}
        rows = read_tsv(mutation_root / "single_substitutions.tsv")
        seen = set()
        for row in rows:
            idx, pos = int(row["test_row_index"]), int(row["observed_region_position_0based"])
            assert idx in panel_ids
            expected, example = manifest[idx], dataset.examples["test"][idx]
            assert row["source_id"] == expected["source_id"] and row["target_id"] == expected["target_id"]
            assert row["reference"] == example.target[pos] and row["alternative"] != row["reference"]
            assert row["alternative"] in "ACGT"
            assert int(row["target_copy_position_0based"]) == expected["target_start"] + pos
            assert math.isfinite(float(row["delta_negative_log_probability_bits"]))
            key = idx, pos, row["alternative"]
            assert key not in seen
            seen.add(key)
        assert len(rows) == mutations["substitutions_scored"] == 3 * sum(len(dataset.examples["test"][idx].target) for idx in panel_ids)
        for idx in panel_ids:
            target = dataset.examples["test"][idx].target
            arrays = np.load(mutation_root / f"target_{idx}.npz", allow_pickle=False)
            assert "".join(arrays["reference"]) == target
            scores = arrays["delta_nll_bits"]
            assert scores.shape == (len(target), 4) and np.isfinite(scores).all()
            assert all(scores[i, "ACGT".index(base)] == 0 for i, base in enumerate(target))
            assert (mutation_root / f"target_{idx}.png").stat().st_size > 0
        ledger = json.loads((self.root / "campaign.json").read_text())
        elapsed = max(stage["finished_unix"] for stage in ledger["stages"]) - ledger["started_unix"]
        pilot = next(stage for stage in ledger["stages"] if stage["stage"] == "pilot")
        pilot_seconds = pilot["finished_unix"] - pilot["started_unix"]
        assert elapsed < self.config.values["budget"]["user_maximum_hours_exclusive"] * 3600
        assert pilot_seconds < 30 * 60
        assert all("finished_unix" in stage for stage in ledger["stages"])
        protocol = json.loads((self.root / "frozen_protocol.json").read_text())
        assert all(sha256(REPO / path) == digest for path, digest in protocol["source_sha256"].items())
        assert not any(self.config.values["scope"][key] for key in ["generation", "interactions_and_sequence_organization", "reliability_and_biological_relevance", "calibrated_constraint"])
        result = {"status": "passed", "checked_unix": time.time(), "models_on_identical_test_manifest": 5,
                  "test_pairs_per_model": len(manifest), "identical_training_draws_across_neural_models": True,
                  "unique_training_rows_used": int((counts[0] > 0).sum()), "training_draws_per_run": int(counts[0].sum()),
                  "target_bases_per_run": int(counts[0] @ lengths), "mutation_targets": len(panel_ids),
                  "single_substitutions": len(rows), "campaign_through_scoring_minutes": elapsed / 60,
                  "pilot_wall_seconds": pilot_seconds, "interactions_executed": False,
                  "reliability_and_biology_executed": False,
                  "note": "Artifact/software checks only; not a biological reliability analysis"}
        save_json(self.root / "output_audit.json", result)
        return result


if __name__ == "__main__":
    print(json.dumps(OutputAudit(Config()).run(), indent=2))
