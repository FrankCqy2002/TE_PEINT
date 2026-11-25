"""User-requested interim test score; never feed test outcomes into training.

The live trainer atomically replaces its best weights. Copy the file first so
the snapshot stays fixed even if training finds a better checkpoint mid-score.
This separate process does not read or change optimizer/controller state.
"""
import json
from pathlib import Path
import shutil
import time

import bootstrap
from bootstrap import EXPERIMENT, PREVIOUS
from common import Config, save_json, sha256, write_tsv
from dataset import BranchDataset
from training import Evaluator, load_model


class InterimInference:
    def __init__(self, config):
        self.config = config

    def run(self):
        started = time.monotonic()
        root = self.config.results / "interim_test" / str(time.time_ns())
        root.mkdir(parents=True)
        snapshot = root / "full_snapshot.pt"
        shutil.copyfile(self.config.path_for("checkpoints") / "full.pt", snapshot)
        digest = sha256(snapshot)
        dataset = BranchDataset(self.config)
        model, saved = load_model(self.config, snapshot)
        score_started = time.monotonic()
        rows, summary = Evaluator(self.config, dataset).score(model, "test")
        scoring_seconds = time.monotonic() - score_started
        write_tsv(root / "full_test_scores.tsv", rows)
        classical = json.loads((PREVIOUS / "results/benchmark/classical_summary.json").read_text())
        result = {"status": "complete", "purpose": "user_requested_interim_test_inference",
                  "interim": True, "test_used_for_training_or_stopping": False,
                  "training_continues_independently": True,
                  "checkpoint": str(snapshot), "checkpoint_sha256": digest,
                  "checkpoint_step": saved["step"], "checkpoint_target_bases_seen": saved["target_bases_seen"],
                  "checkpoint_validation": saved["validation"],
                  "input_sha256": dataset.hashes, "script_sha256": sha256(Path(__file__)),
                  "full_model": summary, "classical_balanced_bits_per_base": classical["balanced_bits_per_base"],
                  "scoring_seconds": scoring_seconds, "total_seconds": time.monotonic() - started,
                  "output_directory": str(root)}
        save_json(root / "receipt.json", result)
        save_json(self.config.results / "interim_test/latest.json", result)
        return result


if __name__ == "__main__":
    config = Config(EXPERIMENT / "config/workflow.yaml")
    print(json.dumps(InterimInference(config).run(), indent=2), flush=True)
