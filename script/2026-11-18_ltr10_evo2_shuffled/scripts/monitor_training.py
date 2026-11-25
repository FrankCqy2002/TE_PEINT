"""Read-only training observation, with a status snapshot every 15 minutes.

This separate process never imports the model, uses the GPU, or changes a
training artifact. Only its own monitoring files are written. The active chat
receives its output and reports progress; it is not a background chat scheduler.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import time
from zoneinfo import ZoneInfo


class TrainingMonitor:
    def __init__(self, root, interval):
        self.root, self.interval = root, interval
        self.launch = self.read("launch.json")
        self.protocol = self.read("frozen_protocol.json")
        repo = Path(__file__).resolve().parents[3]
        split = repo / self.protocol["settings"]["paths"]["split"]
        with (split / "train_pairs.tsv").open() as handle:
            self.training_rows = sum(1 for _ in csv.DictReader(handle, delimiter="\t"))
        self.batch = self.protocol["settings"]["train"]["batch_size"]
        previous = self.read("monitor_status.json")
        self.next_report = previous.get("next_report_unix", self.launch["started_unix"] + interval)

    def read(self, name):
        path = self.root / name
        return json.loads(path.read_text()) if path.exists() else {}

    def snapshot(self):
        now = time.time()
        progress = self.read("progress.json")
        receipt = self.read("runs/full/receipt.json")
        exit_receipt = self.read("worker_exit.json")
        validation = self.read("runs/full/validation_history.json") or []
        reports = self.read("runs/full/test_reporting/history.json") or []
        try:
            os.kill(self.launch["pid"], 0)
            alive = True
        except ProcessLookupError:
            alive = False
        age = now - progress.get("updated_unix", self.launch["started_unix"])
        status = "training"
        if exit_receipt.get("finished_unix", 0) >= self.launch["started_unix"]:
            status = exit_receipt["status"]
        elif not alive:
            status = "worker_not_running"
        elif age > 300:
            status = "needs_attention_stale_progress"
        steps = progress.get("steps", receipt.get("steps", 0))
        draws = progress.get("training_pair_draws", receipt.get("training_pair_draws", 0))
        result = {"checked_unix": now,
                  "local_time": datetime.fromtimestamp(now, ZoneInfo("America/New_York")).isoformat(),
                  "status": status, "pid_alive": alive,
                  "elapsed_minutes": (now - self.launch["started_unix"]) / 60,
                  "steps": steps, "epoch_equivalents": draws / self.training_rows,
                  "target_bases_seen": progress.get("target_bases_seen", receipt.get("target_bases_seen", 0)),
                  "learning_rate": progress.get("learning_rate", receipt.get("controller", {}).get("learning_rate")),
                  "validation_checks": len(validation), "latest_validation": validation[-1] if validation else None,
                  "best_validation": min(validation, key=lambda row: row["balanced_bits_per_base"]) if validation else None,
                  "test_reports": len(reports), "latest_test_report": reports[-1] if reports else None,
                  "test_used_for_training_decisions": False, "run_url": receipt.get("run_url"),
                  "progress_age_seconds": age}
        return result

    def run(self):
        metadata = {"interval_seconds": self.interval, "next_report_unix": self.next_report,
                    "monitor_pid": os.getpid(), "training_pid": self.launch["pid"],
                    "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    "read_only_training_observer": True}
        while True:
            snapshot = self.snapshot()
            terminal = snapshot["status"] != "training"
            if terminal or time.time() >= self.next_report:
                with (self.root / "status_snapshots.jsonl").open("a") as handle:
                    handle.write(json.dumps(snapshot) + "\n")
                print(json.dumps(snapshot), flush=True)
                while self.next_report <= time.time():
                    self.next_report += self.interval
            metadata.update(next_report_unix=self.next_report, last_poll_unix=time.time(),
                            status=snapshot["status"])
            temporary = self.root / "monitor_status.tmp"
            temporary.write_text(json.dumps(metadata, indent=2) + "\n")
            temporary.replace(self.root / "monitor_status.json")
            if terminal:
                return
            time.sleep(min(30, max(1, self.next_report - time.time())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path,
                        default=Path(__file__).resolve().parents[1] / "results/convergence")
    parser.add_argument("--interval-seconds", type=int, default=900)
    args = parser.parse_args()
    if args.interval_seconds <= 0:
        parser.error("Interval must be positive")
    TrainingMonitor(args.results.resolve(), args.interval_seconds).run()
