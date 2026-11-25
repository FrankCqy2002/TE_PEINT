"""Verify online logging, including endpoints with delayed run-summary reads.

The legacy verifier requires a summary marker. Some endpoints expose history
immediately but return an empty summary. Read back the actual diagnostic scalar
from the same just-created run instead of treating authentication as sufficient.
No credential values are read into output or receipts.
"""
from __future__ import annotations

import importlib.util
import json
import time

import wandb
import yaml

from dataset import EXPERIMENT, REPO


class OnlineTrackingCheck:
    def __init__(self):
        config = yaml.safe_load((EXPERIMENT / "config/workflow.yaml").read_text())
        spec = importlib.util.spec_from_file_location(
            "cnn_baseline_legacy_tracking", REPO / "test/2026-11-13_ltr10_evolution/scripts/tracking.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.output = EXPERIMENT / "results/baseline_tracking"
        self.tracker = module.WandbTracker(config["wandb"], self.output)

    def run(self):
        path = self.output / "wandb_preflight.json"
        receipt = json.loads(path.read_text()) if path.exists() else {}
        # Reuse a recent successful upload from this exact global configuration.
        # Authentication failures and stale/mismatched receipts require a fresh
        # write, never a synthetic success or an offline fallback.
        recent = (0 <= time.time() - receipt.get("checked_unix", 0) < 3600
                  and receipt.get("project") == self.tracker.project
                  and receipt.get("entity") == self.tracker.entity
                  and receipt.get("base_url") == self.tracker.base_url)
        if not recent or not receipt.get("run_path"):
            receipt = self.tracker.preflight()
        if not receipt.get("online_verified"):
            if receipt.get("reason") != "W&B run finished but summary read-back did not match":
                raise RuntimeError("Preflight did not complete an authenticated online upload")
            api = wandb.Api(overrides={"base_url": self.tracker.base_url}, timeout=30)
            remote = api.run(receipt["run_path"])
            if remote.state != "finished" or remote.config.get("purpose") != "online-write-read-check":
                raise RuntimeError("Remote run does not match the completed preflight")
            rows = remote.history(samples=100, pandas=False)
            matches = [row for row in rows if row.get("preflight/ok") == 1
                       and receipt["checked_unix"] <= row.get("preflight/checked_unix", 0)
                       <= receipt["checked_unix"] + 300]
            if len(matches) != 1:
                raise RuntimeError("Could not read back the uploaded preflight scalar")
            receipt["summary_readback_limitation"] = receipt.pop("reason")
            receipt.pop("error_type", None)
            receipt.update(status="passed", online_verified=True,
                           verification_method="finished_run_configuration_and_uploaded_scalar_history",
                           verified_remote_scalar={k: matches[0][k] for k in ["preflight/ok", "preflight/checked_unix"]},
                           verified_unix=time.time())
            path.write_text(json.dumps(receipt, indent=2) + "\n")
        self.tracker.require_verified()
        print(json.dumps({k: receipt[k] for k in ["status", "online_verified", "run_url"]}, indent=2))


if __name__ == "__main__":
    OnlineTrackingCheck().run()
