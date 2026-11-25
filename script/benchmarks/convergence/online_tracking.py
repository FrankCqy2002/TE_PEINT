"""Refresh W&B read-back explicitly; its public API caches Run objects."""
import json
import time

import bootstrap
from common import REPO, import_file, save_json

LegacyTracker = import_file("ltr17_online_tracking", REPO / "test/2026-11-13_ltr10_evolution/scripts/tracking.py").WandbTracker


class RefreshedWandbTracker(LegacyTracker):
    def preflight(self):
        path = self.output / "wandb_preflight.json"
        previous = json.loads(path.read_text()) if path.exists() else {}
        # A successfully uploaded marker can become visible after the initial
        # check times out. Verify that same pending write instead of issuing a
        # new write on every retry.
        if (previous.get("run_path") and previous.get("marker")
                and previous.get("project") == self.project
                and previous.get("entity") == self.entity
                and previous.get("base_url") == self.base_url
                and time.time() - previous.get("checked_unix", 0) < 3600):
            verified = self.refresh(previous)
            if verified.get("online_verified"):
                return verified
        receipt = super().preflight()
        if receipt.get("online_verified") or receipt.get("reason") != "W&B run finished but summary read-back did not match":
            return receipt
        return self.refresh(receipt)

    def refresh(self, receipt):
        import wandb
        api = wandb.Api(overrides={"base_url": self.base_url}, timeout=30)
        # api.run(path) returns a cached object on later calls. Force a network
        # refresh so delayed server-side summary visibility can actually recover.
        remote = api.run(receipt["run_path"])
        for attempt in range(15):
            remote.load(force=True)
            # The summary wrapper is also cached separately; summary_metrics
            # contains the newly fetched server attributes after force=True.
            if remote.summary_metrics.get("preflight_marker") == receipt["marker"]:
                receipt.update(status="passed", online_verified=True, entity=remote.entity,
                               readback_forced_refresh=True)
                receipt.pop("reason", None)
                receipt.pop("error_type", None)
                break
            time.sleep(2)
        save_json(self.output / "wandb_preflight.json", receipt)
        return receipt


def tracker(config):
    return RefreshedWandbTracker(config.values["wandb"], config.results / "tracking")
