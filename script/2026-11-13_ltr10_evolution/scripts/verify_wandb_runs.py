"""Read back only this experiment's recorded runs; never inspect credentials."""

import json
from urllib.parse import urlparse

from common import ROOT, WorkflowConfig, sha256, write_json


class OnlineRunAudit:
    """Confirm finished remote runs and their final exposure counters."""

    def __init__(self, config):
        self.config = config

    def run(self):
        import wandb

        preflight = json.loads(
            (ROOT / "results/tracking/wandb_preflight.json").read_text()
        )
        api = wandb.Api(overrides={"base_url": preflight["base_url"]}, timeout=30)
        records = []
        paths = sorted(self.config.path_for("checkpoints").glob("*/result.json"))
        if len(paths) != 14:
            raise RuntimeError(
                "Expected nine neural runs, three neural pilots and two baseline runs"
            )
        for path in paths:
            local = json.loads(path.read_text())
            run_id = urlparse(local["run_url"]).path.rstrip("/").split("/")[-1]
            remote = api.run(f"{preflight['entity']}/{preflight['project']}/{run_id}")
            counter = (
                "processed_target_tokens"
                if "processed_target_tokens" in local
                else "fitted_pairs"
            )
            expected = local.get(counter, local.get("fit_receipt", {}).get("rows"))
            if remote.state != "finished" or remote.summary.get(counter) != expected:
                raise RuntimeError(
                    f"Remote state/counter mismatch for {path.parent.name}"
                )
            records.append(
                {
                    "name": path.parent.name,
                    "url": local["run_url"],
                    "state": remote.state,
                    "counter": counter,
                    "value": expected,
                    "local_result_sha256": sha256(path),
                }
            )
        receipt = {"status": "passed", "verified_runs": len(records), "runs": records}
        write_json(self.config.path_for("results") / "wandb_run_audit.json", receipt)
        print(json.dumps({"status": receipt["status"], "verified_runs": len(records)}))


if __name__ == "__main__":
    OnlineRunAudit(WorkflowConfig(ROOT / "config/benchmark.v3.yaml")).run()
