"""Global online W&B verification and logging for both CNN training stages.

The verification run writes a diagnostic scalar and reads it back from the same
online run. Authentication alone is insufficient. Raw DNA and checkpoints are
kept local; callers send configuration, scalar measurements and hashes only.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import time
import uuid

import yaml

# Tracking should not import torch or load datasets just to discover paths.
EXPERIMENT = Path(__file__).resolve().parents[1]
REPO = EXPERIMENT.parents[1]


# Reuse the existing global-settings/credential discovery, without changing the
# user's global login or copying credentials into experiment configuration.
_spec = importlib.util.spec_from_file_location(
    "ltr10_cnn_global_tracking", REPO / "test/2026-11-13_ltr10_evolution/scripts/tracking.py")
_legacy = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_legacy)


class TrainingTracker(_legacy.WandbTracker):
    """Require a recent shared online receipt before opening a training run."""

    def __init__(self, config, output, verification_path=None):
        super().__init__(config, output)
        self.verification_path = Path(verification_path or
            EXPERIMENT / "results/tracking/wandb_preflight.json").resolve()
        self.verification_path.parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _write_json(path, payload):
        """Replace receipts atomically so readers never accept partial JSON."""
        path = Path(path)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
        temporary.replace(path)

    def require_verified(self):
        """Validate endpoint, project, entity, online mode and receipt freshness."""
        receipt = json.loads(self.verification_path.read_text()) if self.verification_path.exists() else {}
        age = time.time() - receipt.get("checked_unix", 0)
        if not (
            self.mode == "online"
            and receipt.get("status") == "passed"
            and receipt.get("online_verified") is True
            and receipt.get("project") == self.project
            and receipt.get("base_url") == self.base_url
            and (not self.entity or receipt.get("entity") == self.entity)
            and 0 <= age < 86400
        ):
            raise RuntimeError("Training requires a successful online W&B write/read preflight within 24 hours")
        return receipt

    def _open(self, name, config, resume_id=None):
        import wandb

        if self.mode != "online":
            raise RuntimeError("W&B must use the global online mode; offline fallback is disabled")
        if self.run is not None:
            raise RuntimeError("Finish the current W&B run before opening another")
        options = {}
        if resume_id is not None:
            options.update(id=str(resume_id), resume="must")
        self.run = wandb.init(
            project=self.project, entity=self.entity, mode="online", name=name,
            group=self.config.get("group"), dir=str(self.output), config=config,
            save_code=False,
            settings=wandb.Settings(base_url=self.base_url,
                                    init_timeout=self.config.get("init_timeout_seconds", 45),
                                    disable_git=True), **options)
        if self.run is None or self.run.settings.mode != "online":
            raise RuntimeError("W&B did not establish an online run")
        if resume_id is not None and self.run.id != resume_id:
            raise RuntimeError("W&B resumed a different run ID")
        return self.run

    def start(self, name, config, resume_id=None):
        """Open an online training run; resumption must name an existing run."""
        self.require_verified()
        run = self._open(name, config, resume_id)
        self._write_json(self.output / "run.json", {
            "run_id": run.id, "run_path": run.path, "run_url": run.url,
            "project": self.project, "entity": run.entity, "base_url": self.base_url,
            "mode": "online", "started_unix": time.time(),
            "resumed": resume_id is not None, "verification_path": str(self.verification_path),
        })
        return run

    def preflight(self):
        """Authenticate, upload and verify a unique diagnostic run online.

        Some configured endpoints return empty run summaries. In that case,
        require the finished diagnostic run's configuration AND uploaded scalar
        history. The fallback cannot convert an authentication/upload failure
        into a success, and it never accepts another run's history.
        """
        import wandb

        receipt = {
            "status": "pending", "online_verified": False,
            "project": self.project, "entity": self.entity, "base_url": self.base_url,
            "wandb_version": wandb.__version__, "checked_unix": time.time(),
            "credentials_present": self.credentials_present(),
        }
        self._write_json(self.verification_path, receipt)
        exit_code = 1
        try:
            if self.mode != "online" or not self.project or not receipt["credentials_present"]:
                raise RuntimeError("Global online mode, project and authentication are required")
            if not wandb.login(host=self.base_url, verify=True, timeout=30):
                raise RuntimeError("W&B authentication verification failed")
            marker = uuid.uuid4().hex
            run = self._open("cnn-preflight", {"purpose": "online-write-read-check", "preflight_marker": marker})
            receipt.update(run_id=run.id, run_path=run.path, run_url=run.url, marker=marker)
            sent_time = time.time()
            run.log({"preflight/ok": 1, "preflight/checked_unix": sent_time}, step=0)
            run.summary["preflight_marker"] = marker
            self.finish()
            api = wandb.Api(overrides={"base_url": self.base_url}, timeout=30)
            for attempt in range(5):
                remote = api.run(receipt["run_path"])
                if (remote.state == "finished"
                        and remote.config.get("purpose") == "online-write-read-check"
                        and remote.config.get("preflight_marker") == marker):
                    if remote.summary.get("preflight_marker") == marker:
                        receipt["verification_method"] = "finished_run_configuration_and_unique_summary_marker"
                        break
                    rows = remote.history(samples=100, pandas=False)
                    matches = [row for row in rows if row.get("preflight/ok") == 1
                               and abs(row.get("preflight/checked_unix", 0) - sent_time) < 2]
                    if len(matches) == 1:
                        receipt.update(
                            verification_method="finished_run_configuration_and_uploaded_scalar_history",
                            summary_readback_limitation="Summary marker unavailable; verified actual uploaded history",
                            verified_remote_scalar={key: matches[0][key] for key in
                                                    ("preflight/ok", "preflight/checked_unix")})
                        break
                time.sleep(attempt + 1)
                api.flush()
            else:
                raise RuntimeError("Could not read back the diagnostic from its finished online run")
            receipt.update(status="passed", online_verified=True,
                           entity=remote.entity, verified_unix=time.time())
            exit_code = 0
        except Exception as exc:
            # SDK/network exception text may contain request details. Keep the
            # receipt informative without exposing any authentication material.
            receipt.update(status="blocked", online_verified=False,
                           error_type=type(exc).__name__,
                           reason="Global online W&B authentication or diagnostic upload/read-back failed")
        finally:
            try:
                self.finish(exit_code=exit_code)
            except Exception as exc:
                receipt.update(status="blocked", online_verified=False,
                               error_type=type(exc).__name__, reason="W&B diagnostic finalization failed")
            self._write_json(self.verification_path, receipt)
        return receipt

    def finish(self, exit_code=0):
        """Finish once; propagate sync failures to the training workflow."""
        if self.run is not None:
            run, self.run = self.run, None
            run.finish(exit_code=exit_code)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=EXPERIMENT / "config/workflow.yaml")
    parser.add_argument("--preflight", action="store_true", help="Write and read a fresh online diagnostic")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    output = REPO / config["paths"]["results"] / "tracking"
    tracker = TrainingTracker(config["wandb"], output, output / "wandb_preflight.json")
    receipt = tracker.preflight() if args.preflight else tracker.require_verified()
    print(json.dumps({key: receipt[key] for key in
                     ("status", "online_verified", "run_url", "verification_method", "error_type", "reason")
                     if key in receipt}, indent=2))
    raise SystemExit(0 if receipt.get("online_verified") else 2)


if __name__ == "__main__":
    main()
