"""Online W&B preflight and training logger. Never read or print credential values."""

from __future__ import annotations

import argparse
import json
import netrc
import os
from pathlib import Path
import time
import uuid
from urllib.parse import urlparse

import yaml

ROOT = Path(__file__).resolve().parents[1]


class WandbTracker:
    """Require an authenticated write/read round trip before any training starts.

    W&B receives configuration, scalar metrics and hashes only. Raw sequences and
    checkpoints stay local. Offline fallback is intentionally prohibited because
    the user explicitly requested online tracking before the pilot.
    """

    def __init__(self, config: dict, output: Path):
        import wandb

        # Loading settings alone must not launch the W&B background service.
        global_path = (
            Path(os.getenv("WANDB_CONFIG_DIR", str(Path.home() / ".config/wandb")))
            / "settings"
        )
        global_settings = wandb.Settings(settings_system=str(global_path))
        global_settings.update_from_system_settings()
        global_settings.update_from_env_vars(os.environ)
        self.config = dict(config)
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.project = (
            os.getenv("WANDB_PROJECT")
            or config.get("project")
            or global_settings.project
        )
        self.entity = (
            os.getenv("WANDB_ENTITY") or config.get("entity") or global_settings.entity
        )
        self.base_url = (
            os.getenv("WANDB_BASE_URL")
            or config.get("base_url")
            or global_settings.base_url
        )
        self.mode = (
            os.getenv("WANDB_MODE") or config.get("mode") or global_settings.mode
        )
        self.run = None

    def credentials_present(self) -> bool:
        """Check only presence; never return the password or write it to receipts."""
        if os.getenv("WANDB_API_KEY"):
            return True
        try:
            auth = netrc.netrc(os.getenv("NETRC")).authenticators(
                urlparse(self.base_url).hostname
            )
            return bool(auth and auth[2])
        except (FileNotFoundError, netrc.NetrcParseError, OSError):
            return False

    def preflight(self) -> dict:
        """Create, finish, then read back one small online diagnostic run."""
        import wandb

        receipt = {
            "status": "pending",
            "online_verified": False,
            "project": self.project,
            "entity": self.entity,
            "base_url": self.base_url,
            "wandb_version": wandb.__version__,
            "credentials_present": self.credentials_present(),
            "checked_unix": time.time(),
        }
        path = self.output / "wandb_preflight.json"
        try:
            if self.mode != "online":
                raise RuntimeError(
                    "WANDB_MODE must be online; offline fallback is disabled"
                )
            if not self.project:
                raise RuntimeError("Set a global W&B project or WANDB_PROJECT first")
            if not receipt["credentials_present"]:
                raise RuntimeError(
                    "W&B login required; run .venv/bin/wandb login in the repository terminal"
                )
            if not wandb.login(host=self.base_url, verify=True, timeout=30):
                raise RuntimeError("W&B authentication verification failed")
            self.start("preflight", {"purpose": "online-write-read-check"})
            # String tokens survive server serialization exactly; floating-point
            # epoch timestamps can be rounded and cause false read-back failures.
            marker = uuid.uuid4().hex
            run_path = self.run.path
            self.run.log(
                {"preflight/checked_unix": time.time(), "preflight/ok": 1}, step=0
            )
            self.run.summary["preflight_marker"] = marker
            receipt.update(run_url=self.run.url, run_path=run_path, marker=marker)
            self.finish()
            api = wandb.Api(overrides={"base_url": self.base_url}, timeout=30)
            # The server summary can become visible shortly after finish().
            for attempt in range(5):
                remote = api.run(run_path)
                if remote.summary.get("preflight_marker") == marker:
                    break
                time.sleep(1 + attempt)
            else:
                raise RuntimeError(
                    "W&B run finished but summary read-back did not match"
                )
            receipt.update(status="passed", online_verified=True, entity=remote.entity)
        except Exception as exc:
            # Avoid dumping SDK exceptions that could contain request credentials.
            receipt.update(status="blocked", error_type=type(exc).__name__)
            receipt["reason"] = (
                str(exc)
                if isinstance(exc, RuntimeError)
                else "W&B online authentication or write/read verification failed"
            )
        finally:
            self.finish()
            path.write_text(json.dumps(receipt, indent=2) + "\n")
        return receipt

    def require_verified(self):
        """A prior success is valid only for this endpoint/project and for 24 hours."""
        path = self.output / "wandb_preflight.json"
        receipt = json.loads(path.read_text()) if path.exists() else {}
        if not (
            receipt.get("online_verified")
            and receipt.get("project") == self.project
            and receipt.get("base_url") == self.base_url
            and (not self.entity or receipt.get("entity") == self.entity)
            and time.time() - receipt.get("checked_unix", 0) < 86400
        ):
            raise RuntimeError(
                "Training blocked: run a successful online W&B preflight first"
            )

    def start(self, name: str, config: dict):
        import wandb

        self.run = wandb.init(
            project=self.project,
            entity=self.entity,
            mode="online",
            name=name,
            group=self.config.get("group"),
            dir=str(self.output),
            config=config,
            save_code=False,
            settings=wandb.Settings(
                base_url=self.base_url,
                init_timeout=self.config.get("init_timeout_seconds", 45),
                disable_git=True,
            ),
        )
        if self.run is None or self.run.settings.mode != "online":
            raise RuntimeError("W&B did not establish an online run")
        return self.run

    def log(self, values: dict, step: int):
        if self.run is None:
            raise RuntimeError("Logger is not started")
        self.run.log(values, step=step)

    def finish(self):
        if self.run is not None:
            self.run.finish()
            self.run = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config/wandb.yaml")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())["wandb"]
    result = WandbTracker(config, ROOT / "results/tracking").preflight()
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["online_verified"] else 2)


if __name__ == "__main__":
    main()
