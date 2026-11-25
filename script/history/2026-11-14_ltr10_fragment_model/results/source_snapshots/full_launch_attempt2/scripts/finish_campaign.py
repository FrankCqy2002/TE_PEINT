"""Complete the authorized training and fixed-test benchmark after a passed pilot."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time

from common import EXPERIMENT, REPO, Config, save_json, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = Config(args.config)
    results = config.path_for("results")
    pilot = json.loads((results / "pilot_report.json").read_text())
    if pilot["status"] != "passed" or not pilot["under_original_30_minute_limit"]:
        raise RuntimeError(
            "A passed pilot within the original time allowance is required"
        )
    state_path = results / "campaign_process.json"
    if state_path.exists():
        previous = json.loads(state_path.read_text())
        if previous.get("status") == "running":
            try:
                os.kill(previous["pid"], 0)
            except ProcessLookupError:
                pass
            else:
                raise RuntimeError("The existing campaign process is still alive")
    snapshot = results / "source_snapshots/full_launch"
    attempt = 2
    while snapshot.exists():
        snapshot = results / f"source_snapshots/full_launch_attempt{attempt}"
        attempt += 1
    snapshot.mkdir(parents=True, exist_ok=False)
    if state_path.exists():
        previous = json.loads(state_path.read_text())
        save_json(results / f"campaign_process_{previous['pid']}.json", previous)
    hashes = {}
    for directory in ["scripts", "model", "config", "checks"]:
        for source in (EXPERIMENT / directory).glob("*"):
            if source.is_file() and source.suffix in {".py", ".yaml"}:
                destination = snapshot / directory / source.name
                destination.parent.mkdir(exist_ok=True, parents=True)
                if destination.exists() and sha256(destination) != sha256(source):
                    raise RuntimeError(
                        "Existing launch snapshot differs; preserve and inspect it before continuing"
                    )
                shutil.copyfile(source, destination)
                hashes[str(source.relative_to(REPO))] = sha256(source)
    save_json(snapshot / "manifest.json", hashes)
    state = {
        "status": "running",
        "pid": os.getpid(),
        "start_unix": time.time(),
        "stage": "full",
        "config_sha256": sha256(config.path),
        "source_snapshot": str(snapshot),
    }
    save_json(state_path, state)
    for stage in ["full", "benchmark"]:
        state["stage"] = stage
        save_json(state_path, state)
        command = [
            sys.executable,
            str(EXPERIMENT / "scripts/run_training.py"),
            "--config",
            str(config.path),
            stage,
        ]
        result = subprocess.run(command, cwd=REPO, check=False)
        if result.returncode:
            state.update(
                status="failed", exit_code=result.returncode, end_unix=time.time()
            )
            save_json(state_path, state)
            raise SystemExit(result.returncode)
    state.update(status="completed", end_unix=time.time())
    save_json(state_path, state)


if __name__ == "__main__":
    main()
