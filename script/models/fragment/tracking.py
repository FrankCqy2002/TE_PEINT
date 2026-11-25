"""Verify the user's global online W&B configuration without exposing credentials."""

from __future__ import annotations

import argparse
import json

from common import REPO, Config, import_file, save_json, sha256


class OnlinePreflight:
    """Reuse the verified write/read check with outputs isolated to this study."""

    def __init__(self, config):
        self.config = config

    def run(self):
        source = REPO / "test/2026-11-13_ltr10_evolution/scripts/tracking.py"
        module = import_file("fragment_online_tracker", source)
        settings = {
            "mode": "online",
            "group": "ltr10-fragment-preparation",
            "init_timeout_seconds": 45,
        }
        result = module.WandbTracker(settings, self.config.output).preflight()
        result["tracker_source_sha256"] = sha256(source)
        result["no_training"] = True
        save_json(self.config.output / "wandb_preflight.json", result)
        print(json.dumps(result, indent=2))
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    result = OnlinePreflight(Config(args.config)).run()
    raise SystemExit(0 if result["online_verified"] else 2)
