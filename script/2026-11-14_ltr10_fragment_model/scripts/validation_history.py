"""Recover complete validation history from unchanged traces and saved checkpoints.

The training loop records periodic validation in trace.jsonl, but its final
after-loop validation is stored only in last.pt and result.json. Keep the
original trace intact and identify the source of every recovered record.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from common import sha256


class SavedValidationHistory:
    """Verify completed checkpoint metadata and recover the final validation point."""

    @staticmethod
    def read(run):
        if run["status"] != "passed" or run["settings"]["pilot"]:
            raise ValueError("A completed full run is required")
        directory = Path(run["directory"])
        best_path, last_path = directory / "best.pt", directory / "last.pt"
        if sha256(best_path) != run["checkpoint_sha256"]:
            raise ValueError("Validation-selected checkpoint changed")
        # These are this workflow's locally generated completed checkpoints.
        best = torch.load(best_path, map_location="cpu", weights_only=False)
        last = torch.load(last_path, map_location="cpu", weights_only=False)
        for saved in [best, last]:
            if saved["settings"] != run["settings"]:
                raise ValueError("Checkpoint settings differ from the completed run")
        if (
            last["step"] != run["steps"]
            or last["target_tokens"] != run["processed_target_tokens"]
            or last["validation"] != run["last_validation"]
        ):
            raise ValueError("Last checkpoint does not support the final run record")
        if (
            best["step"] != run["best_step"]
            or best["validation"]["balanced_bits_per_base"]
            != run["best_validation_bits_per_base"]
        ):
            raise ValueError("Best checkpoint does not support the selected result")
        records = [
            dict(row, record_source="original_trace")
            for line in (directory / "trace.jsonl").read_text().splitlines()
            if (row := json.loads(line))["kind"] == "validation"
        ]
        final_matches = [r for r in records if r["step"] == last["step"]]
        if final_matches:
            if any(
                any(r[key] != value for key, value in last["validation"].items())
                or r["target_tokens"] != last["target_tokens"]
                for r in final_matches
            ):
                raise ValueError("Final trace metric differs from the saved checkpoint")
        else:
            records.append(
                {
                    "kind": "validation",
                    "step": last["step"],
                    "target_tokens": last["target_tokens"],
                    **last["validation"],
                    "record_source": "last_checkpoint_and_run_result",
                }
            )
        selected = min(records, key=lambda row: row["balanced_bits_per_base"])
        if selected["step"] != best["step"]:
            raise ValueError(
                "Saved checkpoint was not selected by minimum validation loss"
            )
        return {
            "records": records,
            "final_record_recovered_from_checkpoint": not bool(final_matches),
            "original_trace_unchanged": True,
            "selected_step": best["step"],
            "selected_target_tokens": best["target_tokens"],
            "source_sha256": {
                "trace.jsonl": sha256(directory / "trace.jsonl"),
                "result.json": sha256(directory / "result.json"),
                "best.pt": run["checkpoint_sha256"],
                "last.pt": sha256(last_path),
            },
        }
