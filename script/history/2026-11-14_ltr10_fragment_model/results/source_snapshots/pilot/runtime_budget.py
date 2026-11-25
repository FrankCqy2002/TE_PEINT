"""Shared campaign deadline and a separate, strictly bounded pilot process.

The parent watchdog remains independent of Python/CUDA work in the worker.
Cooperative checks reserve 60 seconds for local checkpoint and online log cleanup;
the watchdog forcibly ends the process group five seconds before the user limit.
One GPU is used, so aggregate GPU time cannot exceed elapsed campaign time.
"""

from __future__ import annotations

import json
import math
import os
import signal
import subprocess
import time
from pathlib import Path

from common import save_json


class BudgetExceeded(RuntimeError):
    """The run must save available progress and stop, without claiming completion."""


class Deadline:
    """Use monotonic time within a process and a persisted wall deadline across it."""

    def __init__(self, end_unix, reserve_seconds=60):
        if not math.isfinite(end_unix):
            raise ValueError("A finite deadline is required")
        self.end_unix = end_unix
        self.end_monotonic = time.monotonic() + end_unix - time.time()
        self.reserve_seconds = reserve_seconds

    def remaining(self):
        return self.end_monotonic - time.monotonic()

    def check(self):
        if self.remaining() <= self.reserve_seconds:
            raise BudgetExceeded(
                "Time budget reached; preserve results without starting more work"
            )


class CampaignBudget:
    """Persist one campaign start and count the pilot inside the total allowance."""

    def __init__(self, config):
        self.config = config
        self.path = config.path_for("results") / "campaign_budget.json"

    def load_or_start(self):
        settings = self.config.values["decisions"]
        limits = {
            key: settings[key]
            for key in [
                "compute_budget_gpu_hours",
                "compute_budget_wall_hours",
                "compute_budget_bound",
                "pilot_budget_minutes",
                "pilot_budget_bound",
            ]
        }
        if (
            limits["compute_budget_bound"] != "exclusive"
            or limits["pilot_budget_bound"] != "exclusive"
        ):
            raise ValueError("User limits are strict upper bounds")
        if not 0 < limits["pilot_budget_minutes"] <= 30:
            raise ValueError("Pilot must be bounded below 30 minutes")
        if self.path.exists():
            value = json.loads(self.path.read_text())
            if value["limits"] != limits:
                raise ValueError(
                    "Cannot reset the campaign budget by changing settings"
                )
            return value
        start = time.time()
        value = {
            "start_unix": start,
            "deadline_unix": start
            + 3600
            * min(
                limits["compute_budget_gpu_hours"], limits["compute_budget_wall_hours"]
            ),
            "limits": limits,
            "single_GPU": True,
            "scope": settings["compute_budget_scope"],
        }
        save_json(self.path, value)
        return value

    def run(self, command, stage, log_path):
        ledger = self.load_or_start()
        end = ledger["deadline_unix"]
        state_path = self.config.path_for("results") / f"{stage}_process.json"
        previous = json.loads(state_path.read_text()) if state_path.exists() else {}
        if previous.get("status") == "running":
            try:
                os.kill(previous["pid"], 0)
            except ProcessLookupError:
                pass
            else:
                raise RuntimeError(
                    "A recorded worker is still alive; inspect it rather than restarting"
                )
        if stage == "pilot":
            # Retries consume the original pilot allowance, never a fresh 30 min.
            pilot_end = ledger.get("pilot_deadline_unix", previous.get("deadline_unix"))
            if pilot_end is None:
                pilot_end = time.time() + 60 * ledger["limits"]["pilot_budget_minutes"]
            end = min(end, pilot_end)
            ledger["pilot_deadline_unix"] = end
            save_json(self.path, ledger)
        deadline = Deadline(end)
        deadline.check()
        if previous:
            save_json(
                state_path.with_name(f"{stage}_process_{previous['pid']}.json"),
                previous,
            )
            if Path(log_path).exists():
                Path(log_path).rename(
                    Path(log_path).with_name(f"{stage}_training_{previous['pid']}.log")
                )
        env = dict(
            os.environ,
            LTR_DEADLINE_UNIX=str(end),
            CUDA_VISIBLE_DEVICES="0",
            OMP_NUM_THREADS=str(self.config.values["train"]["cpu_threads"]),
            MKL_NUM_THREADS=str(self.config.values["train"]["cpu_threads"]),
        )
        start = time.time()
        with Path(log_path).open("w") as log:
            worker = subprocess.Popen(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )
            state = {
                "stage": stage,
                "pid": worker.pid,
                "parent_pid": os.getpid(),
                "start_unix": start,
                "deadline_unix": end,
                "command": command,
                "status": "running",
            }
            save_json(state_path, state)
            try:
                code = worker.wait(timeout=max(0, deadline.remaining() - 5))
            except subprocess.TimeoutExpired:
                os.killpg(worker.pid, signal.SIGKILL)
                worker.wait(timeout=3)
                code = 124
            state.update(
                status="finished" if code == 0 else "failed",
                exit_code=code,
                elapsed_seconds=time.time() - start,
            )
            save_json(state_path, state)
        return code
