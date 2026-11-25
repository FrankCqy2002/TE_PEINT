"""Run suites separately because their historical models both import a module named common."""
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("suite", ["sequence_prediction", "fragment"])
def test_workflow(suite):
    subprocess.run([sys.executable, "-m", "pytest", "-q", str(Path(__file__).parent / suite)], check=True)


def test_peint_entry_point():
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "script/run.py", "benchmarks/peint/benchmark.py", "--help"],
        cwd=root, check=True, capture_output=True, text=True,
    )
    assert "--pilot" in result.stdout
