"""Each historical suite imports a different experiment under the name 'common'."""
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("experiment", ["2026-11-13_ltr10_evolution", "2026-11-14_ltr10_fragment_model"])
def test_experiment(experiment):
    suite = Path(__file__).parent / experiment / "checks"
    subprocess.run([sys.executable, "-m", "pytest", "-q", str(suite)], check=True)
