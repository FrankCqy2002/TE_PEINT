"""Reuse the frozen experiment's data/model code without editing its artifacts."""
from pathlib import Path
import sys

EXPERIMENT = Path(__file__).resolve().parents[1]
REPO = EXPERIMENT.parents[1]
PREVIOUS = REPO / "tests/2026-11-17_ltr10_constraint_model"
sys.path.insert(0, str(PREVIOUS / "scripts"))

