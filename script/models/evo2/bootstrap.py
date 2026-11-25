"""Reuse the frozen dataset/decoder implementation without modifying its files."""
from pathlib import Path
import sys

EXPERIMENT = Path(__file__).resolve().parents[1]
REPO = EXPERIMENT.parents[1]
PREVIOUS = REPO / "tests/2026-11-17_ltr10_constraint_model"
CONVERGENCE = REPO / "tests/2026-11-17_ltr10_convergence"
sys.path.insert(0, str(PREVIOUS / "scripts"))
sys.path.append(str(CONVERGENCE / "scripts"))
