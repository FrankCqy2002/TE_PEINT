from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "script"))
from run import RUNTIME, prepare

prepare()
EXPERIMENT = RUNTIME / "test/2026-11-13_ltr10_evolution"
sys.path[:0] = [str(EXPERIMENT / "scripts"), str(EXPERIMENT)]
