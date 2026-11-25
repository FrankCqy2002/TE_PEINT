from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "script"))
from run import RUNTIME, prepare

prepare()
EXPERIMENT = RUNTIME / "tests/2026-11-14_ltr10_fragment_model"
sys.path[:0] = [str(EXPERIMENT / "scripts"), str(EXPERIMENT)]
