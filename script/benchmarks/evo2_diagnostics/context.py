"""Read existing model and dataset code; keep diagnostic outputs separate."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
OLD = REPO / "tests/2026-11-18_ltr10_evo2_layer14"
SHUFFLED = REPO / "tests/2026-11-18_ltr10_evo2_shuffled"
sys.path.insert(0, str(OLD / "scripts"))
import bootstrap
from common import Config, import_file, save_json, sha256, write_tsv
from dataset import BranchDataset, Weighting


def configuration():
    return Config(ROOT / "config/diagnosis.yaml")
