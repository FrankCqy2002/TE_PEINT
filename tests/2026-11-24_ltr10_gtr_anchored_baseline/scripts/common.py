"""Read existing benchmark inputs without modifying or recreating its pairs."""
from __future__ import annotations
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import yaml

EXPERIMENT=Path(__file__).resolve().parents[1]
REPO=EXPERIMENT.parents[1]
sys.path.insert(0,str(EXPERIMENT/'model'))


def import_file(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    return module


DATASET_PATH=REPO/'tests/2026-11-19_ltr10_cnn_pretraining/scripts/dataset.py'
TRACKER_PATH=REPO/'test/2026-11-13_ltr10_evolution/scripts/tracking.py'
dataset=import_file('gtr_frozen_region_pairs',DATASET_PATH)


def sha256(path):
    return dataset.sha256(path)


def write_json(path,value):
    path=Path(path)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def inputs():
    settings=yaml.safe_load((EXPERIMENT/'config/baseline.yaml').read_text())
    neural=yaml.safe_load((REPO/settings['dataset_config']).read_text())
    return settings,dataset.FrozenRegionPairs(neural)


def source_hashes():
    paths=[*EXPERIMENT.glob('model/*.*'),*EXPERIMENT.glob('scripts/*.py'),
           EXPERIMENT/'config/baseline.yaml',EXPERIMENT/'build/forward.so',
           DATASET_PATH,TRACKER_PATH]
    return {str(p.relative_to(REPO)):sha256(p) for p in sorted(paths)}
