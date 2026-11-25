"""Resolve TE inputs and saved pre-cleanup paths without rewriting provenance.

TE_REBUILD_ROOT optionally redirects scientific outputs and TE-SCALE processed
matrices to a separate repository-shaped test directory. Copy required cached
results there first; public raw data and frozen alignment inputs stay shared.
"""
from functools import lru_cache
import json
import os
from pathlib import Path

REPO=Path(__file__).resolve().parents[2]

@lru_cache(maxsize=1)
def mapping():
    return json.loads(Path(__file__).with_suffix('.json').read_text())

def canonical(value):
    p=Path(value)
    if not p.is_absolute():p=REPO/p
    p=Path(os.path.normpath(p))
    if not p.is_relative_to(REPO):return p
    rel=p.relative_to(REPO).as_posix();parts=rel.split('/')
    for n in range(len(parts),0,-1):
        key='/'.join(parts[:n])
        if key in mapping():return REPO/mapping()[key]/Path(*parts[n:])
    return p

def resolve(value):
    p=canonical(value)
    rebuild=os.environ.get('TE_REBUILD_ROOT')
    if rebuild and p.is_relative_to(REPO):
        rel=p.relative_to(REPO).as_posix()
        if any(rel==x or rel.startswith(x+'/') for x in (
            'src/te_evolution/ltr10c_evolution/results',
            'src/te_evolution/public_expression',
            'src/te_evolution/chromatin_activity',
            'data/te_scale/processed',
            'data/te_scale/processing/expression_context_means/provenance',
            'data/te_scale/processing/published_significant_results/provenance')):
            return Path(rebuild).resolve()/rel
    return p

def pair_input(value):
    """Read both original TE-relative and new repository-relative hash receipts."""
    p=Path(value)
    if p.is_absolute():return resolve(p)
    candidate=resolve(REPO/p)
    if candidate.is_file():return candidate
    return resolve(REPO/'te_evolution'/p)
