"""Distinguish repeated targets from exposure as a source in reverse pairs.

This read-only audit does not change the frozen PEINT-style validation split.
DNA comparisons use complete observed copy strings, not cropped target regions.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]


class ValidationOverlapAudit:
    """Count ID, exact-DNA, and directed-pair overlap separately by model role."""

    def __init__(self):
        self.input = REPO/'data/ltr10_evolution/processed/2026-11-16_branch_split'
        self.dna_path = REPO/'data/ltr10_evolution/processed/2026-11-16_no_alt/copies.jsonl'
        self.result = Path(__file__).resolve().parents[1]/'results/validation_overlap_roles.json'

    def run(self):
        copies = {r['copy_id']: r['sequence'] for r in map(json.loads, self.dna_path.read_text().splitlines())}
        rows = {}
        for fold in ['train', 'validation']:
            with (self.input/f'{fold}_pairs.tsv').open() as handle:
                rows[fold] = list(csv.DictReader(handle, delimiter='\t'))
        train, validation = rows['train'], rows['validation']
        source_ids = {r['source_id'] for r in train}
        target_ids = {r['target_id'] for r in train}
        source_dna = {copies[cid] for cid in source_ids}
        target_dna = {copies[cid] for cid in target_ids}
        train_pairs = {(r['source_id'], r['target_id']) for r in train}
        n = len(validation)
        counts = {
            'same_directed_ID_pair_in_training': sum((r['source_id'], r['target_id']) in train_pairs for r in validation),
            'reverse_directed_ID_pair_in_training': sum((r['target_id'], r['source_id']) in train_pairs for r in validation),
            'validation_target_ID_in_training_targets': sum(r['target_id'] in target_ids for r in validation),
            'validation_target_ID_in_training_sources': sum(r['target_id'] in source_ids for r in validation),
            'validation_target_full_DNA_in_training_targets': sum(copies[r['target_id']] in target_dna for r in validation),
            'validation_target_full_DNA_in_training_sources': sum(copies[r['target_id']] in source_dna for r in validation),
            'validation_target_full_DNA_in_either_training_role': sum(copies[r['target_id']] in source_dna | target_dna for r in validation),
        }
        # Conditional on one direction being in validation, its reverse is one
        # of N-1 remaining records, of which n_train are assigned to training.
        expected = len(train)/(len(train)+n-1)
        paths = [self.dna_path, self.input/'train_pairs.tsv', self.input/'validation_pairs.tsv', Path(__file__)]
        result = {
            'training_examples': len(train), 'validation_examples': n,
            'counts': counts, 'fractions_of_validation': {k: v/n for k, v in counts.items()},
            'expected_reverse_overlap_fraction_under_random_directed_split': expected,
            'expected_reverse_overlap_count_under_random_directed_split': n*expected,
            'DNA_comparison_unit': 'complete_observed_copy_string_same_orientation',
            'peint_reference_commit': 'cd145ec50e67f4cc526a8d556c3aca05d55012bd',
            'reference_scope': 'public_implementation_not_measured_overlap_of_authors_training_run',
            'input_and_script_sha256': {str(p.relative_to(REPO)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            'frozen_manifests_modified': False,
        }
        self.result.write_text(json.dumps(result, indent=2)+'\n')
        print(json.dumps(result, indent=2))


if __name__ == '__main__':
    ValidationOverlapAudit().run()
