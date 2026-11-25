"""Independently check frozen membership, pairing, coordinates and weighting."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
import sys

import edlib
from Bio import Phylo, SeqIO
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO/'tests/2026-11-14_ltr10_fragment_model/scripts'))
from common import Config, read_tsv, reverse_complement, save_json, sha256
from regions import ObservedPairRegion


class SplitVerifier:
    """Check semantic invariants rather than only successful script exit codes."""

    def __init__(self, config):
        self.config, self.output = config, config.output
        self.results = config.path_for('results')
        self.results.mkdir(parents=True, exist_ok=True)

    def run(self):
        receipt = json.loads((self.output/'split_receipt.json').read_text())
        for section in ['input_sha256', 'output_sha256', 'source_sha256']:
            for path, digest in receipt[section].items():
                assert sha256(REPO/path) == digest, path
        copies = {r['copy_id']: r for r in self.config.copies()}
        splits = {r['copy_id']: r for r in read_tsv(self.output/'splits.tsv')}
        assert len(copies) == len(splits) == 15474
        assert set(copies) == set(splits)
        by_tip = {r['tip']: r['copy_id'] for r in splits.values()}
        full = Phylo.read(self.config.path_for('tree')/'selected_tree.nwk', 'newick')
        # Recompute leaf counts independently; verify the requested membership
        # is one edge and no other edge is closer to the 20% size target.
        descendants = {}
        target = {r['tip'] for r in splits.values() if r['outer_fold'] == 'test'}
        all_tips = set(by_tip)
        errors, matches = [], 0
        for node in full.find_clades(order='postorder'):
            descendants[node] = {node.name} if node.is_terminal() else set().union(*(descendants[c] for c in node.clades))
            if node is not full.root:
                a = descendants[node]
                if 1 < len(a) < len(all_tips)-1:
                    errors.append(abs(min(len(a), len(all_tips)-len(a)) - .2*len(all_tips)))
                matches += (a == target or all_tips-a == target)
        assert matches == 1
        assert abs(len(target)-.2*len(all_tips)) == min(errors)
        cherries = read_tsv(self.output/'cherry_pairs.tsv')
        assert len(cherries) == (len(target)//2 + (len(all_tips)-len(target))//2)
        appearances = Counter(cid for r in cherries for cid in [r['left'], r['right']])
        assert max(appearances.values()) == 1
        assert len(all_tips)-len(appearances) == 2
        # Independently reproduce PEINT's postorder unmatched-leaf rule on the
        # exported subtrees, not the builder's undirected graph or roots.
        for fold in ['development', 'test']:
            subtree = Phylo.read(self.output/f'{fold}_tree.nwk', 'newick')
            assert {n.name for n in subtree.get_terminals()} == {r['tip'] for r in splits.values() if r['outer_fold'] == fold}
            waiting, expected = {}, set()
            for node in subtree.find_clades(order='postorder'):
                if node.is_terminal():
                    waiting[node] = node.name
                    continue
                pending = [waiting[c] for c in node.clades if waiting[c] is not None]
                expected.update(frozenset([by_tip[pending[i]], by_tip[pending[i+1]]]) for i in range(0, len(pending)-1, 2))
                waiting[node] = pending[-1] if len(pending) % 2 else None
            actual = {frozenset([r['left'], r['right']]) for r in cherries if r['outer_fold'] == fold}
            assert expected == actual
        # MAFFT writes lower-case nucleotides; normalize case as the builder does.
        aligned = {r.id: str(r.seq).upper() for r in SeqIO.parse(self.config.path_for('tree')/'joint_alignment.fa', 'fasta')}
        for tip, sequence in aligned.items():
            assert sequence.replace('-', '') == copies[by_tip[tip]]['sequence']
        rows = {f: read_tsv(self.output/f'{f}_pairs.tsv') for f in ['train', 'validation', 'test']}
        manifest = {(r['source_id'], r['target_id']): r for rs in rows.values() for r in rs}
        assert len(manifest) == sum(map(len, rows.values()))
        eligible = [r for r in cherries if r['eligible'] == 'True']
        assert len(manifest) == 2*len(eligible)
        # Check ALL candidate pair regions with an independent character-based
        # implementation, including rejected and zero-distance examples.
        for i, cherry in enumerate(cherries):
            a, b = cherry['left'], cherry['right']
            assert splits[a]['outer_fold'] == splits[b]['outer_fold'] == cherry['outer_fold']
            region = ObservedPairRegion.from_alignment(aligned[splits[a]['tip']], aligned[splits[b]['tip']])
            shared = region.shared_known_bases if region else 0
            assert shared == int(cherry['shared_known_bases'])
            reason = 'fewer_than_150_shared_known_bases' if shared < self.config.values['processing']['minimum_shared_known_bases'] else ''
            if not reason and float(cherry['distance']) == 0 and region.source_sequence != region.target_sequence:
                reason = 'zero_distance_different_observed_regions'
            assert reason == cherry['exclusion_reason']
            if reason:
                assert (a, b) not in manifest and (b, a) not in manifest
                continue
            for reverse in [False, True]:
                source, target_id = (b, a) if reverse else (a, b)
                sx, sy = ('target', 'source') if reverse else ('source', 'target')
                row = manifest[source, target_id]
                for key, prefix in [('source', sx), ('target', sy)]:
                    for endpoint in ['start', 'end']:
                        assert int(row[key+'_'+endpoint]) == getattr(region, prefix+'_'+endpoint)
                assert int(row['target_length']) == int(row['target_end'])-int(row['target_start'])
                assert math.isclose(float(row['aligned_identity']), region.identity, abs_tol=1e-12)
                assert int(row['internal_gap_bases']) == region.internal_gap_bases
            if i and i % 2000 == 0:
                print(f'Independently checked coordinates for {i} candidate pairs.', flush=True)
        # Library path sums independently validate distance labels on a seeded
        # sample, including both exported components and the original tree.
        rng = random.Random(self.config.values['processing']['seed'])
        sampled = rng.sample(cherries, 128)
        subtrees = {f: Phylo.read(self.output/f'{f}_tree.nwk', 'newick') for f in ['development', 'test']}
        for r in sampled:
            a, b = splits[r['left']]['tip'], splits[r['right']]['tip']
            assert math.isclose(full.distance(a, b), float(r['distance']), abs_tol=1e-10)
            assert math.isclose(subtrees[r['outer_fold']].distance(a, b), float(r['distance']), abs_tol=1e-9)
        # Verify literal directed-example random_split membership from the
        # candidate order, seed and 85/15 fractions, independent of saved folds.
        ordered = [(r['left'], r['right']) if direction == 0 else (r['right'], r['left'])
                   for r in eligible if r['outer_fold'] == 'development' for direction in [0, 1]]
        fraction = 1-self.config.values['processing']['validation_fraction_within_development']
        train, validation = torch.utils.data.random_split(ordered, [fraction, 1-fraction],
            generator=torch.Generator().manual_seed(self.config.values['processing']['seed']))
        for f, subset in [('train', train), ('validation', validation)]:
            assert [(r['source_id'], r['target_id']) for r in rows[f]] == list(subset)
        memberships = {f: {r[k] for r in rs for k in ['source_id', 'target_id']} for f, rs in rows.items()}
        assert not memberships['test'] & (memberships['train'] | memberships['validation'])
        for f, rs in rows.items():
            assert math.isclose(sum(float(r['evaluation_weight']) for r in rs), 1, abs_tol=1e-12)
            species = defaultdict(float)
            groups = defaultdict(float)
            for r in rs:
                assert r['fold'] == f
                species[r['target_species']] += float(r['evaluation_weight'])
                groups[r['target_species'], r['target_group']] += float(r['evaluation_weight'])
            assert len(species) == 9
            assert all(math.isclose(w, 1/9, abs_tol=1e-12) for w in species.values())
            for species_name in species:
                values = [w for (name, _), w in groups.items() if name == species_name]
                assert all(math.isclose(w, 1/(9*len(values)), abs_tol=1e-12) for w in values)
        # Recheck the bounded nearest-neighbor implementation using unbounded
        # Edlib searches over every reference for a fixed sample of queries.
        diagnostic_receipt = json.loads((self.results/'diagnostic_receipt.json').read_text())
        for path, digest in diagnostic_receipt['output_sha256'].items():
            assert sha256(REPO/path) == digest, path
        nearest = read_tsv(self.results/'nearest_training_sequence.tsv')
        test_nearest = [r for r in nearest if r['query_population'] == 'test']
        chosen = rng.sample(test_nearest, 8)
        chosen += [max(test_nearest, key=lambda r: float(r['query_normalized_edit_similarity'])),
                   min(test_nearest, key=lambda r: float(r['query_normalized_edit_similarity']))]
        references = [sequence for cid in memberships['train'] for sequence in
                      [copies[cid]['sequence'], reverse_complement(copies[cid]['sequence'])]]
        for row in chosen:
            query = copies[row['copy_id']]['sequence']
            minimum = min(edlib.align(query, sequence, mode='HW', task='distance')['editDistance'] for sequence in references)
            assert minimum == int(row['minimum_edit_distance'])
            assert math.isclose(1-minimum/len(query), float(row['query_normalized_edit_similarity']), abs_tol=1e-12)
        report = {'status': 'passed', 'all_input_source_and_frozen_output_checksums_match': True,
                  'copies_preserved': len(copies), 'single_edge_closest_to_requested_fraction': True,
                  'all_cherry_pairings_independently_reproduced': True,
                  'all_candidate_pair_coordinates_checked': len(cherries),
                  'independent_BioPhylo_distance_checks': len(sampled),
                  'random_validation_membership_reproduced': True,
                  'test_source_and_target_copies_disjoint_from_train_and_validation': True,
                  'equal_species_then_group_weights_verified': True,
                  'unbounded_exhaustive_nearest_sequence_checks': len(chosen),
                  'validation_intentionally_not_sequence_disjoint': True,
                  'command': [sys.executable, *sys.argv], 'script_sha256': sha256(__file__)}
        save_json(self.results/'verification.json', report)
        print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    SplitVerifier(Config(args.config)).run()
