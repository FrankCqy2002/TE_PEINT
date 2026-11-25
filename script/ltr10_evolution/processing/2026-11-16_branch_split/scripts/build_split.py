"""Freeze a single-edge LTR10 holdout and PEINT-style recursive cherry pairs.

The tree and alignment already exist. This workflow never retrains the tree,
changes DNA, or fits a prediction model. Validation is a random sample of
directed development examples; only the outer test branch is sequence-disjoint.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import importlib.metadata
import math
import os
from pathlib import Path
import platform
import sys

import numpy as np
from Bio import Phylo, SeqIO
import torch

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO / 'tests/2026-11-14_ltr10_fragment_model/scripts'))
from common import Config, UnionFind, import_file, read_tsv, save_json, sha256, text_hash, write_tsv
from regions import SpeciesGroupWeighting

legacy = import_file('branch_alignment_helpers', REPO / 'data/ltr10_evolution/processing/2026-11-14_fragment_model/scripts/validate.py')
TreeIndex, AlignmentRow = legacy.TreeIndex, legacy.AlignmentRow


class EdgePartition:
    """Choose a split using size alone; keep an undirected view for rerooting.

The smaller side of every internal edge is a possible test set. The canonical
bitset breaks equally good size ties reproducibly using sorted, frozen tip IDs.
No support, subfamily label, similarity, or model result influences selection.
"""

    def __init__(self, tree, fraction):
        self.index = TreeIndex(tree)
        idx, n = self.index, len(self.index.names)
        self.key = min(idx.splits, key=lambda b: (abs(min(b.bit_count(), n-b.bit_count()) - fraction*n), b))
        self.test_bits = self.key if self.key.bit_count() <= n/2 else self.key ^ idx.full
        self.test_names = {name for i, name in enumerate(idx.names) if self.test_bits >> i & 1}
        # The accepted FastTree has an unrooted, degree-three display root.
        # Every non-root node identifies its edge to the original parent.
        self.child = next(node for node in idx.parent if idx.canonical(idx.bits[node]) == self.key)
        self.parent = idx.parent[self.child]
        self.adjacency = {}
        for node in tree.find_clades():
            self.adjacency[node] = [(child, child.branch_length) for child in node.clades]
            if node in idx.parent:
                self.adjacency[node].append((idx.parent[node], node.branch_length))
        child_is_test = idx.bits[self.child] == self.test_bits
        self.roots = {'test': self.child if child_is_test else self.parent,
                      'development': self.parent if child_is_test else self.child}

    def children(self, node, parent):
        return [(other, length) for other, length in self.adjacency[node] if other is not parent]

    def opposite(self, root):
        return self.parent if root is self.child else self.child

    def cherries(self, fold):
        """PEINT postorder algorithm: pass at most one unmatched leaf upward.

Removing the chosen edge roots each component at an endpoint. At a node,
adjacent unmatched children pair off; a final odd child continues upward.
This gives floor(n/2) unordered pairs, not all nearest-neighbor combinations.
"""
        pairs = []

        def visit(node, parent):
            children = self.children(node, parent)
            if not children:
                assert node.name in self.index.tips
                return node.name, 0.0
            pending = []
            for child, length in children:
                unmatched = visit(child, node)
                if unmatched is not None:
                    pending.append((unmatched[0], unmatched[1] + length))
            for i in range(0, len(pending)-1, 2):
                a, b = pending[i:i+2]
                pairs.append((a[0], b[0], a[1] + b[1]))
            return pending[-1] if len(pending) % 2 else None

        root = self.roots[fold]
        unmatched = visit(root, self.opposite(root))
        return pairs, unmatched[0] if unmatched else None

    def subtree(self, fold):
        """Export the cut component without changing any retained edge length."""
        def visit(node, parent, incoming):
            result = Phylo.BaseTree.Clade(branch_length=incoming, name=node.name)
            result.clades = [visit(child, node, length) for child, length in self.children(node, parent)]
            # Node support labels belong to original edges. Rerooting can move
            # them onto another edge, so subtrees omit support annotations.
            return result
        root = self.roots[fold]
        return Phylo.BaseTree.Tree(root=visit(root, self.opposite(root), 0.0), rooted=False)


class BranchSplitWorkflow:
    """Validate inputs, split, pair, and freeze immutable training manifests."""

    def __init__(self, config):
        self.config = config
        self.settings = config.values['processing']
        self.output = config.output
        self.output.mkdir(parents=True, exist_ok=True)
        self.tree_dir = config.path_for('tree')
        self.copies = {row['copy_id']: row for row in config.copies()}
        self.metadata = {row['tip']: row for row in read_tsv(self.tree_dir / 'tips.tsv')}
        self.copy_tip = {row['copy_id']: tip for tip, row in self.metadata.items()}

    def inputs(self):
        paths = [self.config.path, self.config.path_for('input')/'copies.jsonl',
                 self.config.path_for('input')/'receipt.json', self.tree_dir/'tips.tsv',
                 self.tree_dir/'joint_alignment.fa', self.tree_dir/'selected_tree.nwk',
                 self.config.path_for('previous')/'tips.tsv',
                 self.config.path_for('previous')/'known_grouping_edges.tsv',
                 self.config.path_for('previous')/'containment_edges.tsv']
        paths += [self.tree_dir/f'joint_occ{int(q*100)}.nwk' for q in self.settings['sensitivity_occupancies']]
        return {str(p.relative_to(REPO)): sha256(p) for p in paths}

    def validate_inputs(self):
        assert len(self.copies) == self.settings['expected_copies']
        assert set(self.copy_tip) == set(self.copies)
        assert len(self.metadata) == len(self.copies)
        assert len({row['species'] for row in self.copies.values()}) == self.settings['expected_species']
        receipt = __import__('json').loads((self.config.path_for('input')/'receipt.json').read_text())
        assert sha256(self.config.path_for('input')/'copies.jsonl') == receipt['outputs']['copies.jsonl']
        old = {r['copy_id']: r for r in read_tsv(self.config.path_for('previous')/'tips.tsv')}
        for cid, row in self.copies.items():
            assert set(row['sequence']) <= set('ACGT')
            assert len(row['sequence']) == row['length'] >= 200
            assert '_alt' not in row['chromosome']
            assert text_hash(row['sequence']) == row['sequence_sha256']
            assert row['sequence_sha256'] == self.metadata[self.copy_tip[cid]]['sequence_sha256']
            # Historical grouping edges are reusable only for unchanged DNA.
            assert row['sequence_sha256'] == old[cid]['sequence_sha256']

    def groups(self, assignment):
        """Reuse retained evidence for weights; groups do not veto the tree split."""
        uf = UnionFind(self.copies)
        edge_counts, crossing = Counter(), []
        for filename in ['known_grouping_edges.tsv', 'containment_edges.tsv']:
            for edge in read_tsv(self.config.path_for('previous')/filename):
                a, b = edge['left'], edge['right']
                if a not in self.copies or b not in self.copies:
                    continue
                if filename == 'containment_edges.tsv' and float(edge['identity_upper_bound']) < self.settings['containment_identity_for_weighting'] - 1e-12:
                    continue
                uf.join(a, b)
                reason = edge.get('reason', 'retrieved_95_percent_containment')
                edge_counts[reason] += 1
                if assignment[a] != assignment[b]:
                    crossing.append({'left': a, 'right': b, 'reason': reason,
                                     'reported_containment_similarity': edge.get('identity_upper_bound', '')})
        groups = {cid: 'g_' + text_hash(uf.find(cid))[:16] for cid in self.copies}
        write_tsv(self.output/'cross_branch_grouping_edges.tsv', crossing,
                  ['left', 'right', 'reason', 'reported_containment_similarity'])
        return groups, {'groups': len(set(groups.values())), 'retained_edges': dict(edge_counts),
                        'cross_branch_edges_by_reason': dict(Counter(r['reason'] for r in crossing)),
                        'containment_search_exhaustive': False,
                        'groups_control_outer_split': False}

    def make_rows(self, fold, pairs, aligned, groups):
        rows, audit = [], []
        for a, b, distance in pairs:
            left, right = self.metadata[a]['copy_id'], self.metadata[b]['copy_id']
            region = aligned[a].compare(aligned[b])
            assert math.isfinite(distance) and distance >= 0
            reason = ''
            if region['shared_known_bases'] < self.settings['minimum_shared_known_bases']:
                reason = 'fewer_than_150_shared_known_bases'
            elif distance == 0 and not region['identical_observed_strings']:
                reason = 'zero_distance_different_observed_regions'
            pair_id = text_hash('\n'.join(sorted([left, right])))[:24]
            audit.append({'pair_id': pair_id, 'outer_fold': fold, 'left': left, 'right': right,
                          'distance': distance, 'shared_known_bases': region['shared_known_bases'],
                          'eligible': not bool(reason), 'exclusion_reason': reason})
            if reason:
                continue
            for reverse in [False, True]:
                source, target = (right, left) if reverse else (left, right)
                sx, sy = ('target', 'source') if reverse else ('source', 'target')
                target_length = region[sy+'_end'] - region[sy+'_start']
                rows.append({'pair_id': pair_id, 'direction': int(reverse), 'fold': fold,
                             'source_id': source, 'target_id': target,
                             'source_group': groups[source], 'target_group': groups[target],
                             'source_species': self.copies[source]['species'], 'target_species': self.copies[target]['species'],
                             'source_subfamily': self.copies[source]['subfamily'], 'target_subfamily': self.copies[target]['subfamily'],
                             'source_start': region[sx+'_start'], 'source_end': region[sx+'_end'],
                             'target_start': region[sy+'_start'], 'target_end': region[sy+'_end'],
                             'target_length': target_length, 'target_known_bases': target_length,
                             'distance': distance, 'shared_known_bases': region['shared_known_bases'],
                             'aligned_identity': region['identity'], 'internal_gap_bases': region['internal_gap_bases'],
                             'source_unknown_bases': 0, 'target_unknown_bases': 0,
                             'identical_observed_regions': bool(region['identical_observed_strings'])})
        return rows, audit

    def run(self):
        frozen = self.output/'split_receipt.json'
        if frozen.exists():
            receipt = __import__('json').loads(frozen.read_text())
            assert receipt['input_sha256'] == self.inputs(), 'Frozen input changed; use a new run directory'
            for path, digest in receipt['output_sha256'].items():
                assert sha256(REPO/path) == digest, f'Frozen output changed: {path}'
            for path, digest in receipt['source_sha256'].items():
                assert sha256(REPO/path) == digest, f'Frozen source changed: {path}'
            print('Verified existing frozen split.', flush=True)
            return
        self.validate_inputs()
        input_hashes = self.inputs()
        partition = EdgePartition(Phylo.read(self.tree_dir/'selected_tree.nwk', 'newick'), self.settings['test_fraction'])
        assert set(partition.index.names) == set(self.metadata)
        assignment = {cid: 'test' if tip in partition.test_names else 'development' for cid, tip in self.copy_tip.items()}
        ntest = len(partition.test_names)
        cut = {'total_copies': len(self.copies), 'test_copies': ntest, 'development_copies': len(self.copies)-ntest,
               'test_fraction': ntest/len(self.copies), 'requested_test_fraction': self.settings['test_fraction'],
               'branch_length': partition.child.branch_length, 'SH_local_support': partition.index.edge_support.get(partition.key),
               'test_tip_membership_sha256': text_hash('\n'.join(sorted(partition.test_names))),
               'criterion': 'minimum_absolute_difference_from_target_test_leaf_count',
               'sensitivity': {}}
        for q in self.settings['sensitivity_occupancies']:
            other = TreeIndex(Phylo.read(self.tree_dir/f'joint_occ{int(100*q)}.nwk', 'newick'))
            assert other.names == partition.index.names
            difference = min(min((b ^ partition.test_bits).bit_count(), len(self.copies)-(b ^ partition.test_bits).bit_count()) for b in other.splits)
            cut['sensitivity'][str(q)] = {'exact_branch_retained': other.canonical(partition.test_bits) in other.splits,
                                         'minimum_tip_reassignments_to_any_branch': difference}
        save_json(self.output/'selected_branch.json', cut)
        print(f'Cut chosen: {ntest} test / {len(self.copies)} copies.', flush=True)
        groups, group_audit = self.groups(assignment)
        aligned = {}
        for row in SeqIO.parse(self.tree_dir/'joint_alignment.fa', 'fasta'):
            sequence = str(row.seq).upper()
            assert sequence.replace('-', '') == self.copies[self.metadata[row.id]['copy_id']]['sequence']
            aligned[row.id] = AlignmentRow(sequence)
        assert set(aligned) == set(self.metadata)
        all_rows, cherry_audit, unpaired = {}, [], {}
        for fold in ['development', 'test']:
            pairs, unmatched = partition.cherries(fold)
            count = sum(v == fold for v in assignment.values())
            assert len(pairs) == count//2
            assert len({name for a, b, _ in pairs for name in [a, b]}) == 2*len(pairs)
            all_rows[fold], audit = self.make_rows(fold, pairs, aligned, groups)
            cherry_audit += audit
            unpaired[fold] = self.metadata[unmatched]['copy_id'] if unmatched else None
            Phylo.write(partition.subtree(fold), self.output/f'{fold}_tree.nwk', 'newick', format_branch_length='%1.12g')
        development = all_rows.pop('development')
        train_fraction = 1 - self.settings['validation_fraction_within_development']
        # Literal PEINT policy: PyTorch random_split on directed records.
        # Reverse directions are allowed to straddle train and validation.
        train, validation = torch.utils.data.random_split(development, [train_fraction, 1-train_fraction],
                                                          generator=torch.Generator().manual_seed(self.settings['seed']))
        all_rows['train'], all_rows['validation'] = list(train), list(validation)
        summaries = {}
        for fold in ['train', 'validation', 'test']:
            rows = all_rows[fold]
            for row, weight in zip(rows, SpeciesGroupWeighting.weights(rows)):
                row['fold'], row['evaluation_weight'] = fold, weight
            write_tsv(self.output/f'{fold}_pairs.tsv', rows)
            summaries[fold] = {'directed_examples': len(rows), 'unordered_pairs': len({r['pair_id'] for r in rows}),
                               'unique_source_or_target_copies': len({r[k] for r in rows for k in ['source_id', 'target_id']}),
                               'unique_target_copies': len({r['target_id'] for r in rows}),
                               'target_species': dict(Counter(r['target_species'] for r in rows)),
                               'target_subfamilies': dict(Counter(r['target_subfamily'] for r in rows)),
                               'weight_sum': sum(r['evaluation_weight'] for r in rows)}
        train_pairs = {r['pair_id'] for r in all_rows['train']}
        validation_pairs = {r['pair_id'] for r in all_rows['validation']}
        crossing_reverse = train_pairs & validation_pairs
        pair_by_copy = {r[k]: r for r in cherry_audit for k in ['left', 'right']}
        split_rows = []
        present = {f: {r[k] for r in rows for k in ['source_id', 'target_id']} for f, rows in all_rows.items()}
        for cid in sorted(self.copies):
            cherry = pair_by_copy.get(cid)
            split_rows.append({'copy_id': cid, 'tip': self.copy_tip[cid], 'outer_fold': assignment[cid],
                               'related_group': groups[cid], 'species': self.copies[cid]['species'],
                               'subfamily': self.copies[cid]['subfamily'],
                               'pair_id': cherry['pair_id'] if cherry else '',
                               'pair_status': ('eligible' if cherry['eligible'] else cherry['exclusion_reason']) if cherry else 'odd_leaf_without_partner',
                               'appears_in_optimizer_training': cid in present['train'],
                               'appears_in_validation': cid in present['validation'],
                               'appears_in_test': cid in present['test']})
        write_tsv(self.output/'splits.tsv', split_rows)
        write_tsv(self.output/'cherry_pairs.tsv', cherry_audit)
        composition = []
        for fold in ['development', 'test']:
            for key in ['species', 'subfamily']:
                for label, count in sorted(Counter(self.copies[cid][key] for cid in self.copies if assignment[cid] == fold).items()):
                    composition.append({'outer_fold': fold, 'attribute': key, 'label': label, 'copies': count})
        write_tsv(self.output/'composition.tsv', composition)
        protocol = {'status': 'frozen', 'schema_version': self.config.values['schema_version'], 'branch': cut,
                    'folds': summaries, 'grouping': group_audit, 'unpaired_copy_per_outer_fold': unpaired,
                    'rejected_unordered_pairs_by_reason': dict(Counter(r['exclusion_reason'] for r in cherry_audit if not r['eligible'])),
                    'reverse_pairs_crossing_train_validation': len(crossing_reverse),
                    'shared_train_validation_copies': len(present['train'] & present['validation']),
                    'shared_train_test_copies': len(present['train'] & present['test']),
                    'shared_validation_test_copies': len(present['validation'] & present['test']),
                    'copies_removed_from_database': 0, 'tree_and_alignment_used_all_copies': True,
                    'model_outcomes_used': False, 'models_trained': False,
                    'decisions': self.config.values['decisions']}
        save_json(self.output/'split_audit.json', protocol)
        versions = {'python': platform.python_version(), **{name: importlib.metadata.version(name) for name in ['biopython', 'numpy', 'torch', 'PyYAML', 'edlib']}}
        save_json(self.output/'software_versions.json', versions)
        assert input_hashes == self.inputs(), 'An input changed during the run'
        sources = [Path(__file__), Path(legacy.__file__), REPO/'tests/2026-11-14_ltr10_fragment_model/scripts/common.py',
                   REPO/'tests/2026-11-14_ltr10_fragment_model/scripts/regions.py',
                   REPO/'tests/2026-11-14_ltr10_joint_phylogeny/scripts/audit.py']
        outputs = list(self.output.glob('*.tsv')) + list(self.output.glob('*.nwk')) + [self.output/'selected_branch.json', self.output/'split_audit.json', self.output/'software_versions.json']
        save_json(frozen, {'input_sha256': input_hashes, 'source_sha256': {str(p.relative_to(REPO)): sha256(p) for p in sources},
                          'output_sha256': {str(p.relative_to(REPO)): sha256(p) for p in outputs},
                          'command': [sys.executable, *sys.argv]})
        print({fold: row['directed_examples'] for fold, row in summaries.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    BranchSplitWorkflow(Config(args.config)).run()
