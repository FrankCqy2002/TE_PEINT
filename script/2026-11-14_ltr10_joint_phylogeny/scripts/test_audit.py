"""Independent checks for the unrooted topology/distance audit."""
from io import StringIO
import copy

from Bio import Phylo
import pytest

from audit import TreeIndex


def test_rerooting_does_not_change_splits_or_path_lengths():
    tree = Phylo.read(StringIO('((a:1,b:2):3,(c:2,(d:1,e:2):2):1);'), 'newick')
    before = TreeIndex(copy.deepcopy(tree))
    tree.root_with_outgroup('d')
    after = TreeIndex(tree)
    assert before.splits == after.splits
    for a in before.names:
        for b in before.names:
            assert before.distance(a,b) == pytest.approx(tree.distance(a,b))
            assert after.distance(a,b) == pytest.approx(tree.distance(a,b))


def test_induced_splits_match_biopython_pruning():
    tree = Phylo.read(StringIO('((a:1,b:2):3,(c:2,(d:1,e:2):2):1);'), 'newick')
    subset = ['a','b','c','e']
    induced = TreeIndex(tree, subset)
    pruned = copy.deepcopy(tree)
    pruned.prune('d')
    assert induced.splits == TreeIndex(pruned).splits


def test_changed_topology_and_invalid_length_are_detected():
    left = TreeIndex(Phylo.read(StringIO('((a:1,b:1):1,(c:1,d:1):1);'), 'newick'))
    right = TreeIndex(Phylo.read(StringIO('((a:1,c:1):1,(b:1,d:1):1);'), 'newick'))
    assert left.compare(right)['normalized_RF'] == 1
    with pytest.raises(AssertionError):
        TreeIndex(Phylo.read(StringIO('(a:-1,b:1);'), 'newick'))
