"""Meaningful correctness checks; fixtures are never biological benchmark data."""

import itertools
import math
import random
import numpy as np
import pytest
import torch
from common import ROOT, WorkflowConfig, reverse_complement, seqhash
from preparation import CoordinateMap, BoundaryReviewer
from grouping import GroupedSplitter, TreeBuilder
from model.conditional import (
    ConditionalSequenceModel,
    DNATokenizer,
    conditional_nll,
    PAD,
    BOS,
    EOS,
)
from model.baseline import ConditionalTransducer
from model.borzoi import FrozenBorzoiPrefix
from benchmarking import BlockComparison, GenerationDiagnostics
from boundaries import AutomatedBoundaryReview
from training import BalancedBucketSampler


def test_distance_shuffle_uses_shared_full_test_population(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import benchmarking
    from common import write_table

    monkeypatch.setattr(benchmarking, "ROOT", tmp_path)
    rows = []
    for pair, family, distance in [
        ("a", "C", "0.1"),
        ("b", "C", "0.2"),
        ("c", "F", "0.3"),
        ("d", "F", "0.4"),
    ]:
        for source, target in [("x", "y"), ("y", "x")]:
            rows.append(
                dict(
                    pair_id=pair,
                    subfamily=family,
                    distance=distance,
                    source_id=source,
                    target_id=target,
                )
            )
    write_table(tmp_path / "test_pairs.tsv", rows)
    config = SimpleNamespace(
        output=tmp_path, values={"benchmark": {"bootstrap_seed": 17}}
    )
    mapping = benchmarking.BenchmarkRunner(config).shared_distance_shuffle()
    assert set(mapping) == {"a", "b", "c", "d"}
    assert sorted(mapping.values()) == ["0.1", "0.2", "0.3", "0.4"]
    # A focal-only comparator must use the same mapping built before filtering.
    assert mapping["b"] == "0.3"


@pytest.fixture
def model_config():
    torch.set_num_threads(2)
    return WorkflowConfig(ROOT / "config/benchmark.yaml").values["model"]


def test_coordinate_orientation_and_insertions():
    assert CoordinateMap.genomic(10, 14, "+") == [10, 11, 12, 13]
    assert CoordinateMap.genomic(10, 14, "-") == [13, 12, 11, 10]
    assert reverse_complement("AACG") == "CGTT"
    with pytest.raises(ValueError):
        CoordinateMap.genomic(-1, 4, "+")
    reviewer = BoundaryReviewer({"LTR10C": "AAAACCCC"}, {})
    evidence = reviewer.inspect("LTR10C", "AAAAGGGCCCC")
    assert len(evidence["consensus_map"]) == 11
    assert evidence["inserted_bases"] == 3
    assert evidence["deleted_consensus_bases"] == 0


def test_uncertain_eos_boundaries_excluded():
    assert not BoundaryReviewer.trusted({}, "hash")
    review = {
        key: "True"
        for key in [
            "whole_copy",
            "flanks_reviewed",
            "neighbors_reviewed",
            "assembly_confident",
            "assignment_confident",
            "fully_observed",
        ]
    }
    review.update(sequence_sha256="hash", reviewer="rule", evidence="native flanks")
    assert BoundaryReviewer.trusted(review, "hash")
    assert not BoundaryReviewer.trusted(review, "changed_source")
    review["fully_observed"] = "False"
    assert not BoundaryReviewer.trusted(review, "hash")


def test_connected_leakage_groups_and_determinism():
    rng = random.Random(7)
    rows = []
    for group in range(40):
        for species in ["human", "chimp"]:
            sequence = "".join(rng.choices("ACGT", k=30))
            rows.append(
                dict(
                    copy_id=f"{group}_{species}",
                    orthology_group=f"OG{group}",
                    provirus_id="",
                    sequence=sequence,
                    subfamily="LTR10C" if group % 2 else "LTR10F",
                    species=species,
                )
            )
    rows[0]["sequence"] = rows[2]["sequence"]
    rows[4]["provirus_id"] = rows[6]["provirus_id"] = "virusA"
    splitter = GroupedSplitter(dict(seed=7, fractions=[0.8, 0.1, 0.1]))
    split = splitter.split(rows)
    byid = {r["copy_id"]: r for r in split}
    assert split == splitter.split(rows)
    assert byid["0_human"]["block"] == byid["1_chimp"]["block"]
    assert byid["2_chimp"]["block"] == byid["3_human"]["block"]
    assert len({r["fold"] for r in split}) == 3
    for group in range(40):
        assert byid[f"{group}_human"]["fold"] == byid[f"{group}_chimp"]["fold"]


def test_tree_path_labels_and_invalid_branches():
    tree = TreeBuilder.parse("((a:0.1,b:0.2):0.3,c:0.4);")
    assert tree.distance("a", "b") == pytest.approx(0.3)
    assert tree.distance("a", "c") == pytest.approx(0.8)
    with pytest.raises(ValueError):
        TreeBuilder.parse("(a,b:0.2);")
    with pytest.raises(ValueError):
        TreeBuilder.parse("(a:-0.1,b:0.2);")


def test_causal_pad_eos_and_parameter_count(model_config):
    torch.manual_seed(8)
    model = ConditionalSequenceModel(model_config, False).eval()
    assert model.parameter_counts()["trainable"] < 1500000
    source = torch.tensor([[0, 1, 2, 3, PAD]])
    y = torch.tensor([[BOS, 0, 1, 2]])
    d = torch.tensor([0.1])
    logits = model(source, y, d)
    changed = y.clone()
    changed[0, 3] = 3
    torch.testing.assert_close(
        logits[:, :3], model(source, changed, d)[:, :3], atol=1e-6, rtol=1e-6
    )
    torch.testing.assert_close(logits, model(source[:, :4], y, d), atol=1e-6, rtol=1e-6)
    target = torch.tensor([[0, 1, EOS, PAD]])
    nll, eos, bases = conditional_nll(logits, target)
    expected = (
        -logits.log_softmax(-1)[0, 0, 0]
        - logits.log_softmax(-1)[0, 1, 1]
        - logits.log_softmax(-1)[0, 2, EOS]
    )
    torch.testing.assert_close(nll[0], expected)
    assert bases.item() == 2 and eos.item() > 0
    nll.sum().backward()
    assert torch.isfinite(model.output.weight.grad).all()
    with pytest.raises(ValueError):
        DNATokenizer().encode("ACN")


def test_features_source_only_detached_and_model_budget(model_config):
    model = ConditionalSequenceModel(model_config, True).eval()
    assert model.parameter_counts()["trainable"] < 1500000
    source = torch.tensor([[0, 1, 2, 3]])
    target = torch.tensor([[BOS, 0, 1]])
    features = torch.randn(1, 4, 512, requires_grad=True)
    model(source, target, torch.tensor([0.2]), features).sum().backward()
    assert features.grad is None
    assert model.adapter[0].weight.grad is not None
    with pytest.raises(ValueError):
        model(source, target, torch.tensor([0.2]))


def test_frozen_prefix_and_native_pool_mapping(tmp_path):
    # Random arrays test interfaces only; never label these as Borzoi features.
    path = tmp_path / "fixture.npz"
    rng = np.random.default_rng(4)
    np.savez(
        path,
        kernel=rng.normal(size=(15, 4, 512)).astype("float32"),
        bias=np.zeros(512, dtype="float32"),
    )
    prefix = FrozenBorzoiPrefix(path)
    prefix.train(True)
    assert not prefix.training and not prefix.conv.training
    assert all(not p.requires_grad for p in prefix.parameters())
    x = torch.eye(4)[torch.arange(64) % 4][None]
    out = prefix(x)
    mapped = prefix.source_map(out, 16, 20)
    assert mapped.shape == (1, 20, 512)
    torch.testing.assert_close(mapped[:, 0], out[:, 8])
    torch.testing.assert_close(mapped[:, 1], out[:, 8])
    assert not mapped.requires_grad


def test_baseline_normalization_and_zero_distance():
    model = ConditionalTransducer(insertion_rate=0.1, deletion_rate=0.2)
    for source in ["", "A"]:
        mass = 0
        for length in range(7):
            for letters in itertools.product("ACGT", repeat=length):
                mass += math.exp(model.log_probability(source, "".join(letters), 0.3))
        assert mass == pytest.approx(1, abs=1e-7)
    assert model.log_probability("AC", "AC", 0) == 0
    assert model.log_probability("AC", "A", 0) == -math.inf
    assert np.isfinite(model.log_probability("A" * 600, "A" * 600, 0.01))
    with pytest.raises(ValueError):
        model.fit([dict(fold="test")])


def test_bootstrap_keeps_pair_directions_and_seeds():
    left = []
    right = []
    for seed in [1, 2, 3]:
        for block in ["a", "b", "c"]:
            for source, target in [("x", "y"), ("y", "x")]:
                row = dict(
                    seed=seed,
                    pair_id=block,
                    block=block,
                    source_id=source,
                    target_id=target,
                    distance=0.1,
                    bits_per_base=2.0,
                )
                left.append(row)
                right.append(dict(row, bits_per_base=1.5))
    result = BlockComparison.compare(left, right, 100)
    assert result["delta_bits_per_base"] == 0.5
    assert result["ci95"] == [0.5, 0.5]
    assert result["independent_blocks"] == 3
    with pytest.raises(ValueError):
        BlockComparison.compare(left, right[:-1], 100)


def test_generation_indel_summaries():
    result = GenerationDiagnostics.alignment_summary("AAAACCCC", "AAAAGGGCCCC")
    assert result["insertions"] == [3] and result["deletions"] == []


def test_baseline_sampling_matches_tiny_forward_probability():
    model = ConditionalTransducer(insertion_rate=0.8, deletion_rate=0.7)
    rng = np.random.default_rng(41)
    draws = [model.sample("A", 0.5, rng, 30)[0] for _ in range(12000)]
    for sequence in ["", "A", "C", "AA"]:
        expected = math.exp(model.log_probability("A", sequence, 0.5))
        observed = draws.count(sequence) / len(draws)
        assert observed == pytest.approx(expected, abs=0.015)
    assert model.sample("AC", 0, rng, 10) == ("AC", True)
    assert model.sample("AC", 0, rng, 1) == ("A", False)


def test_mosaic_screen_flags_supported_neighbor_switch():
    alignment = {
        "x": "A" * 512,
        "a": "A" * 256 + "C" * 256,
        "b": "C" * 256 + "A" * 256,
        "c": "G" * 512,
    }
    records = TreeBuilder.mosaic_candidates(alignment, {tip: tip for tip in alignment})
    assert next(r for r in records if r["copy_id"] == "x")[
        "potential_mosaic_alignment_discordance"
    ]
    tied = {tip: "A" * 512 for tip in alignment}
    assert not any(
        r["potential_mosaic_alignment_discordance"]
        for r in TreeBuilder.mosaic_candidates(tied, {t: t for t in tied})
    )


def test_native_context_negative_strand_is_recomputed():
    rng = random.Random(31)
    sequence = "".join(rng.choices("ACGT", k=200))
    oriented = "T" * 32 + sequence + "G" * 32

    class Client:
        def get(self, url):
            if "track=rmsk" in url:
                return {
                    "rmsk": [
                        dict(genoStart=1000, genoEnd=1200, repName="LTR10C", strand="-")
                    ]
                }, "fixture"
            assert "start=968;end=1232" in url
            return {"dna": reverse_complement(oriented)}, "fixture"

    reviewer = AutomatedBoundaryReview.__new__(AutomatedBoundaryReview)
    reviewer.client = Client()
    reviewer.flank = 32
    reviewer.references = {"LTR10C": sequence}
    reviewer.bulk = {}
    row = dict(
        copy_id="copy",
        sequence_sha256=seqhash(sequence),
        sequence=sequence,
        start=1000,
        end=1200,
        chromosome="chr1",
        assembly="fixture",
        strand="-",
        length=200,
        subfamily="LTR10C",
    )
    review, context, reasons = reviewer.review(row)
    assert not reasons and review["whole_copy"]
    assert context["sequence"] == oriented and context["source_offset"] == 32


def test_small_pilot_bucket_represents_all_families():
    class Dataset:
        rows = [
            dict(
                subfamily=f"F{i}",
                block=f"G{i}",
                target_species="human",
                source_id=f"C{i}",
                target_length=100 + i,
            )
            for i in range(8)
        ]
        copies = {f"C{i}": dict(sequence="A" * (100 + i)) for i in range(8)}

        def tokens(self, i):
            return int(self.rows[i]["target_length"]) + 1

    sampler = BalancedBucketSampler(Dataset(), 17, 8)
    assert {sampler.draw() for _ in range(8)} == set(range(8))
