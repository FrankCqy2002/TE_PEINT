"""Biological failure modes for the revised copy curation and split policy."""

import json
import random
from types import SimpleNamespace

import pytest
from common import ROOT, WorkflowConfig, seqhash
from curation import BoundaryEvidence
from grouping import TreeBuilder
from phylogeny_v3 import RelatednessSplitter, TreeDistances


def dna(rng, n):
    return "".join(rng.choices("ACGT", k=n))


def test_cached_tree_paths_match_branch_sums():
    tree = TreeBuilder.parse("((a:0.1,b:0.2):0.3,(c:0.0,d:0.4):0.2);")
    distances = TreeDistances(tree)
    assert distances.distance("a", "b") == pytest.approx(0.3)
    assert distances.distance("a", "c") == pytest.approx(0.6)
    assert distances.distance("a", "a") == 0
    for a in ["a", "b", "c", "d"]:
        for b in ["a", "b", "c", "d"]:
            assert distances.distance(a, b) == pytest.approx(tree.distance(a, b))


def test_internal_deletion_is_not_an_unobserved_end():
    rng = random.Random(145)
    reference = dna(rng, 500)
    observed = reference[:200] + reference[320:]
    settings = WorkflowConfig(ROOT / "config/benchmark.v3.yaml").values["curation"]
    reviewer = BoundaryEvidence(
        {"LTR10C": reference, "competitor": dna(rng, 500)}, settings
    )
    name, evidence, reasons, _ = reviewer.inspect(
        dna(rng, 100) + observed + dna(rng, 100)
    )
    assert name == "LTR10C"
    assert not reasons
    assert evidence["consensus_coverage"] < 0.9
    assert evidence["deleted_consensus_bases"] == 120
    assert evidence["end"] - evidence["start"] == len(observed)


def test_missing_terminal_sequence_is_not_confident_eos():
    rng = random.Random(32)
    reference = dna(rng, 500)
    settings = WorkflowConfig(ROOT / "config/benchmark.v3.yaml").values["curation"]
    reviewer = BoundaryEvidence(
        {"LTR10C": reference, "competitor": dna(rng, 500)}, settings
    )
    _, _, reasons, _ = reviewer.inspect(dna(rng, 100) + reference[80:] + dna(rng, 100))
    assert "local_alignment_does_not_support_termini" in reasons


def test_unknown_consensus_bases_do_not_count_as_mismatches():
    rng = random.Random(22)
    observed = dna(rng, 500)
    reference = observed[:240] + "N" * 20 + observed[260:]
    settings = WorkflowConfig(ROOT / "config/benchmark.v3.yaml").values["curation"]
    reviewer = BoundaryEvidence(
        {"LTR10C": reference, "competitor": dna(rng, 500)}, settings
    )
    _, evidence, reasons, _ = reviewer.inspect(dna(rng, 100) + observed + dna(rng, 100))
    assert evidence["identity"] == 1
    assert not reasons


def test_unlinked_copies_retained_but_near_duplicates_and_contexts_grouped(tmp_path):
    rng = random.Random(52)
    rows = []
    for i in range(40):
        sequence = dna(rng, 250)
        rows.append(
            {
                "copy_id": f"copy{i}",
                "subfamily": "LTR10C",
                "species": "human",
                "assembly": "hg38",
                "chromosome": "chr1",
                "start": i * 10000 + 2000,
                "end": i * 10000 + 2250,
                "sequence": sequence,
                "sequence_sha256": seqhash(sequence),
                "orthology_groups": [],
                "provirus_ids": [],
                "original_ids": [f"annotation{i}"],
                "orthology_group": "",
                "provirus_id": "",
            }
        )
    # Unknown orthology must neither exclude a copy nor join every unknown row.
    rows[1]["sequence"] = (
        rows[0]["sequence"][:100]
        + ("A" if rows[0]["sequence"][100] != "A" else "C")
        + rows[0]["sequence"][101:]
    )
    rows[2]["start"], rows[2]["end"] = 2400, 2650
    for file in ["candidates.jsonl", "copies.jsonl"]:
        (tmp_path / file).write_text("".join(json.dumps(r) + "\n" for r in rows))
    settings = WorkflowConfig(ROOT / "config/benchmark.v3.yaml").values
    config = SimpleNamespace(output=tmp_path, values=settings)
    report = RelatednessSplitter(config).run()
    from common import read_table

    split = {r["copy_id"]: r for r in read_table(tmp_path / "splits.tsv")}
    assert len(split) == 40
    assert split["copy0"]["block"] == split["copy1"]["block"] == split["copy2"]["block"]
    assert len({r["block"] for r in split.values()}) == 38
    assert {r["fold"] for r in split.values()} == {"train", "validation", "test"}
    assert report["edge_counts"]["global_edit_identity_ge_0.98"] >= 1
