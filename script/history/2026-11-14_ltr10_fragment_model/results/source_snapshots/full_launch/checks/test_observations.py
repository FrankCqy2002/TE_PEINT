"""Biologically meaningful invariants for fragments, weights and leakage."""

import numpy as np
import pytest
from common import EXPERIMENT, REPO, Config, import_file
from readiness import TrainingReadiness
from regions import ObservedPairRegion, SpeciesGroupWeighting

prepare = import_file(
    "fragment_preparation_tests",
    REPO
    / "data/ltr10_evolution/processing/2026-11-14_fragment_model/scripts/prepare.py",
)
borzoi = import_file("fragment_borzoi_tests", EXPERIMENT / "model/borzoi.py")


def test_short_fragment_groups_with_containing_longer_record():
    fragment = "ACGTTAGCCGTA" * 20
    longer = "T" * 150 + fragment + "A" * 110
    assert prepare.ContainmentAuditor.containment_identity(fragment, longer) == 1
    assert (
        prepare.ContainmentAuditor.containment_identity(fragment, "C" * len(longer))
        < 0.95
    )


def test_reverse_complement_containment_is_detected():
    from common import reverse_complement

    fragment = "ACGTTAGCCGTA" * 20
    longer = "T" * 100 + reverse_complement(fragment) + "A" * 100
    assert prepare.ContainmentAuditor.containment_identity(fragment, longer) == 1


def test_bounded_edit_search_agrees_with_independent_alignment():
    rng = np.random.default_rng(17)
    for _ in range(30):
        short = "".join(rng.choice(list("ACGT"), size=200))
        changed = list(short)
        for index in rng.choice(200, size=12, replace=False):
            changed[index] = rng.choice(list("ACGTN"))
        longer = "TTAG" + "".join(changed) + "CACAT"
        exact = prepare.ContainmentAuditor.containment_identity(short, longer)
        fast = prepare.ContainmentAuditor.fast_containment_identity(short, longer, 0.95)
        if exact >= 0.95 - 1e-12:
            assert fast == pytest.approx(exact)
        else:
            assert fast is None
    # Equality at the threshold must survive floating-point rounding.
    assert (
        prepare.ContainmentAuditor.fast_containment_identity(
            "A" * 200, "A" * 190 + "C" * 10, 0.95
        )
        == 0.95
    )


def test_terminal_missing_sequence_does_not_become_an_internal_deletion():
    region = ObservedPairRegion.from_alignment("AAAACGTTTT", "---ACGT---")
    assert region.source_sequence == region.target_sequence == "ACGT"
    assert (region.source_start, region.source_end) == (3, 7)
    assert region.source_unscored_terminal_bases == 6
    assert region.internal_gap_bases == 0


def test_internal_insertion_and_unknown_positions_remain_in_native_strings():
    region = ObservedPairRegion.from_alignment("AA-CNGT", "AATC-GT")
    assert region.source_sequence == "AACNGT"
    assert region.target_sequence == "AATCGT"
    assert region.internal_gap_bases == 2
    assert region.source_unknown_bases == 1


def test_nonoverlapping_fragments_do_not_supply_a_shared_region():
    assert ObservedPairRegion.from_alignment("ACGT----", "----TGCA") is None


def test_weights_do_not_favor_species_with_more_copies_or_partners():
    rows = [
        {"target_species": "a", "target_group": "g", "target_id": "x"}
        for _ in range(10)
    ]
    rows += [{"target_species": "b", "target_group": "h", "target_id": "y"}]
    weights = SpeciesGroupWeighting.weights(rows)
    assert sum(weights[:10]) == pytest.approx(0.5)
    assert weights[-1] == pytest.approx(0.5)
    rows += [{"target_species": "a", "target_group": "g", "target_id": "z"}]
    weights = SpeciesGroupWeighting.weights(rows)
    assert sum(weights[:10]) == pytest.approx(0.25)
    assert weights[-1] == pytest.approx(0.25)


def test_padding_and_unknown_DNA_have_different_meanings():
    value, pad = borzoi.LTRConvolutionFeatures.input_array("ACNT")
    assert pad % 64 == 0
    np.testing.assert_array_equal(value[:, :pad], 0)
    np.testing.assert_array_equal(value[:, pad + 4 :], 0)
    np.testing.assert_array_equal(value[0, pad + 2], [0.25] * 4)
    assert value[0, pad, 0] == 1


def test_disabled_training_cannot_start():
    config = Config(EXPERIMENT / "config/workflow.yaml")
    config.values["train"]["enabled"] = False
    gate = TrainingReadiness(config)
    assert "training_disabled_in_config" in gate.report()["blockers"]
    with pytest.raises(RuntimeError, match="Training is blocked"):
        gate.require_ready()


def test_sparse_coordinates_match_direct_fragment_accounting():
    validation = import_file(
        "fragment_validation_tests",
        REPO
        / "data/ltr10_evolution/processing/2026-11-14_fragment_model/scripts/validate.py",
    )
    rng = np.random.default_rng(23)
    for _ in range(40):
        a = "".join(rng.choice(list("ACGTN-"), size=100))
        b = "".join(rng.choice(list("ACGTN-"), size=100))
        reference = ObservedPairRegion.from_alignment(a, b).metadata()
        result = validation.AlignmentRow(a).compare(validation.AlignmentRow(b))
        for field in set(reference) & set(result):
            assert result[field] == pytest.approx(reference[field])


def test_alignment_comparison_uses_native_positions_not_alignment_columns():
    validation = import_file(
        "fragment_alignment_test",
        REPO
        / "data/ltr10_evolution/processing/2026-11-14_fragment_model/scripts/validate.py",
    )
    first = validation.AlignmentRow("AC-GT").matched_coordinates(
        validation.AlignmentRow("A-CGT")
    )
    second = validation.AlignmentRow("--ACGT").matched_coordinates(
        validation.AlignmentRow("--ACGT")
    )
    assert len(first) == 3
    assert len(second) == 4
    assert len(np.intersect1d(first, second)) == 3


def test_split_previews_keep_related_copies_together_and_ignore_family_names():
    module = import_file(
        "fragment_split_test",
        REPO
        / "data/ltr10_evolution/processing/2026-11-14_fragment_model/scripts/split_diagnostics.py",
    )
    workflow = module.SplitDiagnostics(Config(EXPERIMENT / "config/workflow.yaml"))
    rows = {
        str(i): {"species": "a" if i % 2 else "b", "subfamily": "descriptive"}
        for i in range(100)
    }
    groups = {str(i): str(i // 2) for i in range(100)}
    first = workflow.assign(rows, groups)
    for i in range(0, 100, 2):
        assert first[str(i)] == first[str(i + 1)]
    assert set(first.values()) == {"train", "validation", "test"}
    for i, row in enumerate(rows.values()):
        row["subfamily"] = str(i)
    assert first == workflow.assign(rows, groups)
