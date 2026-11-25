"""Accept fragment uncertainty while still rejecting corrupt tree artifacts."""

from io import StringIO

import pytest
from Bio import Phylo
from common import EXPERIMENT, REPO, Config, import_file, save_json, sha256
from readiness import TrainingReadiness

SOURCE = (
    REPO
    / "data/ltr10_evolution/processing/2026-11-14_fragment_model/scripts/select_tree.py"
)
selected = import_file("selected_tree_checks", SOURCE)


def test_low_support_and_zero_branches_do_not_remove_fragment_tips():
    tree = Phylo.read(StringIO("((fragment:0,whole:0.1)0.01:0.2,other:0.3);"), "newick")
    selected.JointFragmentTree.check_tree(tree, ["fragment", "whole", "other"])
    with pytest.raises(ValueError, match="complete input cohort"):
        selected.JointFragmentTree.check_tree(tree, ["whole", "other"])


@pytest.mark.parametrize("length", [-0.1, float("nan"), float("inf"), None])
def test_accepting_uncertainty_does_not_accept_invalid_branches(length):
    tree = Phylo.read(StringIO("(fragment:0.1,whole:0.2);"), "newick")
    tree.get_terminals()[0].branch_length = length
    with pytest.raises(ValueError, match="Invalid branch length"):
        selected.JointFragmentTree.check_tree(tree, ["fragment", "whole"])


def test_accepted_policy_preserves_failed_diagnostic_and_checks_selected_bytes(
    tmp_path,
):
    config = Config(EXPERIMENT / "config/workflow.yaml")
    config.values["paths"]["processed"] = str(tmp_path)
    artifact = tmp_path / "tree.nwk"
    artifact.write_text("(fragment:0.1,whole:0.2);\n")
    historical = tmp_path / "tree_validation.json"
    save_json(historical, {"status": "not_validated"})
    history_hash = sha256(historical)
    save_json(
        tmp_path / "tree_integrity.json",
        {
            "status": "passed",
            "scope": "artifact_integrity_and_user_accepted_joint_tree_policy",
            "policy": selected.JointFragmentTree.policy,
            "config_sha256": sha256(config.path),
            "source_sha256": {str(SOURCE): sha256(SOURCE)},
            "artifact_sha256": {str(artifact): sha256(artifact)},
            "finite_nonnegative_branches": True,
            "sequence_preservation": True,
            "copies_removed": 0,
            "biological_ground_truth_validated": False,
        },
    )
    gate = TrainingReadiness(config)
    report = gate.report()
    assert not any("tree_validation" in reason for reason in report["blockers"])
    assert report["status"] == "not_ready"  # Other training requirements still apply.
    assert sha256(historical) == history_hash
    artifact.write_text("(fragment:-1,whole:0.2);\n")
    assert any(
        reason.startswith("stale_tree_artifact:")
        for reason in gate.report()["blockers"]
    )
