"""Fail closed on unresolved scientific choices or stale preparation receipts."""

from __future__ import annotations

import argparse
import json
import time

from common import EXPERIMENT, REPO, Config, import_file, save_json, sha256


class TrainingReadiness:
    """A report file's existence cannot authorize an unresolved training run."""

    def __init__(self, config):
        self.config = config

    def report(self):
        values = self.config.values
        decisions = values["decisions"]
        blockers = []
        if decisions["window_length_conditioning"] not in [
            "approved",
            "not_applicable_with_validated_censor_model",
        ]:
            blockers.append("fragment_likelihood_requires_resolution")
        if decisions.get("window_length_conditioning") == "approved" and (
            decisions.get("fragment_objective")
            != "observed_region_given_source_interval_distance_and_target_length"
            or values["model"].get("output_alphabet") != "ACGT"
            or values["model"].get("target_length_encoding") != "log1p_observed_bases"
        ):
            blockers.append("observed_region_objective_contract_mismatch")
        if decisions["no_partner_policy"].startswith("pending"):
            blockers.append("inspect_actual_partner_coverage_before_freezing_pairs")
        budget = decisions.get("compute_budget_gpu_hours")
        if not isinstance(budget, (float, int)) or budget <= 0:
            blockers.append("compute_ceiling_not_selected")
        pilot = decisions.get("pilot_budget_minutes")
        if (
            not isinstance(pilot, (float, int))
            or not 0 < pilot <= 30
            or decisions.get("pilot_budget_bound") != "exclusive"
        ):
            blockers.append("pilot_requires_exclusive_limit_at_most_30_minutes")
        if not decisions.get("numerical_protocol_finalized", False):
            blockers.append("numerical_protocol_not_finalized")
        if not values["train"]["enabled"]:
            blockers.append("training_disabled_in_config")
        for field in [
            "target_token_budget",
            "validation_interval_tokens",
            "pilot_steps",
        ]:
            if (
                not isinstance(values["train"][field], int)
                or values["train"][field] <= 0
            ):
                blockers.append("unset_training_setting:" + field)
        for field in [
            "selected_containment_identity",
            "selected_tree_occupancy",
            "selected_min_shared_bases",
        ]:
            if values["processing"][field] is None:
                blockers.append("unset_preprocessing_setting:" + field)
        if (
            values["processing"].get("distance_stability_policy") != "diagnostic_only"
            and values["processing"]["selected_distance_relative_spread"] is None
        ):
            blockers.append(
                "unset_preprocessing_setting:selected_distance_relative_spread"
            )
        if values["train"]["device"] != "cuda" or values["train"]["allow_cpu_fallback"]:
            blockers.append("require_explicit_GPU_without_silent_CPU_fallback")
        if values["train"]["wandb_mode"] != "online":
            blockers.append("online_WandB_required")
        receipts = {}
        # The user accepted a joint fragment tree despite sensitivity. Check
        # its actual bytes and valid branch lengths without rebranding the
        # previous biological uncertainty as successful validation.
        accepted_joint_tree = (
            decisions.get("tree_policy")
            == "joint_fragment_tree_with_reported_uncertainty"
        )
        for name in [
            "split_audit.json",
            "pair_audit.json",
            "tree_integrity.json" if accepted_joint_tree else "tree_validation.json",
            "model_verification.json",
            "features/receipt.json",
            "features/validation.json",
            "wandb_preflight.json",
        ]:
            path = self.config.output / name
            if not path.exists():
                blockers.append("missing:" + name)
                continue
            receipt = json.loads(path.read_text())
            receipts[name] = sha256(path)
            if receipt.get("status") != "passed":
                blockers.append("not_passed:" + name)
            if name in {
                "model_verification.json",
                "tree_integrity.json",
                "split_audit.json",
                "pair_audit.json",
            }:
                sources = receipt.get("source_sha256", {})
                if not sources:
                    blockers.append(name + ":missing_source_hashes")
                for relative, digest in sources.items():
                    source = REPO / relative
                    if not source.exists() or sha256(source) != digest:
                        blockers.append("stale_source:" + name + ":" + relative)
            if name in {"split_audit.json", "pair_audit.json"}:
                artifacts = receipt.get("artifact_sha256", {})
                if not artifacts or not receipt.get("frozen"):
                    blockers.append("unfrozen_or_missing_artifacts:" + name)
                for relative, digest in artifacts.items():
                    source = REPO / relative
                    if not source.exists() or sha256(source) != digest:
                        blockers.append("stale_data_artifact:" + relative)
            if name == "tree_integrity.json":
                if (
                    receipt.get("policy") != decisions["tree_policy"]
                    or receipt.get("scope")
                    != "artifact_integrity_and_user_accepted_joint_tree_policy"
                    or not receipt.get("finite_nonnegative_branches")
                    or not receipt.get("sequence_preservation")
                    or receipt.get("copies_removed") != 0
                ):
                    blockers.append("joint_tree_integrity_contract_mismatch")
                artifacts = receipt.get("artifact_sha256", {})
                if not artifacts:
                    blockers.append("joint_tree_integrity_missing_artifact_hashes")
                for relative, digest in artifacts.items():
                    source = REPO / relative
                    if not source.exists() or sha256(source) != digest:
                        blockers.append("stale_tree_artifact:" + relative)
            if name == "wandb_preflight.json":
                if (
                    not receipt.get("online_verified")
                    or time.time() - receipt.get("checked_unix", 0) >= 86400
                ):
                    blockers.append("online_WandB_verification_missing_or_expired")
            elif name == "features/validation.json":
                expected = {
                    "manifest_sha256": self.config.output / "features/manifest.json",
                    "input_sha256": self.config.path_for("input") / "copies.jsonl",
                    "cache_receipt_sha256": self.config.output
                    / "features/receipt.json",
                    "numerical_verification_sha256": self.config.output
                    / "features/verification.json",
                }
                for key, source in expected.items():
                    if not source.exists() or receipt.get(key) != sha256(source):
                        blockers.append("stale_feature_artifact:" + key)
                provenance = receipt.get("provenance", {})
                for key, source in {
                    "encoder_sha256": EXPERIMENT / "model/borzoi.py",
                    "tower_sha256": REPO
                    / "test/2026-11-13_ltr10_evolution/model/borzoi_convolution.py",
                    "checkpoint_sha256": self.config.path_for("checkpoint"),
                }.items():
                    if provenance.get(key) != sha256(source):
                        blockers.append("stale_feature_code_or_checkpoint:" + key)
                if provenance.get("native_genomic_context") is not False:
                    blockers.append("LTR_only_feature_provenance_required")
            elif name != "features/receipt.json" and receipt.get(
                "config_sha256"
            ) != sha256(self.config.path):
                blockers.append("stale_configuration:" + name)
        device_receipt = (
            self.config.path_for("results") / "device_staging_verification.json"
        )
        if not device_receipt.exists():
            blockers.append("missing_device_staging_verification")
        else:
            proof = json.loads(device_receipt.read_text())
            receipts["device_staging_verification.json"] = sha256(device_receipt)
            if (
                proof.get("status") != "passed"
                or proof.get("config_sha256") != sha256(self.config.path)
                or not proof.get("exact_input_equality")
                or not proof.get("exact_training_logits_equality")
                or not proof.get("all_model_parameters_unchanged")
                or proof.get("actual_CPU_threads") != values["train"]["cpu_threads"]
            ):
                blockers.append("invalid_device_staging_verification")
            for source, digest in proof.get("source_sha256", {}).items():
                if sha256(source) != digest:
                    blockers.append("stale_device_staging_source:" + source)
            if not proof.get("source_sha256"):
                blockers.append("missing_device_staging_source_hashes")
        return {
            "status": "ready" if not blockers else "not_ready",
            "blockers": blockers,
            "config_sha256": sha256(self.config.path),
            "receipts": receipts,
            "training_started": False,
        }

    def require_ready(self):
        result = self.report()
        if result["status"] != "ready":
            raise RuntimeError("Training is blocked: " + ", ".join(result["blockers"]))
        # The manifest, checkpoint, encoder and complete-cache validation are
        # pinned by report(). VerifiedFeatureStore additionally hashes each
        # payload on its first use, before it reaches the model. Re-reading the
        # entire 9 GB cache here adds I/O without strengthening that guarantee.
        # Current execution settings must still be online and explicitly CUDA.
        tracker_module = import_file(
            "fragment_tracker_at_launch",
            REPO / "test/2026-11-13_ltr10_evolution/scripts/tracking.py",
        )
        tracker = tracker_module.WandbTracker({"mode": "online"}, self.config.output)
        if tracker.mode != "online":
            raise RuntimeError(
                "Online W&B is required; current environment overrides it"
            )
        tracker.require_verified()
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; CPU fallback is prohibited")
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = Config(args.config)
    result = TrainingReadiness(config).report()
    save_json(config.path_for("results") / "readiness.json", result)
    print(json.dumps(result, indent=2))
