"""Report paired validation and runtime changes after the padding pilot."""
from __future__ import annotations

import copy
import json

import bootstrap
from bootstrap import EXPERIMENT
from common import read_tsv, save_json, sha256, write_tsv


class PaddingPilotComparison:
    """Verify matching inputs/settings before interpreting pilot differences."""

    @staticmethod
    def scientific_model_settings(settings):
        model = copy.deepcopy(settings["model"])
        model.pop("source_padding")
        model["evo2"].pop("padding_mode", None)
        return model

    def run(self):
        # This historical comparison isolates padding at batch size 4. The
        # active workflow can now use another batch size/results directory.
        padded_dir = EXPERIMENT / "results/right_padding"
        baseline_dir = EXPERIMENT / "results/true_length_baseline/results"
        before = json.loads((baseline_dir / "pilot.json").read_text())
        after = json.loads((padded_dir / "pilot.json").read_text())
        for key in ["input_sha256", "validation_indices", "parameter_counts", "target_bases_seen"]:
            if before[key] != after[key]:
                raise ValueError(f"Pilot comparison mismatch: {key}")
        assert before["settings"]["train"] == after["settings"]["train"]
        assert before["settings"]["pilot"] == after["settings"]["pilot"]
        assert self.scientific_model_settings(before["settings"]) == self.scientific_model_settings(after["settings"])
        assert not before["test_used"] and not after["test_used"]
        old_rows = read_tsv(baseline_dir / "pilot_validation_scores.tsv")
        new_rows = read_tsv(padded_dir / "pilot_validation_scores.tsv")
        assert len(old_rows) == len(new_rows)
        paired = []
        for old, new in zip(old_rows, new_rows):
            for key in ["pair_id", "direction", "source_id", "target_id", "target_length", "distance"]:
                assert old[key] == new[key], key
            paired.append({"pair_id": old["pair_id"], "direction": old["direction"],
                           "true_length_bits": float(old["bits_per_base"]),
                           "batch_right_bits": float(new["bits_per_base"]),
                           "bits_change": float(new["bits_per_base"]) - float(old["bits_per_base"])})
        encoding = json.loads((padded_dir / "padding_benchmark.json").read_text())
        result = {"status": "complete", "same_data_sampling_seed_objective_and_decoder": True,
                  "test_used": False, "validation_pairs": len(paired),
                  "true_length_initial_validation": before["initial_validation"],
                  "batch_right_initial_validation": after["initial_validation"],
                  "true_length_final_validation": before["final_validation"],
                  "batch_right_final_validation": after["final_validation"],
                  "balanced_validation_bits_change": after["final_validation"]["balanced_bits_per_base"] - before["final_validation"]["balanced_bits_per_base"],
                  "controlled_frozen_encoder_speedup": encoding["balanced_encoder_speedup"],
                  "true_length_training_bases_per_second": before["target_bases_per_second"],
                  "batch_right_training_bases_per_second": after["target_bases_per_second"],
                  "observed_pilot_throughput_ratio": after["target_bases_per_second"] / before["target_bases_per_second"],
                  "current_reference_workload_hours": after["estimated_reference_workload_hours"],
                  "current_reference_workload_hours_with_margin": after["estimated_reference_workload_hours_with_margin"],
                  "timing_caveat": "The two training pilots ran at different times on a shared GPU; only the interleaved encoder benchmark controls execution order/load closely.",
                  "inference_caveat": "One short pilot is evidence of working optimization, not proof of equivalent convergence or biological validity.",
                  "source_pilot_sha256": {str(p): sha256(p) for p in [baseline_dir / "pilot.json", padded_dir / "pilot.json"]},
                  "run_url": after["run_url"]}
        write_tsv(padded_dir / "paired_padding_validation.tsv", paired)
        save_json(padded_dir / "padding_pilot_comparison.json", result)
        return result


if __name__ == "__main__":
    print(json.dumps(PaddingPilotComparison().run(), indent=2))
