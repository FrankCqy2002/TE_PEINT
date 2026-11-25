"""Export concise descriptive findings and verify the completed pilot receipt.

The fully covered interval is used for peak descriptions so those comparisons
do not silently change the contributing cohort. These are descriptive maxima,
not significance tests or an optimization of the final analysis protocol.
"""
from pathlib import Path
import csv
import hashlib
import json

import numpy as np

EXPERIMENT = Path(__file__).resolve().parents[1]
REPO = EXPERIMENT.parents[1]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class PilotDescription:
    def __init__(self, root):
        self.root = Path(root)
        self.results = self.root / "results"

    def run(self):
        inference = json.loads((self.results / "inference_summary.json").read_text())
        panel = json.loads((self.results / "panel_receipt.json").read_text())
        if inference["status"] != "completed" or len(inference["samples"]) != 48:
            raise ValueError("All 48 directional maps must complete")
        if sha256(self.root / "scripts/infer_panel.py") != inference["script_sha256"]:
            raise ValueError("Inference code changed after execution")
        if sha256(self.root / "config/pilot.yaml") != inference["config_sha256"]:
            raise ValueError("Configuration changed after execution")
        if sha256(self.results / "selected_pairs.jsonl") != inference["selection_sha256"]:
            raise ValueError("Selected inputs changed after execution")
        for path, digest in inference["provenance"]["source_hashes"].items():
            if sha256(REPO / path) != digest:
                raise ValueError(f"Trained-model source code changed: {path}")

        with np.load(self.results / "aggregated_maps.npz", allow_pickle=False) as arrays:
            coverage, J, signed = arrays["coverage"], arrays["sensitivity"], arrays["signed_observed_bits"]
            assert np.array_equal(np.isfinite(J), coverage > 0)
            assert np.array_equal(np.isfinite(signed), coverage > 0)
            assert 0 <= coverage.min() <= coverage.max() == 24
        with np.load(self.results / "pair_profiles.npz", allow_pickle=False) as arrays:
            offsets = arrays["target_offsets"]
            valid = np.isfinite(arrays["sensitivity"])
            count = valid.sum(axis=0)
            common = count == 24
            profiles = {key: np.divide(np.where(np.isfinite(arrays[key]), arrays[key], 0).sum(axis=0), count,
                                       out=np.full(count.shape, np.nan), where=count > 0)
                        for key in ("sensitivity", "signed", "background_median", "residual")}
            common_distal = np.flatnonzero(common & (np.abs(offsets) > 30))
            strongest = sorted(common_distal, key=lambda i: profiles["sensitivity"][i], reverse=True)[:10]
            p53 = np.abs(offsets) <= 10
            example_offsets = [int(v) for v in (-100, -81, -80, -35, 0, 35, 80, 100) if v in offsets]
            positions = []
            for value in example_offsets:
                i = int(np.flatnonzero(offsets == value)[0])
                positions.append({"target_offset_bp": value, "pair_count": int(count[i]),
                                  **{key: float(profile[i]) for key, profile in profiles.items()}})
            summary = {"status": "completed_exploratory", "unordered_pairs": 24,
                       "directional_maps": 48, "source_substitutions": inference["total_mutations"],
                       "total_map_minutes": inference["total_map_seconds"] / 60,
                       "peak_gpu_memory_mib_final_process": inference["peak_gpu_memory_mib"],
                       "all_pairs_observed_target_interval": [int(offsets[common].min()), int(offsets[common].max())],
                       "p53_footprint_mean": {key: float(profile[p53].mean()) for key, profile in profiles.items()},
                       "largest_distal_responses_with_all_24_pairs": [
                           {"target_offset_bp": int(offsets[i]), **{key: float(profile[i]) for key, profile in profiles.items()}}
                           for i in strongest],
                       "illustrative_positions": positions,
                       "maximum_batch_vs_single_probability_error": max(s["numerical_checks"]["batch_vs_single_max_abs_probability"] for s in inference["samples"]),
                       "all_numerical_checks_passed": all(s["numerical_checks"]["passed"] for s in inference["samples"]),
                       "source_species_counts": panel["selected_source_species_counts"],
                       "subfamily_pair_counts": panel["selected_unordered_subfamily_pairs"],
                       "protocol_is_final": False,
                       "limitations": ["24-pair distance-stratified exploratory panel",
                                       "Fixed observed target prefixes and distances",
                                       "Mean of source single substitutions, not complete motif knockout",
                                       "Background is unmatched non-p53 row median",
                                       "Predicted target-positive TEAD hits do not measure motif retention"]}
        with (self.results / "partner_spacing.tsv").open() as handle:
            bins = list(csv.DictReader(handle, delimiter="\t"))
        summary["primary_TEAD_spacing_bins"] = [r for r in bins if r["model"] == "TEAD1.H14CORE.0.PSM.A"]
        summary["provenance_check"] = "passed"
        (self.results / "findings.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        print(json.dumps({k: summary[k] for k in ("status", "source_substitutions", "total_map_minutes",
                                                "all_pairs_observed_target_interval", "maximum_batch_vs_single_probability_error",
                                                "p53_footprint_mean", "largest_distal_responses_with_all_24_pairs")}, indent=2))


if __name__ == "__main__":
    PilotDescription(EXPERIMENT).run()
