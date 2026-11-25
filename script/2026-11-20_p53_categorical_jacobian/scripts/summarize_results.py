"""Validate saved arrays and export descriptive p53/partner readouts.

This is an illustrative selected panel, not a significance test. Partner motifs
are PWM matches; several overlap p53 or use a less stringent frozen PWM model.
"""
from pathlib import Path
import csv
import json
import math

import numpy as np

EXPERIMENT = Path(__file__).resolve().parents[1]


def table(path, rows):
    with path.open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


class PilotSummary:
    """Summarize only completed, provenance-checked pilot inference."""

    def __init__(self, results):
        self.results = Path(results)

    def run(self):
        summary = json.loads((self.results / "pilot_summary.json").read_text())
        if summary["status"] != "completed":
            raise ValueError("Inference must finish before describing its results")
        rows, partners, checks = [], [], []
        for record in summary["samples"]:
            with np.load(self.results / record["array_file"], allow_pickle=False) as data:
                J, signed = data["sensitivity"], data["signed_observed_bits"]
                n, m = record["source_length"], record["target_length"]
                assert J.shape == signed.shape == (m, n)
                assert np.isfinite(J).all() and 0 <= J.min() <= J.max() <= math.sqrt(2) + 1e-6
                assert np.allclose(J, data["sensitivity_by_alternative"][:m].mean(axis=2), atol=1e-7)
                assert np.allclose(signed, data["signed_bits_by_alternative"].mean(axis=2), atol=1e-7)
                assert np.max(np.abs(data["base_probabilities"].sum(axis=1) - 1)) < 1e-12
                assert np.max(np.abs(data["mean_delta_probability"].sum(axis=-1))) < 1e-6
                source = record["source_p53"]
                target = record["target_p53"]
                source_slice = slice(source["start"], source["end"])
                profile = J[:, source_slice].mean(axis=1)
                signed_profile = signed[:, source_slice].mean(axis=1)
                assert np.allclose(profile, data["p53_effect_profile"], atol=1e-8)
                assert np.allclose(signed_profile, data["p53_signed_profile"], atol=1e-8)
                target_indices = np.arange(m)
                outside = (target_indices < target["start"]) | (target_indices >= target["end"])
                target_relative = (target_indices - target["center"]) * (-1 if target["strand"] == "-" else 1)
                far = np.abs(target_relative) > 30
                far_indices = np.flatnonzero(far)
                peak = far_indices[np.argmax(profile[far])]
                checks.append({"sample_id": record["sample_id"], "saved_array_checks": "passed",
                               **record["numerical_checks"]})
                rows.append({"sample_id": record["sample_id"], "source_species": record["source_species"],
                             "target_species": record["target_species"], "subfamily": record["source_subfamily"],
                             "source_bp": n, "target_bp": m, "distance": record["distance"],
                             "source_substitutions": record["mutation_count"],
                             "seconds": record["seconds"], "reference_joint_bpb": record["reference_joint_bpb"],
                             "p53_to_p53_mean_sensitivity": float(profile[~outside].mean()),
                             "p53_to_outside_mean_sensitivity": float(profile[outside].mean()),
                             "p53_to_over_30bp_mean_sensitivity": float(profile[far].mean()),
                             "strongest_over_30bp_target_offset": int(target_relative[peak]),
                             "strongest_over_30bp_sensitivity": float(profile[peak]),
                             "strongest_over_30bp_signed_bits": float(signed_profile[peak])})
                for hit in record.get("target_partner_hits", []):
                    region = slice(hit["start"], hit["end"])
                    partners.append({"sample_id": record["sample_id"], "target_model": hit["model"],
                                     "target_start": hit["start"], "target_end": hit["end"],
                                     "target_center_relative_to_p53": (hit["center"] - target["center"]) * (-1 if target["strand"] == "-" else 1),
                                     "target_strand": hit["strand"], "motif_score": hit["score"],
                                     "motif_threshold": hit["threshold"],
                                     "overlaps_p53": hit["start"] < target["end"] and hit["end"] > target["start"],
                                     "mean_sensitivity_to_source_p53_substitutions": float(profile[region].mean()),
                                     "mean_signed_bits_to_source_p53_substitutions": float(signed_profile[region].mean())})
        table(self.results / "pilot_pairs.tsv", rows)
        if partners:
            table(self.results / "partner_readouts.tsv", partners)
        (self.results / "array_checks.json").write_text(json.dumps(checks, indent=2) + "\n")
        print(json.dumps({"status": "passed", "pairs": rows, "partner_matches": len(partners)}, indent=2))


if __name__ == "__main__":
    PilotSummary(EXPERIMENT / "results").run()
