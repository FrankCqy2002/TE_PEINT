#!/usr/bin/env python3
"""Describe the design-QC subset without changing the frozen primary analysis.

Register the subset using PWM scans only, before inspecting neural scores.
Then filter the already-defined paired contrasts to these same backgrounds.
Passing this screen means no unexpected p53/FOSB threshold-hit identity change
was found; it does not establish biological neutrality or independence.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/ltr10_fosb_paired_matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


HERE = Path(__file__).resolve().parents[1]
RESULTS = HERE / "results"
COLORS = {60: "#167e9a", 90: "#b95826"}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def save_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


class CollateralSensitivity:
    """Freeze motif-audit eligibility before reading any model contrast."""

    def __init__(self, results: Path):
        self.results = results
        self.audit_path = results / "collateral_motif_audit.json"
        self.manifest_path = results / "panel_manifest.jsonl"
        self.registration_path = results / "collateral_sensitivity_protocol.json"
        self.audit = read_json(self.audit_path)
        self.records = [json.loads(line) for line in self.manifest_path.read_text().splitlines() if line.strip()]
        if self.audit["panel_manifest_sha256"] != digest(self.manifest_path):
            raise ValueError("Collateral audit does not match the frozen panel")
        eligible = set(self.audit["backgrounds_without_collateral_threshold_crossings"])
        self.selected = [r for r in self.records if r["panel_id"] in eligible]
        if not self.selected or {r["panel_id"] for r in self.selected} != eligible:
            raise ValueError("Invalid or empty design-QC subset")
        self.fingerprint = {"audit_sha256": digest(self.audit_path), "manifest_sha256": digest(self.manifest_path),
                            "sensitivity_script_sha256": digest(Path(__file__))}

    def registration(self) -> dict:
        return {
            "analysis": "additional design-QC sensitivity; frozen primary analysis remains unchanged",
            "timing": "Defined after collateral PWM design audit and before examination of biological model scores",
            "scores_read_by_registration": False,
            "eligibility": "Retain entire backgrounds with no unexpected p53/FOSB threshold-hit identity changes across any designed context",
            "excluded_expected_events": "Planned focal FOSB relocation and planned overlapping p53-hit losses from p53 disruption, as defined by collateral audit",
            "eligible_panel_ids": [r["panel_id"] for r in self.selected],
            "eligible_sample_ids": [r["sample_id"] for r in self.selected],
            "backgrounds_retained": len(self.selected), "backgrounds_in_full_pilot": len(self.records),
            "contrast": "Use unchanged primary PWM-weakening mutation mean; A=mean(p53 sham penalties)-mean(p53-off penalties); compare A(native)-A(move60/90)",
            "sensitivity": "Also retain unchanged background-swap sensitivity, unadjusted effects, all-mutation and PWM-nonweakening results",
            "aggregation": "Individual backgrounds only; no pooled effect, confidence interval, significance test, or independence claim",
            "limits": "Only the chosen p53/FOSB matrices and thresholds are screened. Subthreshold scores, other motifs, local context, and shared ancestry can still differ. Passing is not biological neutrality.",
            "fingerprint": self.fingerprint,
        }

    def register(self) -> None:
        protocol = self.registration()
        if self.registration_path.exists():
            previous = read_json(self.registration_path)
            expected = {key: value for key, value in previous.items() if key != "registered_utc"}
            if expected != protocol:
                raise ValueError("Refusing to overwrite a changed subset registration")
        else:
            save_json(self.registration_path, dict(protocol, registered_utc=datetime.now(timezone.utc).isoformat()))
        print(json.dumps({"status": "registered_without_model_score_reads",
                          "eligible_panel_ids": protocol["eligible_panel_ids"],
                          "registration_sha256": digest(self.registration_path)}), flush=True)

    def plot(self) -> None:
        if not self.registration_path.exists():
            raise ValueError("Register the score-independent subset before plotting")
        protocol = read_json(self.registration_path)
        expected = self.registration()
        self.display_amendment = None
        if protocol["fingerprint"]["sensitivity_script_sha256"] != self.fingerprint["sensitivity_script_sha256"]:
            # Preserve the original subset registration. Any subsequent figure
            # layout correction must be explicitly recorded against both files.
            amendment_path = self.results / "collateral_sensitivity_display_amendment.json"
            amendment = read_json(amendment_path)
            if (amendment["registered_script_sha256"] != protocol["fingerprint"]["sensitivity_script_sha256"]
                    or amendment["current_script_sha256"] != self.fingerprint["sensitivity_script_sha256"]
                    or amendment["registration_sha256"] != digest(self.registration_path)):
                raise ValueError("Unrecorded change to the registered sensitivity implementation")
            expected["fingerprint"]["sensitivity_script_sha256"] = protocol["fingerprint"]["sensitivity_script_sha256"]
            self.display_amendment = amendment
        if {key: value for key, value in protocol.items() if key != "registered_utc"} != expected:
            raise ValueError("Design-QC subset or script changed after registration")
        source_path = self.results / "spacing_contrasts_by_background.tsv"
        with source_path.open() as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            columns = reader.fieldnames
            rows = list(reader)
        sample_ids = {r["sample_id"] for r in self.selected}
        selected = [r for r in rows if r["sample_id"] in sample_ids]
        if {r["sample_id"] for r in selected} != sample_ids:
            raise ValueError("Primary analysis is missing an eligible background")
        for row in selected:
            for name in list(row):
                if name == "distance" or name.endswith("_bits"):
                    row[name] = float(row[name])
            row["alternative_spacing_bp"] = int(row["alternative_spacing_bp"])
        primary = [r for r in selected if r["mutation_family"] == "motif_weakening"]
        distances = sorted({r["distance"] for r in primary})
        for record in self.selected:
            for offset in (60, 90):
                values = [r for r in primary if r["sample_id"] == record["sample_id"] and r["alternative_spacing_bp"] == offset]
                if sorted(r["distance"] for r in values) != distances:
                    raise ValueError("Missing or duplicated paired spacing/distance score")
        for name, values in (
            ("collateral_qc_spacing_contrasts.tsv", selected),
            ("collateral_qc_high_distance.tsv", [r for r in primary if r["distance"] == distances[-1]]),
        ):
            with (self.results / name).open("w") as handle:
                writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t", lineterminator="\n")
                writer.writeheader()
                writer.writerows(values)
        self.render(primary)
        save_json(self.results / "collateral_sensitivity_receipt.json", {
            "status": "completed", "protocol": protocol,
            "display_only_amendment": self.display_amendment,
            "primary_contrast_table_sha256": digest(source_path),
            "sensitivity_contrast_table_sha256": digest(self.results / "collateral_qc_spacing_contrasts.tsv"),
            "primary_high_distance_results": [r for r in primary if r["distance"] == distances[-1]],
            "interpretation": "Descriptive result for the design-QC subset only; no claim of independent replication, neutrality, or biological conservation.",
        })
        print(json.dumps({"status": "completed", "eligible_panel_ids": protocol["eligible_panel_ids"],
                          "backgrounds": len(self.selected)}), flush=True)

    def render(self, rows: list[dict]) -> None:
        plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                             "axes.spines.right": False, "pdf.fonttype": 42, "figure.facecolor": "white"})
        figure, axes = plt.subplots(1, len(self.selected), figsize=(6*len(self.selected), 5), squeeze=False)
        for axis, record in zip(axes.flat, self.selected):
            for offset in (60, 90):
                chosen = sorted([r for r in rows if r["sample_id"] == record["sample_id"]
                                 and r["alternative_spacing_bp"] == offset], key=lambda r: r["distance"])
                x = [r["distance"] for r in chosen]
                axis.plot(x, [r["total_adjusted_spacing_contrast_bits"] for r in chosen],
                          color=COLORS[offset], marker="o", ms=4, lw=1.6)
                axis.plot(x, [r["total_background_swap_sensitivity_spacing_contrast_bits"] for r in chosen],
                          color=COLORS[offset], ls=":", lw=1.4)
            axis.axhline(0, color=".4", lw=.8)
            axis.set_xscale("log")
            axis.set_title(f"{record['panel_id']} · {record['source_species']}\n{record['source_subfamily']} · {record['exposure_stratum']}", fontsize=10)
            axis.set_xlabel("Evolutionary distance (substitutions per base)")
            axis.grid(alpha=.15)
        axes[0, 0].set_ylabel("Native minus alternative p53-dependent penalty (bits)")
        handles = [Line2D([], [], color=COLORS[offset], lw=1.6, label=f"Native versus +{offset} bp") for offset in (60, 90)]
        handles.append(Line2D([], [], color=".3", ls=":", lw=1.4, label="Background-swap sensitivity"))
        figure.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9)
        figure.suptitle(f"Design-QC sensitivity: {len(self.selected)} of {len(self.records)} backgrounds", fontsize=14, y=.98)
        figure.text(.5, .91, "No unexpected p53/FOSB threshold-hit changes; this does not establish biological neutrality.\n"
                    "PWM-weakening SNPs; positive values favor stronger p53-specific mutation penalty at native spacing.", ha="center", va="top", fontsize=9)
        figure.tight_layout(rect=[0, .09, 1, .82])
        output = HERE / "figures"
        output.mkdir(parents=True, exist_ok=True)
        for extension in ("png", "pdf"):
            figure.savefig(output/f"paired_spacing_collateral_qc_subset.{extension}", dpi=180, bbox_inches="tight")
        plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--register", action="store_true", help="Freeze motif-audit subset without reading neural scores")
    args = parser.parse_args()
    analysis = CollateralSensitivity(args.results)
    analysis.register() if args.register else analysis.plot()
