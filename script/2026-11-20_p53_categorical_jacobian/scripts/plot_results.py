#!/usr/bin/env python3
"""Plot a source-mutation categorical-Jacobian pilot without altering inputs.

The model always receives its original TE-oriented DNA.  Only plotting
coordinates are reoriented to put the selected p53 motif on the positive
strand and its saved center at zero.  Rectangular arrays retain their actual
source/target lengths; no rescaling, interpolation, or imputation is applied.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/ltr10_p53_jacobian_matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
import numpy as np


EXPERIMENT = Path(__file__).resolve().parents[1]
P53_COLOR = "#16c8c3"
PARTNER_COLOR = "#df9c2f"
SPECIES_LABELS = {
    "homo_sapiens": "Human", "pan_troglodytes": "Chimpanzee", "pan_paniscus": "Bonobo",
    "gorilla_gorilla": "Gorilla", "pongo_abelii": "Sumatran orangutan",
    "nomascus_leucogenys": "White-cheeked gibbon", "macaca_mulatta": "Rhesus macaque",
    "macaca_fascicularis": "Crab-eating macaque", "chlorocebus_sabaeus": "Green monkey",
}


@dataclass
class PairMap:
    """One complete result, with a separate plotting coordinate system."""

    metadata: dict
    arrays: dict[str, np.ndarray]
    stem: str

    @classmethod
    def read(cls, metadata_path: Path) -> "PairMap":
        metadata = json.loads(metadata_path.read_text())
        with np.load(metadata_path.with_suffix(".npz"), allow_pickle=False) as bundle:
            arrays = {name: bundle[name] for name in bundle.files}
        result = cls(metadata, arrays, metadata_path.stem)
        result.validate()
        return result

    def length(self, role: str) -> int:
        sequence = self.metadata.get(role)
        return len(sequence) if isinstance(sequence, str) else int(self.metadata[f"{role}_length"])

    def validate(self) -> None:
        shape = (self.length("target"), self.length("source"))
        sensitivity = self.arrays["sensitivity"]
        if sensitivity.shape != shape or not np.isfinite(sensitivity).all() or np.any(sensitivity < 0):
            raise ValueError(f"Invalid sensitivity array for {self.stem}: expected {shape}")
        if "signed_observed_bits" in self.arrays:
            signed = self.arrays["signed_observed_bits"]
            if signed.shape != shape or not np.isfinite(signed).all():
                raise ValueError(f"Invalid signed score array for {self.stem}")
        for role in ("source", "target"):
            motif = self.metadata[f"{role}_p53"]
            if not 0 <= int(motif["start"]) < int(motif["end"]) <= self.length(role):
                raise ValueError(f"p53 is outside the {role} interval for {self.stem}")
            if motif["strand"] not in ("+", "-", 1, -1, "+1", "-1"):
                raise ValueError(f"Unknown p53 strand in {self.stem}: {motif['strand']}")

    def sign(self, role: str) -> int:
        return -1 if self.metadata[f"{role}_p53"]["strand"] in ("-", -1, "-1") else 1

    def coordinates(self, role: str) -> np.ndarray:
        center = float(self.metadata[f"{role}_p53"]["center"])
        return self.sign(role) * (np.arange(self.length(role), dtype=float) - center)

    def motif_limits(self, role: str, motif: dict | None = None) -> tuple[float, float]:
        motif = self.metadata[f"{role}_p53"] if motif is None else motif
        center, sign = float(self.metadata[f"{role}_p53"]["center"]), self.sign(role)
        limits = [sign * (int(motif[key]) - 0.5 - center) for key in ("start", "end")]
        return tuple(sorted(limits))

    def display(self, array_name: str = "sensitivity"):
        source, target = self.coordinates("source"), self.coordinates("target")
        source_order, target_order = np.argsort(source), np.argsort(target)
        values = self.arrays[array_name][np.ix_(target_order, source_order)]
        extent = (source.min() - 0.5, source.max() + 0.5,
                  target.min() - 0.5, target.max() + 0.5)
        return values, extent

    def p53_profile(self, array_name: str) -> np.ndarray:
        motif = self.metadata["source_p53"]
        # Each column is already averaged over its three alternative bases.
        return self.arrays[array_name][:, int(motif["start"]):int(motif["end"])].mean(axis=1)

    def heading(self, index: int) -> str:
        source_name = self.metadata.get("source_species", "source")
        target_name = self.metadata.get("target_species", "target")
        source = SPECIES_LABELS.get(source_name, source_name.replace("_", " "))
        target = SPECIES_LABELS.get(target_name, target_name.replace("_", " "))
        return f"{chr(65 + index)}  {source} → {target}"


class PilotPlotter:
    """Create comparable per-pair maps and preserve numerical plotting QC."""

    def __init__(self, results: Path, output: Path, linear_quantile: float):
        self.results, self.output = results, output
        self.output.mkdir(parents=True, exist_ok=True)
        self.maps = [PairMap.read(path) for path in sorted(results.glob("*.json"))
                     if path.with_suffix(".npz").is_file()]
        if not self.maps:
            raise ValueError(f"No paired result JSON/NPZ files found in {results}")
        if not 0 < linear_quantile <= 1:
            raise ValueError("The color-scale quantile must be in (0, 1]")
        self.linear_quantile = linear_quantile
        values = np.concatenate([pair.arrays["sensitivity"].reshape(-1) for pair in self.maps])
        self.vmax = max(float(np.quantile(values, linear_quantile)), np.finfo(np.float32).eps)
        positive = values[values > 0]
        self.batch_probability_error = max(
            float(pair.metadata.get("numerical_checks", {}).get("batch_vs_single_max_abs_probability", 0))
            for pair in self.maps)
        # An empirical numerical-display safeguard, not a significance cutoff:
        # scale the observed componentwise batch discrepancy to a five-vector
        # norm and allow discrepancies in both compared vectors.
        self.display_noise_floor = max(2 * np.sqrt(5) * self.batch_probability_error, 1e-8)
        self.log_vmin = max(float(np.quantile(positive, 0.01)), self.display_noise_floor) if len(positive) else self.display_noise_floor
        self.log_vmax = max(self.vmax, self.log_vmin * 10)
        self.global_max = float(values.max())
        self.plot_receipt = {
            "source": "Per-source-base mean over the three alternative DNA bases",
            "output": "L2 change in five-way A/C/G/T/END probabilities at observed target DNA positions",
            "linear_color_quantile": linear_quantile,
            "linear_color_max": self.vmax,
            "actual_sensitivity_max": self.global_max,
            "log_color_min": self.log_vmin,
            "log_color_max": self.log_vmax,
            "empirical_batch_max_abs_probability_error": self.batch_probability_error,
            "empirical_numerical_display_floor": self.display_noise_floor,
            "numerical_floor_definition": "2 * sqrt(5) * maximum observed componentwise batch-versus-single probability discrepancy; not a significance cutoff",
            "orientation": "Display only: each axis oriented to its fixed p53 strand; model inputs unchanged",
            "interpolation": "none",
            "terminal_END_prediction_row": "Excluded from DNA maps; shown separately",
            "samples": [{"sample_id": pair.metadata.get("sample_id", pair.stem),
                         "source_length": pair.length("source"),
                         "target_length": pair.length("target"),
                         "source_p53": pair.metadata["source_p53"],
                         "target_p53": pair.metadata["target_p53"],
                         "fraction_above_linear_color_max": float(np.mean(pair.arrays["sensitivity"] > self.vmax))}
                        for pair in self.maps],
        }
        plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                             "axes.titlesize": 11, "axes.labelsize": 10,
                             "figure.facecolor": "white", "savefig.facecolor": "white",
                             "axes.spines.top": False, "axes.spines.right": False,
                             "pdf.fonttype": 42, "ps.fonttype": 42})

    def save(self, figure, stem: str) -> None:
        figure.savefig(self.output / f"{stem}.png", dpi=190, bbox_inches="tight")
        figure.savefig(self.output / f"{stem}.pdf", bbox_inches="tight")
        plt.close(figure)

    @staticmethod
    def annotate_motifs(ax, pair: PairMap) -> None:
        """Mark the fixed motif footprint without changing any matrix values."""
        sx, tx = pair.motif_limits("source"), pair.motif_limits("target")
        ax.axvspan(*sx, ymin=1.008, ymax=1.025, color=P53_COLOR, clip_on=False, linewidth=0)
        ax.axhspan(*tx, xmin=-0.025, xmax=-0.008, color=P53_COLOR, clip_on=False, linewidth=0)
        # These are thresholded motif matches, not assertions of TF binding.
        # The two axes retain their own matches; no partner homology is inferred.
        for motif in pair.metadata.get("source_partner_hits", []):
            ax.axvspan(*pair.motif_limits("source", motif), ymin=1.032, ymax=1.046,
                       color=PARTNER_COLOR, clip_on=False, linewidth=0)
        for motif in pair.metadata.get("target_partner_hits", []):
            ax.axhspan(*pair.motif_limits("target", motif), xmin=-0.046, xmax=-0.032,
                       color=PARTNER_COLOR, clip_on=False, linewidth=0)
        ax.axvline(0, color="white", linestyle=(0, (2, 3)), alpha=0.65, linewidth=0.7)
        ax.axhline(0, color="white", linestyle=(0, (2, 3)), alpha=0.65, linewidth=0.7)

    def heatmaps(self, logarithmic: bool = False) -> None:
        n = len(self.maps)
        figure = plt.figure(figsize=(5.0 * n + 0.8, 6.35))
        grid = figure.add_gridspec(1, n + 1, width_ratios=[1] * n + [0.045],
                                  left=0.065, right=0.96, bottom=0.26, top=0.79, wspace=0.25)
        norm = (LogNorm(self.log_vmin, self.log_vmax, clip=True) if logarithmic
                else Normalize(0, self.vmax, clip=True))
        for index, pair in enumerate(self.maps):
            ax = figure.add_subplot(grid[0, index])
            values, extent = pair.display()
            display = np.maximum(values, self.log_vmin) if logarithmic else values
            rendered = ax.imshow(display, extent=extent, origin="lower", interpolation="none",
                                 aspect="equal", cmap="magma", norm=norm, rasterized=True)
            self.annotate_motifs(ax, pair)
            ax.set_xlabel("Mutated source position\n(bp from source p53 center)")
            if index == 0:
                ax.set_ylabel("Measured target position\n(bp from target p53 center)")
            ax.set_title(pair.heading(index) + "\n" +
                         f"{pair.length('source')} → {pair.length('target')} bp  |  d = {pair.metadata['distance']:.4f}",
                         pad=17, loc="left")
            ax.tick_params(length=3)
        color_ax = figure.add_subplot(grid[0, -1])
        colorbar = figure.colorbar(rendered, cax=color_ax, extend="max")
        colorbar.set_label("Mean change in target probabilities (L2)", labelpad=11)
        scale_name = "logarithmic scale" if logarithmic else "linear scale"
        figure.suptitle("How source mutations change target predictions", x=0.065, ha="left",
                         y=0.975, fontsize=19, fontweight="bold")
        figure.text(0.065, 0.913,
                    f"Held-out pairs • observed target prefixes and evolutionary distance fixed • {scale_name}",
                    fontsize=11, color="#424957")
        figure.text(0.065, 0.115,
                    "Cyan bars: selected p53. Gold bars: predicted TEAD1 matches; "
                    "overlapping calls are not separate motif pairs.", fontsize=10)
        figure.text(0.065, 0.083,
                    "Dashed lines: p53 centers. Axes retain actual nucleotide spacing. "
                    "Sensitivity alone does not establish preferential retention.", fontsize=9, color="#555d69")
        floor_note = f" Log display floor = {self.log_vmin:.3g}; smaller effects are shown at that floor." if logarithmic else ""
        figure.text(0.065, 0.055,
                    f"Shared color maximum = pooled {100 * self.linear_quantile:g}th percentile "
                    f"({self.vmax:.4g}); larger values saturate." + floor_note,
                    fontsize=9, color="#555d69")
        self.save(figure, "pilot_heatmaps_log" if logarithmic else "pilot_heatmaps")

    def profiles(self) -> None:
        n = len(self.maps)
        signed_available = all("signed_observed_bits" in pair.arrays for pair in self.maps)
        columns = 2 if signed_available else 1
        figure, axes = plt.subplots(n, columns, figsize=(7.1 * columns, 2.7 * n + 1.45),
                                    squeeze=False, sharex="col")
        for index, pair in enumerate(self.maps):
            x = pair.coordinates("target")
            order = np.argsort(x)
            for column in range(columns):
                ax = axes[index, column]
                array = "sensitivity" if column == 0 else "signed_observed_bits"
                y = pair.p53_profile(array)
                ax.plot(x[order], y[order], color="#7d2c91" if column == 0 else "#236d91", linewidth=1.1)
                ax.axvspan(*pair.motif_limits("target"), color=P53_COLOR, alpha=0.16)
                for motif in pair.metadata.get("target_partner_hits", []):
                    ax.axvspan(*pair.motif_limits("target", motif), ymin=-0.045, ymax=-0.02,
                               color=PARTNER_COLOR, clip_on=False, linewidth=0)
                ax.axvline(0, color="#4b5563", linestyle="--", linewidth=0.8)
                ax.axhline(0, color="#4b5563", linewidth=0.5)
                ax.grid(axis="y", color="#dddddd", alpha=0.5, linewidth=0.6)
                ax.set_title(pair.heading(index), loc="left", fontsize=10, pad=8)
                ax.set_ylabel("Mean change (L2)" if column == 0 else "Original-source support (bits)")
                if index == n - 1:
                    ax.set_xlabel("Target position (bp from target p53 center)")
        # Match vertical scales within each readout so pair comparisons are fair.
        for column in range(columns):
            lows, highs = zip(*(axes[index, column].get_ylim() for index in range(n)))
            for index in range(n):
                axes[index, column].set_ylim(min(lows), max(highs))
        figure.subplots_adjust(left=0.08, right=0.98, top=0.83, bottom=0.11, wspace=0.23, hspace=0.48)
        figure.suptitle("Where mutations within source p53 have an effect", x=0.08, ha="left",
                         y=0.975, fontsize=18, fontweight="bold")
        figure.text(0.08, 0.925, "Each curve averages all three substitutions at every base of the source p53 footprint.",
                    fontsize=11, color="#424957")
        figure.text(0.08, 0.875, "Sensitivity magnitude", fontweight="bold", fontsize=12)
        if signed_available:
            figure.text(0.575, 0.875, "Direction of support for the observed target base", fontweight="bold", fontsize=12)
        figure.text(0.08, 0.04,
                    "Cyan: target p53. Gold: predicted TEAD1 matches, including overlapping calls. "
                    "Positive signed values mean mutations lower the probability", fontsize=9)
        figure.text(0.08, 0.022,
                    "of the observed target base; negative values mean they raise it. These conditional effects do not by themselves establish retention.",
                    fontsize=9)
        self.save(figure, "pilot_p53_profiles")

    def end_profiles(self) -> None:
        available = [pair for pair in self.maps if "end_effect" in pair.arrays]
        if not available:
            return
        figure, axes = plt.subplots(len(available), 1, figsize=(10.2, 2.0 * len(available) + 1.1),
                                    squeeze=False, sharex=True)
        for index, pair in enumerate(available):
            ax = axes[index, 0]
            x = pair.coordinates("source")
            order = np.argsort(x)
            ax.plot(x[order], pair.arrays["end_effect"][order], color="#5e498c", linewidth=1.0)
            ax.axvspan(*pair.motif_limits("source"), color=P53_COLOR, alpha=0.16)
            ax.set_title(pair.heading(index), loc="left", fontsize=10)
            ax.set_ylabel("Mean change (L2)")
            ax.grid(axis="y", alpha=0.2)
        axes[-1, 0].set_xlabel("Mutated source position (bp from source p53 center)")
        figure.suptitle("Sensitivity of the terminal prediction after the observed target", fontsize=14, y=0.99)
        figure.tight_layout(rect=(0, 0.03, 1, 0.96))
        figure.text(0.08, 0.01, "This row predicts A/C/G/T/END after all observed target bases; it is separate from the DNA-position heatmaps.",
                    fontsize=9)
        self.save(figure, "pilot_terminal_prediction")

    def run(self) -> None:
        self.heatmaps()
        self.heatmaps(logarithmic=True)
        self.profiles()
        self.end_profiles()
        (self.output / "plot_receipt.json").write_text(json.dumps(self.plot_receipt, indent=2) + "\n")
        print(json.dumps({"status": "complete", "pairs": len(self.maps),
                          "figures": str(self.output), "linear_color_max": self.vmax}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=EXPERIMENT / "results")
    parser.add_argument("--output", type=Path, default=EXPERIMENT / "figures")
    parser.add_argument("--linear-quantile", type=float, default=0.995)
    args = parser.parse_args()
    PilotPlotter(args.results, args.output, args.linear_quantile).run()


if __name__ == "__main__":
    main()
