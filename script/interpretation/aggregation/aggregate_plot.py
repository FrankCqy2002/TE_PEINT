#!/usr/bin/env python3
"""Aggregate the exploratory p53 Jacobian pilot while preserving DNA spacing.

Every unordered pair contributes a 50:50 mean of its two prediction directions
only where both cover the requested p53-relative coordinates. Missing fragment
coverage stays missing. Pairs then receive equal weight at each available cell.
Plotting is descriptive: no confidence intervals, significance, or retention
probabilities are inferred from this small panel.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/ltr10_p53_aggregation_matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, TwoSlopeNorm
import numpy as np


EXPERIMENT = Path(__file__).resolve().parents[1]
P53_COLOR = "#0bbeb6"
PRIMARY_TEAD = "TEAD1.H14CORE.0.PSM.A"
SECONDARY_TEAD = "TEAD1.H14CORE.2.S.C"
PLOT_PROTOCOL = {
    "pair_weighting": "Equal unordered-pair weight at each covered coordinate",
    "direction_weighting": "50:50; require both directions to cover each matrix cell/profile position",
    "coordinates": "Actual base offsets from fixed p53 center, oriented by each p53 strand for display only",
    "missing_coverage": "NaN, never zero",
    "p53_background": "Median sensitivity across source bases outside the selected p53 footprint, separately per direction",
    "p53_residual": "Mean source-p53 sensitivity minus non-p53 row median; unmatched descriptive background",
    "spacing_bin_width_bp": 10,
    "spacing_bin_origin_bp": 0,
    "spacing_aggregation": "Average target hits within direction/pair/bin, then available directions within pair/bin, then pairs",
    "spacing_orientation": "Partner motif orientation relative to target p53",
    "spacing_population": "Detected target TEAD1 matches only; not motif loss or retention analysis",
    "confidence_intervals": False,
    "predeclared_diagnostics": ["distance stratum", "prediction direction", "p53 strand in model inputs", "exclude cross-subfamily pair"],
    "heatmap_upper_quantile": 0.995,
    "heatmap_log_lower_positive_quantile": 0.01,
    "heatmap_absolute_log_floor": 1e-8,
    "signed_heatmap_absolute_upper_quantile": 0.995,
    "zoom_window_bp": [-150, 150],
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def write_tsv(path, rows):
    if not rows:
        Path(path).write_text("")
        return
    with Path(path).open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def finite_mean(values, axis=0):
    """A missing-safe mean that does not turn empty coverage into zero."""
    values = np.asarray(values)
    valid = np.isfinite(values)
    total = np.where(valid, values, 0).sum(axis=axis)
    count = valid.sum(axis=axis)
    mean = np.divide(total, count, out=np.full_like(total, np.nan, dtype=float), where=count > 0)
    return mean, count


@dataclass
class DirectionMap:
    """An observed model direction with immutable sequence/motif coordinates."""

    meta: dict
    arrays: dict
    metadata_path: Path

    @classmethod
    def read(cls, path):
        meta = json.loads(path.read_text())
        with np.load(path.with_suffix(".npz"), allow_pickle=False) as data:
            # Keep only arrays needed for aggregation; per-mutation tensors can
            # be large and have already been verified by the inference runner.
            names = ("sensitivity", "signed_observed_bits", "base_probabilities")
            arrays = {name: data[name] for name in names if name in data}
        result = cls(meta, arrays, path)
        result.validate()
        return result

    def length(self, role):
        return len(self.meta[role]) if isinstance(self.meta.get(role), str) else int(self.meta[f"{role}_length"])

    def sign(self, role):
        return -1 if self.meta[f"{role}_p53"]["strand"] in ("-", -1, "-1") else 1

    def coordinates(self, role):
        center = self.meta[f"{role}_p53"]["center"]
        if int(center) != center:
            raise ValueError("This fixed p53 model requires an integer saved center")
        return self.sign(role) * (np.arange(self.length(role), dtype=int) - int(center))

    def validate(self):
        shape = (self.length("target"), self.length("source"))
        for name in ("sensitivity", "signed_observed_bits"):
            if self.arrays[name].shape != shape or not np.isfinite(self.arrays[name]).all():
                raise ValueError(f"Invalid {name}: {self.metadata_path}")
        if self.arrays["sensitivity"].min() < 0:
            raise ValueError("Sensitivity cannot be negative")
        for role in ("source", "target"):
            hit = self.meta[f"{role}_p53"]
            if not 0 <= hit["start"] < hit["end"] <= self.length(role):
                raise ValueError("p53 footprint lies outside observed DNA")
        if "base_probabilities" in self.arrays:
            probs = self.arrays["base_probabilities"]
            if probs.shape != (shape[0] + 1, 5) or not np.allclose(probs.sum(axis=-1), 1, atol=1e-10):
                raise ValueError("Reference five-way probabilities are malformed")

    def profile(self):
        hit = self.meta["source_p53"]
        keep = np.ones(self.length("source"), dtype=bool)
        keep[hit["start"]:hit["end"]] = False
        if not keep.any():
            raise ValueError("No non-p53 source positions for the descriptive background")
        J = self.arrays["sensitivity"].astype(np.float64)
        values = {
            "sensitivity": J[:, hit["start"]:hit["end"]].mean(axis=1),
            "signed": self.arrays["signed_observed_bits"][:, hit["start"]:hit["end"]].astype(np.float64).mean(axis=1),
            "background_median": np.median(J[:, keep], axis=1),
        }
        values["residual"] = values["sensitivity"] - values["background_median"]
        return values


class BidirectionalPair:
    """Average directions at coordinates jointly observed in both inputs."""

    def __init__(self, directions):
        if len(directions) != 2 or len({int(d.meta["direction"]) for d in directions}) != 2:
            raise ValueError("Every unordered pair must have exactly two directions")
        self.directions = sorted(directions, key=lambda d: int(d.meta["direction"]))
        first, second = self.directions
        if first.meta["source_id"] != second.meta["target_id"] or first.meta["target_id"] != second.meta["source_id"]:
            raise ValueError("Directions do not swap the same sequence IDs")
        if first.meta["source"] != second.meta["target"] or first.meta["target"] != second.meta["source"]:
            raise ValueError("Directions do not preserve exactly the same observed crops")
        for role, other in (("source", "target"), ("target", "source")):
            for key in ("start", "end", "center", "strand"):
                if first.meta[f"{role}_p53"][key] != second.meta[f"{other}_p53"][key]:
                    raise ValueError("Reverse direction changed its p53 anchor")
        if first.meta["pair_id"] != second.meta["pair_id"] or not np.isclose(first.meta["distance"], second.meta["distance"]):
            raise ValueError("Pair identity/distance differs by direction")
        self.pair_id = first.meta["pair_id"]
        self.meta = first.meta
        self.u = np.intersect1d(first.coordinates("source"), second.coordinates("source"))
        self.v = np.intersect1d(first.coordinates("target"), second.coordinates("target"))
        self.maps, self.profiles = {}, {}
        for key in ("sensitivity", "signed_observed_bits"):
            values = []
            for direction in self.directions:
                source_indices = self.indices(direction.coordinates("source"), self.u)
                target_indices = self.indices(direction.coordinates("target"), self.v)
                values.append(direction.arrays[key][np.ix_(target_indices, source_indices)].astype(np.float64))
            self.maps[key] = (values[0] + values[1]) / 2
        directional_profiles = []
        for direction in self.directions:
            indices = self.indices(direction.coordinates("target"), self.v)
            directional_profiles.append({k: value[indices] for k, value in direction.profile().items()})
        for key in directional_profiles[0]:
            self.profiles[key] = (directional_profiles[0][key] + directional_profiles[1][key]) / 2
        # Both p53 footprints have identical relative coordinates, so averaging
        # the map's p53 columns must recover the independently computed curve.
        first_p53 = first.meta["source_p53"]
        p53_offsets = first.coordinates("source")[first_p53["start"]:first_p53["end"]]
        columns = self.indices(self.u, p53_offsets)
        if not np.allclose(self.maps["sensitivity"][:, columns].mean(axis=1), self.profiles["sensitivity"], atol=1e-10):
            raise AssertionError("Coordinate aggregation changed the p53 profile")

    @staticmethod
    def indices(coordinates, desired):
        lookup = {int(coordinate): index for index, coordinate in enumerate(coordinates)}
        return np.array([lookup[int(value)] for value in desired], dtype=int)


class PilotAggregator:
    """Save raw aggregates, descriptive summaries and reproducible figures."""

    def __init__(self, maps, results, figures):
        self.maps_dir, self.results, self.figures = Path(maps), Path(results), Path(figures)
        self.results.mkdir(parents=True, exist_ok=True)
        self.figures.mkdir(parents=True, exist_ok=True)
        grouped = defaultdict(list)
        for path in sorted(self.maps_dir.glob("*.json")):
            if path.with_suffix(".npz").is_file():
                direction = DirectionMap.read(path)
                grouped[direction.meta["pair_id"]].append(direction)
        if not grouped:
            raise ValueError("No completed direction maps")
        self.pairs = [BidirectionalPair(values) for _, values in sorted(grouped.items())]
        # Do not quietly publish a partial panel while inference continues.
        selected_path = self.results / "selected_pairs.jsonl"
        if selected_path.exists():
            selected = [json.loads(line) for line in selected_path.read_text().splitlines() if line.strip()]
            expected_ids = {item["sample_id"] for item in selected}
            actual_ids = {d.meta["sample_id"] for pair in self.pairs for d in pair.directions}
            if actual_ids != expected_ids:
                raise ValueError(f"Inference is incomplete: {len(actual_ids)} of {len(expected_ids)} directions")
        self.u = np.arange(min(p.u.min() for p in self.pairs), max(p.u.max() for p in self.pairs) + 1)
        self.v = np.arange(min(p.v.min() for p in self.pairs), max(p.v.max() for p in self.pairs) + 1)
        self.aggregates = self.aggregate(self.pairs)
        self.profile_arrays = {}
        for key in self.pairs[0].profiles:
            values = np.full((len(self.pairs), len(self.v)), np.nan)
            for k, pair in enumerate(self.pairs):
                values[k, pair.v - self.v[0]] = pair.profiles[key]
            self.profile_arrays[key] = values
        plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                             "axes.spines.top": False, "axes.spines.right": False,
                             "figure.facecolor": "white", "savefig.facecolor": "white",
                             "pdf.fonttype": 42, "ps.fonttype": 42})

    def aggregate(self, pairs):
        count = np.zeros((len(self.v), len(self.u)), dtype=np.int32)
        sums = {key: np.zeros(count.shape, dtype=np.float64) for key in ("sensitivity", "signed_observed_bits")}
        for pair in pairs:
            indices = np.ix_(pair.v - self.v[0], pair.u - self.u[0])
            count[indices] += 1
            for key in sums:
                sums[key][indices] += pair.maps[key]
        means = {key: np.divide(total, count, out=np.full_like(total, np.nan), where=count > 0)
                 for key, total in sums.items()}
        return {**means, "coverage": count}

    def savefig(self, fig, stem):
        fig.savefig(self.figures / f"{stem}.png", dpi=180, bbox_inches="tight")
        fig.savefig(self.figures / f"{stem}.pdf", bbox_inches="tight")
        plt.close(fig)

    def save_arrays(self):
        np.savez_compressed(self.results / "aggregated_maps.npz", source_offsets=self.u,
                            target_offsets=self.v, **self.aggregates)
        np.savez_compressed(self.results / "pair_profiles.npz", target_offsets=self.v,
                            pair_ids=np.array([pair.pair_id for pair in self.pairs]), **self.profile_arrays)
        rows = []
        means = {key: finite_mean(value)[0] for key, value in self.profile_arrays.items()}
        counts = np.isfinite(self.profile_arrays["sensitivity"]).sum(axis=0)
        for index, offset in enumerate(self.v):
            if counts[index]:
                rows.append({"target_offset_bp": int(offset), "pair_count": int(counts[index]),
                             **{key: float(value[index]) for key, value in means.items()}})
        write_tsv(self.results / "aggregate_profiles.tsv", rows)
        pair_rows = []
        for pair in self.pairs:
            p53 = np.abs(pair.v) <= 10
            distant = (np.abs(pair.v) > 30) & (np.abs(pair.v) <= 150)
            pair_rows.append({"pair_id": pair.pair_id, "block_id": pair.meta.get("block_id", "not_recorded"),
                              "distance": pair.meta["distance"], "distance_stratum": pair.meta.get("distance_stratum", "not_recorded"),
                              "minimum_offset": int(pair.v.min()), "maximum_offset": int(pair.v.max()),
                              "p53_to_p53_mean": float(pair.profiles["sensitivity"][p53].mean()),
                              "p53_to_31_150bp_mean": float(pair.profiles["sensitivity"][distant].mean()),
                              "background_31_150bp_median_mean": float(pair.profiles["background_median"][distant].mean()),
                              "residual_31_150bp_mean": float(pair.profiles["residual"][distant].mean())})
        write_tsv(self.results / "pair_summary.tsv", pair_rows)

    def plot_maps(self, zoom=False):
        J, signed, coverage = (self.aggregates[k] for k in ("sensitivity", "signed_observed_bits", "coverage"))
        positive = J[np.isfinite(J) & (J > 0)]
        jlow = max(float(np.quantile(positive, 0.01)), 1e-8)
        jhigh = max(float(np.quantile(positive, 0.995)), jlow * 10)
        shigh = max(float(np.nanquantile(np.abs(signed), 0.995)), 1e-6)
        fig, axes = plt.subplots(1, 3, figsize=(15.8, 6.1))
        extent = (self.u[0] - .5, self.u[-1] + .5, self.v[0] - .5, self.v[-1] + .5)
        cmap_j, cmap_s = plt.get_cmap("magma").copy(), plt.get_cmap("RdBu_r").copy()
        cmap_j.set_bad("#e7e9ec"); cmap_s.set_bad("#e7e9ec")
        panels = [(J, cmap_j, LogNorm(jlow, jhigh, clip=True), "Mean sensitivity", "Five-way probability change (L2)"),
                  (signed, cmap_s, TwoSlopeNorm(vmin=-shigh, vcenter=0, vmax=shigh), "Signed support", "Original-source support (bits)"),
                  (coverage, "viridis", None, "Coverage", "Distinct unordered pairs")]
        for ax, (values, cmap, norm, title, label) in zip(axes, panels):
            rendered = ax.imshow(values, origin="lower", extent=extent, interpolation="none", aspect="equal", cmap=cmap, norm=norm)
            ax.axhline(0, color=P53_COLOR, linewidth=.7, linestyle="--")
            ax.axvline(0, color=P53_COLOR, linewidth=.7, linestyle="--")
            ax.set_title(title, loc="left", weight="bold", fontsize=13)
            ax.set_xlabel("Mutated source position\n(bp from p53 center)")
            if zoom:
                ax.set_xlim(-150, 150); ax.set_ylim(-150, 150)
            fig.colorbar(rendered, ax=ax, fraction=.046, pad=.025, extend="both" if norm is not None else "neither").set_label(label)
        axes[0].set_ylabel("Measured target position\n(bp from p53 center)")
        fig.suptitle(f"Exploratory aggregate: {len(self.pairs)} LTR10 pairs, both prediction directions", x=.055, ha="left", y=.98, fontsize=17, weight="bold")
        fig.text(.055, .91, "Average directions within each pair, then average pairs at each observed coordinate. Cyan lines mark p53 centers.", fontsize=10, color="#485160")
        fig.text(.055, .065, "Gray effect-map cells = no shared coverage. No resizing or interpolation. Effects are conditional on observed target prefixes.", fontsize=9, color="#485160")
        fig.text(.055, .033, f"Display only: sensitivity logarithmic {jlow:.2g}–{jhigh:.3g}; signed scale ±{shigh:.3g} bits. Values outside display limits saturate.", fontsize=9, color="#485160")
        fig.subplots_adjust(left=.055, right=.97, top=.82, bottom=.22, wspace=.3)
        self.savefig(fig, "aggregate_p53_zoom" if zoom else "aggregate_heatmaps")
        return {"sensitivity_color_min": jlow, "sensitivity_color_max": jhigh, "signed_color_abs_max": shigh,
                "actual_sensitivity_max": float(np.nanmax(J)), "actual_signed_abs_max": float(np.nanmax(np.abs(signed)))}

    def plot_profiles(self, zoom=False):
        mean, counts = finite_mean(self.profile_arrays["sensitivity"])
        median, _ = finite_mean(self.profile_arrays["background_median"])
        residual, _ = finite_mean(self.profile_arrays["residual"])
        signed, _ = finite_mean(self.profile_arrays["signed"])
        fig, axes = plt.subplots(4, 1, figsize=(12.8, 10.4), sharex=True,
                                 gridspec_kw={"height_ratios": [2.2, 1.7, 1.7, .8]})
        for key, ax in (("sensitivity", axes[0]), ("residual", axes[1]), ("signed", axes[2])):
            for profile in self.profile_arrays[key]:
                ax.plot(self.v, profile, color="#9198a1", alpha=.17, linewidth=.65)
            ax.axvspan(-10.5, 10.5, color=P53_COLOR, alpha=.15)
            ax.axhline(0, color="#5a6470", linewidth=.6)
        axes[0].plot(self.v, mean, color="#7439a5", linewidth=1.6, label="Source-p53 substitutions")
        axes[0].plot(self.v, median, color="#bf782e", linewidth=1.4, label="Median outside selected p53 site (unmatched)")
        axes[0].set_ylabel("Mean sensitivity (L2)"); axes[0].legend(loc="upper left", fontsize=9)
        axes[1].plot(self.v, residual, color="#4b2f83", linewidth=1.5)
        axes[1].set_ylabel("p53 minus outside-site\nmedian (L2 difference)")
        axes[2].plot(self.v, signed, color="#176f97", linewidth=1.5)
        axes[2].set_ylabel("Signed observed-base\nsupport (bits)")
        axes[3].fill_between(self.v, counts, step="mid", color="#1d9a94", alpha=.6)
        axes[3].set_ylabel("Pair count"); axes[3].set_xlabel("Target position (actual bp from target p53 center)")
        axes[3].set_ylim(0, len(self.pairs) + 1)
        if zoom:
            axes[3].set_xlim(-150, 150)
        fig.suptitle("Where source-p53 substitutions affect target predictions", x=.075, ha="left", y=.99, fontsize=17, weight="bold")
        fig.text(.075, .946, "Bold curves: equal-pair means. Faint curves: individual bidirectional pairs. Cyan: target p53 footprint.", fontsize=10, color="#485160")
        fig.text(.075, .025, "Row median is an unmatched descriptive background, not a biological control. Positive signed values favor the original source.\nNo confidence intervals or selection/retention claims; edge coverage changes the contributing set of pairs.", fontsize=9, color="#485160")
        fig.subplots_adjust(left=.105, right=.98, top=.90, bottom=.115, hspace=.17)
        self.savefig(fig, "aggregate_p53_profiles_zoom" if zoom else "aggregate_p53_profiles")

    def plot_strata(self):
        strata = sorted({str(pair.meta.get("distance_stratum", "unknown")) for pair in self.pairs})
        fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharex=True)
        colors = ["#2e6f9e", "#2b9b82", "#b18424", "#a44872"]
        diagnostics = []
        for color, stratum in zip(colors, strata):
            chosen = [i for i, p in enumerate(self.pairs) if str(p.meta.get("distance_stratum", "unknown")) == stratum]
            distances = [self.pairs[i].meta["distance"] for i in chosen]
            label = f"{stratum}: n={len(chosen)}, d={min(distances):.3g}–{max(distances):.3g}"
            for row, key in enumerate(("sensitivity", "signed")):
                value, _ = finite_mean(self.profile_arrays[key][chosen])
                axes[row, 0].plot(self.v, value, color=color, linewidth=1.2, label=label)
            ag = self.aggregate([self.pairs[i] for i in chosen])
            safe = stratum.replace("/", "_").replace(" ", "_")
            np.savez_compressed(self.results / f"aggregate_distance_{safe}.npz", source_offsets=self.u, target_offsets=self.v, **ag)
        for direction_index, color in enumerate(("#2e6f9e", "#bd792e")):
            values = {key: np.full((len(self.pairs), len(self.v)), np.nan) for key in ("sensitivity", "signed")}
            for k, pair in enumerate(self.pairs):
                direction = pair.directions[direction_index]
                profile = direction.profile()
                ids = BidirectionalPair.indices(direction.coordinates("target"), pair.v)
                for key in values:
                    values[key][k, pair.v - self.v[0]] = profile[key][ids]
                diagnostics.append({"pair_id": pair.pair_id, "direction": direction.meta["direction"],
                                    "source_p53_strand": direction.meta["source_p53"]["strand"],
                                    "distance_stratum": pair.meta.get("distance_stratum", "unknown"),
                                    "distance": pair.meta["distance"],
                                    "source_species": direction.meta["source_species"], "target_species": direction.meta["target_species"],
                                    "common_position_mean_sensitivity": float(profile["sensitivity"][ids].mean()),
                                    "common_position_mean_signed_bits": float(profile["signed"][ids].mean())})
            for row, key in enumerate(("sensitivity", "signed")):
                mean, _ = finite_mean(values[key])
                axes[row, 1].plot(self.v, mean, color=color, linewidth=1.3,
                                  label="Canonical manifest direction" if direction_index == 0 else "Reverse direction")
        axes[0, 0].set_title("Evolutionary-distance strata", loc="left", weight="bold")
        axes[0, 1].set_title("Prediction direction", loc="left", weight="bold")
        for row in range(2):
            for col in range(2):
                ax = axes[row, col]
                ax.axvspan(-10.5, 10.5, color=P53_COLOR, alpha=.13)
                ax.axhline(0, color="#89919b", linewidth=.6)
                ax.set_ylabel("Sensitivity (L2)" if row == 0 else "Signed support (bits)")
                if row == 1:
                    ax.set_xlabel("Target bp from p53 center")
        axes[0, 0].legend(fontsize=8); axes[0, 1].legend(fontsize=8)
        fig.suptitle("Exploratory checks: distance and reading direction", x=.07, ha="left", y=.985, fontsize=17, weight="bold")
        fig.text(.07, .025, "Different distance strata also contain different sequences. Direction labels are bookkeeping, not ancestor–descendant labels.\nAll curves retain actual tree distances and observed target prefixes; no division by distance is applied.", fontsize=9, color="#485160")
        fig.subplots_adjust(left=.07, right=.98, top=.91, bottom=.13, hspace=.22, wspace=.22)
        self.savefig(fig, "aggregate_distance_direction")
        write_tsv(self.results / "directional_diagnostics.tsv", diagnostics)

    def plot_strand_family(self):
        """Expose reading-order differences and the one cross-family example."""
        fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharex=True)
        rows = []
        grouping = [
            [("p53 + in model input", [i for i, p in enumerate(self.pairs) if p.directions[0].sign("source") == 1], "#2b7d97"),
             ("p53 − in model input", [i for i, p in enumerate(self.pairs) if p.directions[0].sign("source") == -1], "#ab547f")],
            [("All selected pairs", list(range(len(self.pairs))), "#444d5c"),
             ("LTR10F–LTR10F only", [i for i, p in enumerate(self.pairs)
                                    if p.meta["source_subfamily"] == p.meta["target_subfamily"] == "LTR10F"], "#339b78")]
        ]
        for col, groups in enumerate(grouping):
            for label, chosen, color in groups:
                if not chosen:
                    continue
                for row, key in enumerate(("sensitivity", "signed")):
                    mean, count = finite_mean(self.profile_arrays[key][chosen])
                    axes[row, col].plot(self.v, mean, color=color, linewidth=1.4,
                                       label=f"{label} (n={len(chosen)})",
                                       linestyle="--" if col == 1 and "only" in label else "-")
                    for i, offset in enumerate(self.v):
                        if count[i]:
                            rows.append({"group": label, "metric": key, "target_offset_bp": int(offset),
                                         "pair_count": int(count[i]), "mean": float(mean[i])})
        axes[0, 0].set_title("p53 strand and decoder reading order", loc="left", weight="bold")
        axes[0, 1].set_title("Cross-subfamily sensitivity check", loc="left", weight="bold")
        for row in range(2):
            for col in range(2):
                ax = axes[row, col]
                ax.axvspan(-10.5, 10.5, color=P53_COLOR, alpha=.13)
                ax.axhline(0, color="#89919b", linewidth=.6)
                ax.set_ylabel("Sensitivity (L2)" if row == 0 else "Signed support (bits)")
                if row == 1:
                    ax.set_xlabel("Target bp from p53 center")
        axes[0, 0].legend(fontsize=9); axes[0, 1].legend(fontsize=9)
        fig.suptitle("Exploratory checks: p53 strand and subfamily composition", x=.07, ha="left", y=.985, fontsize=17, weight="bold")
        fig.text(.07, .025, "Coordinates are oriented to p53 only for display; the model keeps its trained TE orientation. Therefore upstream/downstream\nrelative to p53 can correspond to different positions in the decoder's reading order. Differences also reflect sequence composition.", fontsize=9, color="#485160")
        fig.subplots_adjust(left=.07, right=.98, top=.91, bottom=.13, hspace=.22, wspace=.22)
        self.savefig(fig, "aggregate_strand_subfamily")
        write_tsv(self.results / "strand_subfamily_profiles.tsv", rows)

    def partner_summary(self):
        """Keep motif models/orientations separate and avoid hit-count weighting."""
        hits = []
        for pair in self.pairs:
            for direction in pair.directions:
                profiles = direction.profile()
                p53 = direction.meta["target_p53"]
                for hit in direction.meta.get("target_partner_hits", []):
                    # Overlap is biologically distinct from a separate partner.
                    overlap = hit["start"] < p53["end"] and hit["end"] > p53["start"]
                    spacing = (hit["center"] - p53["center"]) * direction.sign("target")
                    relative_strand = "+" if hit["strand"] == p53["strand"] else "-"
                    segment = slice(hit["start"], hit["end"])
                    hits.append({"pair_id": pair.pair_id, "sample_id": direction.meta["sample_id"],
                                 "direction": direction.meta["direction"], "block_id": pair.meta.get("block_id", "not_recorded"),
                                 "model": hit["model"], "relative_strand": relative_strand,
                                 "spacing_bp": int(spacing), "bin_start_bp": int(np.floor(spacing / 10) * 10),
                                 "start": hit["start"], "end": hit["end"], "score": hit["score"],
                                 "threshold": hit["threshold"], "overlaps_p53": overlap,
                                 **{key: float(value[segment].mean()) for key, value in profiles.items()}})
        write_tsv(self.results / "partner_hits.tsv", hits)
        # First average multiple hits in the same direction/pair/bin. Overlapping
        # p53 hits remain in the audit but are excluded from partner-spacing plots.
        grouped = defaultdict(list)
        for hit in hits:
            if not hit["overlaps_p53"]:
                grouped[(hit["pair_id"], hit["direction"], hit["model"], hit["relative_strand"], hit["bin_start_bp"])].append(hit)
        direction_rows = []
        for (pair_id, direction, model, strand, bin_start), records in sorted(grouped.items()):
            direction_rows.append({"pair_id": pair_id, "direction": direction, "model": model,
                                   "relative_strand": strand, "bin_start_bp": bin_start,
                                   "hit_count": len(records), **{key: float(np.mean([r[key] for r in records]))
                                       for key in ("sensitivity", "signed", "background_median", "residual")}})
        pair_groups = defaultdict(list)
        for row in direction_rows:
            pair_groups[(row["pair_id"], row["model"], row["relative_strand"], row["bin_start_bp"])].append(row)
        pair_rows = []
        for (pair_id, model, strand, bin_start), records in sorted(pair_groups.items()):
            pair_rows.append({"pair_id": pair_id, "model": model, "relative_strand": strand,
                              "bin_start_bp": bin_start, "direction_count": len(records),
                              "hit_count": sum(r["hit_count"] for r in records),
                              **{key: float(np.mean([r[key] for r in records])) for key in
                                 ("sensitivity", "signed", "background_median", "residual")}})
        write_tsv(self.results / "partner_pair_bins.tsv", pair_rows)
        population_groups = defaultdict(list)
        for row in pair_rows:
            population_groups[(row["model"], row["relative_strand"], row["bin_start_bp"])].append(row)
        bins = []
        for (model, strand, bin_start), records in sorted(population_groups.items()):
            bins.append({"model": model, "relative_strand": strand, "bin_start_bp": bin_start,
                         "bin_end_exclusive_bp": bin_start + 10, "pair_count": len(records),
                         "both_direction_pair_count": sum(r["direction_count"] == 2 for r in records),
                         **{key: float(np.mean([r[key] for r in records])) for key in
                            ("sensitivity", "signed", "background_median", "residual")}})
        write_tsv(self.results / "partner_spacing.tsv", bins)
        self.plot_partners(pair_rows, bins)
        return {"target_hit_count": len(hits), "p53_overlapping_hits_excluded_from_spacing": sum(h["overlaps_p53"] for h in hits),
                "nonoverlapping_pair_model_orientation_bins": len(pair_rows), "spacing_bin_count": len(bins),
                "minimum_pairs_per_populated_bin": min((b["pair_count"] for b in bins), default=0),
                "maximum_pairs_per_populated_bin": max((b["pair_count"] for b in bins), default=0)}

    def plot_partners(self, pairs, bins):
        models = [model for model in (PRIMARY_TEAD, SECONDARY_TEAD) if any(row["model"] == model for row in bins)]
        if not models:
            return
        fig, axes = plt.subplots(len(models), 3, figsize=(15.4, 4.1 * len(models)), squeeze=False, sharex=True)
        colors = {"+": "#2a7e9a", "-": "#b46835"}
        for r, model in enumerate(models):
            for strand, color in colors.items():
                current_pairs = [p for p in pairs if p["model"] == model and p["relative_strand"] == strand]
                current_bins = [b for b in bins if b["model"] == model and b["relative_strand"] == strand]
                for col, key in enumerate(("sensitivity", "signed")):
                    axes[r, col].scatter([p["bin_start_bp"] + 5 for p in current_pairs], [p[key] for p in current_pairs],
                                         s=13, alpha=.20, color=color, edgecolors="none")
                    axes[r, col].scatter([b["bin_start_bp"] + 5 for b in current_bins], [b[key] for b in current_bins],
                                         s=38, color=color, marker="D", edgecolors="white", linewidths=.5,
                                         label=f"Partner {strand} relative to p53")
                axes[r, 2].scatter([b["bin_start_bp"] + 5 for b in current_bins], [b["pair_count"] for b in current_bins],
                                    s=38, color=color, marker="D", edgecolors="white", linewidths=.5)
            label = "Primary TEAD1 PWM" if model == PRIMARY_TEAD else "Secondary TEAD1 PWM"
            axes[r, 0].set_ylabel(f"{label}\nMean sensitivity (L2)")
            axes[r, 1].set_ylabel("Signed observed-base support\n(bits per motif base)")
            axes[r, 2].set_ylabel("Distinct pairs in bin")
            axes[r, 2].set_ylim(bottom=0)
            for ax in axes[r]:
                ax.axhline(0, color="#7c858f", linewidth=.65)
                ax.axvline(0, color="#7c858f", linewidth=.65, linestyle="--")
                ax.set_xlabel("Target motif center minus p53 center (bp)")
        axes[0, 0].set_title("Response to source-p53 substitutions", loc="left", weight="bold")
        axes[0, 1].set_title("Direction of support", loc="left", weight="bold")
        axes[0, 2].set_title("Coverage of spacing bins", loc="left", weight="bold")
        axes[0, 0].legend(fontsize=8)
        fig.suptitle("Exploratory TEAD1 spacing readout", x=.065, ha="left", y=.99, fontsize=17, weight="bold")
        fig.text(.065, .938, "Faint dots: pair-level averages. Diamonds: equal-pair means in fixed 10-bp bins. Motif orientations are kept separate.", fontsize=10, color="#485160")
        fig.text(.065, .025, "Only detected target motif matches contribute; this does not measure motif loss or retention. Target-p53-overlapping hits are excluded.\nSome bins contain one pair or one prediction direction. Available directions are averaged within pair/bin; counts are shown, without confidence intervals.", fontsize=9, color="#485160")
        fig.subplots_adjust(left=.075, right=.98, top=.865, bottom=.13, hspace=.3, wspace=.28)
        self.savefig(fig, "aggregate_tead_spacing")

    def run(self):
        self.save_arrays()
        scales = self.plot_maps()
        self.plot_maps(zoom=True)
        self.plot_profiles()
        self.plot_profiles(zoom=True)
        self.plot_strata()
        self.plot_strand_family()
        partner_receipt = self.partner_summary()
        blocks = {pair.meta.get("block_id", "not_recorded") for pair in self.pairs}
        summary = {"status": "completed", "protocol": PLOT_PROTOCOL,
                   "unordered_pairs": len(self.pairs), "direction_maps": 2 * len(self.pairs),
                   "represented_preexisting_blocks": len(blocks), "block_ids": sorted(blocks),
                   "source_coordinate_range": [int(self.u[0]), int(self.u[-1])],
                   "target_coordinate_range": [int(self.v[0]), int(self.v[-1])],
                   "maximum_coverage": int(self.aggregates["coverage"].max()),
                   "figure_scales": scales, "partner_summary": partner_receipt,
                   "source_hashes": {str(path): sha256(path)
                                     for pair in self.pairs for d in pair.directions
                                     for path in (d.metadata_path, d.metadata_path.with_suffix(".npz"))},
                   "script_sha256": sha256(__file__), "numpy": np.__version__, "matplotlib": matplotlib.__version__}
        write_json(self.results / "aggregate_summary.json", summary)
        print(json.dumps({key: value for key, value in summary.items() if key not in ("source_hashes", "protocol", "block_ids")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maps", type=Path, default=EXPERIMENT / "results/maps")
    parser.add_argument("--results", type=Path, default=EXPERIMENT / "results")
    parser.add_argument("--figures", type=Path, default=EXPERIMENT / "figures")
    parser.add_argument("--write-protocol-only", action="store_true")
    args = parser.parse_args()
    if args.write_protocol_only:
        args.results.mkdir(parents=True, exist_ok=True)
        write_json(args.results / "aggregation_protocol.json", PLOT_PROTOCOL)
    else:
        PilotAggregator(args.maps, args.results, args.figures).run()
