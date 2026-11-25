#!/usr/bin/env python3
"""Aggregate the FOSB distance-response inventory without treating copies as independent.

Reconstruct every score from saved five-way probabilities. Average focal calls
within a unique source, sources within the recorded related-group component,
then weight components equally. Optional controls are paired by p53 anchor
before source/group averaging. These are conditional predictions using original
prefixes, not simulations of gap survival or evidence of binding/selection.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/ltr10_fosb_matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
FOSB = "FOSB.H14CORE.1.M.C"
DRAWS = 5000
SEED = 17
METRICS = ("word_bpb", "delta_bpb", "score", "score_loss", "end_mean", "end_max")
PROTOCOL = {
    "conditioning": "P(Y_i=b | original source x, distance d, original prefix x_<i)",
    "primary": "mean negative log2 five-way probability of the original motif letters",
    "distance_change": "B(d) minus B(lowest evaluated positive distance)",
    "secondary": "FOSB PWM expectation conditional on the next token being DNA; score loss is score(lowest d)-score(d)",
    "aggregation": "mean focal instances per unique source, mean sources per related-group component, equal component mean",
    "related_components": "Original related groups joined when bridged by exact or reverse-complement-identical source DNA",
    "controls": "Within each shared p53 anchor average calls by role, contrast comparator minus focal, then average anchors per source and sources per component",
    "advantage_sign": "positive control-minus-focal DeltaB means less loss of original-letter support at focal FOSB",
    "bootstrap": {"draws": DRAWS, "seed": SEED, "unit": "related-group component", "interval": "descriptive pointwise 2.5/97.5 percentiles; omitted for one component"},
    "exposure": "No exact/RC training match is not proof of phylogenetic independence or absence of closely related training copies",
    "comparators": "Natural other-spacing FOSB and optional TEAD sites; not assumed neutral; motif strength/local composition/prefix remain confounders",
    "interpretation": "Local model support at fixed observed geometry; not marginal motif retention, gap survival, TF occupancy, or natural selection",
}


def digest(path: Path | str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def save_tsv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("")
        return
    with path.open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


@dataclass
class ScoredSource:
    """A unique DNA input with reconstructed motif scores and provenance."""

    meta: dict
    features: dict
    distances: np.ndarray
    map_path: Path
    metadata_path: Path

    @property
    def sample_id(self) -> str:
        return self.meta["sample_id"]

    @property
    def group(self) -> str:
        return str(self.meta["aggregation_group"])

    @property
    def exposed(self) -> bool:
        return bool(self.meta["training_exact_match"] or self.meta["training_rc_match"])

    def values(self, metric: str, role: str = "focal") -> np.ndarray:
        chosen = [f[metric] for f in self.features.values() if f["meta"]["role"] == role]
        if not chosen:
            raise ValueError(f"No {role} features in {self.sample_id}")
        return np.mean(chosen, axis=0)

    def labels(self, kind: str) -> list[str]:
        plural = {"fold": "source_folds", "species": "source_species_all", "subfamily": "source_subfamilies"}[kind]
        singular = {"fold": "fold", "species": "source_species", "subfamily": "source_subfamily"}[kind]
        return sorted(set(self.meta.get(plural, [self.meta[singular]])))

    def paired(self, control_role: str, metric: str) -> tuple[np.ndarray, np.ndarray] | None:
        """Do not compare features around unrelated p53 anchors in one source."""
        anchors = sorted({f["meta"]["anchor_id"] for f in self.features.values()})
        pairs = []
        for anchor in anchors:
            focal = [f[metric] for f in self.features.values()
                     if f["meta"]["anchor_id"] == anchor and f["meta"]["role"] == "focal"]
            control = [f[metric] for f in self.features.values()
                       if f["meta"]["anchor_id"] == anchor and f["meta"]["role"] == control_role]
            if focal and control:
                pairs.append((np.mean(focal, axis=0), np.mean(control, axis=0)))
        if not pairs:
            return None
        return np.mean([p[0] for p in pairs], axis=0), np.mean([p[1] for p in pairs], axis=0)

    @classmethod
    def read(cls, record: dict, results: Path, models: dict) -> "ScoredSource":
        array_path = results / "maps" / f"{record['sample_id']}.npz"
        metadata_path = array_path.with_suffix(".json")
        meta = json.loads(metadata_path.read_text())
        for key in ("sample_id", "source", "features", "aggregation_group"):
            if meta[key] != record[key]:
                raise AssertionError(f"Saved metadata differs from manifest: {key}")
        if meta.get("array_sha256") and meta["array_sha256"] != digest(array_path):
            raise AssertionError("Probability array hash differs")
        with np.load(array_path, allow_pickle=False) as saved:
            distances, q = saved["distances"], saved["q_reference"]
        source = record["source"]
        assert q.shape == (len(distances), len(source), 5)
        assert (distances > 0).all() and (np.diff(distances) > 0).all()
        assert np.isfinite(q).all() and (q >= 0).all() and (q <= 1).all()
        np.testing.assert_allclose(q.sum(-1), 1, atol=1e-12, rtol=0)
        features = {}
        for feature in record["features"]:
            a, b = int(feature["start"]), int(feature["end"])
            assert 0 <= a < b <= len(source)
            native_word = source[a:b]
            values = q[:, a:b]
            labels = ["ACGT".index(letter) for letter in native_word]
            original = values[:, np.arange(b-a), labels]
            assert (original > 0).all()
            position_bpb = -np.log2(original)
            dna = values[..., :4] / values[..., :4].sum(-1, keepdims=True)
            pwm = np.asarray(models[feature["model"]]["pwm"], dtype=np.float64).T
            assert pwm.shape == (b-a, 4)
            if feature["strand"] == "-":
                dna = dna[:, ::-1, ::-1]
                original = original[:, ::-1]
                position_bpb = position_bpb[:, ::-1]
                motif_word = native_word.translate(str.maketrans("ACGT", "TGCA"))[::-1]
            else:
                assert feature["strand"] == "+"
                motif_word = native_word
            raw_score = sum(pwm[i, "ACGT".index(letter)] for i, letter in enumerate(motif_word))
            assert abs(raw_score-feature["score"]) < 1e-8
            bpb, score = position_bpb.mean(-1), (dna*pwm[None]).sum(axis=(-2, -1))
            name = feature["name"]
            assert name not in features
            features[name] = {"meta": feature, "word_bpb": bpb, "delta_bpb": bpb-bpb[0],
                "score": score, "score_loss": score[0]-score,
                "end_mean": values[..., 4].mean(-1), "end_max": values[..., 4].max(-1),
                "raw_word_score": float(raw_score), "original_base_probability": original,
                "position_delta_bpb": position_bpb-position_bpb[0], "dna_probability": dna,
                "canonical_word": motif_word}
        assert any(f["meta"]["role"] == "focal" for f in features.values())
        return cls(record, features, distances, array_path, metadata_path)


class GroupedEstimate:
    """A fixed source subset and component-resampled descriptive estimate."""

    def __init__(self, sources: list[ScoredSource], values: list[np.ndarray], bootstrap: bool = True):
        assert sources and len(sources) == len(values)
        self.sources = sources
        self.groups = sorted({s.group for s in sources})
        self.values = np.asarray(values)
        self.group_values = np.asarray([np.mean([v for s, v in zip(sources, values) if s.group == group], axis=0)
                                        for group in self.groups])
        self.mean = self.group_values.mean(axis=0)
        self.interval = None
        if bootstrap and len(self.groups) >= 2:
            indices = np.random.default_rng(SEED).integers(0, len(self.groups), size=(DRAWS, len(self.groups)))
            draws = self.group_values[indices].mean(axis=1)
            self.interval = np.quantile(draws, [.025, .975], axis=0)

    def summary(self) -> dict:
        return {"sources": len(self.sources), "groups": len(self.groups), "group_ids": self.groups,
                "group_sizes": dict(Counter(s.group for s in self.sources)),
                "group_equal_mean": self.mean.tolist(), "group_median": np.median(self.group_values, axis=0).tolist(),
                "pointwise_95_group_interval": self.interval.tolist() if self.interval is not None else None,
                "source_equal_mean": self.values.mean(axis=0).tolist()}


class FOSBPlotter:
    """Validate numerical outputs and render the complete source-cohort results."""

    def __init__(self, results: Path, figures: Path):
        self.results, self.figures = results, figures
        self.figures.mkdir(parents=True, exist_ok=True)
        self.manifest_path = results / "source_manifest.jsonl"
        self.records = [json.loads(line) for line in self.manifest_path.read_text().splitlines() if line.strip()]
        assert self.records and len({r["sample_id"] for r in self.records}) == len(self.records)
        assert len({r["source"] for r in self.records}) == len(self.records)
        self.models_path = ROOT / "src/te_evolution/ltr10c_evolution/config/frozen_grammar/motif_models.json"
        self.models = json.loads(self.models_path.read_text())
        self.sources = [ScoredSource.read(r, results, self.models) for r in self.records]
        self.distances = self.sources[0].distances
        assert all(np.array_equal(s.distances, self.distances) for s in self.sources)
        self.check_components()
        self.max_engine_error = self.check_engine_table()
        self.cohorts = {"all_sources": self.sources,
                        "training_exposed": [s for s in self.sources if s.exposed],
                        "no_exact_training_match": [s for s in self.sources if not s.exposed]}
        self.cohorts = {name: sources for name, sources in self.cohorts.items() if sources}
        self.estimates = {name: {metric: GroupedEstimate(sources, [s.values(metric) for s in sources])
                               for metric in METRICS} for name, sources in self.cohorts.items()}
        self.controls = self.make_controls()
        plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                             "axes.spines.top": False, "axes.spines.right": False,
                             "figure.facecolor": "white", "savefig.facecolor": "white", "pdf.fonttype": 42})

    def check_components(self) -> None:
        """No shared related label or canonical-RC string may cross components."""
        group_to_component, dna_to_component = {}, {}
        for source in self.sources:
            for label in source.meta.get("source_groups", [source.meta["source_group"]]):
                assert group_to_component.setdefault(label, source.group) == source.group
            canonical = source.meta.get("canonical_rc_sha256", min(
                digest_text(source.meta["source"]), digest_text(source.meta["source"].translate(str.maketrans("ACGT", "TGCA"))[::-1])))
            assert dna_to_component.setdefault(canonical, source.group) == source.group

    def check_engine_table(self) -> float:
        expected = {(s.sample_id, name, float(d)): (f, di)
                    for s in self.sources for name, f in s.features.items()
                    for di, d in enumerate(self.distances)}
        seen, max_error = set(), 0.0
        with (self.results / "feature_curves.tsv").open() as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                key = row["sample_id"], row["feature_name"], float(row["distance"])
                assert key not in seen and key in expected
                feature, di = expected[key]
                seen.add(key)
                for column, metric in (("word_bpb", "word_bpb"), ("bpb_change_from_first", "delta_bpb"),
                                       ("score", "score"), ("end_mean", "end_mean"), ("end_max", "end_max")):
                    error = abs(float(row[column])-float(feature[metric][di]))
                    max_error = max(max_error, error)
                    assert error < 1e-7, (key, column, error)
                assert abs(float(row["raw_word_score"])-feature["raw_word_score"]) < 1e-7
        assert seen == set(expected)
        return max_error

    def make_controls(self) -> dict:
        output = {}
        for role, title in (("same_motif_control", "FOSB at other spacings"),
                            ("tead_comparator", "TEAD19 at +80–84 bp")):
            selected = [s for s in self.sources if s.paired(role, "delta_bpb") is not None]
            if not selected:
                continue
            metrics = ["delta_bpb"] + (["score_loss"] if role == "same_motif_control" else [])
            records = {"title": title, "sources": selected}
            for metric in metrics:
                pairs = [s.paired(role, metric) for s in selected]
                records[metric] = {
                    "focal": GroupedEstimate(selected, [p[0] for p in pairs]),
                    "control": GroupedEstimate(selected, [p[1] for p in pairs]),
                    "advantage": GroupedEstimate(selected, [p[1]-p[0] for p in pairs]),
                }
            output[role] = records
        return output

    def save_figure(self, fig, name: str) -> None:
        fig.savefig(self.figures / f"{name}.png", dpi=180, bbox_inches="tight")
        fig.savefig(self.figures / f"{name}.pdf", bbox_inches="tight")
        plt.close(fig)

    def distance_axis(self, ax) -> None:
        ax.set_xscale("log")
        ax.set_xticks(self.distances)
        ax.set_xticklabels([f"{d:.3g}" for d in self.distances], fontsize=8)
        ax.set_xlabel("Evolutionary distance (substitutions/base)")

    def curve(self, ax, estimate: GroupedEstimate, color: str, label: str, faint: bool = False) -> None:
        if faint:
            for values in estimate.group_values:
                ax.plot(self.distances, values, color=color, alpha=.15, linewidth=.7)
        ax.plot(self.distances, estimate.mean, color=color, linewidth=2, marker="o", markersize=4, label=label)
        if estimate.interval is not None:
            ax.fill_between(self.distances, *estimate.interval, color=color, alpha=.13, linewidth=0)

    def overview(self) -> None:
        fig, axes = plt.subplots(2, 2, figsize=(13.5, 10))
        colors = {"all_sources": "#226e89", "training_exposed": "#ba7043", "no_exact_training_match": "#4e8d67"}
        labels = {"all_sources": "All sources", "training_exposed": "Exact/RC training match", "no_exact_training_match": "No exact/RC training match"}
        for metric, ax, title, ylabel in [
            ("delta_bpb", axes[0, 0], "Original FOSB letters", "Loss of original-letter support ΔB (bits/base)"),
            ("score_loss", axes[0, 1], "FOSB motif compatibility", "FOSB PWM support loss from lowest distance")]:
            for cohort, estimates in self.estimates.items():
                est = estimates[metric]
                self.curve(ax, est, colors[cohort], f"{labels[cohort]}: {len(est.sources)} sources, {len(est.groups)} groups")
            ax.axhline(0, color="#77818a", linewidth=.7)
            ax.set_title(title, loc="left", weight="bold")
            ax.set_ylabel(ylabel)
            self.distance_axis(ax)
            ax.legend(fontsize=8)
        est = self.estimates["all_sources"]["delta_bpb"]
        order = np.argsort(est.group_values[:, -1])
        matrix = est.group_values[order]
        image = axes[1, 0].imshow(matrix, aspect="auto", cmap="magma", interpolation="nearest")
        axes[1, 0].set_xticks(range(len(self.distances)), [f"{d:.3g}" for d in self.distances])
        axes[1, 0].set_xlabel("Evolutionary distance")
        axes[1, 0].set_ylabel(f"{len(est.groups)} related groups\n(sorted by final ΔB, display only)")
        if len(est.groups) <= 25:
            axes[1, 0].set_yticks(range(len(order)), [est.groups[i] for i in order], fontsize=7)
        else:
            axes[1, 0].set_yticks([])
        axes[1, 0].set_title("Variation among related groups", loc="left", weight="bold")
        fig.colorbar(image, ax=axes[1, 0], label="ΔB (bits/base)", shrink=.85)
        ax = axes[1, 1]
        for role, color in (("same_motif_control", "#8255a1"), ("tead_comparator", "#8d7a2e")):
            if role in self.controls:
                control = self.controls[role]
                ce = control["delta_bpb"]["advantage"]
                self.curve(ax, ce, color, f"vs {control['title']}\n{len(ce.sources)} sources, {len(ce.groups)} groups")
        ax.axhline(0, color="#77818a", linewidth=.85)
        ax.set_title("Matched comparisons within the same source", loc="left", weight="bold")
        ax.set_ylabel("Focal advantage: ΔB comparator − ΔB focal\nPositive favors FOSB +34–38")
        self.distance_axis(ax)
        if self.controls:
            ax.legend(fontsize=8)
        else:
            ax.text(.5, .5, "No eligible matched controls", ha="center", transform=ax.transAxes)
        fig.suptitle("FOSB at +34–38 bp from p53: model response across distance", x=.075, ha="left", y=.99, fontsize=17, weight="bold")
        fig.text(.075, .945, f"{len(self.sources)} unique source strings · {len(est.groups)} related-group components · unchanged source/reference; no sequence generation", fontsize=10, color="#475561")
        fig.text(.075, .02, "Lower loss means better preservation of local model support. Bands are descriptive pointwise group-bootstrap intervals.\nSources are averaged within related groups; groups receive equal weight. No exact training match does not establish independence.\nFixed spacing is not a measurement of spacer survival; native controls differ in motif strength, local sequence and decoder context.", fontsize=9, color="#475561")
        fig.subplots_adjust(left=.085, right=.975, top=.87, bottom=.17, hspace=.43, wspace=.3)
        self.save_figure(fig, "fosb_distance_aggregate")

    def position_heatmap(self) -> None:
        # All focal calls use the same 11-base model; reverse-complement readouts
        # into its canonical orientation before positionwise aggregation.
        observed = GroupedEstimate(self.sources, [s.values("original_base_probability") for s in self.sources], bootstrap=False)
        change = GroupedEstimate(self.sources, [s.values("position_delta_bpb") for s in self.sources], bootstrap=False)
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
        im = axes[0].imshow(observed.mean, aspect="auto", cmap="viridis", vmin=0, vmax=1)
        fig.colorbar(im, ax=axes[0], label="Probability of the original base", shrink=.85)
        bound = max(1e-6, np.max(np.abs(change.mean)))
        im = axes[1].imshow(change.mean, aspect="auto", cmap="RdBu_r", vmin=-bound, vmax=bound)
        fig.colorbar(im, ax=axes[1], label="Increase in loss (bits/base)", shrink=.85)
        for ax, title in zip(axes, ["Support for each original FOSB base", "Change from the lowest evaluated distance"]):
            ax.set_title(title, loc="left", weight="bold", fontsize=11)
            ax.set_xticks(range(observed.mean.shape[-1]), range(1, observed.mean.shape[-1]+1))
            ax.set_yticks(range(len(self.distances)), [f"{d:.4g}" for d in self.distances])
            ax.set_xlabel("Position in the FOSB model (motif orientation)")
            ax.set_ylabel("Evolutionary distance")
        fig.suptitle("Which parts of the FOSB motif lose model support?", x=.075, ha="left", y=.99, fontsize=17, weight="bold")
        fig.text(.075, .035, "Original-base probabilities include END competition. Motif instances → unique sources → related groups; groups receive equal weight.\nThe source and earlier decoder letters stay unchanged. This is not an independently simulated descendant motif.", fontsize=9, color="#475561")
        fig.subplots_adjust(left=.08, right=.98, top=.78, bottom=.24, wspace=.27)
        self.save_figure(fig, "fosb_position_support")

    def control_detail(self) -> None:
        if not self.controls:
            return
        fig, axes = plt.subplots(1, len(self.controls), figsize=(6.5*len(self.controls), 5.7), squeeze=False)
        for ax, (role, values) in zip(axes.flat, self.controls.items()):
            for key, color, label in (("focal", "#226e89", "FOSB +34–38 bp"),
                                      ("control", "#a56950", values["title"])):
                estimate = values["delta_bpb"][key]
                self.curve(ax, estimate, color, label, faint=True)
            estimate = values["delta_bpb"]["focal"]
            ax.set_title(f"{values['title']}\n{len(estimate.sources)} sources · {len(estimate.groups)} groups", loc="left", weight="bold", fontsize=11)
            ax.set_ylabel("ΔB (bits/base; lower loss is better)")
            self.distance_axis(ax)
            ax.legend(fontsize=9)
        fig.suptitle("Focal FOSB and its available within-source comparisons", x=.075, ha="left", y=.99, fontsize=16, weight="bold")
        fig.text(.075, .035, "Both curves use exactly the same matched source/anchor subset. Faint curves are related-group means.\nNatural comparison sites are not neutral controls and are not matched for initial motif strength or local sequence composition.", fontsize=9, color="#475561")
        fig.subplots_adjust(left=.08, right=.98, top=.75, bottom=.25, wspace=.25)
        self.save_figure(fig, "fosb_matched_controls")

    def summarize(self) -> None:
        feature_rows, source_rows, group_rows, contrast_rows, covariate_rows = [], [], [], [], []
        for source in self.sources:
            for name, feature in source.features.items():
                for di, d in enumerate(self.distances):
                    feature_rows.append(dict(sample_id=source.sample_id, aggregation_group=source.group,
                        feature_name=name, role=feature["meta"]["role"], anchor_id=feature["meta"]["anchor_id"],
                        motif_model=feature["meta"]["model"], spacing_bp=feature["meta"]["spacing_bp"], distance=float(d),
                        **{metric:float(feature[metric][di]) for metric in METRICS}, raw_word_score=feature["raw_word_score"],
                        motif_gc_fraction=sum(letter in "GC" for letter in feature["canonical_word"])/len(feature["canonical_word"]),
                        motif_cpg_count=feature["canonical_word"].count("CG"),
                        distance_to_nearest_source_edge=min(feature["meta"]["start"], len(source.meta["source"])-feature["meta"]["end"])))
            for di, d in enumerate(self.distances):
                source_rows.append(dict(sample_id=source.sample_id, aggregation_group=source.group,
                    exposure_stratum=source.meta.get("exposure_stratum", "training_exposed" if source.exposed else "no_exact_training_match"),
                    source_species=";".join(source.labels("species")), source_subfamilies=";".join(source.labels("subfamily")),
                    source_folds=";".join(source.labels("fold")), focal_instances=sum(f["meta"]["role"] == "focal" for f in source.features.values()),
                    distance=float(d), **{metric:float(source.values(metric)[di]) for metric in METRICS}))
        for cohort, estimates in self.estimates.items():
            for metric, est in estimates.items():
                for gi, group in enumerate(est.groups):
                    for di, d in enumerate(self.distances):
                        group_rows.append(dict(cohort=cohort, aggregation_group=group, metric=metric,
                            source_count=sum(s.group == group for s in est.sources), distance=float(d), value=float(est.group_values[gi, di])))
        control_summaries = {}
        for role, control in self.controls.items():
            stats = {"title": control["title"], "metrics": {}}
            for metric in [m for m in ("delta_bpb", "score_loss") if m in control]:
                values = control[metric]
                stats["metrics"][metric] = {k:e.summary() for k, e in values.items()}
                advantage = values["advantage"]
                stats["metrics"][metric]["positive_group_counts"] = (advantage.group_values > 0).sum(axis=0).tolist()
                stats["metrics"][metric]["positive_source_counts"] = (advantage.values > 0).sum(axis=0).tolist()
                for si, source in enumerate(control["sources"]):
                    for di, d in enumerate(self.distances):
                        contrast_rows.append(dict(comparison=role, sample_id=source.sample_id, aggregation_group=source.group,
                            metric=metric, distance=float(d), focal=float(values["focal"].values[si, di]),
                            comparator=float(values["control"].values[si, di]), advantage=float(advantage.values[si, di])))
            control_features = [f["meta"] for s in control["sources"] for f in s.features.values() if f["meta"]["role"] == role]
            stats["control_spacing_range"] = [min(f["spacing_bp"] for f in control_features), max(f["spacing_bp"] for f in control_features)]
            stats["control_spacing_counts"] = dict(sorted(Counter(str(f["spacing_bp"]) for f in control_features).items(), key=lambda x:float(x[0])))
            stats["exposure_counts"] = dict(Counter("training_exposed" if s.exposed else "no_exact_training_match" for s in control["sources"]))
            # An other-spacing site relative to one p53 can itself be a focal
            # site relative to a second p53 in the same source. Preserve the
            # declared same-anchor analysis and disclose a separate sensitivity.
            shared_focal_sources = []
            for source in control["sources"]:
                focal_sites = [f["meta"] for f in source.features.values() if f["meta"]["role"] == "focal"]
                control_sites = [f["meta"] for f in source.features.values() if f["meta"]["role"] == role]
                if any(max(f["start"], c["start"]) < min(f["end"], c["end"])
                       for f in focal_sites for c in control_sites):
                    shared_focal_sources.append(source.sample_id)
            stats["control_overlaps_focal_at_another_anchor_sources"] = shared_focal_sources
            if shared_focal_sources:
                selected = [s for s in control["sources"] if s.sample_id not in shared_focal_sources]
                stats["sensitivity_excluding_sources_with_cross_anchor_overlap"] = {}
                if selected:
                    for metric in [m for m in ("delta_bpb", "score_loss") if m in control]:
                        pairs = [s.paired(role, metric) for s in selected]
                        stats["sensitivity_excluding_sources_with_cross_anchor_overlap"][metric] = GroupedEstimate(
                            selected, [p[1]-p[0] for p in pairs]).summary()
            stats["covariates"] = {}
            for current_role in ("focal", role):
                per_source = []
                for source in control["sources"]:
                    # Compare covariates only at anchors that actually enter
                    # this matched contrast, including sources with two anchors.
                    anchors = {f["meta"]["anchor_id"] for f in source.features.values() if f["meta"]["role"] == role}
                    anchor_values = []
                    for anchor in sorted(anchors):
                        features = [f for f in source.features.values()
                                    if f["meta"]["role"] == current_role and f["meta"]["anchor_id"] == anchor]
                        if not features:
                            continue
                        values = {
                            "raw_word_pwm_score": np.mean([f["raw_word_score"] for f in features]),
                            "gc_fraction": np.mean([sum(b in "GC" for b in f["canonical_word"])/len(f["canonical_word"]) for f in features]),
                            "cpg_count": np.mean([f["canonical_word"].count("CG") for f in features]),
                            "motif_width": np.mean([len(f["canonical_word"]) for f in features]),
                            "distance_to_nearest_source_edge": np.mean([min(f["meta"]["start"], len(source.meta["source"])-f["meta"]["end"]) for f in features]),
                            "source_position_fraction": np.mean([f["meta"]["start"]/len(source.meta["source"]) for f in features]),
                            "maximum_END_probability": max(float(f["end_max"].max()) for f in features),
                        }
                        anchor_values.append(values)
                    entry = {name:float(np.mean([a[name] for a in anchor_values])) for name in anchor_values[0]}
                    entry["maximum_END_probability"] = max(a["maximum_END_probability"] for a in anchor_values)
                    per_source.append(entry)
                    covariate_rows.append(dict(comparison=role, role=current_role, sample_id=source.sample_id,
                                              aggregation_group=source.group, **entry))
                stats["covariates"][current_role] = {}
                for name in per_source[0]:
                    values = [row[name] for row in per_source]
                    estimate = GroupedEstimate(control["sources"], values, bootstrap=False)
                    stats["covariates"][current_role][name] = {
                        "source_range": [float(min(values)), float(max(values))],
                        "source_median": float(np.median(values)), "equal_group_mean": float(estimate.mean)}
            control_summaries[role] = stats
        strata = {}
        for kind in ("species", "subfamily", "fold"):
            strata[kind] = {}
            for label in sorted({label for s in self.sources for label in s.labels(kind)}):
                selected = [s for s in self.sources if label in s.labels(kind)]
                strata[kind][label] = {metric:GroupedEstimate(selected, [s.values(metric) for s in selected]).summary()
                                      for metric in ("delta_bpb", "score_loss")}
        equal_species = {metric:np.mean([entry[metric]["group_equal_mean"]
                                        for entry in strata["species"].values()], axis=0).tolist()
                         for metric in ("delta_bpb", "score_loss")}
        summary = {"status": "completed", "protocol": PROTOCOL, "distances": self.distances.tolist(),
            "unique_sources": len(self.sources), "related_group_components": len({s.group for s in self.sources}),
            "feature_instance_counts": dict(Counter(f["meta"]["role"] for s in self.sources for f in s.features.values())),
            "source_length_range": [min(len(s.meta["source"]) for s in self.sources), max(len(s.meta["source"]) for s in self.sources)],
            "cohorts": {name:{metric:e.summary() for metric, e in estimates.items()} for name, estimates in self.estimates.items()},
            "matched_comparisons": control_summaries, "stratified_diagnostics": strata,
            "equal_species_sensitivity": {"definition":"Equal species mean of each species' equal-related-group means; exact DNA shared across species appears once within each provenance species", "species_count":len(strata["species"]), "mean":equal_species},
            "no_exact_match_groups_also_containing_exposed_sources": sorted({s.group for s in self.sources if s.exposed} & {s.group for s in self.sources if not s.exposed}),
            "maximum_feature_END_probability": max(float(f["end_max"].max()) for s in self.sources for f in s.features.values()),
            "checks": {"all_probability_rows_normalize": True, "all_native_PWM_scores_reconstructed": True,
                       "all_engine_feature_rows_reconstructed": True, "maximum_engine_metric_difference": self.max_engine_error,
                       "related_labels_and_RC_identity_do_not_cross_components": True},
            "input_sha256": {str(p):digest(p) for p in [self.manifest_path, self.models_path, self.results/"feature_curves.tsv",
                               *[path for s in self.sources for path in (s.map_path, s.metadata_path)]]},
            "script_sha256": digest(__file__), "numpy": np.__version__, "matplotlib": matplotlib.__version__}
        save_tsv(self.results/"plot_feature_readouts.tsv", feature_rows)
        save_tsv(self.results/"plot_source_curves.tsv", source_rows)
        save_tsv(self.results/"plot_group_curves.tsv", group_rows)
        save_tsv(self.results/"plot_source_contrasts.tsv", contrast_rows)
        save_tsv(self.results/"plot_control_covariates.tsv", covariate_rows)
        save_json(self.results/"plot_summary.json", summary)
        print(json.dumps({"status":"completed", "sources":len(self.sources), "groups":summary["related_group_components"],
                          "high_distance_focal_delta_bpb":summary["cohorts"]["all_sources"]["delta_bpb"]["group_equal_mean"][-1],
                          "high_distance_focal_pwm_loss":summary["cohorts"]["all_sources"]["score_loss"]["group_equal_mean"][-1]}))

    def run(self) -> None:
        self.overview()
        self.position_heatmap()
        self.control_detail()
        self.summarize()


def digest_text(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE/"results")
    parser.add_argument("--figures", type=Path, default=HERE/"figures")
    parser.add_argument("--write-protocol-only", action="store_true")
    args = parser.parse_args()
    if args.write_protocol_only:
        args.results.mkdir(parents=True, exist_ok=True)
        save_json(args.results/"plot_protocol.json", PROTOCOL)
    else:
        FOSBPlotter(args.results, args.figures).run()
