#!/usr/bin/env python3
"""Extract current LTR10-supported spacing features without refitting any model.

Strict support requires the SAME repeat subfamily to pass the existing removal
test in every module containing the feature. Partial support is kept explicitly.
Human atlas anchor counts are not counts of independent primate training cases.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform

import pandas as pd
import yaml


class FeatureInventory:
    """Validate two published result tables, then export a readable inventory."""

    def __init__(self) -> None:
        self.here = Path(__file__).resolve().parents[1]
        self.root = self.here.parents[1]
        self.config_path = self.here / "config/inventory.yaml"
        self.config = yaml.safe_load(self.config_path.read_text())
        self.core = self.root / self.config["core"]
        self.te = self.root / self.config["te_support"]
        self.output = self.here / "results"
        self.output.mkdir(parents=True, exist_ok=True)
        self.inputs: dict[str, str] = {}

    @staticmethod
    def digest(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def read(self, path: Path) -> pd.DataFrame:
        self.inputs[str(path.relative_to(self.root))] = self.digest(path)
        return pd.read_csv(path, sep="\t")

    def save(self, frame: pd.DataFrame, name: str) -> None:
        frame.to_csv(self.output / name, sep="\t", index=False)

    def run(self, with_anchor_counts: bool = False) -> None:
        catalogue = self.read(self.core / "results/features/unified_features.tsv")
        evidence = self.read(self.te / "results/panel/feature_subfamily_module_support.tsv.gz")
        significant = self.read(self.te / "results/significant_TE_group_feature_module_results.tsv.gz")
        groups = self.read(self.te / "results/TE_group_summary.tsv")
        annotations = self.read(self.te / "annotation/fixed_anchor_TE_overlaps.tsv.gz")
        local = self.read(self.core / "results/features/feature_by_group_local_support_counts.tsv")
        allow = self.config["ltr10_subfamilies"]
        evidence = evidence[evidence.group_name.isin(allow)].copy()
        significant = significant[significant.group_name.isin(allow)].copy()
        assert evidence.repeat_family.eq("ERV1").all()
        assert evidence.repeat_class.eq("LTR").all()
        assert not evidence.duplicated(["feature_id", "group_id"]).any()
        assert not significant.duplicated(["feature_id", "group_id", "module"]).any()
        assert significant.q_bh.lt(self.config["alpha"]).all()
        assert significant.delta_z.gt(0).all()
        assert set(significant.feature_id) == set(evidence.feature_id)

        # Rebuild strict support from the separate per-module significant table.
        key = ["feature_id", "group_id"]
        summary = significant.groupby(key, as_index=False).agg(
            significant_modules=("module", lambda x: ",".join(sorted(set(x)))),
            significant_module_count=("module", "nunique"),
            min_q=("q_bh", "min"), max_significant_q=("q_bh", "max"),
            min_significant_delta_z=("delta_z", "min"),
            max_significant_delta_z=("delta_z", "max"),
            min_removed_anchors=("removed_regions", "min"),
            max_removed_anchors=("removed_regions", "max"),
        )
        table = evidence.merge(summary, on=key, validate="one_to_one")
        assert (table.supported_modules == table.significant_module_count).all()
        assert (table.supported_in_all_passing_modules ==
                (table.supported_modules == table.passing_module_count)).all()
        table = table.merge(catalogue.drop(columns=["passing_module_count", "passing_modules"]),
                            on="feature_id", validate="many_to_one")
        table["support_scope"] = table.supported_in_all_passing_modules.map(
            {True: "all_passing_modules", False: "some_passing_modules"})
        # These counts include non-TE anchors; label them so they cannot be
        # mistaken for the number of LTR10 sequences carrying a motif pair.
        table = table.merge(local[["feature_id", "all_regions"]].rename(
            columns={"all_regions": "all_atlas_anchors_with_local_hit_NOT_LTR10_specific"}),
            on="feature_id", validate="many_to_one")
        front = ["feature_id", "group_name", "support_scope", "motif_name",
                 "representative_gene_symbol", "orientation", "scoring_start_bp",
                 "scoring_end_bp", "passing_modules", "significant_modules",
                 "min_q", "max_significant_q", "min_significant_delta_z",
                 "max_significant_delta_z"]
        table = table[front + [c for c in table if c not in front]].sort_values(
            ["group_name", "motif_name", "scoring_start_bp", "feature_id"])
        strict = table[table.supported_in_all_passing_modules].copy()
        self.save(table, "ltr10_features_any_support.tsv")
        self.save(strict, "ltr10_features_strict_support.tsv")
        self.save(table[~table.supported_in_all_passing_modules], "ltr10_features_partial_only.tsv")
        self.save(significant.sort_values(["feature_id", "group_name", "module"]),
                  "ltr10_significant_module_evidence.tsv")

        rows = []
        for name in allow:
            a = annotations[annotations.repeat_name.eq(name)]
            g = groups[groups.group_name.eq(name) & groups.level.eq("subfamily")]
            sub = table[table.group_name.eq(name)]
            rows.append(dict(subfamily=name, human_atlas_anchors=a.region_id.nunique(),
                tested_modules=int(g.tested_modules.iloc[0]) if len(g) else 0,
                features_any_support=sub.feature_id.nunique(),
                features_strict_support=sub.loc[sub.supported_in_all_passing_modules, "feature_id"].nunique(),
                significant_modules=",".join(sorted(set(
                    significant.loc[significant.group_name.eq(name), "module"])))),
            )
        self.save(pd.DataFrame(rows), "subfamily_summary.tsv")
        self.save(strict.groupby(["group_name", "passing_modules"], as_index=False).agg(
            feature_count=("feature_id", "nunique")), "strict_support_by_module_combination.tsv")

        # Link old pilot labels by actual motif identity/orientation/interval
        # overlap. Feature IDs are run-local and must never be joined directly.
        old = self.read(self.root / self.config["historical_features"])
        correspondence = []
        for old_id in ["U00828", "U00830", "U00832", "U00833", "U01579", "U01580"]:
            o = old.loc[old.feature_id.eq(old_id)].iloc[0]
            matched = catalogue[catalogue.motif_name.eq(o.motif_name) &
                catalogue.scoring_start_bp.le(o.scoring_end_bp) &
                catalogue.scoring_end_bp.ge(o.scoring_start_bp)]
            for _, new in matched.iterrows():
                correspondence.append(dict(historical_feature_id=old_id,
                    historical_start=o.scoring_start_bp, historical_end=o.scoring_end_bp,
                    current_feature_id=new.feature_id, current_start=new.scoring_start_bp,
                    current_end=new.scoring_end_bp, motif_name=new.motif_name,
                    current_strict_ltr10_support=new.feature_id in set(strict.feature_id),
                    identical_interval=(o.scoring_start_bp == new.scoring_start_bp and
                                        o.scoring_end_bp == new.scoring_end_bp)))
        self.save(pd.DataFrame(correspondence), "historical_feature_correspondence.tsv")
        self.save(table[table.representative_gene_symbol.isin(
            ["TEAD1", "SPI1", "GABPA", "FOSB", "ZNF516", "NR2C1"])],
            "selected_features_for_review.tsv")
        if with_anchor_counts:
            # Explicit second stage after the direct human sequence scan. Every
            # feature has one count row, including features with zero local hits.
            carriers = self.read(self.output / "anchor_hit_counts.tsv")
            assert carriers.feature_id.is_unique
            assert set(carriers.feature_id) == set(table.feature_id)
            for column in ["motif_name", "scoring_start_bp", "scoring_end_bp"]:
                pd.testing.assert_series_equal(
                    table.set_index("feature_id")[column].sort_index(),
                    carriers.set_index("feature_id")[column].sort_index())
            counts = carriers.drop(columns=["motif_name", "scoring_start_bp", "scoring_end_bp"])
            joined = strict.merge(counts, on="feature_id", validate="one_to_one")
            self.save(joined, "ltr10_features_strict_support_with_anchor_counts.tsv")
            self.save(joined[joined.representative_gene_symbol.isin(
                ["TEAD1", "SPI1", "GABPA", "FOSB", "ZNF516", "NR2C1"])],
                "selected_features_with_anchor_counts.tsv")
        receipt = dict(status="complete", factorization=self.config["factorization"],
            core=self.config["core"], te_support=self.config["te_support"],
            total_catalogue_features=len(catalogue),
            ltr10_features_any_support=table.feature_id.nunique(),
            ltr10_features_strict_support=strict.feature_id.nunique(),
            ltr10_feature_subfamily_rows=len(table),
            directional_motifs_any_support=table.motif_name.nunique(),
            directional_motifs_strict_support=strict.motif_name.nunique(),
            human_carrier_counts_attached=with_anchor_counts,
            subfamily_summary=rows,
            human_atlas_ltr10_anchors=annotations.loc[
                annotations.repeat_name.isin(allow), "region_id"].nunique(),
            unrelated_prefix_matches_excluded=sorted(set(annotations.loc[
                annotations.repeat_name.str.startswith("LTR10") &
                ~annotations.repeat_name.isin(allow), "repeat_name"])),
            python=platform.python_version(), pandas=pd.__version__,
            input_sha256=self.inputs, script_sha256=self.digest(Path(__file__)),
            config_sha256=self.digest(self.config_path),
            output_sha256={p.name:self.digest(p) for p in sorted(self.output.glob("*.tsv"))
                           if not p.name.startswith("anchor_hit_")},
            interpretation="TE contribution to human aggregate motif-spacing profiles; not evolutionary conservation or counts of independent primate cases")
        (self.output / "inventory_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps({k:receipt[k] for k in ["status", "total_catalogue_features",
            "ltr10_features_any_support", "ltr10_features_strict_support",
            "human_atlas_ltr10_anchors"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-anchor-counts", action="store_true",
                        help="Attach output of count_anchor_hits.py to strict features")
    FeatureInventory().run(parser.parse_args().with_anchor_counts)
