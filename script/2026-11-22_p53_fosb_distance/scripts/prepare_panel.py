#!/usr/bin/env python3
"""Find every modeled source carrying the current p53--FOSB spacing feature.

All source crops, folds, subfamilies and qualifying motif instances are retained.
Exact source DNA is scored once, but every provenance row is preserved. Full
annotation copies are scanned only to audit omissions caused by pairing/cropping.
No model predictions or observed partner targets select the panel.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np


HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
SCANNER_PATH = ROOT / "tests/2026-11-20_p53_categorical_jacobian/scripts/select_pairs.py"
spec = importlib.util.spec_from_file_location("fosb_frozen_motif_scanner", SCANNER_PATH)
scanner_module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = scanner_module
spec.loader.exec_module(scanner_module)
P53 = "P53.H14CORE.0.P.B"
FOSB = "FOSB.H14CORE.1.M.C"
TEAD = "TEAD1.H14CORE.2.S.C"
FOLDS = ("train", "validation", "test")


def dna_hash(sequence):
    return hashlib.sha256(sequence.encode()).hexdigest()


def reverse_complement(sequence):
    return sequence.translate(str.maketrans("ACGT", "TGCA"))[::-1]


def overlap(left, right):
    return max(0, min(left["end"], right["end"]) - max(left["start"], right["start"]))


def write_table(path, rows):
    if not rows:
        raise ValueError(f"Refuse to write a table without a schema: {path}")
    with path.open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


class DisjointGroups:
    """Merge related-group labels bridged by identical or RC-identical DNA."""

    def __init__(self):
        self.parent = {}

    def find(self, value):
        self.parent.setdefault(value, value)
        if self.parent[value] != value:
            self.parent[value] = self.find(self.parent[value])
        return self.parent[value]

    def union(self, values):
        values = sorted(set(values))
        if not values:
            return
        for value in values:
            self.find(value)
        for value in values[1:]:
            left, right = sorted((self.find(values[0]), self.find(value)))
            self.parent[right] = left


class FOSBPanelPreparer:
    """Audit frozen inputs, enumerate motif sites and preserve sampling lineage."""

    def __init__(self):
        self.output = HERE / "results"
        self.output.mkdir(parents=True, exist_ok=True)
        self.split = ROOT / "data/ltr10_evolution/processed/2026-11-16_branch_split"
        self.copy_path = ROOT / "data/ltr10_evolution/processed/2026-11-16_no_alt/copies.jsonl"
        self.models_path = ROOT / "src/te_evolution/ltr10c_evolution/config/frozen_grammar/motif_models.json"
        self.catalogue_path = ROOT / "src/motif_grammar/spacing/2026-11-22_renormalized_mask_smoothing/results/features/unified_features.tsv"
        self.scanner = scanner_module.MotifScanner(self.models_path)
        self.cache = {}
        self.hashes = {}

    def load_inputs(self):
        receipt_path = self.split / "split_receipt.json"
        receipt = json.loads(receipt_path.read_text())
        expected = receipt["input_sha256"] | receipt["output_sha256"]
        for path in [self.copy_path, self.models_path, self.catalogue_path, receipt_path,
                     SCANNER_PATH, Path(__file__), *(self.split / f"{f}_pairs.tsv" for f in FOLDS)]:
            key, value = str(path.relative_to(ROOT)), scanner_module.sha256(path)
            if key in expected and expected[key] != value:
                raise ValueError(f"Frozen input changed: {path}")
            self.hashes[key] = value
        catalogue = {r["feature_id"]: r for r in scanner_module.tsv(self.catalogue_path)}
        for fid, name, lo, hi, width, center in [
            ("C00088", FOSB, 34, 38, 11, 5), ("C00445", TEAD, 80, 84, 19, 9)
        ]:
            row, model = catalogue[fid], self.scanner.models[name]
            assert row["motif_name"] == name and row["orientation"] == "direct"
            assert (int(row["scoring_start_bp"]), int(row["scoring_end_bp"])) == (lo, hi)
            assert (model["width"], model["center"]) == (width, center)
        assert np.isclose(self.scanner.models[P53]["threshold"], 1.01961, atol=1e-12)

        # Compare actual current aligned kernels against the frozen scalar
        # matrices. No imported plotting/catalogue name substitutes for this.
        import torch
        kernel_path = ROOT / "data/reference/hocomoco14/motifs_with_rc_aligned.pt"
        annotation_path = ROOT / "data/reference/hocomoco14/data/hocomoco/H14CORE_annotation.jsonl"
        current = torch.load(kernel_path, map_location="cpu", weights_only=False)
        lookup = {name: i for i, name in enumerate(current["motif_names"])}
        annotation = {r["name"]: r for r in map(json.loads, annotation_path.read_text().splitlines())}
        self.motif_checks = {}
        for name in (P53, FOSB, TEAD):
            frozen = self.scanner.models[name]
            kernel = np.asarray(current["motif_kernels"][lookup[name]], dtype=float).T
            active = np.flatnonzero(np.any(kernel != 0, axis=0))
            observed = kernel[:, active[0]:active[-1]+1]
            wanted = np.asarray(frozen["pwm"], dtype=float)
            np.testing.assert_array_equal(observed, wanted)
            assert active[0] - 15 == -frozen["center"]
            raw_threshold = annotation[name]["standard_thresholds"]["0.001"]
            assert float(frozen["threshold"]) == max(0, float(raw_threshold))
            self.motif_checks[name] = dict(width=frozen["width"], center=frozen["center"],
                threshold=frozen["threshold"], raw_p001_threshold=raw_threshold,
                current_and_frozen_pwm_max_abs_difference=0.0)
        for path in (kernel_path, annotation_path):
            self.hashes[str(path.relative_to(ROOT))] = scanner_module.sha256(path)

        self.copies = {r["copy_id"]: r for r in map(json.loads, self.copy_path.read_text().splitlines())}
        self.rows = {f: scanner_module.tsv(self.split / f"{f}_pairs.tsv") for f in FOLDS}
        self.training_hashes = {"source": Counter(), "target": Counter()}
        for row in self.rows["train"]:
            for role, counts in self.training_hashes.items():
                counts[dna_hash(self.crop(row, role))] += 1

    def crop(self, row, role="source"):
        sequence = self.copies[row[f"{role}_id"]]["sequence"]
        start, end = int(row[f"{role}_start"]), int(row[f"{role}_end"])
        assert 0 <= start < end <= len(sequence)
        result = sequence[start:end]
        assert not (set(result) - set("ACGT"))
        return result

    def annotate(self, sequence):
        """Preserve every eligible p53 anchor and every partner placement.

        All coordinates are native TE input positions. Signed spacing uses the
        p53 direction. The sequences themselves are never reoriented for scoring.
        """
        digest = dna_hash(sequence)
        if digest in self.cache:
            return self.cache[digest]
        p53_hits = self.scanner.scan(sequence, P53)
        fosb_hits = self.scanner.scan(sequence, FOSB) if p53_hits else []
        anchors, features = [], []
        tead_hits = None
        for p53 in sorted(p53_hits, key=lambda x: (x["start"], x["strand"])):
            sign = 1 if p53["strand"] == "+" else -1
            direct = [h for h in fosb_hits if h["strand"] == p53["strand"] and not overlap(p53, h)]
            focal = [h for h in direct if 34 <= sign*(h["center"]-p53["center"]) <= 38]
            if not focal:
                continue
            anchor_id = f"p53_{p53['start']}_{p53['strand']}"
            anchors.append(dict(p53, anchor_id=anchor_id))
            controls = [h for h in direct if -250 <= sign*(h["center"]-p53["center"]) <= 250
                        and not 34 <= sign*(h["center"]-p53["center"]) <= 38
                        and not any(overlap(h, f) for f in focal)]
            if tead_hits is None:
                tead_hits = self.scanner.scan(sequence, TEAD)
            teads = [h for h in tead_hits if h["strand"] == p53["strand"]
                     and 80 <= sign*(h["center"]-p53["center"]) <= 84
                     and not overlap(p53, h) and not any(overlap(h, f) for f in focal)]
            for role, fid, hits in [("focal", "C00088", focal),
                                    ("same_motif_control", None, controls),
                                    ("tead_comparator", "C00445", teads)]:
                for hit in sorted(hits, key=lambda h: (h["start"], h["end"], h["strand"])):
                    features.append(dict(hit, name=f"{anchor_id}_{role}_{hit['start']}_{hit['strand']}",
                        role=role, anchor_id=anchor_id, feature_id=fid,
                        spacing_bp=sign*(hit["center"]-p53["center"]),
                        relative_orientation="direct", p53overlap=False))
        result = dict(anchors=anchors, features=features, total_p53_hits=len(p53_hits))
        self.cache[digest] = result
        return result

    def select(self):
        by_dna = {}
        by_rc = defaultdict(set)
        all_source_rows = []
        for fold in FOLDS:
            for index, row in enumerate(self.rows[fold]):
                source = self.crop(row)
                digest = dna_hash(source)
                rc_digest = dna_hash(reverse_complement(source))
                # Grouping sees every frozen source row, including unselected
                # intermediates that might connect two selected groups.
                by_rc[min(digest, rc_digest)].add(row["source_group"])
                annotation = self.annotate(source)
                if not annotation["anchors"]:
                    continue
                provenance = dict(fold=fold, origin_row_index=index, source_id=row["source_id"],
                    source_start=int(row["source_start"]), source_end=int(row["source_end"]),
                    source_group=row["source_group"], source_species=row["source_species"],
                    source_subfamily=row["source_subfamily"])
                all_source_rows.append(dict(provenance, sequence_sha256=digest))
                if digest not in by_dna:
                    exact = {role: counts[digest] for role, counts in self.training_hashes.items()}
                    rc = {role: counts[rc_digest] for role, counts in self.training_hashes.items()}
                    by_dna[digest] = dict(provenance, source=source, sequence_sha256=digest,
                        reverse_complement_sha256=rc_digest, canonical_rc_sha256=min(digest, rc_digest),
                        training_exact_match=bool(sum(exact.values())), training_rc_match=bool(sum(rc.values())),
                        training_exact_match_counts_by_role=exact, training_rc_match_counts_by_role=rc,
                        equivalent_source_provenance=[], source_p53_anchors=annotation["anchors"],
                        source_p53=annotation["anchors"][0], features=annotation["features"],
                        total_p53_hits=annotation["total_p53_hits"])
                by_dna[digest]["equivalent_source_provenance"].append(provenance)
        records = list(by_dna.values())
        components = DisjointGroups()
        for record in records:
            provenances = record["equivalent_source_provenance"]
            for field, name in [("source_group", "source_groups"), ("source_species", "source_species_all"),
                                ("source_subfamily", "source_subfamilies"), ("fold", "source_folds"),
                                ("source_id", "source_ids")]:
                record[name] = sorted({p[field] for p in provenances})
        for labels in by_rc.values():
            components.union(labels)
        component_members = defaultdict(set)
        for group in components.parent:
            component_members[components.find(group)].add(group)
        for i, record in enumerate(records, 1):
            group = components.find(record["source_groups"][0])
            members = sorted(component_members[group])
            record["sample_id"] = f"fosb_{i:05d}"
            record["aggregation_group"] = "ag_" + hashlib.sha256("|".join(members).encode()).hexdigest()[:16]
            record["aggregation_group_members"] = members
            record["exposure_stratum"] = "training_exposed" if (
                record["training_exact_match"] or record["training_rc_match"]) else (
                "test_unmatched" if "test" in record["source_folds"] else "validation_unmatched")
        return records, all_source_rows

    def full_copy_audit(self, records, selected_rows):
        """Audit full-copy carriers without introducing full-copy model inputs."""
        selected_ids = {r["source_id"] for r in selected_rows}
        paired_ids = {r["source_id"] for rows in self.rows.values() for r in rows}
        output = []
        for copy_id, copy in self.copies.items():
            annotation = self.annotate(copy["sequence"])
            if not annotation["anchors"]:
                continue
            output.append(dict(copy_id=copy_id, species=copy["species"], subfamily=copy["subfamily"],
                sequence_length=len(copy["sequence"]), full_copy_qualifying_anchors=len(annotation["anchors"]),
                full_copy_focal_instances=sum(f["role"] == "focal" for f in annotation["features"]),
                appears_as_model_source=copy_id in paired_ids,
                qualifying_source_crop_available=copy_id in selected_ids,
                omission_reason=("none" if copy_id in selected_ids else
                    "feature_missing_after_frozen_crop" if copy_id in paired_ids else "no_model_source_pair")))
        assert selected_ids <= {r["copy_id"] for r in output}
        write_table(self.output / "full_copy_fosb_audit.tsv", output)
        return output

    def run(self):
        started = time.monotonic()
        self.load_inputs()
        records, source_rows = self.select()
        if not records:
            raise RuntimeError("No qualifying source exists")
        full = self.full_copy_audit(records, source_rows)
        manifest = self.output / "source_manifest.jsonl"
        with manifest.open("w") as handle:
            for r in records:
                handle.write(json.dumps(r, sort_keys=True) + "\n")
        with (self.output / "sources.fa").open("w") as handle:
            for r in records:
                handle.write(f">{r['sample_id']} {r['source_id']} exposure={r['exposure_stratum']}\n{r['source']}\n")
        features = []
        provenance = []
        for r in records:
            for p in r["equivalent_source_provenance"]:
                provenance.append(dict(sample_id=r["sample_id"], **p))
            for f in r["features"]:
                features.append(dict(sample_id=r["sample_id"], exposure_stratum=r["exposure_stratum"],
                    aggregation_group=r["aggregation_group"], source_id=r["source_id"], **f))
        write_table(self.output / "source_features.tsv", features)
        write_table(self.output / "source_provenance.tsv", provenance)
        def counts_for(selected):
            return dict(unique_source_dna=len(selected),
                source_copy_ids=len({p["source_id"] for r in selected for p in r["equivalent_source_provenance"]}),
                related_groups=len({g for r in selected for g in r["source_groups"]}),
                aggregation_groups=len({r["aggregation_group"] for r in selected}),
                species=sorted({s for r in selected for s in r["source_species_all"]}),
                subfamilies=sorted({s for r in selected for s in r["source_subfamilies"]}),
                qualifying_p53_anchors=sum(len(r["source_p53_anchors"]) for r in selected),
                feature_instances=dict(Counter(f["role"] for r in selected for f in r["features"])),
                sources_with_same_motif_control=sum(any(f["role"] == "same_motif_control" for f in r["features"]) for r in selected),
                sources_with_tead_comparator=sum(any(f["role"] == "tead_comparator" for f in r["features"]) for r in selected))
        receipt = dict(status="complete", selection="all qualifying frozen source crops; no response-based selection",
            focal=dict(feature_id="C00088", model=FOSB, interval=[34,38], orientation="direct"),
            p53_threshold_convention="prior evolution pilot p=0.001 threshold; current human atlas initially uses a different anchor ascertainment",
            same_motif_control="any other signed distance in [-250,250], same p53 anchor/orientation, disjoint p53 and every focal FOSB footprint at that anchor",
            aggregation_group_construction="connected components of source_group labels joined by exact or RC-equivalent crop DNA across ALL frozen source rows before exposure splitting",
            other_motif_comparator="current C00445 TEAD19 +80..84, same p53 anchor and orientation, nonoverlapping focal",
            motif_checks=self.motif_checks, source_row_counts={f:len(rows) for f,rows in self.rows.items()},
            qualifying_rows_by_fold=dict(Counter(r["fold"] for r in source_rows)),
            overall=counts_for(records), by_exposure={e:counts_for([r for r in records if r["exposure_stratum"]==e])
                for e in ("training_exposed", "validation_unmatched", "test_unmatched")},
            full_copy_audit=dict(total_curated_copies=len(self.copies), full_copy_carriers=len(full),
                omissions=dict(Counter(r["omission_reason"] for r in full))),
            merged_group_components=[sorted(v) for v in sorted(
                {tuple(r["aggregation_group_members"]) for r in records}) if len(v)>1],
            rc_equivalent_dna_pair_count=sum(1 for h,count in Counter(r["canonical_rc_sha256"] for r in records).items() if count>1),
            input_sha256=self.hashes,
            output_sha256={p.name:scanner_module.sha256(p) for p in self.output.iterdir()
                if p.name in ["source_manifest.jsonl", "sources.fa", "source_features.tsv", "source_provenance.tsv", "full_copy_fosb_audit.tsv"]},
            seconds=time.monotonic()-started, python=platform.python_version(), numpy=np.__version__)
        (self.output / "selection_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps({k:receipt[k] for k in ["status","qualifying_rows_by_fold","overall","by_exposure","full_copy_audit","seconds"]}), flush=True)


if __name__ == "__main__":
    FOSBPanelPreparer().run()
