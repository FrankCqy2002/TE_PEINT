#!/usr/bin/env python3
"""Count real human LTR10 anchors carrying the current supported features.

This is an inventory, not a new discovery test. It keeps the Nov22 feature
intervals, PWM kernels, score thresholds, anchor coordinates, and memberships.
The counts describe the accessibility-ascertained human atlas, not the
nine-primate evolution dataset. No neural model or GPU is used.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd
import pysam
import torch


HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
CORE = ROOT / "src/motif_grammar/spacing/2026-11-22_renormalized_mask_smoothing/results"
TE = ROOT / "src/motif_grammar/spacing/2026-11-22_renormalized_te_support"
SCAN = ROOT / "tests/2026-11-20_anchor_baseline_spacing/results"
REF = ROOT / "data/reference/hocomoco14"
FASTA = ROOT / "data/genome_references/processed/hg38_chromap_primary/hg38_primary_chr1_22_X_Y_M.fa"
ALLOWLIST = ["LTR10A", "LTR10B", "LTR10B1", "LTR10B2", "LTR10C", "LTR10D", "LTR10E", "LTR10F", "LTR10G"]


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


class HumanLTR10HitInventory:
    """Recount positive PWM calls and preserve a genomic-coordinate hit ledger."""

    def __init__(self) -> None:
        self.output = HERE / "results"
        self.input_paths = [
            CORE / "features/unified_features.tsv",
            CORE / "features/feature_by_group_local_support_counts.tsv",
            TE / "results/panel/feature_subfamily_module_support.tsv.gz",
            TE / "annotation/fixed_anchor_TE_overlaps.tsv.gz",
            SCAN / "eligible_anchors.tsv.gz", SCAN / "memberships.npz",
            SCAN / "motif_metadata.tsv", SCAN / "run_manifest.json",
            REF / "motifs_with_rc_aligned.pt",
            REF / "data/hocomoco/H14CORE_annotation.jsonl",
            Path(str(FASTA) + ".fai"), Path(__file__).resolve(),
        ]
        evidence = pd.read_csv(self.input_paths[2], sep="\t")
        evidence = evidence[evidence.group_name.isin(ALLOWLIST)].copy()
        assert evidence.repeat_family.eq("ERV1").all()
        catalogue = pd.read_csv(self.input_paths[0], sep="\t")
        self.features = catalogue[catalogue.feature_id.isin(evidence.feature_id)].copy()
        assert len(self.features) == 280 and self.features.feature_id.is_unique
        self.evidence = evidence
        self.supporting_subfamilies = evidence.groupby("feature_id").group_name.agg(set).to_dict()

        annotations = pd.read_csv(self.input_paths[3], sep="\t")
        annotations = annotations[annotations.repeat_name.isin(ALLOWLIST)].copy()
        assert annotations.region_id.is_unique
        assert annotations.fixed_anchor_contained.all()
        anchors = pd.read_csv(SCAN / "eligible_anchors.tsv.gz", sep="\t")
        with np.load(SCAN / "memberships.npz", allow_pickle=False) as data:
            np.testing.assert_array_equal(anchors.region_id.astype(str), data["region_ids"])
            self.groups = data["groups"].astype(str)
            indices = np.flatnonzero(anchors.region_id.isin(annotations.region_id))
            self.memberships = data["memberships"][indices].copy()
        selected = anchors.iloc[indices].reset_index(drop=True)
        self.anchors = selected.merge(
            annotations[["region_id", "repeat_start", "repeat_end", "repeat_name", "repeat_strand"]],
            on="region_id", how="left", validate="one_to_one", sort=False,
        )
        assert len(self.anchors) == len(annotations) == 128
        self.meta = pd.read_csv(SCAN / "motif_metadata.tsv", sep="\t").set_index("motif_name")
        names = self.features.motif_name.drop_duplicates().tolist()
        self.names = names
        checkpoint = torch.load(REF / "motifs_with_rc_aligned.pt", map_location="cpu", weights_only=False)
        lookup = {name: i for i, name in enumerate(checkpoint["motif_names"])}
        self.kernels = torch.as_tensor(checkpoint["motif_kernels"])[
            [lookup[n] for n in names]
        ].permute(0, 2, 1).float().contiguous()
        assert self.kernels.shape == (len(names), 4, 31)
        self.thresholds = self.meta.loc[names, "support_score_threshold"].to_numpy(np.float32)
        annotation = {r["name"]: r for r in map(json.loads, (REF / "data/hocomoco/H14CORE_annotation.jsonl").read_text().splitlines())}
        np.testing.assert_array_equal(self.thresholds, np.array([
            annotation[n.removesuffix("_RC")]["standard_thresholds"]["0.001"] for n in names
        ], dtype=np.float32))
        for i, name in enumerate(names):
            active = np.flatnonzero(np.any(self.kernels[i].numpy() != 0, axis=0))
            assert active[0] - 15 == self.meta.loc[name, "active_start_offset"]
            assert active[-1] - 15 == self.meta.loc[name, "active_end_offset"]
        # Reuse the previously verified genome identity without claiming a new
        # complete hash of the 3.15-GB FASTA. Every fetched context is hashed below.
        self.previous = json.loads((SCAN / "run_manifest.json").read_text())
        assert FASTA.stat().st_size == self.previous["genome_stat_size"]
        # The frozen scan manifest records absolute paths on its original host.
        # Derive that checkout from its genome entry and verify the same members.
        recorded_genome = Path(self.previous["genome"])
        genome_member = FASTA.relative_to(ROOT)
        if recorded_genome.parts[-len(genome_member.parts):] != genome_member.parts:
            raise ValueError("Genome path differs from the frozen scan manifest")
        recorded_root = recorded_genome.parents[len(genome_member.parts) - 1]
        self.reference_hashes = {
            Path(name).relative_to(recorded_root): value
            for name, value in self.previous["input_sha256"].items()
        }
        for p in [REF / "motifs_with_rc_aligned.pt", REF / "data/hocomoco/H14CORE_annotation.jsonl"]:
            assert digest(p) == self.reference_hashes[p.relative_to(ROOT)]

    def sequences(self) -> tuple[np.ndarray, list[str]]:
        """Fetch exactly the current scan's 535 bases in p53 orientation."""
        words = []
        comp = str.maketrans("ACGT", "TGCA")
        with pysam.FastaFile(str(FASTA)) as genome:
            for row in self.anchors.itertuples():
                center = int(row.p53_center_genomic)
                sequence = genome.fetch(row.chrom, center - 267, center + 268).upper()
                assert len(sequence) == 535 and set(sequence) <= set("ACGT")
                if row.p53_motif_strand == "-":
                    sequence = sequence.translate(comp)[::-1]
                words.append(sequence)
        letters = np.array([65, 67, 71, 84], dtype=np.uint8)
        onehot = np.stack([
            (np.frombuffer(word.encode(), dtype=np.uint8)[:, None] == letters).T for word in words
        ]).astype(np.float32)
        return onehot, words

    def run(self) -> None:
        started = time.monotonic()
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        self.output.mkdir(parents=True, exist_ok=True)
        onehot, words = self.sequences()
        with torch.inference_mode():
            # This is the current scanner's FP32 valid convolution followed by
            # ReLU, evaluated on the CPU with no padding or strand reinterpretation.
            scores = torch.nn.functional.conv1d(torch.from_numpy(onehot), self.kernels).relu().numpy()
        assert scores.shape == (128, len(self.names), 505)
        feature_presence = np.zeros((128, len(self.features)), dtype=bool)
        inside_presence = np.zeros_like(feature_presence)
        records = []
        maximum_score_error = 0.0
        maximum_all_candidate_score_error = 0.0
        checked_candidates = 0
        minimum_margin = float("inf")
        bases = onehot.argmax(axis=1)
        motif_index = {name: i for i, name in enumerate(self.names)}
        for fi, feature in enumerate(self.features.itertuples()):
            mi = motif_index[feature.motif_name]
            meta = self.meta.loc[feature.motif_name]
            lo, hi = int(feature.scoring_start_bp), int(feature.scoring_end_bp)
            assert hi < feature.mask_start_bp or lo > feature.mask_end_bp
            # Feature-local support counts an anchor at most once, even when
            # several neighboring placements pass within the feature interval.
            calls = (scores[:, mi, lo + 252:hi + 253] > self.thresholds[mi]) & (
                scores[:, mi, lo + 252:hi + 253] > 0
            )
            # Independently inspect negative calls too: gather letter weights
            # directly instead of convolution, and compare every candidate.
            window_positions = np.arange(lo + 252, hi + 253)[:, None] + np.arange(31)[None, :]
            window_letters = bases[:, window_positions]
            direct_candidates = self.kernels[mi].numpy()[window_letters, np.arange(31)].astype(np.float64).sum(axis=2)
            direct_calls = direct_candidates > max(0, float(self.thresholds[mi]))
            np.testing.assert_array_equal(calls, direct_calls)
            maximum_all_candidate_score_error = max(maximum_all_candidate_score_error,
                float(np.max(np.abs(scores[:, mi, lo + 252:hi + 253] - np.maximum(0, direct_candidates)))))
            checked_candidates += int(calls.size)
            feature_presence[:, fi] = calls.any(axis=1)
            for ai, di in np.argwhere(calls):
                row = self.anchors.iloc[ai]
                offset = lo + int(di)
                start_rel = offset + int(meta.active_start_offset)
                end_rel = offset + int(meta.active_end_offset)
                center = int(row.p53_center_genomic)
                if row.p53_motif_strand == "+":
                    genomic_start, genomic_end = center + start_rel, center + end_rel + 1
                else:
                    genomic_start, genomic_end = center - end_rel, center - start_rel + 1
                inside = int(row.repeat_start) <= genomic_start and genomic_end <= int(row.repeat_end)
                inside_presence[ai, fi] |= inside
                # Independently sum the selected letter weights in float64,
                # checking every positive witness, not just one example.
                kernel = self.kernels[mi].numpy()
                position = offset + 252
                direct_score = float((onehot[ai, :, position:position + 31].astype(np.float64) * kernel).sum())
                conv_score = float(scores[ai, mi, position])
                maximum_score_error = max(maximum_score_error, abs(conv_score - max(0, direct_score)))
                margin = direct_score - max(0, float(self.thresholds[mi]))
                minimum_margin = min(minimum_margin, margin)
                assert margin > 0, "FP32 threshold call disagrees with direct score"
                modules = [f"M{j:02d}" for j in range(1, 15) if self.memberships[ai, j]]
                passing_here = sorted(set(modules) & set(feature.passing_modules.split(",")))
                partner_strand = row.p53_motif_strand
                if feature.orientation == "RC":
                    partner_strand = "-" if partner_strand == "+" else "+"
                records.append(dict(
                    feature_id=feature.feature_id, motif_name=feature.motif_name,
                    orientation=feature.orientation, region_id=row.region_id,
                    repeat_name=row.repeat_name, chrom=row.chrom,
                    repeat_start=int(row.repeat_start), repeat_end=int(row.repeat_end),
                    repeat_strand=row.repeat_strand, p53_center_genomic=center,
                    p53_motif_strand=row.p53_motif_strand, offset_bp=offset,
                    motif_genomic_start=genomic_start, motif_genomic_end=genomic_end,
                    motif_genomic_strand=partner_strand, motif_inside_same_repeat=inside,
                    p53_oriented_word=words[ai][267 + start_rel:268 + end_rel],
                    score=conv_score, direct_score=direct_score,
                    threshold=float(self.thresholds[mi]), effective_threshold=max(0, float(self.thresholds[mi])),
                    anchor_modules=",".join(modules), passing_modules_here=",".join(passing_here),
                    subfamily_supports_feature=row.repeat_name in self.supporting_subfamilies[feature.feature_id],
                ))
        assert maximum_score_error < 2e-5
        assert maximum_all_candidate_score_error < 2e-5
        ledger = pd.DataFrame(records)
        comp = str.maketrans("ACGT", "TGCA")
        with pysam.FastaFile(str(FASTA)) as genome:
            for hit in ledger.itertuples():
                word = genome.fetch(hit.chrom, hit.motif_genomic_start, hit.motif_genomic_end).upper()
                if hit.p53_motif_strand == "-":
                    word = word.translate(comp)[::-1]
                assert word == hit.p53_oriented_word
        # The recounted subset cannot exceed the saved full-atlas support in any
        # module. This also checks feature order and membership-matrix alignment.
        full_counts = pd.read_csv(CORE / "features/feature_by_group_local_support_counts.tsv", sep="\t").set_index("feature_id")
        subset_counts = self.memberships.astype(np.int64).T @ feature_presence.astype(np.int64)
        expected = full_counts.loc[self.features.feature_id, self.groups].to_numpy().T
        assert (subset_counts <= expected).all()
        summaries = []
        for fi, feature in enumerate(self.features.itertuples()):
            supports = self.supporting_subfamilies[feature.feature_id]
            selected_subfamily = self.anchors.repeat_name.isin(supports).to_numpy()
            passing = [int(m[1:]) for m in feature.passing_modules.split(",")]
            in_passing_module = self.memberships[:, passing].any(axis=1)
            d = dict(
                feature_id=feature.feature_id, motif_name=feature.motif_name,
                scoring_start_bp=int(feature.scoring_start_bp), scoring_end_bp=int(feature.scoring_end_bp),
                all_ltr10_anchor_hits=int(feature_presence[:, fi].sum()),
                all_ltr10_anchor_hits_inside_repeat=int(inside_presence[:, fi].sum()),
                supporting_subfamily_anchor_hits=int((feature_presence[:, fi] & selected_subfamily).sum()),
                supporting_subfamily_anchor_hits_inside_repeat=int((inside_presence[:, fi] & selected_subfamily).sum()),
                supporting_subfamily_passing_module_anchor_hits=int((feature_presence[:, fi] & selected_subfamily & in_passing_module).sum()),
                supporting_subfamily_passing_module_anchor_hits_inside_repeat=int((inside_presence[:, fi] & selected_subfamily & in_passing_module).sum()),
            )
            for subfamily in ALLOWLIST:
                mask = self.anchors.repeat_name.eq(subfamily).to_numpy()
                d[f"{subfamily}_anchor_hits"] = int((feature_presence[:, fi] & mask).sum())
                d[f"{subfamily}_anchor_hits_inside_repeat"] = int((inside_presence[:, fi] & mask).sum())
            summaries.append(d)
        summary = pd.DataFrame(summaries)
        anchors = self.anchors.copy()
        anchors["scan_sequence_sha256"] = [hashlib.sha256(s.encode()).hexdigest() for s in words]
        anchors["anchor_modules"] = [",".join(f"M{j:02d}" for j in range(1, 15) if self.memberships[i, j]) for i in range(len(anchors))]
        files = []
        for name, table in [("anchor_hit_counts.tsv", summary), ("anchor_hit_ledger.tsv.gz", ledger), ("anchor_hit_source_anchors.tsv", anchors)]:
            p = self.output / name
            table.to_csv(p, sep="\t", index=False)
            files.append(p)
        receipt = dict(
            status="complete", analysis="CPU-only recount; no neural inference or discovery retesting",
            population="Human current atlas anchors; accessibility-ascertained, not nine-primate evolution inputs",
            features=len(self.features), directional_motifs=len(self.names), anchors=len(anchors),
            anchors_by_subfamily=anchors.repeat_name.value_counts().sort_index().to_dict(),
            positive_placements=len(ledger), feature_anchor_presences=int(feature_presence.sum()),
            feature_anchor_presences_inside_repeat=int(inside_presence.sum()),
            all_positive_witnesses_independently_scored=True,
            all_candidate_calls_independently_checked=True,
            candidate_calls_checked=checked_candidates,
            maximum_all_candidate_score_error=maximum_all_candidate_score_error,
            all_positive_genomic_coordinate_words_checked=True,
            maximum_fp32_vs_direct_score_error=maximum_score_error,
            smallest_positive_threshold_margin=minimum_margin,
            subset_counts_bounded_by_full_atlas_all_modules=True,
            genome=str(FASTA), genome_current_stat=dict(size=FASTA.stat().st_size, mtime_ns=FASTA.stat().st_mtime_ns),
            genome_sha256_from_previous_verified_scan=self.reference_hashes[FASTA.relative_to(ROOT)],
            genome_full_hash_recomputed_this_inventory=False,
            input_sha256={str(p): digest(p) for p in self.input_paths},
            output_sha256={str(p): digest(p) for p in files},
            seconds=time.monotonic() - started,
            versions=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, torch=torch.__version__, pysam=pysam.__version__),
        )
        (self.output / "anchor_hit_receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        print(json.dumps({k: receipt[k] for k in ["status", "features", "anchors", "positive_placements", "feature_anchor_presences", "seconds"]}))
        print(summary[summary.motif_name.str.startswith(("TEAD", "ZN516", "GABPA", "SPI1", "FOSB"))].to_string(index=False))


if __name__ == "__main__":
    HumanLTR10HitInventory().run()
