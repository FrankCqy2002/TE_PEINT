"""Nine-assembly LTR10 curation independent of human orthology.

Keep an inclusive inventory and a separate endpoint-supported modeling subset.
Boundary evidence is automated and explicitly scored, not called manual review.
All accepted strings are contiguous substrings of a native assembly; no deleted
consensus columns or nested repeats are spliced out of training targets.
"""

from __future__ import annotations

import gzip
import json
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pysam
import yaml
from Bio import Align, SeqIO
from common import (
    WorkflowConfig,
    read_table,
    reverse_complement,
    seqhash,
    sha256,
    write_json,
    write_table,
)
from preparation import CoordinateMap


class RepeatIndex:
    """Retain only repeat records near candidate intervals, with bounded memory."""

    def __init__(self, path, seeds, margin):
        self.bins = defaultdict(list)
        wanted = set()
        for row in seeds:
            for index in range(
                max(0, row["start"] - margin) // 4096, (row["end"] + margin) // 4096 + 1
            ):
                wanted.add((row["chromosome"], index))
        with gzip.open(path, "rt") as handle:
            for line in handle:
                fields = line.rstrip().split("\t")
                chrom, start, end = fields[5], int(fields[6]), int(fields[7])
                keys = [(chrom, i) for i in range(start // 4096, end // 4096 + 1)]
                if not any(key in wanted for key in keys):
                    continue
                row = {
                    "chromosome": chrom,
                    "start": start,
                    "end": end,
                    "strand": fields[9],
                    "name": fields[10],
                    "family": fields[12],
                }
                for key in keys:
                    if key in wanted:
                        self.bins[key].append(row)

    def overlap(self, chrom, start, end):
        result = {}
        for index in range(start // 4096, end // 4096 + 1):
            for row in self.bins.get((chrom, index), []):
                if row["start"] < end and row["end"] > start:
                    result[tuple(row.values())] = row
        return list(result.values())


class BoundaryEvidence:
    """Use terminal anchors, competing models and gap-penalty sensitivity.

    Internal deletions do not reduce endpoint coverage. Unknown consensus bases
    are wildcard positions and are excluded from identity denominators.
    """

    def __init__(self, references, settings):
        self.references, self.settings = references, settings
        self.aligner = self.make_aligner(-5)
        self.sensitivity = self.make_aligner(-8)
        self.local = self.make_aligner(-5)
        self.local.mode = "local"

    @staticmethod
    def make_aligner(gap):
        value = Align.PairwiseAligner(
            mode="global",
            match_score=2,
            mismatch_score=-2,
            open_gap_score=gap,
            extend_gap_score=-1,
        )
        value.wildcard = "N"
        value.left_insertion_score = value.right_insertion_score = 0
        return value

    @staticmethod
    def details(ref, seq, alignment, window=25):
        positions = [
            (i, j)
            for a, b in zip(*alignment.aligned)
            for i, j in zip(range(*a), range(*b))
        ]
        valid = [(i, j) for i, j in positions if ref[i] in "ACGT" and seq[j] in "ACGT"]
        anchors = []
        for lower, upper in [(0, window), (len(ref) - window, len(ref))]:
            pairs = [(i, j) for i, j in valid if lower <= i < upper]
            anchors.append(
                {
                    "aligned": len(pairs),
                    "identity": sum(ref[i] == seq[j] for i, j in pairs)
                    / max(1, len(pairs)),
                }
            )
        return {
            "start": int(alignment.aligned[1][0][0]),
            "end": int(alignment.aligned[1][-1][1]),
            "reference_start": int(alignment.aligned[0][0][0]),
            "reference_end": int(alignment.aligned[0][-1][1]),
            "aligned_bases": len(valid),
            "identity": sum(ref[i] == seq[j] for i, j in valid) / max(1, len(valid)),
            "anchors": anchors,
            "consensus_coverage": len(positions) / len(ref),
            "inserted_bases": (
                int(alignment.aligned[1][-1][1]) - int(alignment.aligned[1][0][0])
            )
            - len(positions),
            "deleted_consensus_bases": len(ref) - len(positions),
        }

    def inspect(self, sequence):
        variant_scores = {
            name: float(self.aligner.score(ref, sequence))
            for name, ref in self.references.items()
        }
        scores = {}
        for name, score in variant_scores.items():
            family = name.split("@")[0]
            scores[family] = max(scores.get(family, float("-inf")), score)
        order = sorted(scores, key=lambda name: (-scores[name], name))
        family, runner_up = order[:2]
        model_id = max(
            (name for name in variant_scores if name.split("@")[0] == family),
            key=lambda name: variant_scores[name],
        )
        ref = self.references[model_id]
        matches = self.aligner.align(ref, sequence)
        alignment = matches[0]
        evidence = self.details(ref, sequence, alignment)
        margin = (scores[family] - scores[runner_up]) / max(1, abs(scores[family]))
        reasons = []
        if (
            evidence["aligned_bases"] < self.settings["min_aligned_bases"]
            or evidence["identity"] < self.settings["min_identity"]
        ):
            reasons.append("weak_homology")
        if margin < self.settings["assignment_margin"]:
            reasons.append("ambiguous_subfamily")
        if (
            evidence["reference_start"] > self.settings["terminal_tolerance"]
            or len(ref) - evidence["reference_end"]
            > self.settings["terminal_tolerance"]
        ):
            reasons.append("unsupported_reference_terminus")
        if any(
            a["aligned"] < self.settings["anchor_min_bases"]
            or a["identity"] < self.settings["anchor_min_identity"]
            for a in evidence["anchors"]
        ):
            reasons.append("weak_terminal_anchor")
        # Check several tied optimal paths; an unenumerated tie set is explicitly
        # recorded rather than interpreted as a unique biological boundary.
        tie_count = 0
        for i in range(1, 16):
            try:
                alt = matches[i]
            except IndexError:
                break
            tie_count += 1
            if (int(alt.aligned[1][0][0]), int(alt.aligned[1][-1][1])) != (
                evidence["start"],
                evidence["end"],
            ):
                reasons.append("tied_boundary_ambiguity")
                break
        alternate = self.details(
            ref, sequence, self.sensitivity.align(ref, sequence)[0]
        )
        if (
            max(abs(evidence[k] - alternate[k]) for k in ["start", "end"])
            > self.settings["boundary_sensitivity_bp"]
        ):
            reasons.append("boundary_gap_penalty_sensitive")
        # Global alignment can force missing terminal DNA onto unrelated flanks.
        # Require a positive-scoring local alignment to independently reach both
        # reference ends; high overall identity alone cannot establish endpoints.
        local_matches = self.local.align(ref, sequence)
        try:
            local = self.details(ref, sequence, local_matches[0])
        except IndexError:
            local = {
                "reference_start": len(ref),
                "reference_end": 0,
                "start": -1,
                "end": -1,
            }
        if (
            local["reference_start"] > self.settings["terminal_tolerance"]
            or len(ref) - local["reference_end"] > self.settings["terminal_tolerance"]
        ):
            reasons.append("local_alignment_does_not_support_termini")
        evidence["local_reference_bounds"] = [
            local["reference_start"],
            local["reference_end"],
        ]
        evidence["local_observed_bounds"] = [local["start"], local["end"]]
        evidence.update(
            assignment_scores=scores,
            model_scores=variant_scores,
            model_id=model_id,
            model_sequence_sha256=seqhash(ref),
            assignment_margin=margin,
            alternate_boundary=[alternate["start"], alternate["end"]],
            examined_alternative_alignments=tie_count,
        )
        return family, evidence, sorted(set(reasons)), alignment


class NineSpeciesCurator:
    """Merge annotation/search evidence, then curate every locus independently."""

    def __init__(self, config):
        self.config, self.settings = config, config.values["curation"]
        self.root, self.output = config.path_for("assemblies"), config.output
        members = yaml.safe_load(config.path_for("membership").read_text())["members"]
        self.members = {r["name"]: r for r in members}
        self.references = {
            name: str(
                next(
                    SeqIO.parse(
                        config.path_for("references") / row["consensus"], "fasta"
                    )
                ).seq
            ).upper()
            for name, row in self.members.items()
        }
        if "curated_models" in config.values["paths"]:
            model_path = config.path_for("curated_models")
            for model in yaml.safe_load(model_path.read_text())["models"]:
                path = model_path.parent / model["file"]
                if (
                    sha256(path) != model["sha256"]
                    or model["family"] not in self.members
                ):
                    raise ValueError("Unverified local family model")
                self.references[model["family"] + "@" + model["model_id"]] = str(
                    next(SeqIO.parse(path, "fasta")).seq
                ).upper()
        self.orthology = {
            r["interval_id"]: r
            for r in read_table(
                config.path_for("legacy")
                / "processed/orthology_mapping/tables/copy_orthology.tsv.gz"
            )
        }
        self.proviruses = {}
        for row in read_table(
            config.path_for("legacy")
            / "processed/structural_context/selected_pairs.tsv"
        ):
            if row["accepted"].lower() == "true":
                for side in ["left", "right"]:
                    cid = f"hg38|{row['chrom']}:{row[side + '_start']}-{row[side + '_end']}|{row[side + '_name']}|{row['strand']}"
                    self.proviruses[cid] = "hg38_structural_" + row["pair_id"]

    def inventory(self, assembly):
        originals = read_table(
            self.config.path_for("legacy")
            / f"raw/all_subfamilies/{assembly}.LTR10.rmsk.tsv"
        )
        seeds = []
        for row in originals:
            seeds.append(
                {
                    "assembly": assembly,
                    "species": row["species"],
                    "chromosome": row["genoName"],
                    "start": int(row["genoStart"]),
                    "end": int(row["genoEnd"]),
                    "strand": row["strand"],
                    "original_annotations": [row],
                    "original_ids": [row["interval_id"]],
                    "search_hits": [],
                }
            )
        # Genomic overlap reconciles duplicate searches against related models;
        # candidate generation never filters on a human anchor or species count.
        by_chrom = defaultdict(list)
        for row in seeds:
            by_chrom[(row["chromosome"], row["strand"])].append(row)
        novel = []
        with (self.root / assembly / "ltr10_search.tsv").open() as handle:
            for line in handle:
                f = line.split()
                if int(f[3]) < self.settings["discovery_min_alignment"]:
                    continue
                hit = {
                    "family": f[0].split("|")[0],
                    "start": min(int(f[6]), int(f[7])) - 1,
                    "end": max(int(f[6]), int(f[7])),
                    "identity": float(f[2]) / 100,
                    "query_start": int(f[4]) - 1,
                    "query_end": int(f[5]),
                    "bitscore": float(f[9]),
                }
                strand = "+" if int(f[6]) <= int(f[7]) else "-"
                key = (f[1], strand)
                overlapping = [
                    r
                    for r in by_chrom[key]
                    if min(r["end"], hit["end"]) - max(r["start"], hit["start"])
                    >= min(50, (hit["end"] - hit["start"]) * 0.5)
                ]
                if overlapping:
                    for row in overlapping:
                        row["search_hits"].append(hit)
                else:
                    row = {
                        "assembly": assembly,
                        "species": originals[0]["species"],
                        "chromosome": f[1],
                        "start": hit["start"],
                        "end": hit["end"],
                        "strand": strand,
                        "original_annotations": [],
                        "original_ids": [],
                        "search_hits": [hit],
                    }
                    by_chrom[key].append(row)
                    novel.append(row)
        seeds.extend(novel)
        # Adjacent, nonoverlapping annotation fragments may belong to one copy.
        # Retain the intervening native DNA and let nested-repeat/endpoint QC
        # decide admission. Shared RepeatMasker IDs alone are not sufficient.
        merged = []
        for key, rows in sorted(by_chrom.items()):
            rows.sort(key=lambda r: r["start"])
            for row in rows:
                prev = (
                    merged[-1]
                    if merged
                    and (merged[-1]["chromosome"], merged[-1]["strand"]) == key
                    else None
                )
                join = False
                if (
                    prev
                    and row["original_annotations"]
                    and prev["original_annotations"]
                ):
                    a, b = (
                        prev["original_annotations"][-1],
                        row["original_annotations"][0],
                    )
                    gap = row["start"] - prev["end"]
                    qa = abs(int(a["repStart"] if key[1] == "+" else a["repLeft"]))
                    qb = abs(int(b["repStart"] if key[1] == "+" else b["repLeft"]))
                    collinear = (
                        int(a["repEnd"]) <= qb + 5
                        if key[1] == "+"
                        else int(b["repEnd"]) <= qa + 5
                    )
                    join = (
                        a["repName"] == b["repName"]
                        and 0 <= gap <= self.settings["fragment_max_gap"]
                        and collinear
                        and row["end"] - prev["start"] <= self.settings["max_length"]
                    )
                if join:
                    prev["end"] = row["end"]
                    for field in [
                        "original_annotations",
                        "original_ids",
                        "search_hits",
                    ]:
                        prev[field].extend(row[field])
                else:
                    merged.append(dict(row))
        return merged, len(originals), len(novel)

    def run_assembly(self, assembly):
        directory = self.output / "assembly_curation" / assembly
        directory.mkdir(parents=True, exist_ok=True)
        receipt_file = directory / "receipt.json"
        input_hashes = {
            "search": sha256(self.root / assembly / "ltr10_search.tsv"),
            "search_receipt": sha256(self.root / assembly / "search_receipt.json"),
            "original_annotations": sha256(
                self.config.path_for("legacy")
                / f"raw/all_subfamilies/{assembly}.LTR10.rmsk.tsv"
            ),
            "membership": sha256(self.config.path_for("membership")),
            "models": {name: seqhash(seq) for name, seq in self.references.items()},
        }
        if receipt_file.exists():
            receipt = json.loads(receipt_file.read_text())
            if (
                receipt.get("input_sha256") == input_hashes
                and receipt["config_sha256"] == sha256(self.config.path)
                and receipt["code_sha256"] == sha256(Path(__file__))
            ):
                return receipt
            if (self.output / "splits.tsv").exists():
                raise RuntimeError(
                    f"Frozen assembly configuration changed: {assembly}; use a new version"
                )
            write_json(directory / "previous_unfrozen_receipt.json", receipt)
        seeds, original_count, novel_count = self.inventory(assembly)
        repeats = RepeatIndex(self.root / assembly / "rmsk.txt.gz", seeds, 512)
        genome = pysam.FastaFile(str(self.root / assembly / f"{assembly}.fa"))
        reviewer = BoundaryEvidence(self.references, self.settings)
        candidates, contexts = [], {}
        started = time.time()
        for index, seed in enumerate(seeds):
            chrom, start, end = seed["chromosome"], seed["start"], seed["end"]
            reasons = []
            if any(x in chrom.lower() for x in ["_alt", "_hap", "_fix"]):
                reasons.append("alternative_haplotype")
            if chrom not in genome.references:
                family = (
                    seed["original_annotations"][0]["repName"]
                    if seed["original_annotations"]
                    else seed["search_hits"][0]["family"]
                )
                candidates.append(
                    {
                        "copy_id": f"{assembly}|{chrom}:{start}-{end}|{family}|{seed['strand']}",
                        "assembly": assembly,
                        "species": seed["species"],
                        "chromosome": chrom,
                        "start": start,
                        "end": end,
                        "strand": seed["strand"],
                        "subfamily": family,
                        "sequence": "",
                        "sequence_sha256": seqhash(""),
                        "length": 0,
                        "orthology_group": "",
                        "orthology_groups": [],
                        "provirus_id": "",
                        "provirus_ids": [],
                        "original_ids": seed["original_ids"],
                        "original_annotations": seed["original_annotations"],
                        "discovery_only": not seed["original_annotations"],
                        "exclusion_reasons": sorted(
                            set(reasons + ["reference_contig_unavailable"])
                        ),
                        "boundary_status": "not_assessed_reference_unavailable",
                        "boundary_evidence": {},
                    }
                )
                continue
            if start < 0 or end > genome.get_reference_length(chrom) or end <= start:
                raise ValueError("Invalid source interval")
            left, right = (
                max(0, start - self.settings["boundary_search_flank"]),
                min(
                    genome.get_reference_length(chrom),
                    end + self.settings["boundary_search_flank"],
                ),
            )
            context = genome.fetch(chrom, left, right).upper()
            if seed["strand"] == "-":
                context = reverse_complement(context)
            family, evidence, failures, alignment = reviewer.inspect(context)
            reasons.extend(failures)
            qstart, qend = evidence["start"], evidence["end"]
            proposed_start, proposed_end = (
                (left + qstart, left + qend)
                if seed["strand"] == "+"
                else (right - qend, right - qstart)
            )
            sequence = context[qstart:qend]
            if proposed_start >= end or proposed_end <= start:
                reasons.append("alignment_moved_to_neighbor")
            if (
                not self.settings["min_length"]
                <= len(sequence)
                <= self.settings["max_length"]
            ):
                reasons.append("length_outside_model_range")
            if set(sequence) - set("ACGT"):
                reasons.append("assembly_unknown_bases")
            overlaps = repeats.overlap(chrom, proposed_start, proposed_end)
            incompatible = [
                r
                for r in overlaps
                if r["name"] not in self.members
                and min(r["end"], proposed_end) - max(r["start"], proposed_start)
                >= self.settings["neighbor_overlap_tolerance"]
            ]
            if incompatible:
                reasons.append("nested_or_competing_repeat")
            native_left, native_right = (
                proposed_start - self.settings["native_flank"],
                proposed_end + self.settings["native_flank"],
            )
            native = ""
            if native_left < 0 or native_right > genome.get_reference_length(chrom):
                reasons.append("insufficient_native_context")
            else:
                native = genome.fetch(chrom, native_left, native_right).upper()
                if seed["strand"] == "-":
                    native = reverse_complement(native)
                if set(native) - set("ACGT"):
                    reasons.append("assembly_unknown_context")
                if (
                    native[
                        self.settings["native_flank"] : self.settings["native_flank"]
                        + len(sequence)
                    ]
                    != sequence
                ):
                    raise ValueError("Native strand/sequence mapping failed")
            cid = f"{assembly}|{chrom}:{proposed_start}-{proposed_end}|{family}|{seed['strand']}"
            orthology = sorted(
                {
                    self.orthology[i]["ortholog_group"]
                    for i in seed["original_ids"]
                    if i in self.orthology
                    and self.orthology[i]["orthology_status"]
                    == "reciprocal_chain_supported"
                    and self.orthology[i]["ortholog_group"]
                }
            )
            proviruses = sorted(
                {
                    self.proviruses[i]
                    for i in seed["original_ids"]
                    if i in self.proviruses
                }
            )
            mapping = CoordinateMap.consensus(alignment, len(context))[qstart:qend]
            row = {
                "copy_id": cid,
                "assembly": assembly,
                "species": seed["species"],
                "chromosome": chrom,
                "start": proposed_start,
                "end": proposed_end,
                "strand": seed["strand"],
                "subfamily": family,
                "repName": family,
                "repFamily": "ERV1",
                "repClass": "LTR",
                "component": "terminal_LTR",
                "orthology_group": orthology[0] if len(orthology) == 1 else "",
                "orthology_groups": orthology,
                "provirus_id": proviruses[0] if len(proviruses) == 1 else "",
                "provirus_ids": proviruses,
                "homology_group": family,
                "library_release": "Dfam_explicit_v4_models_2026-11-13",
                "library_accession": self.members[family]["accession"],
                "sequence": sequence,
                "sequence_sha256": seqhash(sequence),
                "length": len(sequence),
                "original_annotations": seed["original_annotations"],
                "original_ids": seed["original_ids"],
                "discovery_hits": seed["search_hits"],
                "discovery_only": not seed["original_annotations"],
                "annotation_fragment_count": len(seed["original_annotations"]),
                "original_start": start,
                "original_end": end,
                "boundary_evidence": evidence,
                "neighboring_repeats": overlaps,
                "coordinate_map": {
                    "genomic": CoordinateMap.genomic(
                        proposed_start, proposed_end, seed["strand"]
                    ),
                    "consensus": mapping,
                },
                "exclusion_reasons": sorted(set(reasons)),
                "boundary_status": "automated_endpoint_supported"
                if not reasons
                else "uncertain_or_ineligible",
                "native_context_interval": [native_left, native_right],
                "curation_rule": "nine_species_terminal_anchors_v3",
            }
            candidates.append(row)
            if not reasons:
                contexts[cid] = {
                    "sequence": native,
                    "source_offset": self.settings["native_flank"],
                    "assembly": assembly,
                    "chromosome": chrom,
                    "strand": seed["strand"],
                    "genomic_start": native_left,
                    "genomic_end": native_right,
                    "provenance": {
                        "genome_receipt": str(
                            self.root / assembly / f"{assembly}.2bit.receipt.json"
                        ),
                        "curation_rule": row["curation_rule"],
                    },
                }
            if (index + 1) % 250 == 0:
                print(
                    f"{assembly}: reviewed {index + 1}/{len(seeds)}; endpoint-supported {len(contexts)}",
                    flush=True,
                )
        # Several annotation fragments/discovery HSPs can converge on the same
        # corrected interval. Merge provenance instead of counting them twice.
        unique = {}
        for row in candidates:
            cid = row["copy_id"]
            if cid not in unique:
                unique[cid] = row
            else:
                old = unique[cid]
                best = (
                    row
                    if len(row["exclusion_reasons"]) < len(old["exclusion_reasons"])
                    else old
                )
                for field in ["original_ids", "orthology_groups", "provirus_ids"]:
                    best[field] = sorted(set(old[field] + row[field]))
                best["original_annotations"] = list(
                    {
                        x["interval_id"]: x
                        for x in old["original_annotations"]
                        + row["original_annotations"]
                    }.values()
                )
                best["annotation_fragment_count"] = len(best["original_annotations"])
                best["discovery_only"] = not best["original_annotations"]
                unique[cid] = best
        with (directory / "candidates.jsonl").open("w") as handle:
            for row in sorted(unique.values(), key=lambda r: r["copy_id"]):
                handle.write(json.dumps(row, separators=(",", ":")) + "\n")
        write_json(directory / "contexts.json", contexts)
        receipt = {
            "assembly": assembly,
            "input_sha256": input_hashes,
            "original_annotation_records": original_count,
            "novel_search_seed_records": novel_count,
            "reconciled_candidates": len(unique),
            "accepted": sum(not r["exclusion_reasons"] for r in unique.values()),
            "accepted_families": dict(
                Counter(
                    r["subfamily"]
                    for r in unique.values()
                    if not r["exclusion_reasons"]
                )
            ),
            "exclusions": dict(
                Counter(x for r in unique.values() for x in r["exclusion_reasons"])
            ),
            "config_sha256": sha256(self.config.path),
            "code_sha256": sha256(Path(__file__)),
            "elapsed_seconds": time.time() - started,
        }
        write_json(receipt_file, receipt)
        genome.close()
        return receipt

    def run(self):
        self.output.mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(max_workers=self.settings["workers"]) as pool:
            receipts = list(
                pool.map(
                    curate_worker,
                    [(str(self.config.path), a) for a in self.settings["assemblies"]],
                )
            )
        candidates, contexts = [], {}
        for assembly in self.settings["assemblies"]:
            directory = self.output / "assembly_curation" / assembly
            candidates.extend(
                json.loads(line)
                for line in (directory / "candidates.jsonl").read_text().splitlines()
            )
            contexts.update(json.loads((directory / "contexts.json").read_text()))
        accepted = [r for r in candidates if not r["exclusion_reasons"]]
        for name, rows in [("candidates", candidates), ("copies", accepted)]:
            with (self.output / f"{name}.jsonl").open("w") as handle:
                for row in rows:
                    handle.write(json.dumps(row, separators=(",", ":")) + "\n")
        write_json(self.config.path_for("context_sequences"), contexts)
        write_table(
            self.output / "exclusions.tsv",
            [
                {
                    "copy_id": r["copy_id"],
                    "subfamily": r["subfamily"],
                    "reasons": ";".join(r["exclusion_reasons"]),
                }
                for r in candidates
                if r["exclusion_reasons"]
            ],
        )
        summary = {
            "status": "curated",
            "assemblies": receipts,
            "input_copies": sum(r["original_annotation_records"] for r in receipts),
            "candidate_copies": len(candidates),
            "accepted_copies": len(accepted),
            "accepted_subfamily_counts": dict(
                Counter(r["subfamily"] for r in accepted)
            ),
            "accepted_species_counts": dict(Counter(r["species"] for r in accepted)),
            "accepted_without_resolved_orthology": sum(
                not r["orthology_groups"] for r in accepted
            ),
            "accepted_discovery_only": sum(r["discovery_only"] for r in accepted),
            "accepted_internal_deletions": sum(
                r["boundary_evidence"]["deleted_consensus_bases"] > 10 for r in accepted
            ),
            "accepted_coverage_below_90_percent": sum(
                r["boundary_evidence"]["consensus_coverage"] < 0.9 for r in accepted
            ),
            "exclusion_counts": dict(
                Counter(reason for r in candidates for reason in r["exclusion_reasons"])
            ),
            "limitations": [
                "Automated terminal evidence, not manual biological validation.",
                "BLAST discovery is not an exhaustive sensitivity guarantee.",
                "Historical UCSC annotation library releases are not recorded.",
                "Assembly ambiguity, uncertain termini and unresolved nested inserts remain in the inventory, excluded from whole-copy EOS training.",
                "Orthology is optional and incomplete; sequence/context grouping supplements known links.",
            ],
        }
        write_json(self.output / "data_audit.json", summary)
        return summary


def curate_worker(args):
    """Process workers use independent aligners and indexed genome handles."""
    config, assembly = args
    return NineSpeciesCurator(WorkflowConfig(Path(config))).run_assembly(assembly)
