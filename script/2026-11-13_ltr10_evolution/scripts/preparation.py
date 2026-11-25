"""Audit real UCSC copies, preserve annotations, and admit only reviewed whole copies."""

from __future__ import annotations
from collections import Counter
import json
import numpy as np
from Bio import Align, SeqIO
import yaml
from common import (
    read_table,
    write_table,
    write_json,
    sha256,
    seqhash,
    reverse_complement,
)


class CoordinateMap:
    """Maps retain inserted bases (consensus coordinate None), never impute DNA."""

    @staticmethod
    def genomic(start: int, end: int, strand: str) -> list[int]:
        if start < 0 or end <= start or strand not in ("+", "-"):
            raise ValueError("Invalid zero-based half-open genomic interval")
        return (
            list(range(start, end))
            if strand == "+"
            else list(range(end - 1, start - 1, -1))
        )

    @staticmethod
    def consensus(alignment, observed_length: int):
        mapping = [None] * observed_length
        for ref, obs in zip(*alignment.aligned):
            for r, q in zip(range(*ref), range(*obs)):
                mapping[q] = r
        return mapping


class BoundaryReviewer:
    """Consensus alignment proposes evidence; it cannot certify biological ends.

    Explicit review records must cover flanks, assembly uncertainty, neighboring
    repeats, assignment and whole-copy status. Missing review is an exclusion,
    not implicit permission to train EOS at a RepeatMasker fragment boundary.
    """

    def __init__(self, references: dict[str, str], settings: dict):
        self.references, self.settings = references, settings
        self.aligner = Align.PairwiseAligner(
            mode="global",
            match_score=2,
            mismatch_score=-2,
            open_gap_score=-5,
            extend_gap_score=-1,
        )

    def inspect(self, name: str, sequence: str):
        ref = self.references[name]
        alignment = self.aligner.align(ref, sequence)[0]
        mapping = CoordinateMap.consensus(alignment, len(sequence))
        aligned = [(i, j) for j, i in enumerate(mapping) if i is not None]
        identity = sum(ref[i] == sequence[j] for i, j in aligned) / max(len(aligned), 1)
        return dict(
            consensus_coverage=len(aligned) / len(ref),
            consensus_identity=identity,
            consensus_score=float(alignment.score),
            consensus_map=mapping,
            inserted_bases=sum(x is None for x in mapping),
            deleted_consensus_bases=len(ref) - len(aligned),
        )

    @staticmethod
    def trusted(review: dict, sequence_hash: str):
        required = [
            "whole_copy",
            "flanks_reviewed",
            "neighbors_reviewed",
            "assembly_confident",
            "assignment_confident",
            "fully_observed",
        ]
        return (
            review.get("sequence_sha256") == sequence_hash
            and all(str(review.get(k, "")).lower() == "true" for k in required)
            and bool(review.get("evidence"))
            and bool(review.get("reviewer"))
        )


class DataPreparer:
    """Normalize real sequences into immutable-ID candidates and strict accepted rows."""

    def __init__(self, config):
        self.config = config
        self.legacy, self.output = config.path_for("legacy"), config.output
        self.settings = config.values["prepare"]

    def run(self):
        membership_path = self.config.path_for("membership")
        membership = yaml.safe_load(membership_path.read_text())
        members = {r["name"]: r for r in membership["members"]}
        references = {
            name: str(
                next(
                    SeqIO.parse(
                        self.config.path_for("references") / r["consensus"], "fasta"
                    )
                ).seq
            ).upper()
            for name, r in members.items()
        }
        reviewer = BoundaryReviewer(references, self.settings)
        source = (
            self.legacy / "processed/orthology_mapping/tables/copy_orthology.tsv.gz"
        )
        rows = read_table(source)
        sequences = {}
        input_hashes = {
            str(source): sha256(source),
            str(membership_path): sha256(membership_path),
        }
        # Retained structural evidence explicitly links both LTR ends of known
        # human proviruses. Orthology connectivity propagates these links to all
        # species when constructing leakage groups.
        structural_path = (
            self.legacy / "processed/structural_context/selected_pairs.tsv"
        )
        proviruses = {}
        if structural_path.exists():
            input_hashes[str(structural_path)] = sha256(structural_path)
            for pair in read_table(structural_path):
                if pair["accepted"].lower() != "true":
                    continue
                for side in ["left", "right"]:
                    cid = f"hg38|{pair['chrom']}:{pair[side + '_start']}-{pair[side + '_end']}|{pair[side + '_name']}|{pair['strand']}"
                    proviruses[cid] = "hg38_structural_" + pair["pair_id"]
        for path in sorted(
            (self.legacy / "raw/all_subfamilies").glob("*.sequences.json")
        ):
            sequences.update(json.loads(path.read_text()))
            input_hashes[str(path)] = sha256(path)
        reviews_path = self.config.path_for("boundary_reviews")
        reviews = (
            {r["copy_id"]: r for r in read_table(reviews_path)}
            if reviews_path.exists()
            else {}
        )
        if reviews_path.exists():
            input_hashes[str(reviews_path)] = sha256(reviews_path)
        contexts_path = self.config.path_for("context_sequences")
        contexts = (
            json.loads(contexts_path.read_text()) if contexts_path.exists() else {}
        )
        accepted, candidates, exclusions, proposals = [], [], [], []
        seen = set()
        for original in rows:
            cid = original["interval_id"]
            if cid in seen:
                raise ValueError(f"Duplicate copy ID: {cid}")
            seen.add(cid)
            start, end = int(original["genoStart"]), int(original["genoEnd"])
            genomic_map = CoordinateMap.genomic(start, end, original["strand"])
            reasons = []
            name = original["repName"]
            genomic_sequence = sequences.get(cid, "").upper()
            # Historical *.sequences.json stores reference-forward DNA, including
            # negative-strand annotations. Orient exactly once before alignment.
            sequence = (
                reverse_complement(genomic_sequence)
                if original["strand"] == "-"
                else genomic_sequence
            )
            if (
                name not in members
                or original["repClass"] != "LTR"
                or original["repFamily"] != "ERV1"
            ):
                reasons.append("not_allowlisted_terminal_LTR")
            if not sequence:
                reasons.append("missing_sequence")
            elif len(sequence) != end - start:
                raise ValueError(f"Sequence/coordinate length mismatch: {cid}")
            if set(sequence) - set("ACGT"):
                reasons.append("assembly_unknown_bases")
            if (
                not self.settings["min_length"]
                <= len(sequence)
                <= self.settings["max_length"]
            ):
                reasons.append("length_outside_predeclared_range")
            if original["alternative_haplotype"].lower() == "true":
                reasons.append("alternative_haplotype")
            if original["duplicate_annotation"].lower() == "true":
                reasons.append("duplicate_annotation")
            if (
                original["orthology_status"] != "reciprocal_chain_supported"
                or not original["ortholog_group"]
            ):
                reasons.append("orthology_unresolved")
            record = dict(
                copy_id=cid,
                species=original["species"],
                assembly=original["assembly"],
                chromosome=original["genoName"],
                start=start,
                end=end,
                strand=original["strand"],
                subfamily=name,
                repName=name,
                repFamily=original["repFamily"],
                repClass=original["repClass"],
                library_release="historical_UCSC_library_release_not_recorded",
                library_accession=members.get(name, {}).get("accession", ""),
                consensus_version=members.get(name, {}).get("version", ""),
                component="terminal_LTR",
                orthology_group=original["ortholog_group"],
                provirus_id=proviruses.get(cid)
                or reviews.get(cid, {}).get("provirus_id", ""),
                fragment_id=original["id"],
                homology_group=name + "|" + original["ortholog_group"],
                sequence=sequence,
                sequence_sha256=seqhash(sequence),
                length=len(sequence),
                original_genomic_sequence_sha256=seqhash(genomic_sequence),
                original_annotation=original,
            )
            proposal = dict(
                copy_id=cid,
                sequence_sha256=record["sequence_sha256"],
                subfamily=name,
                original_start=start,
                original_end=end,
                proposed_start=start,
                proposed_end=end,
                annotation_5prime_missing=abs(
                    int(
                        original["repStart"]
                        if original["strand"] == "+"
                        else original["repLeft"]
                    )
                ),
                annotation_3prime_missing=abs(
                    int(
                        original["repLeft"]
                        if original["strand"] == "+"
                        else original["repStart"]
                    )
                ),
                consensus_coverage="",
                consensus_identity="",
                inserted_bases="",
                deleted_consensus_bases="",
                boundary_status="not_reviewed",
                context_available=cid in contexts,
            )
            # Align promising copies first. No family/p53 selection from historical analyses is used.
            if not reasons:
                evidence = reviewer.inspect(name, sequence)
                proposal.update(
                    {
                        k: evidence[k]
                        for k in [
                            "consensus_coverage",
                            "consensus_identity",
                            "inserted_bases",
                            "deleted_consensus_bases",
                        ]
                    }
                )
                record["coordinate_map"] = {
                    "genomic": genomic_map,
                    "consensus": evidence.pop("consensus_map"),
                }
                record["boundary_evidence"] = evidence
                review = reviews.get(cid, {})
                verified_truncation = (
                    reviewer.trusted(review, record["sequence_sha256"])
                    and str(review.get("biological_truncation", "")).lower() == "true"
                )
                if (
                    evidence["consensus_coverage"]
                    < self.settings["min_consensus_coverage"]
                    and not verified_truncation
                ):
                    reasons.append("partial_consensus_coverage_unresolved_end")
                if (
                    evidence["consensus_identity"]
                    < self.settings["min_consensus_identity"]
                ):
                    reasons.append("weak_consensus_homology")
                if not reviewer.trusted(review, record["sequence_sha256"]):
                    reasons.append(
                        "boundary_review_failed"
                        if review
                        else "whole_copy_boundary_review_required"
                    )
                    if review:
                        record["boundary_review"] = review
                else:
                    proposal["boundary_status"] = (
                        "trusted_biological_truncation"
                        if verified_truncation
                        else "trusted_observed_end"
                    )
                    record["boundary_review"] = review
                # Comparative scoring records ambiguous subfamily labels without relabeling them.
                if not reasons:
                    competitors = {
                        n: float(reviewer.aligner.score(ref, sequence))
                        for n, ref in references.items()
                    }
                    others = max(v for n, v in competitors.items() if n != name)
                    if evidence["consensus_score"] - others < self.settings[
                        "ambiguous_score_margin"
                    ] * max(abs(evidence["consensus_score"]), 1):
                        reasons.append("ambiguous_subfamily_assignment")
                    record["assignment_scores"] = competitors
            record["exclusion_reasons"] = reasons
            candidates.append(record)
            proposals.append(proposal)
            if reasons:
                exclusions.append(
                    dict(copy_id=cid, subfamily=name, reasons=";".join(reasons))
                )
            else:
                accepted.append(record)
        self.output.mkdir(parents=True, exist_ok=True)
        for name, values in [
            ("candidates.jsonl", candidates),
            ("copies.jsonl", accepted),
        ]:
            with (self.output / name).open("w") as handle:
                for row in values:
                    handle.write(json.dumps(row, separators=(",", ":")) + "\n")
        write_table(self.output / "boundary_candidates.tsv", proposals)
        write_table(
            self.output / "exclusions.tsv",
            exclusions,
            ["copy_id", "subfamily", "reasons"],
        )
        review_fields = [
            "copy_id",
            "sequence_sha256",
            "whole_copy",
            "flanks_reviewed",
            "neighbors_reviewed",
            "assembly_confident",
            "assignment_confident",
            "fully_observed",
            "provirus_id",
            "reviewer",
            "evidence",
        ]
        write_table(self.output / "boundary_reviews.template.tsv", [], review_fields)
        summary = dict(
            status="prepared" if accepted else "blocked_no_verified_whole_copies",
            input_copies=len(rows),
            candidate_copies=len(candidates),
            accepted_copies=len(accepted),
            subfamily_counts=dict(Counter(r["subfamily"] for r in candidates)),
            species_counts=dict(Counter(r["species"] for r in candidates)),
            independent_orthology_groups=len(
                {r["orthology_group"] for r in candidates if r["orthology_group"]}
            ),
            accepted_loci=len({r["orthology_group"] for r in accepted}),
            accepted_subfamily_counts=dict(Counter(r["subfamily"] for r in accepted)),
            accepted_species_counts=dict(Counter(r["species"] for r in accepted)),
            known_provirus_pairs=len(set(proviruses.values())),
            exclusion_counts=dict(
                Counter(reason for r in candidates for reason in r["exclusion_reasons"])
            ),
            length_quantiles=np.quantile(
                [r["length"] for r in candidates], [0, 0.25, 0.5, 0.75, 1]
            ).tolist(),
            input_sha256=input_hashes,
            limitations=[
                "Historical annotation library releases are not recorded.",
                "Unlinked insertion loci are excluded, never randomly split.",
                "Whole-copy EOS boundaries require recorded review evidence.",
                "Provirus links are used when known; absence is not evidence of independent insertions.",
                "Conservative boundary and alignment exclusions create ascertainment bias.",
            ],
        )
        write_json(self.output / "data_audit.json", summary)
        return summary
