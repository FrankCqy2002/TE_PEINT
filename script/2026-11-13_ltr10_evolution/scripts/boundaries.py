"""Conservative automated whole-copy review using native flanks and all nearby repeats.

This rule accepts only existing, near-complete annotated intervals whose two
ends are independently supported by a flank-aware consensus realignment. It
does not join fragments, impute bases, splice nested repeats or extend through
neighboring annotations. Biological truncations need separate explicit review.
"""

from __future__ import annotations
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import threading
import time
import urllib.request
import urllib.error
from Bio import Align, SeqIO
from common import (
    read_table,
    write_table,
    write_json,
    seqhash,
    sha256,
    reverse_complement,
)
import yaml


class UCSCContextClient:
    """Cache public API responses and limit aggregate request rate across workers."""

    def __init__(self, directory):
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.next_request = 0.0

    def get(self, url):
        path = self.directory / (seqhash(url) + ".json")
        if path.exists():
            return json.loads(path.read_text()), sha256(path)
        for attempt in range(5):
            with self.lock:
                delay = max(0, self.next_request - time.monotonic())
                self.next_request = max(self.next_request, time.monotonic()) + 0.25
            if delay:
                time.sleep(delay)
            try:
                req = urllib.request.Request(
                    url, headers={"User-Agent": "LTR10-whole-copy-review/1.0"}
                )
                with urllib.request.urlopen(req, timeout=40) as response:
                    payload = response.read()
                data = json.loads(payload)
                if data.get("error"):
                    raise ValueError(data["error"])
                path.write_bytes(payload)
                return data, sha256(path)
            except urllib.error.HTTPError as exc:
                if exc.code in (400, 404, 415):
                    raise
                if attempt == 4:
                    raise
                time.sleep(2**attempt)
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(2**attempt)


class AutomatedBoundaryReview:
    """Predeclared conservative rule, not a claim to comprehensive TE reannotation."""

    rule = "existing_annotation_flank_consensus_no_overlap_v1"

    def __init__(self, config):
        self.config = config
        self.output = config.output
        self.flank = config.values["prepare"]["candidate_flank"]
        members = yaml.safe_load(config.path_for("membership").read_text())["members"]
        self.references = {
            r["name"]: str(
                next(
                    SeqIO.parse(config.path_for("references") / r["consensus"], "fasta")
                ).seq
            ).upper()
            for r in members
        }
        self.client = UCSCContextClient(
            config.path_for("references").parent / "context_requests"
        )
        self.bulk = {}
        for path in (
            config.path_for("references").parent / "repeat_neighborhoods"
        ).glob("*.json"):
            self.bulk[path.stem] = json.loads(path.read_text())

    def review(self, row):
        left, right = row["start"] - self.flank, row["end"] + self.flank
        if left < 0:
            raise ValueError("Assembly edge lacks full native context")
        query = f"genome={row['assembly']};chrom={row['chromosome']};start={left};end={right}"
        sequence_url = "https://api.genome.ucsc.edu/getData/sequence?" + query
        repeats_url = "https://api.genome.ucsc.edu/getData/track?track=rmsk;" + query
        sequence, seq_digest = self.client.get(sequence_url)
        if row["assembly"] in self.bulk:
            bulk = self.bulk[row["assembly"]]
            repeats = {"rmsk": bulk["neighborhoods"][row["copy_id"]]}
            repeats_url, rep_digest = bulk["source_url"], bulk["source_sha256"]
        else:
            repeats, rep_digest = self.client.get(repeats_url)
        context = sequence["dna"].upper()
        if len(context) != right - left:
            raise ValueError("Context response length mismatch")
        if row["strand"] == "-":
            context = reverse_complement(context)
        if context[self.flank : self.flank + row["length"]] != row["sequence"]:
            raise ValueError(
                "Current reference differs from retained copy; never silently substitute"
            )
        reasons = []
        if set(context) - set("ACGT"):
            reasons.append("unknown_context_bases")
        annotations = repeats["rmsk"]
        if isinstance(annotations, dict):
            annotations = annotations[row["chromosome"]]
        if (
            repeats.get("maxItemsLimit")
            or repeats.get("itemsReturned", len(annotations)) >= 100000
        ):
            raise ValueError("Truncated repeat-neighborhood response")
        matching = [
            r
            for r in annotations
            if r["genoStart"] == row["start"]
            and r["genoEnd"] == row["end"]
            and r["repName"] == row["subfamily"]
            and r["strand"] == row["strand"]
        ]
        if len(matching) != 1:
            reasons.append("original_annotation_not_uniquely_reconfirmed")
        overlaps = [
            r
            for r in annotations
            if r not in matching
            and r["genoStart"] < row["end"]
            and r["genoEnd"] > row["start"]
        ]
        if overlaps:
            reasons.append("overlapping_or_nested_repeat_annotation")
        # A fresh aligner per worker avoids shared mutable alignment state.
        aligner = Align.PairwiseAligner(
            mode="global",
            match_score=2,
            mismatch_score=-2,
            open_gap_score=-5,
            extend_gap_score=-1,
        )
        aligner.left_insertion_score = 0
        aligner.right_insertion_score = 0
        matches = aligner.align(self.references[row["subfamily"]], context)
        alignment = matches[0]
        query_start = int(alignment.aligned[1][0][0])
        query_end = int(alignment.aligned[1][-1][1])
        if (
            abs(query_start - self.flank) > 2
            or abs(query_end - (self.flank + row["length"])) > 2
        ):
            reasons.append("flank_alignment_does_not_confirm_annotated_ends")
        try:
            alternate = matches[1]
            alt_bounds = (
                int(alternate.aligned[1][0][0]),
                int(alternate.aligned[1][-1][1]),
            )
            if alt_bounds != (query_start, query_end):
                reasons.append("ambiguous_equal_score_boundary")
        except IndexError:
            pass
        evidence = dict(
            rule=self.rule,
            sequence_url=sequence_url,
            sequence_response_sha256=seq_digest,
            repeat_url=repeats_url,
            repeat_response_sha256=rep_digest,
            source_offset=self.flank,
            aligned_start=query_start,
            aligned_end=query_end,
            existing_annotation_retained=True,
            overlapping_repeats=len(overlaps),
            exclusion_reasons=reasons,
            notes="Only full annotation candidates; ambiguous termini and biological truncations excluded",
        )
        record = dict(
            copy_id=row["copy_id"],
            sequence_sha256=row["sequence_sha256"],
            whole_copy=not reasons,
            flanks_reviewed=True,
            neighbors_reviewed=True,
            assembly_confident="unknown_context_bases" not in reasons,
            assignment_confident=True,
            fully_observed=True,
            provirus_id="",
            reviewer=self.rule,
            evidence=json.dumps(evidence, sort_keys=True),
        )
        ctx = dict(
            sequence=context,
            source_offset=self.flank,
            assembly=row["assembly"],
            strand=row["strand"],
            chromosome=row["chromosome"],
            genomic_start=left,
            genomic_end=right,
            provenance=evidence,
        )
        return record, ctx, reasons

    def run(self, groups_per_family=12):
        candidates = [
            json.loads(s)
            for s in (self.output / "candidates.jsonl").read_text().splitlines()
        ]
        proposals = {
            r["copy_id"]: r for r in read_table(self.output / "boundary_candidates.tsv")
        }
        groups = defaultdict(lambda: defaultdict(list))
        for row in candidates:
            p = proposals[row["copy_id"]]
            if (
                not set(row["exclusion_reasons"])
                - {"whole_copy_boundary_review_required", "boundary_review_failed"}
                and max(
                    int(p["annotation_5prime_missing"]),
                    int(p["annotation_3prime_missing"]),
                )
                <= 2
            ):
                groups[row["subfamily"]][row["orthology_group"]].append(row)
        selected = []
        group_counts = {}
        for family, values in sorted(groups.items()):
            eligible = [g for g, rows in values.items() if len(rows) >= 4]
            eligible.sort(key=lambda g: seqhash("20261113|" + g))
            if groups_per_family:
                eligible = eligible[:groups_per_family]
            group_counts[family] = len(eligible)
            selected.extend(r for g in eligible for r in values[g])
        reviews_path = self.config.path_for("boundary_reviews")
        contexts_path = self.config.path_for("context_sequences")
        reviews = (
            {r["copy_id"]: r for r in read_table(reviews_path)}
            if reviews_path.exists()
            else {}
        )
        contexts = (
            json.loads(contexts_path.read_text()) if contexts_path.exists() else {}
        )
        failures = []
        counts = Counter()
        with ThreadPoolExecutor(max_workers=4) as executor:
            jobs = {executor.submit(self.review, row): row for row in selected}
            for i, future in enumerate(as_completed(jobs), 1):
                row = jobs[future]
                try:
                    review, context, reasons = future.result()
                    reviews[row["copy_id"]] = review
                    contexts[row["copy_id"]] = context
                    for reason in reasons:
                        counts[reason] += 1
                    if not reasons:
                        counts["accepted_by_boundary_rule"] += 1
                except Exception as exc:
                    failures.append(
                        dict(
                            copy_id=row["copy_id"],
                            error=type(exc).__name__,
                            reason=str(exc),
                        )
                    )
                if i % 25 == 0 or i == len(jobs):
                    write_table(reviews_path, list(reviews.values()))
                    write_json(contexts_path, contexts)
                    write_json(self.output / "boundary_request_errors.json", failures)
                    print(
                        f"Boundary review {i}/{len(jobs)}; accepted {counts['accepted_by_boundary_rule']}; errors {len(failures)}",
                        flush=True,
                    )
        receipt = dict(
            rule=self.rule,
            groups_per_family_limit=groups_per_family,
            selected_groups=group_counts,
            reviewed_copies=len(selected),
            counts=dict(counts),
            request_errors=failures,
            ascertainment="Near-complete original annotations only; at least four available orthologs; no p53 selection",
            scope="pilot data subset"
            if groups_per_family
            else "all eligible retained loci",
        )
        write_json(self.output / "boundary_review_run.json", receipt)
        return receipt
