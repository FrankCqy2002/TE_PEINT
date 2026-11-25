"""Read-only checks of frozen manifests and candidate near-identical neighbors."""

from collections import defaultdict, Counter
import json
from Bio import Align
from common import read_table, write_table, write_json, sha256
from grouping import load_copies


class DatasetAuditor:
    def __init__(self, config):
        self.config = config

    def run(self):
        output = self.config.output
        copies = {r["copy_id"]: r for r in load_copies(output)}
        split = {r["copy_id"]: r for r in read_table(output / "splits.tsv")}
        native_audit = {}
        if self.config.values.get("schema_version") == 3:
            import pysam
            from Bio import SeqIO
            from common import reverse_complement, seqhash
            from pathlib import Path

            intervals = set()
            for row in copies.values():
                interval = tuple(
                    row[k] for k in ["assembly", "chromosome", "start", "end", "strand"]
                )
                if (
                    interval in intervals
                    or row["end"] <= row["start"]
                    or row["start"] < 0
                ):
                    raise ValueError("Duplicate or invalid corrected genomic interval")
                intervals.add(interval)
            aligned_checked = 0
            for tree in read_table(output / "trees.tsv"):
                tip_map = json.loads(
                    (Path(tree["directory"]) / "tips.json").read_text()
                )
                for record in SeqIO.parse(tree["alignment"], "fasta"):
                    if (
                        str(record.seq).upper().replace("-", "")
                        != copies[tip_map[record.id]]["sequence"]
                    ):
                        raise ValueError("Alignment changed the observed copy string")
                    aligned_checked += 1
            if aligned_checked != len(copies):
                raise ValueError(
                    "Some accepted copies are missing from family alignments"
                )
            contexts = json.loads(self.config.path_for("context_sequences").read_text())
            checked = original_checked = missing_historical = 0
            for assembly in self.config.values["curation"]["assemblies"]:
                genome = pysam.FastaFile(
                    str(
                        self.config.path_for("assemblies") / assembly / f"{assembly}.fa"
                    )
                )
                historical = json.loads(
                    (
                        self.config.path_for("legacy")
                        / f"raw/all_subfamilies/{assembly}.sequences.json"
                    ).read_text()
                )
                for row in copies.values():
                    if row["assembly"] != assembly:
                        continue
                    native = genome.fetch(
                        row["chromosome"], row["start"], row["end"]
                    ).upper()
                    if row["strand"] == "-":
                        native = reverse_complement(native)
                    context = contexts[row["copy_id"]]
                    offset = context["source_offset"]
                    if (
                        native != row["sequence"]
                        or seqhash(native) != row["sequence_sha256"]
                        or context["sequence"][offset : offset + len(native)] != native
                    ):
                        raise ValueError(
                            "Curated string does not equal contiguous native DNA"
                        )
                    if len(row["coordinate_map"]["consensus"]) != len(native):
                        raise ValueError("Observed/consensus coordinate map mismatch")
                    for original in row["original_annotations"]:
                        cid = original["interval_id"]
                        if cid in historical:
                            if (
                                genome.fetch(
                                    original["genoName"],
                                    int(original["genoStart"]),
                                    int(original["genoEnd"]),
                                ).upper()
                                != historical[cid].upper()
                            ):
                                raise ValueError(
                                    "Native assembly conflicts with retained historical sequence"
                                )
                            original_checked += 1
                        else:
                            missing_historical += 1
                    checked += 1
                genome.close()
            native_audit = dict(
                native_sequences_verified=checked,
                historical_sequences_reconfirmed=original_checked,
                historical_sequences_unavailable=missing_historical,
                full_alignment_strings_verified=aligned_checked,
                duplicate_corrected_intervals=0,
            )
        directions = defaultdict(set)
        pair_fold = {}
        variable = Counter()
        for fold in ["train", "validation", "test"]:
            for pair in read_table(output / f"{fold}_pairs.tsv"):
                a, b = pair["source_id"], pair["target_id"]
                if (
                    pair["fold"] != fold
                    or split[a]["fold"] != fold
                    or split[b]["fold"] != fold
                ):
                    raise ValueError("Pair crosses split")
                block_key = (
                    "evaluation_block"
                    if self.config.values.get("schema_version") == 3
                    else "block"
                )
                if (
                    split[a][block_key] != split[b][block_key]
                    or pair["block"] != split[a][block_key]
                ):
                    raise ValueError("Pair joins evaluation blocks")
                key = pair["pair_id"]
                if key in pair_fold and pair_fold[key] != fold:
                    raise ValueError("Reverse pair leaks across folds")
                pair_fold[key] = fold
                directions[key].add((a, b))
                variable["indel_bearing_directed_pairs"] += int(
                    int(pair["indel_bases"]) > 0
                )
                variable["zero_distance_directed_pairs"] += int(
                    float(pair["distance"]) == 0
                )
        if any(
            len(rows) != 2 or {(b, a) for a, b in rows} != rows
            for rows in directions.values()
        ):
            raise ValueError("Missing/duplicated reverse pair")
        # Candidate retrieval uses 15-mer overlap, followed by exact edit distance
        # for five candidates. This is a disclosed audit, not an exhaustive proof
        # that all possible near neighbors have been discovered.
        index = defaultdict(lambda: defaultdict(set))
        kmers = {}
        for cid, row in copies.items():
            sequence = row["sequence"]
            kmers[cid] = {
                sequence[i : i + 15] for i in range(max(len(sequence) - 14, 0))
            }
            if split[cid]["fold"] == "train":
                for kmer in kmers[cid]:
                    index[row["subfamily"]][kmer].add(cid)
        aligner = Align.PairwiseAligner(
            mode="global",
            match_score=0,
            mismatch_score=-1,
            open_gap_score=-1,
            extend_gap_score=-1,
        )
        neighbors = []
        for cid, row in copies.items():
            if split[cid]["fold"] != "test":
                continue
            matches = Counter()
            for kmer in kmers[cid]:
                matches.update(index[row["subfamily"]].get(kmer, ()))
            candidates = sorted(
                matches,
                key=lambda other: (
                    -matches[other] / max(len(kmers[cid] | kmers[other]), 1),
                    other,
                ),
            )[:5]
            best = None
            for other in candidates:
                a, b = row["sequence"], copies[other]["sequence"]
                identity = 1 + aligner.score(a, b) / max(len(a), len(b))
                if best is None or identity > best[0]:
                    best = (identity, other)
            neighbors.append(
                dict(
                    test_copy_id=cid,
                    subfamily=row["subfamily"],
                    train_copy_id=best[1] if best else "",
                    edit_identity=best[0] if best else "",
                    exceeds_threshold=bool(
                        best
                        and best[0]
                        >= self.config.values["split"]["near_identity_threshold"]
                    ),
                    candidates_examined=len(candidates),
                )
            )
        write_table(output / "near_neighbor_audit.tsv", neighbors)
        if self.config.values.get("schema_version") == 3:
            for edge in read_table(output / "grouping_edges.tsv"):
                if split[edge["left"]]["fold"] != split[edge["right"]]["fold"]:
                    raise ValueError(
                        "Known relatedness or native context edge crosses folds"
                    )
            if any(r["exceeds_threshold"] for r in neighbors):
                raise ValueError("Near-identical train/test neighbor escaped grouping")
        receipt = dict(
            status="passed",
            **native_audit,
            unordered_pairs=len(directions),
            **dict(variable),
            test_copies_with_near_train_neighbor=sum(
                r["exceeds_threshold"] for r in neighbors
            ),
            audit_method="top-five same-subfamily 15-mer Jaccard candidates; exact Levenshtein identity; not exhaustive",
            remaining_dependence="Related paralogs/clades may remain across folds; evaluation is new loci, not clade holdout",
            manifest_sha256={
                f: sha256(output / f"{f}_pairs.tsv")
                for f in ["train", "validation", "test"]
            },
            data_sha256={
                name: sha256(output / name)
                for name in ["copies.jsonl", "splits.tsv", "trees.tsv"]
            },
        )
        write_json(output / "integrity_audit.json", receipt)
        return receipt
