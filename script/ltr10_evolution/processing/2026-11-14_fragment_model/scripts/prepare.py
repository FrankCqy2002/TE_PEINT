"""Audit fragment containment and build an unlabelled joint LTR10 phylogeny.

These stages are independent of the eventual sequence likelihood. No optimizer
or neural training is invoked. Sensitivity thresholds are reported rather than
silently selected. Near-match retrieval is not an exhaustive homology search.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import edlib
import numpy as np
from Bio import Align, Phylo, SeqIO
from Bio.Align import substitution_matrices

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO / "tests/2026-11-14_ltr10_fragment_model/scripts"))
from common import (
    Config,
    UnionFind,
    read_tsv,
    reverse_complement,
    save_json,
    sha256,
    text_hash,
    write_tsv,
)


class ExternalRunner:
    """Pin commands, input bytes and executable bytes before reusing artifacts."""

    def __init__(self, output, threads):
        self.output, self.threads = Path(output), threads
        self.output.mkdir(parents=True, exist_ok=True)

    def run(self, name, command, inputs, outputs, stdout=None):
        receipt = self.output / f"{name}.receipt.json"
        signature = {
            "command": command,
            "inputs": {str(p): sha256(p) for p in inputs},
            "executable_sha256": sha256(shutil.which(command[0]) or command[0]),
            "threads": self.threads,
        }
        if receipt.exists():
            old = json.loads(receipt.read_text())
            if old["signature"] != signature or any(
                not Path(p).exists() or sha256(p) != h
                for p, h in old["outputs"].items()
            ):
                raise RuntimeError(f"Frozen external artifact changed: {name}")
            print(f"{name}: verified existing outputs", flush=True)
            return
        print(f"{name}: running", flush=True)
        start = time.monotonic()
        with (
            Path(stdout or self.output / f"{name}.stdout.log").open("w") as out,
            (self.output / f"{name}.stderr.log").open("w") as err,
        ):
            subprocess.run(
                command,
                stdout=out,
                stderr=err,
                check=True,
                env={**os.environ, "OMP_NUM_THREADS": str(self.threads)},
            )
        save_json(
            receipt,
            {
                "signature": signature,
                "elapsed_seconds": time.monotonic() - start,
                "outputs": {str(p): sha256(p) for p in outputs},
            },
        )
        print(f"{name}: finished in {time.monotonic() - start:.1f}s", flush=True)


class Inventory:
    """Retain every curated record; canonical tip identifiers ignore labels."""

    def __init__(self, config):
        self.config, self.output = config, config.output

    def run(self):
        self.output.mkdir(parents=True, exist_ok=True)
        rows = sorted(
            self.config.copies(), key=lambda r: (r["sequence_sha256"], r["copy_id"])
        )
        if len({r["copy_id"] for r in rows}) != len(rows):
            raise ValueError("Duplicate input IDs")
        tips = []
        with (self.output / "copies.fa").open("w") as fasta:
            for index, row in enumerate(rows):
                sequence = row["sequence"]
                if (
                    not sequence
                    or set(sequence) - set("ACGTN")
                    or text_hash(sequence) != row["sequence_sha256"]
                ):
                    raise ValueError(f"Invalid native sequence: {row['copy_id']}")
                if len(sequence) != row["length"]:
                    raise ValueError("Length mismatch")
                tip = f"t{index:05d}"
                fasta.write(f">{tip}\n{sequence}\n")
                tips.append(
                    dict(
                        tip=tip,
                        **{
                            k: row[k]
                            for k in [
                                "copy_id",
                                "assembly",
                                "species",
                                "subfamily",
                                "length",
                                "sequence_sha256",
                            ]
                        },
                    )
                )
        write_tsv(self.output / "tips.tsv", tips)
        counts = {
            "copies": len(rows),
            "bases": sum(r["length"] for r in rows),
            "species": dict(Counter(r["species"] for r in rows)),
            "unknown_sequence_records": sum("N" in r["sequence"] for r in rows),
            "minimum_length": min(r["length"] for r in rows),
            "maximum_length": max(r["length"] for r in rows),
        }
        save_json(
            self.output / "inventory.json",
            dict(
                **counts,
                input_sha256=sha256(self.config.path_for("input") / "copies.jsonl"),
                fasta_sha256=sha256(self.output / "copies.fa"),
                subfamily_labels_used_for_inference=False,
                native_genomic_flanks_used=False,
                annotation_endpoints_are_biological_endpoints=False,
            ),
        )
        return counts


class ContainmentAuditor:
    """Detect a short observed copy contained inside a longer copy.

    A glocal edit alignment charges every base of the shorter string, while
    longer-string terminal flanks are free. Thus a 200-base fragment can group
    with its 500-base counterpart. N is a wildcard ONLY for conservative leakage
    grouping: this upper-bound identity is never an evolutionary-distance label.
    """

    def __init__(self, config):
        self.config, self.output = config, config.output
        self.settings = config.values["processing"]
        self.runner = ExternalRunner(self.output, self.settings["threads"])

    @staticmethod
    def aligner():
        matrix = substitution_matrices.Array("ACGTN", dims=2)
        for a in "ACGTN":
            for b in "ACGTN":
                matrix[a, b] = 0 if a == b or "N" in (a, b) else -1
        aligner = Align.PairwiseAligner(
            mode="global",
            substitution_matrix=matrix,
            open_gap_score=-1,
            extend_gap_score=-1,
        )
        # target=longer, query=shorter: insertions in the target at the ends
        # correspond to unobserved flanks, rather than deletions in the fragment.
        aligner.open_left_deletion_score = 0
        aligner.extend_left_deletion_score = 0
        aligner.open_right_deletion_score = 0
        aligner.extend_right_deletion_score = 0
        return aligner

    @classmethod
    def containment_identity(cls, a, b, aligner=None):
        short, long = sorted((a, b), key=len)
        observed = sum(base != "N" for base in short)
        if not observed:
            return 0.0
        aligner = aligner or cls.aligner()
        return max(
            0.0,
            1.0
            + max(
                aligner.score(long, short),
                aligner.score(long, reverse_complement(short)),
            )
            / observed,
        )

    @staticmethod
    def fast_containment_identity(a, b, minimum):
        """Exact infix edit distance, with a bound that cannot remove a hit.

        Edlib uses the same unit edit costs as the independent BioPython
        implementation. A result below the diagnostic minimum is returned as
        None, rather than reporting the search bound as a measured identity.
        """
        short, long = sorted((a, b), key=len)
        observed = sum(base != "N" for base in short)
        if not observed:
            return None
        limit = int(np.floor((1 - minimum) * observed + 1e-9))
        distances = [
            edlib.align(
                query,
                long,
                mode="HW",
                task="distance",
                k=limit,
                additionalEqualities=[("N", base) for base in "ACGT"],
            )["editDistance"]
            for query in (short, reverse_complement(short))
        ]
        valid = [value for value in distances if value >= 0]
        return 1 - min(valid) / observed if valid else None

    def search(self):
        fasta, database = self.output / "copies.fa", self.output / "blast_db"
        self.runner.run(
            "makeblastdb",
            [
                "makeblastdb",
                "-in",
                str(fasta),
                "-dbtype",
                "nucl",
                "-out",
                str(database),
            ],
            [fasta],
            [Path(str(database) + ".nhr")],
        )
        p = self.settings["retrieval"]
        command = [
            "blastn",
            "-query",
            str(fasta),
            "-db",
            str(database),
            "-task",
            p["task"],
            "-num_threads",
            str(self.settings["threads"]),
            "-word_size",
            str(p["word_size"]),
            "-dust",
            "no",
            "-soft_masking",
            "false",
            "-perc_identity",
            str(p["minimum_identity_percent"]),
            "-evalue",
            str(p["evalue"]),
            "-max_target_seqs",
            str(p["maximum_targets"]),
            "-outfmt",
            "6 qseqid sseqid qstart qend sstart send qlen slen pident length",
        ]
        self.runner.run(
            "containment_search",
            command,
            [fasta],
            [self.output / "containment_hits.tsv"],
            self.output / "containment_hits.tsv",
        )

    def known_edges(self, by_id):
        """Carry historical links through excluded bridge records; never filter."""
        historical = [
            json.loads(s)
            for s in (self.config.path_for("historical") / "candidates.jsonl").open()
        ]
        uf = UnionFind(list(by_id) + ["history:" + r["copy_id"] for r in historical])
        original = defaultdict(list)
        for row in by_id.values():
            for name in row["original_ids"]:
                original[name].append(row["copy_id"])
        seen = {}
        for row in historical:
            name = "history:" + row["copy_id"]
            for original_id in row["original_ids"]:
                for current in original[original_id]:
                    uf.join(name, current)
            for kind in ["orthology_groups", "provirus_ids"]:
                for value in row.get(kind, []):
                    if not value:
                        continue
                    key = (kind, value)
                    if key in seen:
                        uf.join(name, seen[key])
                    else:
                        seen[key] = name
        groups = defaultdict(list)
        for name in by_id:
            groups[uf.find(name)].append(name)
        edges = []
        for group in groups.values():
            edges += [(group[0], b, "historical_locus_link") for b in group[1:]]
        seen = {}
        for name, row in by_id.items():
            canonical = min(row["sequence"], reverse_complement(row["sequence"]))
            if canonical in seen:
                edges.append(
                    (seen[canonical], name, "exact_or_reverse_complement_duplicate")
                )
            else:
                seen[canonical] = name
        intervals = defaultdict(list)
        for row in by_id.values():
            intervals[row["assembly"], row["chromosome"]].append(row)
        for records in intervals.values():
            active = None
            for row in sorted(records, key=lambda r: r["start"]):
                if active and row["start"] < active["end"]:
                    edges.append((active["copy_id"], row["copy_id"], "genomic_overlap"))
                if active is None or row["end"] > active["end"]:
                    active = row
        return edges

    def audit(self):
        tips = {r["tip"]: r["copy_id"] for r in read_tsv(self.output / "tips.tsv")}
        copies = {r["copy_id"]: r for r in self.config.copies()}
        fasta = {
            r.id: str(r.seq) for r in SeqIO.parse(self.output / "copies.fa", "fasta")
        }
        edges = self.known_edges(copies)
        write_tsv(
            self.output / "known_grouping_edges.tsv",
            [{"left": a, "right": b, "reason": why} for a, b, why in edges],
            ["left", "right", "reason"],
        )
        minimum = min(self.settings["containment_identity_sensitivity"])
        comparisons = []
        seen = set()
        started = time.monotonic()
        with (self.output / "containment_hits.tsv").open() as handle:
            for line in handle:
                q, s, _qs, _qe, _ss, _se, _ql, _sl, _pident, _span = line.split()
                key = tuple(sorted((q, s)))
                if q == s or key in seen:
                    continue
                # Retrieval is permissive. The full shorter string is scored by
                # the independent edit alignment below; HSP identity is not used.
                seen.add(key)
                identity = self.fast_containment_identity(fasta[q], fasta[s], minimum)
                if identity is not None and identity >= minimum - 1e-12:
                    comparisons.append(
                        {
                            "left": tips[q],
                            "right": tips[s],
                            "identity_upper_bound": identity,
                            "shorter_length": min(len(fasta[q]), len(fasta[s])),
                            "longer_length": max(len(fasta[q]), len(fasta[s])),
                        }
                    )
                if len(seen) % 100000 == 0:
                    print(
                        f"Containment: {len(seen)} pairs in {time.monotonic() - started:.1f}s",
                        flush=True,
                    )
        write_tsv(
            self.output / "containment_edges.tsv",
            comparisons,
            [
                "left",
                "right",
                "identity_upper_bound",
                "shorter_length",
                "longer_length",
            ],
        )
        summaries = []
        for threshold in self.settings["containment_identity_sensitivity"]:
            uf = UnionFind(copies)
            for a, b, _ in edges:
                uf.join(a, b)
            for row in comparisons:
                if row["identity_upper_bound"] >= threshold - 1e-12:
                    uf.join(row["left"], row["right"])
            groups = Counter(uf.find(name) for name in copies)
            summaries.append(
                {
                    "identity": threshold,
                    "groups": len(groups),
                    "largest_group": max(groups.values()),
                    "singleton_groups": sum(n == 1 for n in groups.values()),
                    "edges": sum(
                        r["identity_upper_bound"] >= threshold - 1e-12
                        for r in comparisons
                    ),
                }
            )
            write_tsv(
                self.output / f"groups_identity_{int(100 * threshold)}.tsv",
                [{"copy_id": name, "group": uf.find(name)} for name in sorted(copies)],
            )
        save_json(
            self.output / "containment_audit.json",
            {
                "comparisons": len(seen),
                "known_edges": len(edges),
                "sensitivity": summaries,
                "elapsed_seconds": time.monotonic() - started,
                "wildcard_N_is_conservative_grouping_only": True,
                "search_is_exhaustive": False,
                "thresholds_selected": False,
                "inputs": {
                    str(self.output / "copies.fa"): sha256(self.output / "copies.fa"),
                    str(self.output / "containment_hits.tsv"): sha256(
                        self.output / "containment_hits.tsv"
                    ),
                },
            },
        )
        print(json.dumps(summaries), flush=True)


class JointTreeBuilder:
    """Keep full strings in the MSA; vary only the columns used for trees."""

    def __init__(self, config):
        self.config, self.output = config, config.output
        self.settings = config.values["processing"]
        self.runner = ExternalRunner(self.output, self.settings["threads"])

    def run(self):
        fasta = self.output / "copies.fa"
        msa = self.output / "joint_alignment.fa"
        command = [
            str(self.config.path_for("mafft")),
            "--nuc",
            "--retree",
            "2",
            "--maxiterate",
            "0",
            "--thread",
            str(self.settings["threads"]),
            str(fasta),
        ]
        self.runner.run("joint_alignment", command, [fasta], [msa], msa)
        original = {r.id: str(r.seq).upper() for r in SeqIO.parse(fasta, "fasta")}
        aligned = {r.id: str(r.seq).upper() for r in SeqIO.parse(msa, "fasta")}
        if (
            set(original) != set(aligned)
            or len({len(s) for s in aligned.values()}) != 1
        ):
            raise ValueError("Alignment tips or lengths differ")
        if any(aligned[k].replace("-", "") != s for k, s in original.items()):
            raise ValueError("Alignment changed an observed base")
        names = list(aligned)
        matrix = np.stack(
            [np.frombuffer(aligned[name].encode(), dtype="S1") for name in names]
        )
        occupancy = np.isin(matrix, [b"A", b"C", b"G", b"T"]).mean(axis=0)
        summaries = []
        for threshold in self.settings["occupancy_sensitivity"]:
            tag = f"joint_occ{int(100 * threshold)}"
            mask = occupancy >= threshold
            known_counts = np.isin(matrix[:, mask], [b"A", b"C", b"G", b"T"]).sum(
                axis=1
            )
            write_tsv(
                self.output / (tag + ".known_bases.tsv"),
                [
                    {"tip": name, "known_bases": int(count)}
                    for name, count in zip(names, known_counts)
                ],
            )
            if mask.sum() < 4:
                raise ValueError("Too few observed columns for tree inference")
            path = self.output / (tag + ".fa")
            treepath = self.output / (tag + ".nwk")
            with path.open("w") as handle:
                for i, name in enumerate(names):
                    handle.write(
                        f">{name}\n" + "".join(matrix[i, mask].astype("U1")) + "\n"
                    )
            save_json(
                self.output / (tag + ".columns.json"),
                {
                    "occupancy": threshold,
                    "full_alignment_columns": matrix.shape[1],
                    "columns_zero_based": np.flatnonzero(mask).tolist(),
                },
            )
            command = [
                str(self.config.path_for("fasttree")),
                "-nt",
                "-gtr",
                "-gamma",
                "-seed",
                str(self.settings["seed"]),
                str(path),
            ]
            self.runner.run(tag, command, [path], [treepath], treepath)
            tree = Phylo.read(treepath, "newick")
            tips = tree.get_terminals()
            if {t.name for t in tips} != set(names) or len(tips) != len(names):
                raise ValueError("Tree tips differ from input")
            for node in tree.find_clades():
                if node is tree.root and node.branch_length is None:
                    continue
                if (
                    node.branch_length is None
                    or not np.isfinite(node.branch_length)
                    or node.branch_length < 0
                ):
                    raise ValueError("Invalid branch length")
            supports = [
                float(n.confidence)
                for n in tree.get_nonterminals()
                if n.confidence is not None
            ]
            summaries.append(
                {
                    "occupancy": threshold,
                    "columns": int(mask.sum()),
                    "tips": len(tips),
                    "tips_with_no_observed_bases": int((known_counts == 0).sum()),
                    "tips_with_fewer_than_100_observed_bases": int(
                        (known_counts < 100).sum()
                    ),
                    "local_support_ge_095_fraction": sum(s >= 0.95 for s in supports)
                    / max(1, len(supports)),
                }
            )
        save_json(
            self.output / "joint_tree_audit.json",
            {
                "trees": summaries,
                "full_alignment_columns": matrix.shape[1],
                "observed_sequences_preserved": True,
                "rooted_ancestry_established": False,
                "distances_use_full_cohort_including_test": True,
                "local_support_is_not_bootstrap": True,
                "selected_tree": None,
                "prior_8778_copy_audit_is_not_validation_of_this_cohort": True,
            },
        )
        print(json.dumps(summaries), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("stage", choices=["inventory", "search", "containment", "tree"])
    args = parser.parse_args()
    config = Config(args.config)
    if args.stage == "inventory":
        print(json.dumps(Inventory(config).run()))
    elif args.stage == "search":
        ContainmentAuditor(config).search()
    elif args.stage == "containment":
        ContainmentAuditor(config).audit()
    else:
        JointTreeBuilder(config).run()


if __name__ == "__main__":
    main()
