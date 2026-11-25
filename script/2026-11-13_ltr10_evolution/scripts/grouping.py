"""Connected leakage groups, frozen splits, DNA trees and bounded within-fold pairs."""

from __future__ import annotations
from collections import defaultdict, Counter
from io import StringIO
import json
from pathlib import Path
import random
import subprocess
import numpy as np
from Bio import Phylo, SeqIO, Align
from common import (
    write_json,
    write_table,
    read_table,
    seqhash,
    sha256,
    reverse_complement,
)


def load_copies(output):
    return [
        json.loads(line) for line in (output / "copies.jsonl").read_text().splitlines()
    ]


class UnionFind:
    def __init__(self, ids):
        self.parent = {i: i for i in ids}

    def find(self, i):
        if self.parent[i] != i:
            self.parent[i] = self.find(self.parent[i])
        return self.parent[i]

    def join(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


class GroupedSplitter:
    """Connect orthologs, known provirus ends and duplicates before splitting.

    Excluded candidates also supply connectivity, so an excluded sequence cannot
    conceal an orthology/provirus bridge between two accepted copies.
    """

    def __init__(self, settings):
        self.settings = settings

    def split(self, accepted, candidates=None):
        candidates = candidates or accepted
        uf = UnionFind([r["copy_id"] for r in candidates])
        seen = {}
        for row in candidates:
            keys = [
                ("orthology", row.get("orthology_group")),
                ("provirus", row.get("provirus_id")),
            ]
            if row["sequence"]:
                canonical = min(row["sequence"], reverse_complement(row["sequence"]))
                keys.append(("sequence", seqhash(canonical)))
            for kind, value in keys:
                if not value:
                    continue
                key = kind, value
                if key in seen:
                    uf.join(row["copy_id"], seen[key])
                else:
                    seen[key] = row["copy_id"]
        groups = defaultdict(list)
        for row in accepted:
            groups[uf.find(row["copy_id"])].append(row)
        if len(groups) < 10:
            raise RuntimeError(
                "At least ten independent reviewed insertion groups are needed for a grouped split"
            )
        # Greedy assignment balances group-level family/species incidence rather
        # than forcing raw sequence counts to exact percentages.
        folds = ["train", "validation", "test"]
        fractions = np.array(self.settings["fractions"])
        if not np.isclose(fractions.sum(), 1) or np.any(fractions <= 0):
            raise ValueError("Invalid split fractions")
        labels = sorted(
            {("family", r["subfamily"]) for r in accepted}
            | {("species", r["species"]) for r in accepted}
        )
        index = {k: i for i, k in enumerate(labels)}
        vectors = {}
        for group, rows in groups.items():
            vector = np.zeros(len(labels) + 1)
            vector[-1] = 1
            for row in rows:
                vector[index["family", row["subfamily"]]] = 1
                vector[index["species", row["species"]]] = 1
            vectors[group] = vector
        total = sum(vectors.values())
        targets = fractions[:, None] * total[None]
        counts = np.zeros_like(targets)
        rng = random.Random(self.settings["seed"])
        order = sorted(groups)
        rng.shuffle(order)
        order.sort(key=lambda g: -vectors[g].sum())
        assignment = {}
        for group in order:
            objectives = []
            for f in range(3):
                trial = counts.copy()
                trial[f] += vectors[group]
                objectives.append(
                    np.sum((trial - targets) ** 2 / np.maximum(targets, 1))
                )
            fold = int(np.argmin(objectives))
            counts[fold] += vectors[group]
            assignment[group] = folds[fold]
        return [
            dict(
                copy_id=r["copy_id"],
                block=seqhash(uf.find(r["copy_id"]))[:20],
                fold=assignment[uf.find(r["copy_id"])],
                subfamily=r["subfamily"],
                species=r["species"],
            )
            for r in accepted
        ]

    def run(self, output):
        copies = load_copies(output)
        candidates = [
            json.loads(s)
            for s in (output / "candidates.jsonl").read_text().splitlines()
        ]
        # Freeze group assignments over the whole audited candidate population.
        # Boundary review may later admit more copies without moving any locus
        # between folds. Only accepted copies enter trees/pairs/training.
        rows = self.split(candidates, candidates)
        manifest = output / "splits.tsv"
        if manifest.exists():
            if read_table(manifest) != rows:
                raise RuntimeError(
                    "Frozen split differs: use a new versioned processing directory"
                )
        else:
            write_table(manifest, rows)
        write_json(
            output / "split_audit.json",
            dict(
                seed=self.settings["seed"],
                sha256=sha256(manifest),
                rows_by_fold=dict(Counter(r["fold"] for r in rows)),
                accepted_rows_by_fold=dict(
                    Counter(
                        r["fold"]
                        for r in rows
                        if r["copy_id"] in {c["copy_id"] for c in copies}
                    )
                ),
                blocks_by_fold={
                    f: len({r["block"] for r in rows if r["fold"] == f})
                    for f in ["train", "validation", "test"]
                },
                grouping="connected orthology/provirus/exact sequence and reverse-complement duplicates; full candidate population frozen before admission",
                phylogenetic_dependence="New loci in represented subfamilies; related paralogs may remain across folds",
            ),
        )
        return rows


class TreeBuilder:
    """Infer separate same-subfamily orthology-group trees; never species guide distances."""

    def __init__(self, config):
        self.config, self.settings = config, config.values["tree"]

    @staticmethod
    def parse(newick: str):
        tree = Phylo.read(StringIO(newick), "newick")
        names = [leaf.name for leaf in tree.get_terminals()]
        if len(names) != len(set(names)):
            raise ValueError("Duplicate tree tip")
        for clade in tree.find_clades():
            if clade is tree.root and clade.branch_length is None:
                continue
            if (
                clade.branch_length is None
                or not np.isfinite(clade.branch_length)
                or clade.branch_length < 0
            ):
                raise ValueError("Missing or invalid DNA branch length")
        return tree

    @staticmethod
    def mosaic_candidates(alignment, tip_map):
        """Flag strong window-wise nearest-neighbor switches for later review.

        This descriptive screen is not a recombination test. Require two
        nonoverlapping 128-column windows supporting each of two different
        neighbors, at least 80 aligned bases/window, and a 0.02 identity margin.
        Ties and weak windows cannot supply evidence. Flags do not change folds.
        """
        records = []
        for tip, sequence in alignment.items():
            windows = []
            for start in range(0, len(sequence), 128):
                scores = []
                for other, reference in alignment.items():
                    if other == tip:
                        continue
                    bases = [
                        (a, b)
                        for a, b in zip(
                            sequence[start : start + 128],
                            reference[start : start + 128],
                        )
                        if a in "ACGT" and b in "ACGT"
                    ]
                    if len(bases) >= 80:
                        scores.append(
                            (sum(a == b for a, b in bases) / len(bases), other)
                        )
                scores.sort(reverse=True)
                if len(scores) >= 2 and scores[0][0] - scores[1][0] >= 0.02:
                    windows.append(
                        dict(
                            start_column=start,
                            neighbor=tip_map[scores[0][1]],
                            identity=scores[0][0],
                        )
                    )
            counts = Counter(w["neighbor"] for w in windows)
            flag = sum(n >= 2 for n in counts.values()) >= 2
            records.append(
                dict(
                    copy_id=tip_map[tip],
                    potential_mosaic_alignment_discordance=flag,
                    informative_windows=windows,
                )
            )
        return records

    def run(self):
        output = self.config.output
        if not (output / "splits.tsv").exists():
            raise RuntimeError("Freeze the grouped split before tree/pair generation")
        groups = defaultdict(list)
        for row in load_copies(output):
            groups[row["homology_group"]].append(row)
        manifest, excluded = [], []
        for group_index, (group, rows) in enumerate(sorted(groups.items()), 1):
            if group_index % 25 == 0:
                print(f"Tree inference {group_index}/{len(groups)}", flush=True)
            if len(rows) < self.settings["min_sequences"]:
                excluded.append(
                    dict(
                        homology_group=group,
                        reason="fewer_than_four_reliable_sequences",
                    )
                )
                continue
            directory = output / "trees" / seqhash(group)[:20]
            directory.mkdir(parents=True, exist_ok=True)
            fasta, msa = directory / "copies.fa", directory / "alignment.fa"
            tip_map = {
                f"c{i:06d}": r["copy_id"]
                for i, r in enumerate(sorted(rows, key=lambda r: r["copy_id"]))
            }
            lookup = {r["copy_id"]: r for r in rows}
            fasta.write_text(
                "".join(
                    f">{tip}\n{lookup[cid]['sequence']}\n"
                    for tip, cid in tip_map.items()
                )
            )
            treepath = Path(str(msa) + ".treefile")
            receipt_path = directory / "provenance.json"
            if receipt_path.exists() and treepath.exists() and msa.exists():
                receipt = json.loads(receipt_path.read_text())
                if (
                    receipt.get("input_sha256") == sha256(fasta)
                    and receipt.get("settings") == self.settings
                    and receipt.get("tree_sha256") == sha256(treepath)
                    and receipt.get("msa_sha256") == sha256(msa)
                ):
                    self.parse(treepath.read_text())
                    manifest.append(
                        dict(
                            homology_group=group,
                            directory=str(directory),
                            tree=str(treepath),
                            alignment=str(msa),
                        )
                    )
                    continue
            mafft = [
                str(self.config.path_for("mafft")),
                "--auto",
                "--thread",
                str(self.settings["threads"]),
                str(fasta),
            ]
            with msa.open("w") as out, (directory / "mafft.log").open("w") as err:
                subprocess.run(mafft, stdout=out, stderr=err, check=True)
            iqtree = [
                str(self.config.path_for("iqtree")),
                "-s",
                str(msa),
                "-m",
                self.settings["model"],
                "-nt",
                str(self.settings["threads"]),
                "-seed",
                str(self.settings["seed"]),
                "-redo",
                "-keep-ident",
            ]
            subprocess.run(
                iqtree,
                stdout=(directory / "stdout.log").open("w"),
                stderr=subprocess.STDOUT,
                check=True,
            )
            treepath = Path(str(msa) + ".treefile")
            tree = self.parse(treepath.read_text())
            if {x.name for x in tree.get_terminals()} != set(tip_map):
                raise ValueError("Tree tips changed")
            write_json(directory / "tips.json", tip_map)
            aligned = {r.id: str(r.seq).upper() for r in SeqIO.parse(msa, "fasta")}
            strings = list(aligned.values())
            mosaic = self.mosaic_candidates(aligned, tip_map)
            write_json(directory / "mosaic_screen.json", mosaic)
            variable_sites = sum(
                len(set(column) - set("-N?")) > 1 for column in zip(*strings)
            )
            gap_columns = sum("-" in column for column in zip(*strings))
            write_json(
                directory / "provenance.json",
                dict(
                    mafft_command=mafft,
                    tree_command=iqtree,
                    input_sha256=sha256(fasta),
                    settings=self.settings,
                    model=self.settings["model"],
                    branch_units="expected substitutions per nucleotide",
                    transductive=True,
                    tree_sha256=sha256(treepath),
                    msa_sha256=sha256(msa),
                    alignment_columns=len(strings[0]),
                    variable_sites=variable_sites,
                    gap_columns=gap_columns,
                    uncertainty="Short per-insertion alignments; branch estimates have sampling/model uncertainty",
                    suspected_mosaic_copies=sum(
                        r["potential_mosaic_alignment_discordance"] for r in mosaic
                    ),
                    recombination_screen="Descriptive window-neighbor switch flag; not a calibrated breakpoint test; flags retained",
                ),
            )
            manifest.append(
                dict(
                    homology_group=group,
                    directory=str(directory),
                    tree=str(treepath),
                    alignment=str(msa),
                )
            )
        write_table(
            output / "trees.tsv",
            manifest,
            ["homology_group", "directory", "tree", "alignment"],
        )
        write_table(
            output / "tree_exclusions.tsv", excluded, ["homology_group", "reason"]
        )
        return dict(trees=len(manifest), excluded=len(excluded))


class PairBuilder:
    """Bound partner sampling; both directions share a pair ID, fold and block."""

    def __init__(self, config):
        self.config = config

    @staticmethod
    def tandem_bases(sequence):
        positions = set()
        for width in range(1, 7):
            repeats = 4 if width == 1 else 3
            for i in range(len(sequence) - width * repeats + 1):
                motif = sequence[i : i + width]
                if sequence[i : i + width * repeats] == motif * repeats:
                    positions.update(range(i, i + width * repeats))
        return positions

    @staticmethod
    def indel_confidence(source, target, msa_indel_bases):
        if not msa_indel_bases:
            return "no_indel"
        aligner = Align.PairwiseAligner(
            mode="global",
            match_score=2,
            mismatch_score=-2,
            open_gap_score=-5,
            extend_gap_score=-1,
        )
        alignments = aligner.align(source, target)
        first = alignments[0]
        try:
            alignments[1]
            return "ambiguous_pair_alignment"
        except IndexError:
            pass
        gaps = sum(
            abs(int(b - a) - int(d - c))
            for (a, c), (b, d) in zip(first.coordinates.T[:-1], first.coordinates.T[1:])
        )
        return (
            "unique_alignment_MSA_agreement"
            if gaps == msa_indel_bases
            else "pair_MSA_disagreement"
        )

    def run(self):
        output = self.config.output
        settings = self.config.values["pairs"]
        qc = self.config.values["tree"]
        copies = {r["copy_id"]: r for r in load_copies(output)}
        split = {r["copy_id"]: r for r in read_table(output / "splits.tsv")}
        rng = random.Random(settings["seed"])
        pairs = []
        excluded = Counter()
        tandem = {cid: self.tandem_bases(r["sequence"]) for cid, r in copies.items()}
        for record in read_table(output / "trees.tsv"):
            tips = json.loads((Path(record["directory"]) / "tips.json").read_text())
            tree = TreeBuilder.parse(Path(record["tree"]).read_text())
            alignment = {
                s.id: str(s.seq).upper()
                for s in SeqIO.parse(record["alignment"], "fasta")
            }
            selected = set()
            names = sorted(tips)
            for left in names:
                buckets = defaultdict(list)
                # Tree groups are small ortholog sets; no all-family N-squared matrix is built.
                for right in names:
                    if left == right:
                        continue
                    a, b = copies[tips[left]], copies[tips[right]]
                    if a["subfamily"] != b["subfamily"]:
                        continue
                    if split[a["copy_id"]]["fold"] != split[b["copy_id"]]["fold"]:
                        raise ValueError("Pair crosses frozen folds")
                    distance = float(tree.distance(left, right))
                    if distance > settings["max_distance"]:
                        continue
                    x, y = alignment[left], alignment[right]
                    valid = [
                        (u, v) for u, v in zip(x, y) if u in "ACGT" and v in "ACGT"
                    ]
                    if (
                        len(valid) < qc["min_aligned_bases"]
                        or len(valid) / max(len(a["sequence"]), len(b["sequence"]))
                        < qc["min_pair_coverage"]
                        or sum(u == v for u, v in valid) / max(len(valid), 1)
                        < qc["min_pair_identity"]
                    ):
                        excluded["pair_alignment_qc"] += 1
                        continue
                    if distance == 0 and a["sequence"] != b["sequence"]:
                        excluded["zero_distance_conflicting_strings"] += 1
                        continue
                    bucket = int(
                        np.searchsorted(
                            settings["distance_bins"], distance, side="right"
                        )
                        - 1
                    )
                    buckets[bucket].append((right, distance))
                available = []
                for key in sorted(buckets):
                    rng.shuffle(buckets[key])
                while (
                    any(buckets.values())
                    and len(available) < settings["partners_per_source"]
                ):
                    for key in sorted(buckets):
                        if (
                            buckets[key]
                            and len(available) < settings["partners_per_source"]
                        ):
                            available.append(buckets[key].pop())
                for right, distance in available:
                    key = tuple(sorted([left, right]))
                    if key in selected:
                        continue
                    selected.add(key)
                    x, y = alignment[left], alignment[right]
                    indels = sum((u == "-") != (v == "-") for u, v in zip(x, y))
                    a0, b0 = copies[tips[left]], copies[tips[right]]
                    confidence = self.indel_confidence(
                        a0["sequence"], b0["sequence"], indels
                    )
                    tandem_indels = 0
                    apos = bpos = 0
                    for u, v in zip(x, y):
                        if (u == "-") != (v == "-"):
                            tandem_indels += int(
                                apos in tandem[a0["copy_id"]]
                                or bpos in tandem[b0["copy_id"]]
                            )
                        apos += u != "-"
                        bpos += v != "-"
                    for source, target in [(left, right), (right, left)]:
                        a, b = copies[tips[source]], copies[tips[target]]
                        block = split[a["copy_id"]]["block"]
                        if block != split[b["copy_id"]]["block"]:
                            excluded["cross_block_evaluation_pair"] += 1
                            continue
                        pairid = seqhash(
                            "|".join(sorted([a["copy_id"], b["copy_id"]]))
                        )[:24]
                        pairs.append(
                            dict(
                                pair_id=pairid,
                                source_id=a["copy_id"],
                                target_id=b["copy_id"],
                                distance=distance,
                                fold=split[a["copy_id"]]["fold"],
                                block=block,
                                subfamily=a["subfamily"],
                                source_species=a["species"],
                                target_species=b["species"],
                                pair_type="ortholog",
                                target_length=len(b["sequence"]),
                                indel_bases=indels,
                                indel_confidence=confidence,
                                tandem_indel_bases=tandem_indels,
                                target_tandem_bases=len(tandem[b["copy_id"]]),
                                target_length_change=len(b["sequence"])
                                - len(a["sequence"]),
                                source_cpg_fraction=a["sequence"].count("CG")
                                / max(len(a["sequence"]) - 1, 1),
                                zero_distance=distance == 0,
                                homology_group=record["homology_group"],
                            )
                        )
        if not pairs:
            raise RuntimeError("No valid frozen evolutionary pairs")
        for fold in ["train", "validation", "test"]:
            rows = [r for r in pairs if r["fold"] == fold]
            if not rows:
                raise RuntimeError(f"No pairs in {fold}")
            path = output / f"{fold}_pairs.tsv"
            if path.exists():
                # Compare exact TSV bytes by writing to a temporary sibling.
                temp = path.with_suffix(".candidate.tsv")
                write_table(temp, rows)
                if sha256(path) != sha256(temp):
                    raise RuntimeError("Frozen pair manifest differs; version the run")
                temp.unlink()
            else:
                write_table(path, rows)
        write_json(
            output / "pair_audit.json",
            dict(
                directed_pairs=len(pairs),
                unordered_pairs=len(pairs) // 2,
                exclusions=dict(excluded),
                fold_counts=dict(Counter(r["fold"] for r in pairs)),
                manifests={
                    f: sha256(output / f"{f}_pairs.tsv")
                    for f in ["train", "validation", "test"]
                },
                evaluation_policy="within-insertion-block ortholog pairs only; no suitable paralogs included",
                distances="Full-data per-locus GTR+G4 trees; conditional transductive distance labels",
            ),
        )
        return dict(pairs=len(pairs))
