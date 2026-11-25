"""Leakage grouping and family trees for orthologous and paralogous TE copies."""

import gzip
import json
import os
import random
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from Bio import Align, SeqIO
from common import (
    read_table,
    reverse_complement,
    seqhash,
    sha256,
    write_json,
    write_table,
)
from grouping import GroupedSplitter, PairBuilder, TreeBuilder, UnionFind, load_copies


class RelatednessSplitter:
    """Connect known links, context overlap and high-identity whole-copy matches.

    No missing orthology value is used as a shared group. The similarity search
    includes both DNA orientations, irrespective of the assigned subfamily.
    """

    def __init__(self, config):
        self.config = config

    def run(self):
        output = self.config.output
        candidates = [
            json.loads(line)
            for line in (output / "candidates.jsonl").read_text().splitlines()
        ]
        copies = load_copies(output)
        uf = UnionFind([r["copy_id"] for r in candidates])
        seen, edges = {}, []
        for row in candidates:
            keys = [("orthology", x) for x in row["orthology_groups"]] + [
                ("provirus", x) for x in row["provirus_ids"]
            ]
            keys += [("original", x) for x in row["original_ids"]]
            if row["sequence"]:
                keys.append(
                    (
                        "sequence",
                        seqhash(
                            min(row["sequence"], reverse_complement(row["sequence"]))
                        ),
                    )
                )
            for kind, value in keys:
                if not value:
                    continue
                key = (kind, value)
                if key in seen:
                    uf.join(row["copy_id"], seen[key])
                    edges.append(
                        {"left": row["copy_id"], "right": seen[key], "reason": kind}
                    )
                else:
                    seen[key] = row["copy_id"]
        intervals = defaultdict(list)
        margin = self.config.values["split"]["context_margin"]
        for row in candidates:
            intervals[row["assembly"], row["chromosome"]].append(row)
        for rows in intervals.values():
            rows.sort(key=lambda r: r["start"])
            active = None
            for row in rows:
                if (
                    active is not None
                    and row["start"] - margin < active["end"] + margin
                ):
                    uf.join(row["copy_id"], active["copy_id"])
                    edges.append(
                        {
                            "left": row["copy_id"],
                            "right": active["copy_id"],
                            "reason": "native_context_overlap",
                        }
                    )
                if active is None or row["end"] > active["end"]:
                    active = row
        if hasattr(self.config, "path_for") and "assemblies" in self.config.values.get(
            "paths", {}
        ):
            # Retain possible paired-LTR dependence around HERV-I internal
            # annotations in every species. This conservative connection is
            # provenance for splitting, not a claim of an intact provirus.
            for assembly in self.config.values["curation"]["assemblies"]:
                internals = defaultdict(list)
                with gzip.open(
                    self.config.path_for("assemblies") / assembly / "rmsk.txt.gz", "rt"
                ) as handle:
                    for line in handle:
                        f = line.rstrip().split("\t")
                        if f[10].startswith("HERVI") and f[10].endswith("-int"):
                            internals[f[5], f[9]].append((int(f[6]), int(f[7])))
                merged = {}
                for key, values in internals.items():
                    spans = []
                    for start, end in sorted(values):
                        if (
                            spans
                            and start - spans[-1][1] <= 1000
                            and end - spans[-1][0] <= 20000
                        ):
                            spans[-1] = (spans[-1][0], max(end, spans[-1][1]))
                        else:
                            spans.append((start, end))
                    merged[key] = spans
                structural = {}
                for row in candidates:
                    if row["assembly"] != assembly:
                        continue
                    for left, right in merged.get(
                        (row["chromosome"], row["strand"]), []
                    ):
                        if left <= row["end"] + 200 and right >= row["start"] - 200:
                            key = (row["chromosome"], row["strand"], left, right)
                            if key in structural:
                                uf.join(row["copy_id"], structural[key])
                                edges.append(
                                    {
                                        "left": row["copy_id"],
                                        "right": structural[key],
                                        "reason": "potential_provirus_neighborhood",
                                    }
                                )
                            else:
                                structural[key] = row["copy_id"]
        # Search every candidate, so excluded bridge records still connect two
        # admitted copies. Confirm near hits using global edit distance.
        names = {
            f"c{i:06d}": r
            for i, r in enumerate(candidates)
            if r["sequence"] and not set(r["sequence"]) - set("ACGT")
        }
        fasta = output / "relatedness_candidates.fa"
        fasta.write_text(
            "".join(f">{name}\n{row['sequence']}\n" for name, row in names.items())
        )
        hits = output / "relatedness_hits.tsv"
        database = output / "relatedness_db"
        database_command = [
            "makeblastdb",
            "-in",
            str(fasta),
            "-dbtype",
            "nucl",
            "-out",
            str(database),
        ]
        with (output / "relatedness_database.log").open("w") as log:
            subprocess.run(
                database_command, stdout=log, stderr=subprocess.STDOUT, check=True
            )
        # Indexed database mode enables multiple threads. MegaBLAST's greedy
        # extension is appropriate for this near-identity retrieval; admission
        # still requires the independent exact global edit-identity calculation.
        command = [
            "blastn",
            "-task",
            "megablast",
            "-query",
            str(fasta),
            "-db",
            str(database),
            "-num_threads",
            str(self.config.values["tree"]["threads"]),
            "-word_size",
            "16",
            "-dust",
            "no",
            "-soft_masking",
            "false",
            "-perc_identity",
            "95",
            "-evalue",
            "1e-15",
            "-max_target_seqs",
            "1000000",
            "-outfmt",
            "6 qseqid sseqid qstart qend sstart send qlen slen pident",
        ]
        with hits.open("w") as out, (output / "relatedness_blast.log").open("w") as err:
            subprocess.run(command, stdout=out, stderr=err, check=True)
        aligner = Align.PairwiseAligner(
            mode="global",
            match_score=0,
            mismatch_score=-1,
            open_gap_score=-1,
            extend_gap_score=-1,
        )
        checked = set()
        threshold = self.config.values["split"]["near_identity_threshold"]
        with hits.open() as handle:
            for line in handle:
                q, s, qs, qe, ss, se, ql, sl, _ = line.split()
                key = tuple(sorted([q, s]))
                if (
                    q == s
                    or key in checked
                    or (int(qe) - int(qs) + 1) / max(int(ql), int(sl)) < 0.9
                ):
                    continue
                checked.add(key)
                a, b = names[q], names[s]
                y = (
                    b["sequence"]
                    if int(ss) < int(se)
                    else reverse_complement(b["sequence"])
                )
                identity = 1 + aligner.score(a["sequence"], y) / max(
                    len(a["sequence"]), len(y)
                )
                if identity >= threshold:
                    uf.join(a["copy_id"], b["copy_id"])
                    edges.append(
                        {
                            "left": a["copy_id"],
                            "right": b["copy_id"],
                            "reason": "global_edit_identity_ge_0.98",
                        }
                    )
        # Reuse the tested group-balancing algorithm with explicit connectivity.
        prepared = [
            dict(
                r, orthology_group="connected:" + uf.find(r["copy_id"]), provirus_id=""
            )
            for r in candidates
        ]
        rows = GroupedSplitter(self.config.values["split"]).split(prepared, prepared)
        by_block = defaultdict(list)
        for row in rows:
            by_block[row["block"]].append(row)
        # Disjoint evaluation bundles permit paralog comparisons while preserving
        # pair dependence for bootstrap. Bundles are fixed before any model fit.
        strata = defaultdict(list)
        for block, members in by_block.items():
            family = Counter(r["subfamily"] for r in members).most_common(1)[0][0]
            strata[members[0]["fold"], family].append(block)
        bundles = {}
        width = self.config.values["split"]["evaluation_groups_per_block"]
        for (fold, family), blocks in sorted(strata.items()):
            blocks.sort(
                key=lambda b: seqhash(str(self.config.values["split"]["seed"]) + b)
            )
            for i in range(0, len(blocks), width):
                selected = blocks[i : i + width]
                value = seqhash("|".join(selected))[:20]
                for block in selected:
                    bundles[block] = value
        for row in rows:
            row["evaluation_block"] = bundles[row["block"]]
        manifest = output / "splits.tsv"
        if manifest.exists() and read_table(manifest) != rows:
            raise RuntimeError("Frozen split changed; version the dataset")
        write_table(manifest, rows)
        write_table(output / "grouping_edges.tsv", edges)
        accepted = {r["copy_id"] for r in copies}
        report = {
            "seed": self.config.values["split"]["seed"],
            "sha256": sha256(manifest),
            "rows_by_fold": dict(Counter(r["fold"] for r in rows)),
            "accepted_rows_by_fold": dict(
                Counter(r["fold"] for r in rows if r["copy_id"] in accepted)
            ),
            "blocks_by_fold": {
                f: len(
                    {
                        r["block"]
                        for r in rows
                        if r["fold"] == f and r["copy_id"] in accepted
                    }
                )
                for f in ["train", "validation", "test"]
            },
            "evaluation_bundles_by_fold": {
                f: len(
                    {
                        r["evaluation_block"]
                        for r in rows
                        if r["fold"] == f and r["copy_id"] in accepted
                    }
                )
                for f in ["train", "validation", "test"]
            },
            "edge_counts": dict(Counter(r["reason"] for r in edges)),
            "near_match_search_command": command,
            "near_match_database_command": database_command,
            "near_match_pairs_checked": len(checked),
            "grouping": "Known orthology/provirus/original-annotation links, exact/RC duplicates, native context overlaps, confirmed >=98% global edit identity; excluded candidates retain connectivity",
            "evaluation_policy": f"Deterministic disjoint bundles of at most {width} connected groups; same-bundle pairs only; bundles may remain phylogenetically related",
            "unknown_orthology": "Not treated as evidence of independent ancestry",
        }
        write_json(output / "split_audit.json", report)
        return report


class FamilyTreeBuilder:
    """Infer subfamily-wide DNA trees, preserving full observed target strings."""

    def __init__(self, config):
        self.config = config

    @staticmethod
    def mosaic_screen(aligned, tip_map):
        """Bounded descriptive screen against 32 deterministic representatives."""
        names = sorted(aligned)
        refs = sorted(names, key=seqhash)[:32]
        matrix = np.array([list(aligned[n]) for n in refs], dtype="S1")
        result = []
        for name in names:
            sequence = np.array(list(aligned[name]), dtype="S1")
            windows = []
            for start in range(0, len(sequence), 128):
                a, b = sequence[start : start + 128], matrix[:, start : start + 128]
                valid = np.isin(a, [b"A", b"C", b"G", b"T"]) & np.isin(
                    b, [b"A", b"C", b"G", b"T"]
                )
                counts = valid.sum(1)
                scores = np.where(
                    counts >= 80,
                    ((b == a) & valid).sum(1) / np.maximum(counts, 1),
                    -1.0,
                )
                if name in refs:
                    scores[refs.index(name)] = -1
                order = np.argsort(-scores)
                if (
                    len(order) >= 2
                    and scores[order[0]] >= 0
                    and scores[order[0]] - scores[order[1]] >= 0.02
                ):
                    windows.append(
                        {
                            "start_column": start,
                            "neighbor": tip_map[refs[order[0]]],
                            "identity": float(scores[order[0]]),
                        }
                    )
            counts = Counter(x["neighbor"] for x in windows)
            result.append(
                {
                    "copy_id": tip_map[name],
                    "potential_mosaic_alignment_discordance": sum(
                        n >= 2 for n in counts.values()
                    )
                    >= 2,
                    "informative_windows": windows,
                }
            )
        return result

    def run(self):
        output, settings = self.config.output, self.config.values["tree"]
        if not (output / "splits.tsv").exists():
            raise RuntimeError("Freeze splits before tree inference")
        groups = defaultdict(list)
        for row in load_copies(output):
            groups[row["subfamily"]].append(row)
        manifest = []
        for family, rows in sorted(groups.items()):
            directory = output / "trees" / family
            directory.mkdir(parents=True, exist_ok=True)
            fasta, full, msa, treepath = [
                directory / n
                for n in [
                    "copies.fa",
                    "full_alignment.fa",
                    "alignment.fa",
                    "alignment.fa.treefile",
                ]
            ]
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
            receipt_path = directory / "provenance.json"
            if not receipt_path.exists():
                mafft = [
                    str(self.config.path_for("mafft")),
                    "--retree",
                    "2",
                    "--maxiterate",
                    "0",
                    "--thread",
                    str(settings["threads"]),
                    str(fasta),
                ]
                print(f"{family}: aligning {len(rows)} copies", flush=True)
                with full.open("w") as out, (directory / "mafft.log").open("w") as err:
                    subprocess.run(mafft, stdout=out, stderr=err, check=True)
                aligned = {r.id: str(r.seq).upper() for r in SeqIO.parse(full, "fasta")}
                matrix = np.array([list(s) for s in aligned.values()], dtype="S1")
                occupancy = np.isin(matrix, [b"A", b"C", b"G", b"T"]).mean(0)
                mask = occupancy >= settings["min_column_occupancy"]
                msa.write_text(
                    "".join(
                        f">{name}\n{''.join(np.array(list(seq))[mask])}\n"
                        for name, seq in aligned.items()
                    )
                )
                write_json(
                    directory / "alignment_column_mask.json",
                    {
                        "retained_columns": np.flatnonzero(mask).tolist(),
                        "rule": f"ACGT occupancy >= {settings['min_column_occupancy']}",
                        "full_length": len(mask),
                    },
                )
                command = [
                    str(self.config.path_for("fasttree")),
                    "-nt",
                    "-gtr",
                    "-gamma",
                    "-seed",
                    str(settings["seed"]),
                    str(msa),
                ]
                with (
                    treepath.open("w") as out,
                    (directory / "fasttree.log").open("w") as err,
                ):
                    subprocess.run(
                        command,
                        stdout=out,
                        stderr=err,
                        check=True,
                        env={**os.environ, "OMP_NUM_THREADS": str(settings["threads"])},
                    )
                tree = TreeBuilder.parse(treepath.read_text())
                if {x.name for x in tree.get_terminals()} != set(tip_map):
                    raise ValueError("Tree tip mismatch")
                write_json(directory / "tips.json", tip_map)
                mosaic = self.mosaic_screen(aligned, tip_map)
                write_json(directory / "mosaic_screen.json", mosaic)
                write_json(
                    receipt_path,
                    {
                        "input_sha256": sha256(fasta),
                        "settings": settings,
                        "mafft_command": mafft,
                        "tree_command": command,
                        "executable_sha256": sha256(self.config.path_for("fasttree")),
                        "model": settings["model"],
                        "branch_units": "expected substitutions per nucleotide",
                        "transductive": True,
                        "tree_sha256": sha256(treepath),
                        "msa_sha256": sha256(msa),
                        "full_alignment_sha256": sha256(full),
                        "alignment_columns": int(mask.sum()),
                        "full_alignment_columns": len(mask),
                        "variable_sites": sum(
                            len(set(column) - set("-N?")) > 1
                            for column in zip(*aligned.values())
                        ),
                        "suspected_mosaic_copies": sum(
                            r["potential_mosaic_alignment_discordance"] for r in mosaic
                        ),
                        "recombination_screen": "Nearest-neighbor switches against 32 deterministic representatives; descriptive, not a calibrated recombination test",
                        "uncertainty": "Subfamily-wide short repeat alignments; GTR CAT topology with Gamma20-rescaled branches, not IQ-TREE GTR+G4; uncertain/gappy columns excluded only from tree inference",
                    },
                )
            else:
                receipt = json.loads(receipt_path.read_text())
                if (
                    receipt["input_sha256"] != sha256(fasta)
                    or receipt["settings"] != settings
                    or receipt["tree_sha256"] != sha256(treepath)
                ):
                    raise RuntimeError("Frozen tree provenance changed")
            manifest.append(
                {
                    "homology_group": family,
                    "directory": str(directory),
                    "tree": str(treepath),
                    "alignment": str(full),
                }
            )
        write_table(output / "trees.tsv", manifest)
        return {"trees": len(manifest), "model": settings["model"]}


class TreeDistances:
    """Cache ancestor depths for exact path sums without all-pairs matrices."""

    def __init__(self, tree):
        self.ancestors = {}
        self.visit(tree.root, {}, 0.0)
        self.depths = {
            name: max(path.values()) for name, path in self.ancestors.items()
        }

    def visit(self, node, path, depth):
        current = {**path, id(node): depth}
        if node.is_terminal():
            self.ancestors[node.name] = current
        for child in node.clades:
            self.visit(child, current, depth + child.branch_length)

    def distance(self, a, b):
        common = self.ancestors[a].keys() & self.ancestors[b].keys()
        return max(
            0.0,
            self.depths[a]
            + self.depths[b]
            - 2 * max(self.ancestors[a][key] for key in common),
        )


class FamilyPairBuilder:
    """Bounded within-fold/bundle partners, including different insertion loci."""

    def __init__(self, config):
        self.config = config

    def run(self):
        output, settings, qc = (
            self.config.output,
            self.config.values["pairs"],
            self.config.values["tree"],
        )
        copies = {r["copy_id"]: r for r in load_copies(output)}
        split = {r["copy_id"]: r for r in read_table(output / "splits.tsv")}
        tandem = {
            cid: PairBuilder.tandem_bases(r["sequence"]) for cid, r in copies.items()
        }
        rng = random.Random(settings["seed"])
        pairs, excluded = [], Counter()
        for record in read_table(output / "trees.tsv"):
            directory = Path(record["directory"])
            tips = json.loads((directory / "tips.json").read_text())
            tree = TreeBuilder.parse(Path(record["tree"]).read_text())
            {leaf.name: leaf for leaf in tree.get_terminals()}
            # Ancestor-distance dictionaries avoid repeated full-tree traversals.
            distances = TreeDistances(tree)
            alignment = {
                r.id: str(r.seq).upper()
                for r in SeqIO.parse(record["alignment"], "fasta")
            }
            bundles = defaultdict(list)
            for tip, cid in tips.items():
                bundles[split[cid]["fold"], split[cid]["evaluation_block"]].append(tip)
            for (fold, block), names in sorted(bundles.items()):
                selected = set()
                for left in sorted(names):
                    buckets = defaultdict(list)
                    for right in sorted(names):
                        if left == right:
                            continue
                        d = distances.distance(left, right)
                        if d > settings["max_distance"]:
                            continue
                        a, b = copies[tips[left]], copies[tips[right]]
                        valid = [
                            (u, v)
                            for u, v in zip(alignment[left], alignment[right])
                            if u in "ACGT" and v in "ACGT"
                        ]
                        if (
                            len(valid) < qc["min_aligned_bases"]
                            or len(valid) / max(a["length"], b["length"])
                            < qc["min_pair_coverage"]
                            or sum(u == v for u, v in valid) / max(1, len(valid))
                            < qc["min_pair_identity"]
                        ):
                            excluded["pair_alignment_qc"] += 1
                            continue
                        if d == 0 and a["sequence"] != b["sequence"]:
                            excluded["zero_distance_conflicting_strings"] += 1
                            continue
                        bucket = (
                            int(
                                np.searchsorted(
                                    settings["distance_bins"], d, side="right"
                                )
                                - 1
                            ),
                            bool(
                                set(a["orthology_groups"]) & set(b["orthology_groups"])
                            ),
                        )
                        buckets[bucket].append((right, d))
                    for values in buckets.values():
                        rng.shuffle(values)
                    chosen = []
                    while (
                        any(buckets.values())
                        and len(chosen) < settings["partners_per_source"]
                    ):
                        for bucket in sorted(buckets):
                            if (
                                buckets[bucket]
                                and len(chosen) < settings["partners_per_source"]
                            ):
                                chosen.append(buckets[bucket].pop())
                    for right, d in chosen:
                        key = tuple(sorted([left, right]))
                        if key in selected:
                            continue
                        selected.add(key)
                        a, b = copies[tips[left]], copies[tips[right]]
                        indels = sum(
                            (u == "-") != (v == "-")
                            for u, v in zip(alignment[left], alignment[right])
                        )
                        confidence = PairBuilder.indel_confidence(
                            a["sequence"], b["sequence"], indels
                        )
                        tandem_indels = apos = bpos = 0
                        for u, v in zip(alignment[left], alignment[right]):
                            if (u == "-") != (v == "-"):
                                tandem_indels += int(
                                    apos in tandem[a["copy_id"]]
                                    or bpos in tandem[b["copy_id"]]
                                )
                            apos += u != "-"
                            bpos += v != "-"
                        ortholog = bool(
                            set(a["orthology_groups"]) & set(b["orthology_groups"])
                        )
                        pair_type = (
                            "ortholog"
                            if ortholog
                            else (
                                "paralog"
                                if a["assembly"] == b["assembly"]
                                and split[a["copy_id"]]["block"]
                                != split[b["copy_id"]]["block"]
                                else "homolog_orthology_unresolved"
                            )
                        )
                        pairid = seqhash(
                            "|".join(sorted([a["copy_id"], b["copy_id"]]))
                        )[:24]
                        for source, target in [(a, b), (b, a)]:
                            pairs.append(
                                {
                                    "pair_id": pairid,
                                    "source_id": source["copy_id"],
                                    "target_id": target["copy_id"],
                                    "distance": d,
                                    "fold": fold,
                                    "block": block,
                                    "subfamily": source["subfamily"],
                                    "source_species": source["species"],
                                    "target_species": target["species"],
                                    "pair_type": pair_type,
                                    "target_length": target["length"],
                                    "indel_bases": indels,
                                    "indel_confidence": confidence,
                                    "tandem_indel_bases": tandem_indels,
                                    "target_tandem_bases": len(
                                        tandem[target["copy_id"]]
                                    ),
                                    "target_length_change": target["length"]
                                    - source["length"],
                                    "source_cpg_fraction": source["sequence"].count(
                                        "CG"
                                    )
                                    / max(source["length"] - 1, 1),
                                    "zero_distance": d == 0,
                                    "homology_group": record["homology_group"],
                                }
                            )
        for fold in ["train", "validation", "test"]:
            rows = [r for r in pairs if r["fold"] == fold]
            if not rows:
                raise RuntimeError(f"No pairs in {fold}")
            path = output / f"{fold}_pairs.tsv"
            temp = path.with_suffix(".candidate.tsv")
            write_table(temp, rows)
            if path.exists() and sha256(path) != sha256(temp):
                raise RuntimeError("Frozen pair manifest changed")
            temp.replace(path)
        report = {
            "directed_pairs": len(pairs),
            "unordered_pairs": len(pairs) // 2,
            "fold_counts": dict(Counter(r["fold"] for r in pairs)),
            "pair_type_counts": dict(Counter(r["pair_type"] for r in pairs)),
            "subfamily_counts": dict(Counter(r["subfamily"] for r in pairs)),
            "exclusions": dict(excluded),
            "manifests": {
                f: sha256(output / f"{f}_pairs.tsv")
                for f in ["train", "validation", "test"]
            },
            "evaluation_policy": "Same-family, same-fold, same-prespecified-disjoint-bundle; includes orthologs, confirmed within-assembly paralogs and homologs of unresolved orthology",
            "distances": "Full-data subfamily FastTree GTR+CAT20 topology with Gamma20-rescaled branch lengths; transductive conditional distance labels",
        }
        write_json(output / "pair_audit.json", report)
        return report
