"""Independent tree and pair diagnostics; does not freeze model evaluation rows."""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from Bio import Phylo, SeqIO
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO / "tests/2026-11-14_ltr10_fragment_model/scripts"))
from common import Config, import_file, read_tsv, save_json, sha256, write_tsv

prepare = import_file(
    "fragment_prepare_validation", Path(__file__).with_name("prepare.py")
)
legacy = import_file(
    "fragment_tree_index",
    REPO / "tests/2026-11-14_ltr10_joint_phylogeny/scripts/audit.py",
)
TreeIndex = legacy.TreeIndex


class AlignmentRow:
    """Sparse observed coordinates avoid scanning thousands of gap columns per pair."""

    def __init__(self, sequence):
        self.values = np.frombuffer(sequence.encode(), dtype="S1")
        self.known = np.flatnonzero(np.isin(self.values, [b"A", b"C", b"G", b"T"]))
        self.native = np.flatnonzero(self.values != b"-")
        self.unknown = int((self.values == b"N").sum())

    def matched_coordinates(self, other):
        """Encode observed native-base homology links, independent of MSA columns."""
        shared = np.intersect1d(self.known, other.known, assume_unique=True)
        x = np.searchsorted(self.native, shared).astype(np.uint64)
        y = np.searchsorted(other.native, shared).astype(np.uint64)
        return (x << np.uint64(32)) | y

    def compare(self, other):
        shared = np.intersect1d(self.known, other.known, assume_unique=True)
        if len(shared) == 0:
            return {
                "shared_known_bases": 0,
                "identity": None,
                "internal_gap_bases": None,
                "source_start": None,
                "source_end": None,
                "target_start": None,
                "target_end": None,
                "source_unscored_terminal_bases": None,
                "target_unscored_terminal_bases": None,
                "identical_observed_strings": None,
            }
        left, right = shared[0], shared[-1] + 1
        x0, x1 = np.searchsorted(self.native, [left, right]).tolist()
        y0, y1 = np.searchsorted(other.native, [left, right]).tolist()
        xs, ys = self.native[x0:x1], other.native[y0:y1]
        return {
            "shared_known_bases": len(shared),
            "identity": float((self.values[shared] == other.values[shared]).mean()),
            "internal_gap_bases": len(np.setxor1d(xs, ys, assume_unique=True)),
            "source_start": x0,
            "source_end": x1,
            "target_start": y0,
            "target_end": y1,
            "source_unscored_terminal_bases": len(self.native) - (x1 - x0),
            "target_unscored_terminal_bases": len(other.native) - (y1 - y0),
            "identical_observed_strings": np.array_equal(
                self.values[xs], other.values[ys]
            ),
        }


class PairDiagnostics:
    """Search bounded, unlabelled neighbors and random partners before final splits.

    These rows are diagnostic candidates, not training pairs. The final pair
    selection must run again inside each frozen fold. No candidate found means
    exactly that, rather than a biological claim that no homolog exists.
    """

    def __init__(self, config):
        self.config, self.output = config, config.output
        self.settings = config.values["processing"]

    def run(self):
        metadata = {r["tip"]: r for r in read_tsv(self.output / "tips.tsv")}
        aligned = {
            r.id: AlignmentRow(str(r.seq).upper())
            for r in SeqIO.parse(self.output / "joint_alignment.fa", "fasta")
        }
        trees = {
            str(int(100 * t)): TreeIndex(
                Phylo.read(self.output / f"joint_occ{int(100 * t)}.nwk", "newick")
            )
            for t in self.settings["occupancy_sensitivity"]
        }
        names = [tip.name for tip in trees["20"].tree.get_terminals()]
        count = self.settings["candidates_per_source"]
        rng = np.random.default_rng(self.settings["seed"])
        pairs = set()
        for i, name in enumerate(names):
            # Half the candidates are local in Newick leaf order, not asserted
            # nearest genetic neighbors. Half sample the whole collection.
            local = list(
                range(max(0, i - count // 4), min(len(names), i + count // 4 + 1))
            )
            partners = (
                local + rng.choice(len(names), size=count // 2, replace=False).tolist()
            )
            for j in partners:
                if i != j:
                    pairs.add(tuple(sorted((name, names[j]))))
        rows = []
        for i, (a, b) in enumerate(sorted(pairs), 1):
            distances = np.array([tree.distance(a, b) for tree in trees.values()])
            middle = float(np.median(distances))
            spread = (
                float(np.ptp(distances) / middle)
                if middle > 0
                else (0.0 if not distances.any() else None)
            )
            region = aligned[a].compare(aligned[b])
            rows.append(
                dict(
                    source=a,
                    target=b,
                    source_id=metadata[a]["copy_id"],
                    target_id=metadata[b]["copy_id"],
                    both_complete_observations_ACGT=aligned[a].unknown
                    == aligned[b].unknown
                    == 0,
                    **region,
                    **{
                        f"distance_occ{tag}": float(d)
                        for tag, d in zip(trees, distances)
                    },
                    relative_distance_spread=spread,
                    zero_distance_conflict=bool(
                        (distances == 0).any()
                        and region["identical_observed_strings"] is False
                    ),
                )
            )
            if i % 50000 == 0:
                print(f"Pair diagnostics: {i}/{len(pairs)}", flush=True)
        write_tsv(self.output / "diagnostic_pairs.tsv", rows)
        sensitivity = []
        for bases, spread in itertools.product(
            self.settings["pair_shared_base_sensitivity"],
            self.settings["pair_distance_relative_spread_sensitivity"],
        ):
            eligible = [
                r
                for r in rows
                if r["both_complete_observations_ACGT"]
                and r["shared_known_bases"] >= bases
                and r["relative_distance_spread"] is not None
                and r["relative_distance_spread"] <= spread
                and not r["zero_distance_conflict"]
            ]
            covered = {r[key] for r in eligible for key in ["source", "target"]}
            per_species = {
                species: sum(metadata[n]["species"] == species for n in covered)
                for species in sorted({r["species"] for r in metadata.values()})
            }
            sensitivity.append(
                {
                    "min_shared_bases": bases,
                    "max_relative_distance_spread": spread,
                    "eligible_unordered_pairs": len(eligible),
                    "covered_copies": len(covered),
                    "copies_without_qualifying_candidate": len(names) - len(covered),
                    "coverage_by_species": per_species,
                }
            )
        values = [
            r["relative_distance_spread"]
            for r in rows
            if r["relative_distance_spread"] is not None
        ]
        summary = {
            "status": "diagnostic_only",
            "candidate_pairs": len(rows),
            "selection": "half_leaf_order_neighbors_half_uniform_random",
            "labels_used": False,
            "final_pairs_frozen": False,
            "search_exhaustive": False,
            "transductive_full_cohort_tree": True,
            "zero_distance_conflicts": sum(r["zero_distance_conflict"] for r in rows),
            "median_shared_known_bases": float(
                np.median([r["shared_known_bases"] for r in rows])
            ),
            "median_relative_distance_spread": float(np.median(values)),
            "sensitivity": sensitivity,
            "no_candidate_does_not_prove_no_biological_partner": True,
            "topology_comparisons": [
                dict(left=a, right=b, **trees[a].compare(trees[b]))
                for a, b in itertools.combinations(trees, 2)
            ],
            "inputs": {
                p.name: sha256(p)
                for p in [
                    self.output / "joint_alignment.fa",
                    *[self.output / f"joint_occ{t}.nwk" for t in trees],
                ]
            },
            "configuration_sha256": sha256(self.config.path),
        }
        save_json(self.output / "pair_diagnostics.json", summary)
        print(
            json.dumps(
                {
                    k: v
                    for k, v in summary.items()
                    if k not in ["inputs", "topology_comparisons"]
                }
            ),
            flush=True,
        )


class IndependentTreeCheck:
    """Diversity panel, more thorough alignment, and a separate tree engine.

    The panel checks sensitivity; it is not a random population sample. Missing
    bases contribute no 4-mer observations. Family names never select records.
    """

    def __init__(self, config):
        self.config, self.output = config, config.output
        self.settings = config.values["processing"]
        self.runner = prepare.ExternalRunner(self.output, self.settings["threads"])

    def representatives(self):
        records = {
            str(r.seq).upper(): r.id
            for r in reversed(list(SeqIO.parse(self.output / "copies.fa", "fasta")))
        }
        unique = sorted(records.items(), key=lambda r: prepare.text_hash(r[0]))
        counts = np.zeros((len(unique), 256), dtype=float)
        mapping = dict(zip("ACGT", range(4)))
        for i, (seq, _) in enumerate(unique):
            for start in range(len(seq) - 3):
                word = seq[start : start + 4]
                if "N" not in word:
                    value = 0
                    for base in word:
                        value = value * 4 + mapping[base]
                    counts[i, value] += 1
        counts /= np.maximum(np.linalg.norm(counts, axis=1, keepdims=True), 1e-12)
        selected = []
        nearest = np.full(len(unique), np.inf)
        current = 0
        for _ in range(
            min(self.settings["independent_tree_representatives"], len(unique))
        ):
            selected.append(current)
            nearest = np.minimum(
                nearest,
                cdist(counts, counts[current : current + 1], "sqeuclidean")[:, 0],
            )
            nearest[selected] = -1
            current = int(nearest.argmax())
        path = self.output / "representatives.fa"
        with path.open("w") as handle:
            for i in selected:
                seq, name = unique[i]
                handle.write(f">{name}\n{seq}\n")
        save_json(
            self.output / "representatives.selection.json",
            {
                "method": "farthest_first_normalized_4mers",
                "population_sample": False,
                "subfamily_labels_used": False,
                "unknown_containing_kmers_skipped": True,
                "input_sha256": sha256(self.output / "copies.fa"),
                "selected_tips": [unique[i][1] for i in selected],
            },
        )
        return path

    def run(self):
        fasta = self.representatives()
        msa = self.output / "subset_linsi.fa"
        command = [
            str(self.config.path_for("mafft")),
            "--nuc",
            "--localpair",
            "--maxiterate",
            "1000",
            "--thread",
            str(self.settings["threads"]),
            str(fasta),
        ]
        self.runner.run("subset_linsi", command, [fasta], [msa], msa)
        original = {r.id: str(r.seq).upper() for r in SeqIO.parse(fasta, "fasta")}
        aligned = {r.id: str(r.seq).upper() for r in SeqIO.parse(msa, "fasta")}
        if set(original) != set(aligned) or any(
            aligned[k].replace("-", "") != s for k, s in original.items()
        ):
            raise ValueError("Independent alignment changed observed sequences")
        names = list(aligned)
        matrix = np.stack(
            [np.frombuffer(s.encode(), dtype="S1") for s in aligned.values()]
        )
        occupancy = np.isin(matrix, [b"A", b"C", b"G", b"T"]).mean(axis=0)
        trees = {}
        columns = {}
        for threshold in self.settings["occupancy_sensitivity"]:
            tag = str(int(threshold * 100))
            mask = occupancy >= threshold
            path = self.output / f"subset_occ{tag}.fa"
            tree = self.output / f"subset_occ{tag}.nwk"
            with path.open("w") as handle:
                for name, row in zip(names, matrix):
                    handle.write(f">{name}\n" + row[mask].tobytes().decode() + "\n")
            command = [
                str(self.config.path_for("fasttree")),
                "-nt",
                "-gtr",
                "-gamma",
                "-seed",
                str(self.settings["seed"]),
                str(path),
            ]
            self.runner.run(f"subset_occ{tag}", command, [path], [tree], tree)
            trees["subset_" + tag] = TreeIndex(Phylo.read(tree, "newick"))
            columns[tag] = int(mask.sum())
        # A tree engine cannot infer a terminal distance from zero observed
        # bases. Retain these copies in the database, but explicitly omit the
        # uninformative rows from this independent diagnostic comparison.
        source_path = self.output / "subset_occ50.fa"
        panel_rows = list(SeqIO.parse(source_path, "fasta"))
        excluded = [r.id for r in panel_rows if not set(str(r.seq)) & set("ACGT")]
        path = self.output / "subset_occ50_informative.fa"
        SeqIO.write([r for r in panel_rows if r.id not in excluded], path, "fasta")
        names = [name for name in names if name not in excluded]
        trees = {
            key: TreeIndex(value.tree, names=names) for key, value in trees.items()
        }
        prefix = self.output / "subset_iqtree_informative"
        command = [
            str(self.config.path_for("iqtree")),
            "-s",
            str(path),
            "-m",
            "GTR+F+G4",
            "-B",
            str(self.settings["iqtree_bootstraps"]),
            "--alrt",
            str(self.settings["iqtree_alrt"]),
            "-bnni",
            "-T",
            str(self.settings["threads"]),
            "-seed",
            str(self.settings["seed"]),
            "--prefix",
            str(prefix),
        ]
        self.runner.run(
            "subset_iqtree_informative",
            command,
            [path],
            [Path(str(prefix) + ".treefile"), Path(str(prefix) + ".iqtree")],
        )
        iq = Phylo.read(Path(str(prefix) + ".treefile"), "newick")
        trees["iqtree"] = TreeIndex(iq)
        trees["full_50"] = TreeIndex(
            Phylo.read(self.output / "joint_occ50.nwk", "newick"), names=names
        )
        informative = {
            "subset_" + tag: {
                r.id
                for r in SeqIO.parse(self.output / f"subset_occ{tag}.fa", "fasta")
                if set(str(r.seq)) & set("ACGT")
            }
            for tag in columns
        }
        informative["iqtree"] = set(names)
        informative["full_50"] = {
            r.id
            for r in SeqIO.parse(self.output / "joint_occ50.fa", "fasta")
            if set(str(r.seq)) & set("ACGT")
        }
        comparisons = []
        for a, b in itertools.combinations(trees, 2):
            common = sorted(set(names) & informative[a] & informative[b])
            first_tree = TreeIndex(trees[a].tree, names=common)
            second_tree = TreeIndex(trees[b].tree, names=common)
            da = []
            db = []
            for x, y in itertools.combinations(common, 2):
                da.append(first_tree.distance(x, y))
                db.append(second_tree.distance(x, y))
            da, db = np.asarray(da), np.asarray(db)
            topology = first_tree.compare(second_tree, minimum=20)
            if not any(s >= 0.95 for s in first_tree.edge_support.values()):
                # IQ-TREE's paired support labels have different semantics.
                # An unavailable FastTree support statistic is not zero support.
                topology["strong_left_splits_retained"] = None
            comparisons.append(
                dict(
                    left=a,
                    right=b,
                    **topology,
                    uninformative_tips_excluded=len(names) - len(common),
                    distance_spearman=float(spearmanr(da, db).statistic),
                    median_absolute_distance_difference=float(np.median(abs(da - db))),
                    median_relative_distance_difference=float(
                        np.median(abs(da - db) / np.maximum(da, 1e-12))
                    ),
                )
            )
        support = []
        for node in iq.get_nonterminals():
            if node.name and "/" in node.name:
                alrt, bootstrap = map(float, node.name.split("/"))
                support.append((alrt, bootstrap))
        if not support:
            raise ValueError("Expected separately labelled IQ-TREE support values")
        full_alignment = {
            r.id: AlignmentRow(str(r.seq).upper())
            for r in SeqIO.parse(self.output / "joint_alignment.fa", "fasta")
            if r.id in set(names)
        }
        alternate_alignment = {name: AlignmentRow(aligned[name]) for name in names}
        alignment_changes = []
        for a, b in itertools.combinations(sorted(names), 2):
            first = full_alignment[a].matched_coordinates(full_alignment[b])
            second = alternate_alignment[a].matched_coordinates(alternate_alignment[b])
            intersection = len(np.intersect1d(first, second, assume_unique=True))
            union = len(first) + len(second) - intersection
            alignment_changes.append(
                {
                    "left": a,
                    "right": b,
                    "shared_full": len(first),
                    "shared_alternate": len(second),
                    "matching_coordinate_links": intersection,
                    "coordinate_agreement": intersection / union if union else None,
                }
            )
        write_tsv(self.output / "independent_alignment_pairs.tsv", alignment_changes)
        agreements = [
            r["coordinate_agreement"]
            for r in alignment_changes
            if r["coordinate_agreement"] is not None
        ]
        summary = {
            "status": "diagnostic_only",
            "tips": len(names),
            "panel_size_before_mask": len(original),
            "no_bases_after_50_percent_mask_excluded_from_comparison": excluded,
            "copies_removed_from_database": 0,
            "alignment_columns": columns,
            "subset_no_observed_bases_by_mask": {
                tag: len(original) - len(informative["subset_" + tag])
                for tag in columns
            },
            "comparisons": comparisons,
            "iqtree_support_branches": len(support),
            "iqtree_both_supports_ge95_fraction": sum(min(s) >= 95 for s in support)
            / len(support),
            "observations_preserved": True,
            "full_tree_validated_as_ground_truth": False,
            "median_pair_alignment_coordinate_agreement": float(np.median(agreements)),
            "selected_tree": None,
            "configuration_sha256": sha256(self.config.path),
        }
        save_json(self.output / "independent_tree_diagnostics.json", summary)
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("stage", choices=["pairs", "independent_tree"])
    args = parser.parse_args()
    config = Config(args.config)
    (
        PairDiagnostics(config)
        if args.stage == "pairs"
        else IndependentTreeCheck(config)
    ).run()
