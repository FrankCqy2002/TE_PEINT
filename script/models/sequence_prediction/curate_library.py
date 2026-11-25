"""Audit a local LTR10A terminal model using independent native-flank alignments.

This creates an explicitly local family-model variant. It never edits observed
copies or fills their missing sequence, and retains the original Dfam model.
"""

import json
import subprocess
from pathlib import Path

import numpy as np
import pysam
import yaml
from Bio import SeqIO
from common import (
    ROOT,
    WorkflowConfig,
    read_table,
    reverse_complement,
    sha256,
    write_json,
    write_table,
)
from curation import BoundaryEvidence, RepeatIndex


class LibraryCurator:
    """Use 50 human loci rather than repeated orthologs of the same insertion."""

    def __init__(self, config):
        self.config = config

    def run(self):
        c = self.config
        directory = c.path_for("assemblies") / "curated_library"
        directory.mkdir(exist_ok=True)
        refpath = c.path_for("references") / "LTR10A.fa"
        reference = str(next(SeqIO.parse(refpath, "fasta")).seq).upper()
        genome = pysam.FastaFile(str(c.path_for("assemblies") / "hg38/hg38.fa"))
        annotations = read_table(
            c.path_for("legacy") / "raw/all_subfamilies/hg38.LTR10.rmsk.tsv"
        )
        aligner = BoundaryEvidence.make_aligner(-5)
        candidates = []
        for row in annotations:
            if (
                row["repName"] != "LTR10A"
                or row["alternative_haplotype"].lower() == "true"
            ):
                continue
            start, end = int(row["genoStart"]), int(row["genoEnd"])
            five = abs(int(row["repStart"] if row["strand"] == "+" else row["repLeft"]))
            if five > 5 or not 400 <= end - start <= 1000:
                continue
            if (
                row["genoName"] not in genome.references
                or start < 150
                or end + 150 > genome.get_reference_length(row["genoName"])
            ):
                continue
            native = genome.fetch(row["genoName"], start - 150, end + 150).upper()
            if row["strand"] == "-":
                native = reverse_complement(native)
            if set(native) - set("ACGT"):
                continue
            score = aligner.score(reference, native[150:-150])
            candidates.append(
                {
                    "copy_id": row["interval_id"],
                    "chromosome": row["genoName"],
                    "start": start,
                    "end": end,
                    "strand": row["strand"],
                    "sequence": native,
                    "score": float(score),
                    "annotation": row,
                }
            )
        repeats = RepeatIndex(
            c.path_for("assemblies") / "hg38/rmsk.txt.gz", candidates, 150
        )
        selected = []
        for row in sorted(candidates, key=lambda r: (-r["score"], r["copy_id"])):
            if any(
                r["name"] != "LTR10A"
                for r in repeats.overlap(row["chromosome"], row["start"], row["end"])
            ):
                continue
            if any(
                r["chromosome"] == row["chromosome"]
                and abs(r["start"] - row["start"]) < 20000
                for r in selected
            ):
                continue
            selected.append(row)
            if len(selected) == 50:
                break
        if len(selected) < 30:
            raise RuntimeError("Too few independent loci for a family-model audit")
        fasta, msa = (
            directory / "LTR10A.native_contexts.fa",
            directory / "LTR10A.native_contexts.aligned.fa",
        )
        fasta.write_text(
            "".join(f">c{i:03d}\n{r['sequence']}\n" for i, r in enumerate(selected))
        )
        command = [
            str(c.path_for("mafft")),
            "--localpair",
            "--maxiterate",
            "1000",
            "--thread",
            "4",
            str(fasta),
        ]
        old = (
            {
                r.id: str(r.seq).upper().replace("-", "")
                for r in SeqIO.parse(msa, "fasta")
            }
            if msa.exists()
            else {}
        )
        expected = {f"c{i:03d}": r["sequence"] for i, r in enumerate(selected)}
        if old != expected:
            with msa.open("w") as out, (directory / "mafft.log").open("w") as err:
                subprocess.run(command, stdout=out, stderr=err, check=True)
        aligned = {r.id: str(r.seq).upper() for r in SeqIO.parse(msa, "fasta")}
        matrix = np.array([list(aligned[f"c{i:03d}"]) for i in range(len(selected))])
        counts = np.array([(matrix == base).sum(0) for base in "ACGT"])
        # Rare insertions produce long runs of MSA gaps. Assess terminal windows
        # in majority-occupied columns so a shared indel does not hide a real end.
        informative = np.flatnonzero(counts.sum(0) >= len(selected) * 0.5)
        support = counts[:, informative].max(0) / len(selected)
        good = support >= 0.6
        # Endpoints are consensus-supported positions; windows prevent a lone
        # matching base in an unrelated flank from defining a terminal extension.
        windows = (
            np.convolve(good.astype(int), np.ones(25, dtype=int), mode="valid") >= 20
        )
        locations = np.flatnonzero(windows)
        if not len(locations):
            raise RuntimeError("No well-supported family core")
        first, last = int(locations[0]), int(locations[-1]) + 25
        while not good[first]:
            first += 1
        while not good[last - 1]:
            last -= 1
        left, right = int(informative[first]), int(informative[last - 1]) + 1
        kept = counts[:, left:right].sum(0) >= len(selected) * 0.5
        consensus = "".join(
            "ACGT"[int(np.argmax(counts[:, j]))]
            if counts[:, j].max() / max(counts[:, j].sum(), 1) >= 0.5
            else "N"
            for j in range(left, right)
            if kept[j - left]
        )
        boundaries = []
        for i, row in enumerate(selected):
            s = aligned[f"c{i:03d}"]
            begin = sum(x != "-" for x in s[:left])
            end = sum(x != "-" for x in s[:right])
            boundaries.append(
                {
                    "copy_id": row["copy_id"],
                    "start_delta": begin - 150,
                    "end_delta": end - (len(row["sequence"]) - 150),
                    "aligned_native_start": begin,
                    "aligned_native_end": end,
                }
            )
        write_table(directory / "LTR10A.boundary_support.tsv", boundaries)
        output = directory / "LTR10A.curated.fa"
        output.write_text(">LTR10A|local_native_flank_model_v1\n" + consensus + "\n")
        core_support = [
            float(support[first : first + 25].mean()),
            float(support[last - 25 : last].mean()),
        ]
        flank_support = [
            float(support[max(0, first - 25) : first].mean()),
            float(support[last : last + 25].mean()),
        ]
        supported = (
            consensus.startswith("TG")
            and consensus.endswith("CA")
            and min(core_support) >= 0.65
            and max(flank_support) < 0.55
        )
        report = {
            "status": "automated_family_variant_supported"
            if supported
            else "candidate_requires_review",
            "family": "LTR10A",
            "selected_loci": len(selected),
            "selection": "50 highest Dfam-scoring human annotations with supported 5prime coordinate, length 400-1000, no overlapping other repeats, native 150bp flanks and >=20kb separation",
            "original_model_sha256": sha256(refpath),
            "candidate_model_sha256": sha256(output),
            "alignment_sha256": sha256(msa),
            "command": command,
            "original_length": len(reference),
            "candidate_length": len(consensus),
            "start_deltas": [r["start_delta"] for r in boundaries],
            "end_deltas": [r["end_delta"] for r in boundaries],
            "core_columns": [left, right],
            "terminal_core_support": core_support,
            "adjacent_flank_support": flank_support,
            "native_input_sha256": sha256(fasta),
            "code_sha256": sha256(Path(__file__)),
            "support_rule": ">=60% of all copies share a base, >=20/25 columns in terminal windows; majority-occupancy internal columns",
            "limits": "An empirical family-model variant, not an ancestral reconstruction; cohort-wide unsupervised curation precedes the split",
        }
        write_json(directory / "LTR10A.model_audit.json", report)
        if not supported:
            raise RuntimeError("Candidate family model lacks terminal/flank evidence")
        (directory / "models.yaml").write_text(
            yaml.safe_dump(
                {
                    "models": [
                        {
                            "family": "LTR10A",
                            "model_id": "native_flank_v1",
                            "file": output.name,
                            "sha256": sha256(output),
                            "evidence": "LTR10A.model_audit.json",
                            "parent_model": "DF000000390.4",
                        }
                    ]
                },
                sort_keys=False,
            )
        )
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    LibraryCurator(WorkflowConfig(ROOT / "config/benchmark.v3.yaml")).run()
