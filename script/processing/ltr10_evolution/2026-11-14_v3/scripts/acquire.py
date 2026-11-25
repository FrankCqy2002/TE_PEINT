#!/usr/bin/env python3
"""Acquire nine public assemblies and search them independently for LTR10.

Downloads are resumable, atomically published, and hashed. UCSC twoBit sequences
are converted to uppercase FASTA: soft masking must not hide the repeats being
searched. BLAST is a candidate-discovery step, not a completeness certificate.
"""

import argparse
import hashlib
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pysam
from Bio import SeqIO

REPO = Path(__file__).resolve().parents[5]
DATA = REPO / "data/ltr10_evolution"
ASSEMBLIES = [
    "hg38",
    "panTro6",
    "panPan2",
    "gorGor4",
    "ponAbe3",
    "nomLeu3",
    "rheMac10",
    "macFas5",
    "chlSab2",
]


class AssemblyAcquirer:
    """One independent, restartable download/conversion/search per assembly."""

    def __init__(self, threads=6):
        self.root = DATA / "raw/nine_species_v3"
        self.root.mkdir(parents=True, exist_ok=True)
        self.threads = threads
        self.queries = self.root / "ltr10_discovery_models.fa"
        self.queries.write_text(
            "".join(
                p.read_text()
                for p in sorted((DATA / "raw/references").glob("LTR10*.fa"))
            )
        )
        local_model = self.root / "curated_library/LTR10A.curated.fa"
        model_receipt = self.root / "curated_library/LTR10A.model_audit.json"
        if (
            model_receipt.exists()
            and json.loads(model_receipt.read_text())["status"]
            == "automated_family_variant_supported"
        ):
            with self.queries.open("a") as handle:
                handle.write(local_model.read_text())

    @staticmethod
    def digest(path):
        h = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(8 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    def download(self, url, path):
        receipt = path.with_suffix(path.suffix + ".receipt.json")
        if path.exists() and receipt.exists():
            return json.loads(receipt.read_text())
        partial = path.with_suffix(path.suffix + ".partial")
        subprocess.run(
            [
                "curl",
                "-fL",
                "--retry",
                "5",
                "--retry-delay",
                "2",
                "--connect-timeout",
                "30",
                "--speed-limit",
                "1024",
                "--speed-time",
                "120",
                "-C",
                "-",
                "-o",
                str(partial),
                url,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=(path.parent / (path.name + ".download.log")).open("a"),
        )
        partial.rename(path)
        value = {
            "url": url,
            "path": str(path),
            "bytes": path.stat().st_size,
            "sha256": self.digest(path),
            "retrieved_unix": time.time(),
        }
        receipt.write_text(json.dumps(value, indent=2) + "\n")
        return value

    def run_one(self, assembly):
        directory = self.root / assembly
        directory.mkdir(exist_ok=True)
        base = f"https://hgdownload.soe.ucsc.edu/goldenPath/{assembly}"
        packed = directory / f"{assembly}.2bit"
        fasta = directory / f"{assembly}.fa"
        sources = [self.download(f"{base}/bigZips/{assembly}.2bit", packed)]
        print(f"{assembly}: genome downloaded", flush=True)
        sources.append(
            self.download(f"{base}/database/rmsk.txt.gz", directory / "rmsk.txt.gz")
        )
        if not fasta.exists():
            temp = fasta.with_suffix(".partial.fa")
            with packed.open("rb") as handle, temp.open("w") as out:
                for record in SeqIO.parse(handle, "twobit"):
                    out.write(f">{record.id}\n")
                    # Bound memory; force decoding while the twoBit handle is open.
                    for start in range(0, len(record), 65536):
                        out.write(str(record.seq[start : start + 65536]).upper() + "\n")
            temp.rename(fasta)
        if not Path(str(fasta) + ".fai").exists():
            pysam.faidx(str(fasta))
        print(f"{assembly}: native FASTA indexed", flush=True)
        result = directory / "ltr10_search.tsv"
        command = [
            "blastn",
            "-task",
            "blastn",
            "-query",
            str(self.queries),
            "-subject",
            str(fasta),
            "-word_size",
            "11",
            "-dust",
            "no",
            "-soft_masking",
            "false",
            "-evalue",
            "1e-10",
            "-perc_identity",
            "60",
            "-max_target_seqs",
            "1000000",
            "-num_threads",
            str(self.threads),
            "-outfmt",
            "6 qseqid sseqid pident length qstart qend sstart send evalue bitscore qlen",
        ]
        receipt_path = directory / "search_receipt.json"
        old = json.loads(receipt_path.read_text()) if receipt_path.exists() else {}
        reusable = (
            result.exists()
            and old.get("query_sha256") == self.digest(self.queries)
            and old.get("output_sha256") == self.digest(result)
        )
        if not reusable:
            if receipt_path.exists():
                (directory / "previous_search_receipt.json").write_text(
                    receipt_path.read_text()
                )
            temp = result.with_suffix(".partial.tsv")
            started = time.time()
            with temp.open("w") as out, (directory / "blast.log").open("w") as err:
                subprocess.run(command, stdout=out, stderr=err, check=True)
            temp.rename(result)
            receipt_path.write_text(
                json.dumps(
                    {
                        "command": command,
                        "version": subprocess.check_output(
                            ["blastn", "-version"], text=True
                        ),
                        "query_sha256": self.digest(self.queries),
                        "genome_source": sources[0],
                        "annotation_source": sources[1],
                        "output_sha256": self.digest(result),
                        "elapsed_seconds": time.time() - started,
                    },
                    indent=2,
                )
                + "\n"
            )
        print(f"{assembly}: whole-genome discovery complete", flush=True)
        return assembly


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--assemblies", nargs="+", default=ASSEMBLIES, choices=ASSEMBLIES
    )
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    worker = AssemblyAcquirer(args.threads)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(worker.run_one, args.assemblies))
