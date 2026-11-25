"""Fetch four real native contexts for CNN conversion/coordinate verification."""

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO / "test/2026-11-13_ltr10_evolution/scripts"))
from boundaries import UCSCContextClient
from common import reverse_complement, sha256


class ConvolutionContextFixtures:
    """Use two species and both strands; preserve source DNA exactly."""

    def run(self):
        root = REPO / "data/ltr10_evolution"
        client = UCSCContextClient(root / "raw/context_requests")
        rows = [
            json.loads(line)
            for line in (root / "processed/2026-11-13_v2/copies.jsonl").open()
        ]
        selected = [
            next(r for r in rows if r["assembly"] == db and r["strand"] == strand)
            for db in ["hg38", "panTro6"]
            for strand in ["+", "-"]
        ]
        output = {}
        for row in selected:
            left, right = row["start"] - 512, row["end"] + 512
            url = (
                f"https://api.genome.ucsc.edu/getData/sequence?genome={row['assembly']}"
                f";chrom={row['chromosome']};start={left};end={right}"
            )
            response, digest = client.get(url)
            sequence = response["dna"].upper()
            if row["strand"] == "-":
                sequence = reverse_complement(sequence)
            if (
                sequence[512 : 512 + row["length"]] != row["sequence"]
                or len(sequence) != right - left
                or set(sequence) - set("ACGT")
            ):
                raise ValueError(f"Invalid native fixture: {row['copy_id']}")
            output[row["copy_id"]] = {
                "sequence": sequence,
                "source_offset": 512,
                "source_length": row["length"],
                "assembly": row["assembly"],
                "strand": row["strand"],
                "chromosome": row["chromosome"],
                "genomic_start": left,
                "genomic_end": right,
                "sequence_url": url,
                "response_sha256": digest,
            }
        path = root / "raw/convolution_review_v3/native_contexts.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(output, indent=2) + "\n")
        return {"contexts": len(output), "path": str(path), "sha256": sha256(path)}


if __name__ == "__main__":
    print(json.dumps(ConvolutionContextFixtures().run(), indent=2))
