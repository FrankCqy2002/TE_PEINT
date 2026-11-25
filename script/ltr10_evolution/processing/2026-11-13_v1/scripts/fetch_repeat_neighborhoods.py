"""Fallback for UCSC assemblies whose rmsk API track type is unsupported."""

from pathlib import Path
import argparse
import bisect
from collections import defaultdict
import gzip
import hashlib
import json
import urllib.request


class RepeatNeighborhoodIndexer:
    def run(self, assembly):
        root = Path(__file__).resolve().parents[3]
        directory = root / "raw/repeat_neighborhoods"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{assembly}.rmsk.txt.gz"
        url = f"https://hgdownload.soe.ucsc.edu/goldenPath/{assembly}/database/rmsk.txt.gz"
        if not path.exists():
            with (
                urllib.request.urlopen(url, timeout=90) as response,
                path.with_suffix(".part").open("wb") as out,
            ):
                for chunk in iter(lambda: response.read(1024 * 1024), b""):
                    out.write(chunk)
            path.with_suffix(".part").replace(path)
        by_chrom = defaultdict(list)
        for line in (root / "processed/2026-11-13_v1/candidates.jsonl").open():
            row = json.loads(line)
            if row["assembly"] == assembly:
                by_chrom[row["chromosome"]].append(
                    (row["start"] - 32, row["end"] + 32, row["copy_id"])
                )
        for values in by_chrom.values():
            values.sort()
        starts = {c: [r[0] for r in values] for c, values in by_chrom.items()}
        maxlen = {c: max(r[1] - r[0] for r in values) for c, values in by_chrom.items()}
        result = {r[2]: [] for values in by_chrom.values() for r in values}
        lines = 0
        with gzip.open(path, "rt") as handle:
            for line in handle:
                a = line.rstrip("\n").split("\t")
                lines += 1
                if len(a) != 17:
                    raise ValueError("Unexpected UCSC rmsk column count")
                chrom = a[5]
                if chrom not in by_chrom:
                    continue
                start, end = int(a[6]), int(a[7])
                lo = bisect.bisect_left(starts[chrom], start - maxlen[chrom])
                hi = bisect.bisect_left(starts[chrom], end)
                for qstart, qend, cid in by_chrom[chrom][lo:hi]:
                    if qend <= start:
                        continue
                    result[cid].append(
                        dict(
                            genoName=chrom,
                            genoStart=start,
                            genoEnd=end,
                            strand=a[9],
                            repName=a[10],
                            repClass=a[11],
                            repFamily=a[12],
                            repStart=int(a[13]),
                            repEnd=int(a[14]),
                            repLeft=int(a[15]),
                            id=a[16],
                        )
                    )
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        receipt = dict(
            source_url=url,
            source_sha256=digest.hexdigest(),
            repeat_rows=lines,
            coordinate_system="zero-based half-open",
            flank=32,
            neighborhoods=result,
        )
        (directory / f"{assembly}.json").write_text(
            json.dumps(receipt, separators=(",", ":")) + "\n"
        )
        print(
            assembly,
            "indexed",
            lines,
            "repeat rows into",
            len(result),
            "copy neighborhoods",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("assembly")
    a = p.parse_args()
    RepeatNeighborhoodIndexer().run(a.assembly)
