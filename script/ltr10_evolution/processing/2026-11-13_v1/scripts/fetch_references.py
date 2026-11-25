"""Retrieve small public reference files with hashes; never infer LTR membership by prefix."""

from pathlib import Path
import hashlib
import json
import urllib.request
from datetime import datetime, timezone


class ReferenceDownloader:
    """Download only the nine reviewed primate LTR10 terminal-repeat models."""

    names = (
        "LTR10A",
        "LTR10B",
        "LTR10B1",
        "LTR10B2",
        "LTR10C",
        "LTR10D",
        "LTR10E",
        "LTR10F",
        "LTR10G",
    )

    def __init__(self):
        self.root = Path(__file__).resolve().parents[3] / "raw/references"
        self.root.mkdir(parents=True, exist_ok=True)
        self.receipts = []

    def fetch(self, url, name):
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()
        (self.root / name).write_bytes(data)
        self.receipts.append(
            dict(
                url=url,
                path=name,
                bytes=len(data),
                sha256=hashlib.sha256(data).hexdigest(),
                retrieved_utc=datetime.now(timezone.utc).isoformat(),
            )
        )
        return data

    def run(self):
        data = self.fetch(
            "https://dfam.org/api/families?name=LTR10&limit=100",
            "dfam_LTR10_search.json",
        )
        search = json.loads(data)
        if len(search["results"]) != search["total_count"]:
            raise RuntimeError(
                "Dfam response is paginated; membership review incomplete"
            )
        by_name = {row["name"]: row for row in search["results"]}
        membership = []
        for name in self.names:
            row = by_name[name]
            assert (
                row["repeat_type_name"] == "LTR"
                and row["repeat_subtype_name"] == "ERV1"
            )
            accession = row["accession"]
            details = json.loads(
                self.fetch(f"https://dfam.org/api/families/{accession}", f"{name}.json")
            )
            seq = details.get("consensus_sequence") or details.get("consensus")
            if not seq:
                raise RuntimeError(
                    f"No consensus returned for {name}; inspect retained metadata"
                )
            (self.root / f"{name}.fa").write_text(
                f">{name}|{accession}.{row['version']}\n{seq.upper()}\n"
            )
            membership.append(
                dict(
                    name=name,
                    accession=accession,
                    version=row["version"],
                    repClass="LTR",
                    repFamily="ERV1",
                    component="terminal_LTR",
                    consensus=f"{name}.fa",
                )
            )
        (self.root / "membership.json").write_text(
            json.dumps(membership, indent=2) + "\n"
        )
        for repo, commit, path, local in [
            (
                "calico/borzoi",
                "f10f8c799639dd2cfc0c1eb09499bfc47ab9cf8a",
                "examples/params_pred.json",
                "borzoi_params.json",
            ),
            (
                "calico/baskerville-tf",
                "b06950be1be704ab09ab23ffb6f5102d9e2a63a0",
                "src/baskerville/blocks.py",
                "baskerville_blocks.py",
            ),
        ]:
            self.fetch(
                f"https://raw.githubusercontent.com/{repo}/{commit}/{path}", local
            )
        (self.root / "download_receipts.json").write_text(
            json.dumps(self.receipts, indent=2) + "\n"
        )
        print(
            "Retrieved",
            len(membership),
            "explicit LTR10 models and pinned Borzoi references",
        )


if __name__ == "__main__":
    ReferenceDownloader().run()
