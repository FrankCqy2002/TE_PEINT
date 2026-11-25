"""Download official human fold-0 Borzoi HDF5 weights with a provenance receipt."""

from pathlib import Path
import hashlib
import json
import urllib.request
from datetime import datetime, timezone


class CheckpointDownloader:
    url = "https://storage.googleapis.com/seqnn-share/borzoi/f0/model0_best.h5"

    def run(self):
        directory = Path(__file__).resolve().parents[3] / "raw/borzoi"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "model0_best.h5"
        if path.exists():
            print("Existing checkpoint retained:", path)
            return
        temporary = path.with_suffix(".h5.part")
        digest = hashlib.sha256()
        count = 0
        with (
            urllib.request.urlopen(self.url, timeout=90) as response,
            temporary.open("wb") as output,
        ):
            expected = int(response.headers["Content-Length"])
            for chunk in iter(lambda: response.read(1024 * 1024), b""):
                output.write(chunk)
                digest.update(chunk)
                count += len(chunk)
            if count != expected:
                raise ValueError("Incomplete checkpoint download")
        temporary.replace(path)
        receipt = dict(
            url=self.url,
            bytes=count,
            sha256=digest.hexdigest(),
            retrieved_utc=datetime.now(timezone.utc).isoformat(),
            model="official Borzoi human fold 0",
            source="https://github.com/calico/borzoi",
        )
        (directory / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    CheckpointDownloader().run()
