"""Download the pinned public Evo 2 checkpoint and verify its upstream SHA-256."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time
import urllib.request


class VerifiedCheckpointDownload:
    repository = "arcinstitute/evo2_7b_base"
    revision = "074097e9dc788e8bfe045d6495b9f6153a7c6bfc"
    filename = "evo2_7b_base.pt"
    expected_size = 13006429947
    expected_sha256 = "d8a0e775a5d849921b8725837c6a3cbc71fa15e712f4189a2ed52ef955aad29b"

    def __init__(self):
        self.run = Path(__file__).resolve().parents[1]
        self.root = self.run.parents[1]
        self.destination = self.root / "raw/weights" / self.revision

    @staticmethod
    def digest(path):
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(16 * 1024**2), b""):
                digest.update(block)
        return digest.hexdigest()

    def run_download(self):
        start = time.monotonic()
        self.destination.mkdir(parents=True, exist_ok=True)
        path = self.destination / self.filename
        url = f"https://huggingface.co/{self.repository}/resolve/{self.revision}/{self.filename}?download=true"
        if not path.exists():
            partial = path.with_suffix(".pt.partial")
            offset = partial.stat().st_size if partial.exists() else 0
            request = urllib.request.Request(url, headers={"Range": f"bytes={offset}-"} if offset else {})
            with urllib.request.urlopen(request, timeout=120) as response:
                resumed = offset > 0 and response.status == 206
                if resumed:
                    assert response.headers["Content-Range"].startswith(f"bytes {offset}-")
                written = offset if resumed else 0
                last_report = time.monotonic()
                with partial.open("ab" if resumed else "wb") as handle:
                    while chunk := response.read(16 * 1024**2):
                        handle.write(chunk)
                        written += len(chunk)
                        if time.monotonic() - last_report >= 15:
                            print(json.dumps({"downloaded_bytes": written, "expected_bytes": self.expected_size}), flush=True)
                            last_report = time.monotonic()
            assert partial.stat().st_size == self.expected_size, "Checkpoint size mismatch"
            assert self.digest(partial) == self.expected_sha256, "Checkpoint checksum mismatch"
            partial.replace(path)
        else:
            assert path.stat().st_size == self.expected_size
            assert self.digest(path) == self.expected_sha256
        for name in ["README.md", "config.json"]:
            metadata_url = f"https://huggingface.co/{self.repository}/resolve/{self.revision}/{name}"
            with urllib.request.urlopen(metadata_url, timeout=60) as response:
                (self.destination / name).write_bytes(response.read())
        receipt = {"status": "verified", "repository": self.repository, "revision": self.revision,
                   "url": url, "path": str(path), "bytes": self.expected_size,
                   "sha256": self.expected_sha256, "retrieved_unix": time.time(),
                   "download_seconds": time.monotonic() - start}
        (self.run / "download_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    VerifiedCheckpointDownload().run_download()
