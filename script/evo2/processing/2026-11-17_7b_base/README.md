# Evo 2 7B base checkpoint retrieval

- **Purpose/date:** obtain a reproducible frozen nucleotide encoder for the LTR10
  paired-prediction pilot, 2026-11-17.
- **Source/inputs:** https://huggingface.co/arcinstitute/evo2_7b_base at revision
  `074097e9dc788e8bfe045d6495b9f6153a7c6bfc`; official Evo 2 source at
  https://github.com/ArcInstitute/evo2 commit
  `53f195997257c56c00e5ef8d33a54f5baad143a6`.
- **Samples/references:** not applicable; these are public pretrained weights.
  LTR10 sequences are not sent to an external inference service.
- **Software:** downloader uses the standard Python library; the model runs in
  `tests/2026-11-17_ltr10_evo2/.venv` (Python 3.12). Exact installed dependencies
  will be recorded by the pilot.
- **Parameters:** checkpoint `evo2_7b_base`, 8,192-token context, expected file
  size 13,006,429,947 bytes; upstream LFS SHA-256
  `d8a0e775a5d849921b8725837c6a3cbc71fa15e712f4189a2ed52ef955aad29b`.
  No filtering or modifications to checkpoint contents.

Commands from `/mnt/storage/qc2358/CTDecoder_TP53`:

```bash
git clone --depth 1 https://github.com/ArcInstitute/evo2.git data/evo2/raw/source/evo2
git -C data/evo2/raw/source/evo2 rev-parse HEAD
.venv/bin/python data/evo2/processing/2026-11-17_7b_base/scripts/download.py
```

- **Outputs:** unchanged weights and model card under
  `data/evo2/raw/weights/074097e9dc788e8bfe045d6495b9f6153a7c6bfc/`;
  `download_receipt.json` in this processing directory. No processed dataset yet.
- **Checks/limitations:** exact byte count and upstream SHA-256 are required
  before a partial file becomes the final checkpoint. Numerical validation on
  this GPU is required before interpreting embeddings or beginning the pilot.
