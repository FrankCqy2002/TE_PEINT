# LTR10 conditional prediction — processing run, 13 November 2026

- **Purpose:** audit and process real primate LTR10 copies for a grouped held-out
  conditional sequence-prediction benchmark. Pilot and final v2 outputs share
  candidate-population split logic, including known provirus connections.
- **Sources:** existing `data/ltr10_primates/raw/all_subfamilies` and
  `processed/orthology_mapping/tables/copy_orthology.tsv.gz`; the retained
  `processed/structural_context/selected_pairs.tsv` provides nine known pairs of
  terminal LTRs. Original UCSC download receipts are retained. Historical
  annotation-library releases are **not recorded**.
- **References:** [Dfam family API](https://dfam.org/api/families?name=LTR10&limit=100),
  [UCSC API](https://genome.ucsc.edu/goldenPath/help/api.html), and
  [official Borzoi](https://github.com/calico/borzoi). Per-file download URLs,
  accessions, versions and hashes are saved with the raw files. The allowlist is
  `test/2026-11-13_ltr10_evolution/config/ltr10_membership.v1.yaml`; no prefix
  expansion is allowed. Dfam models are a new reference, not an inferred
  historical library version.
- **Samples:** hg38, panTro6, panPan2, gorGor4, ponAbe3, nomLeu3, rheMac10,
  macFas5 and chlSab2. Coordinates are zero-based half-open. Historical sequence
  JSON files contain genomic-forward DNA and are reverse-complemented once for
  minus-strand copies. Native context margins are 32 bp, also TE-oriented.
- **Software:** repository Python/PyTorch plus W&B, PyYAML and h5py; exact versions
  in `config/training_versions.json`. Separate Python 3.11/TensorFlow 2.15.1 CPU
  extraction environment, locked in `config/borzoi_environment.lock.txt`.
  MAFFT 7.526 (2024/Apr/26) and IQ-TREE 2.4.0 (2025-02-07 build) use the
  retained repository installations. Full neural runs used the RTX 5090.
- **Parameters:** explicit YAML files define all limits, seeds, model dimensions,
  grouping and token budgets. Automated boundaries require complete annotation
  ends within two consensus bases, at least 90% consensus coverage, 65% identity,
  compatible native-flank realignment and no overlapping/nested repeat annotation.
  Original observed DNA is retained, including insertions and deletions. No
  fragment joining, consensus filling or target truncation is performed.

Commands below run from `/mnt/storage/qc2358/CTDecoder_TP53`:

```bash
UV_CACHE_DIR=/tmp/ltr10-uv-cache uv pip install --python .venv/bin/python -r test/2026-11-13_ltr10_evolution/config/requirements-training.txt
.venv/bin/python data/ltr10_evolution/processing/2026-11-13_v1/scripts/fetch_references.py
.venv/bin/python data/ltr10_evolution/processing/2026-11-13_v1/scripts/download_borzoi.py
.venv/bin/python data/ltr10_evolution/processing/2026-11-13_v1/scripts/fetch_repeat_neighborhoods.py ponAbe3
UV_CACHE_DIR=/tmp/ltr10-uv-cache UV_PYTHON_INSTALL_DIR=/tmp/ltr10-python uv venv --python 3.11 test/2026-11-13_ltr10_evolution/.venv-borzoi
UV_CACHE_DIR=/tmp/ltr10-uv-cache uv pip install --python test/2026-11-13_ltr10_evolution/.venv-borzoi/bin/python -r test/2026-11-13_ltr10_evolution/config/requirements-borzoi.txt
TF_NUM_INTRAOP_THREADS=4 TF_NUM_INTEROP_THREADS=2 CUDA_VISIBLE_DEVICES='' test/2026-11-13_ltr10_evolution/.venv-borzoi/bin/python test/2026-11-13_ltr10_evolution/scripts/extract_prefix_tf.py --checkpoint data/ltr10_evolution/raw/borzoi/model0_best.h5 --output test/2026-11-13_ltr10_evolution/model --contexts data/ltr10_evolution/raw/pilot_sources/source_contexts.json
```

The first `prepare` audit and 12-group-per-family review used
`config/benchmark.initial-v1.yaml`. Pilot boundary/context files were then
snapshotted to `raw/pilot_sources/`. The expanding review of all 4,258 eligible
copies also started with that v1 candidate inventory; its receipt is under
`processed/2026-11-13_v1/`. Final normalization and inference use
`config/benchmark.yaml` and write `processed/2026-11-13_v2/`.
The completed raw boundary/context inputs are also snapshotted, with SHA-256
receipts, under `raw/full_sources/v2/`. The final data audit admitted 4,197 copies
from 654 orthology loci after 41 failed boundary checks and 20 ambiguous family
assignments among the 4,258 reviewed candidates. The final split is byte-identical
to the pilot v2 candidate-population split. There are 650 trees; four admitted
loci have fewer than four reliable sequences and are excluded from pairing.
The current experiment README gives each CLI command in order. Stage receipts
are in `results/stage_history.jsonl`; early commands predate that recorder and
are recorded above and in the named logs.

- **Outputs:** normalized candidates/accepted copies with original annotations,
  sequence hashes and genomic/consensus coordinate maps; boundary proposals and
  exclusions; split/tree/pair manifests; native source-feature cache; QC receipts.
  Tree branch paths are in expected substitutions per nucleotide. NLL is in
  natural-log units or bits per observed target base, always explicitly labeled.
- **Checks:** online W&B write/read check; software invariants; TensorFlow versus
  PyTorch prefix agreement; source-context/strand/hash checks; group and pair
  integrity; near-neighbor audit. The biological benchmark uses only real data.
- **Limitations:** conservative full-boundary ascertainment, human-centered
  reciprocal orthology, missing provirus links beyond the recorded nine pairs,
  short per-locus trees and transductive test-distance estimation. The orangutan
  API exposes an unsupported rmsk track type; a hashed bulk UCSC table provides
  its actual repeat-neighborhood evidence instead.
