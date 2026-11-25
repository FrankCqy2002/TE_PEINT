# TE_PEINT

LTR10 sequence evolution modeling across primates. This repository brings together the sequence curation, phylogenies and frozen splits, classical and neural models, held-out benchmarks, and model-interpretation experiments from CTDecoder_TP53.

| Start here | What it contains |
| --- | --- |
| [Frozen branch split](script/2026-11-16_ltr10_branch_split/README.md) | Tree-based separation of development and test pairs |
| [CNN pretraining and evolution](script/2026-11-19_ltr10_cnn_pretraining/README.md) | Training stages, checkpoint selection and evaluation |
| [PEINT benchmark](script/2026-11-23_cnn_peint_benchmarks/README.md) | Complete-sequence prediction, distance recovery, figures and audit |
| [Anchored GTR baseline](script/2026-11-24_ltr10_gtr_anchored_baseline/README.md) | Train-fitted substitution and indel comparator |
| [Evo 2 experiments](script/2026-11-17_ltr10_evo2/README.md) | Frozen-encoder comparisons and historical run settings |
| [LTR10C event catalogue](script/te_evolution/ltr10c_evolution/README.md) | Observed motif-pair changes and alignment checks |

## Environment and checks

Run from the checkout root on Linux x86-64. The root uv lock uses Python 3.12 and PyTorch 2.7.1 with CUDA 12.8. The unit suites run on CPU.

```bash
uv sync --locked
uv run --locked python script/prepare_workspace.py
uv run --locked pytest -q
```

The two historical test suites run in separate processes because both import different modules named `common`. For individual test output, pass the desired suite directory to pytest, for example `uv run --locked pytest -q tests/2026-11-14_ltr10_fragment_model/checks`.

Use `uv sync --locked --extra evo2` and `uv run --locked --extra evo2` for frozen Evo 2 workflows. The lock pins the upstream source commit and the Python 3.12 FlashAttention wheel used with PyTorch 2.7.1. The historical Borzoi TensorFlow conversion uses a separate Python 3.11 interpreter. Its original requirements can be installed with uv when rebuilding the conversion fixtures.

```bash
BORZOI_ENV=script/2026-11-13_ltr10_evolution/.venv-borzoi
uv venv --python 3.11 "$BORZOI_ENV"
uv pip install --python "$BORZOI_ENV/bin/python" -r config/2026-11-13_ltr10_evolution/requirements-borzoi.txt
```

## Local data and results

| Directory | Contents |
| --- | --- |
| `script/<experiment>/` | Analysis scripts, model code and original run notes |
| `script/ltr10_evolution/`, `script/ltr10_primates/`, `script/evo2/` | Dataset acquisition and processing code |
| `script/history/` | Source snapshots recovered from previous runs |
| `config/` | Experiment settings, frozen motif definitions and historical environment specifications |
| `data/` | Raw and processed datasets, external references, pretrained weights and dataset notes |
| `results/<experiment>/` | Original output groups, including score tables, figures, model checkpoints and logs |
| `results/reports/` | Historical reports, methods and provenance |
| `tests/` | Unit suites and compatibility paths for frozen manifests |

Git tracks the project scripts, tests, configs and notes. Large inputs, generated results and local runtimes live on the analysis host. To reproduce a saved analysis on another machine, restore the `data/` and `results/` trees from this checkout or a backup, preserving symlinks. Relative links preserve historical paths recorded in checkpoints and receipts. The frozen CNN and anchored GTR scripts are also exposed under their original `tests/<experiment>/scripts` paths because their checks include the resolved filenames. The former CTDecoder_TP53 directories also forward to this checkout on the migration host. [Data inventory](data/README.md)

With the local files present, this command audits all 3,012 held-out directions, verifies the frozen source and input hashes, and writes the audit receipt under the PEINT results directory.

```bash
uv run --locked python script/2026-11-23_cnn_peint_benchmarks/scripts/audit.py
```

The PEINT figure files are in `results/2026-11-23_cnn_peint_benchmarks/figures/`. The saved scores and receipt are in its `results/` subdirectory. Training and GPU scoring commands are documented with their original runs.
