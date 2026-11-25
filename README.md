# TE_PEINT

Sequence evolution modeling for primate LTR10 transposable elements. The main benchmark evaluates a distance-conditioned CNN on 3,012 held-out directions from 1,506 pairs.

| Workflow | Code and methods | Settings |
| --- | --- | --- |
| Tree-based train/test split | [Branch split](script/phylogeny/branch_split/README.md) | [Split configuration](config/phylogeny/branch_split) |
| CNN pretraining and evolution | [Pretrained CNN](script/models/pretrained_cnn/README.md) | [Training configuration](config/models/pretrained_cnn) |
| Held-out likelihood and distance recovery | [PEINT benchmark](script/benchmarks/peint/README.md) | [Benchmark configuration](config/benchmarks/peint) |
| Classical substitution and indel baseline | [Anchored GTR](script/benchmarks/anchored_gtr/README.md) | [Baseline configuration](config/benchmarks/anchored_gtr) |
| Source-encoder comparison | [Evo 2](script/models/evo2/README.md) | [Encoder configuration](config/models/evo2) |

## Layout

```text
script/     curation, processing, phylogeny, models, benchmarks and interpretation
config/     settings under the same workflow names
data/       sequences, frozen pairs, phylogenies, references and pretrained weights
results/    outputs under the same workflow names, plus historical reports
tests/      automated tests for sequence prediction and fragment modeling
```

For example, the PEINT audit is `script/benchmarks/peint/audit.py`, its settings are in `config/benchmarks/peint/`, and its score tables and figures are in `results/benchmarks/peint/`. The earlier comparative analyses are in `script/evolution/`. Historical code snapshots are in `script/history/`. Large data, outputs and environments stay local. [Data inventory](data/README.md)

## Running workflows

On Linux x86-64, install the locked Python 3.12 environment and run the CPU tests from the checkout root.

```bash
uv sync --locked
uv run --locked pytest -q
```

With the project data and results available, verify the saved scores and frozen checkpoint hashes with the benchmark audit.

```bash
uv run --locked python script/run.py benchmarks/peint/audit.py
```

The launcher accepts a Python entry point relative to `script/`, followed by its arguments. It prepares the ignored `.workflows/` directory with the original filenames recorded in checkpoints, then starts the selected script there. Sources and configs use hard links. Data and results use links to their project stores. Dated paths in historical run notes refer to this execution directory. To execute those commands manually, run `uv run --locked python script/run.py --prepare`, then change into `.workflows/`.

For Evo 2 GPU workflows, include `--extra evo2` in both `uv sync` and `uv run`. The lock pins PyTorch 2.7.1 with CUDA 12.8 and the original Evo 2 source revision. The optional historical Borzoi conversion uses a separate Python 3.11 environment.

```bash
BORZOI_ENV=.historical-envs/2026-11-13_ltr10_evolution/.venv-borzoi
uv venv --python 3.11 "$BORZOI_ENV"
uv pip install --python "$BORZOI_ENV/bin/python" -r config/models/sequence_prediction/requirements-borzoi.txt
```

On another machine, restore `data/` and `results/` from the analysis host or a backup, preserving symlinks. A fresh code checkout can run the unit suites without those stores.
