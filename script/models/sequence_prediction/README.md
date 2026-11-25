# LTR10 held-out evolutionary sequence prediction

**Dataset revision, 2026-11-14:** the user-selected broader curation now follows
the paper's annotation/extraction/minimum-200-bases strategy across nine species.
It retains **15,615 annotated segments**, including fragments and flagged uncertain
sequence, in `data/ltr10_evolution/processed/2026-11-14_annotation_min200/`.
See the [processing note](../../processing/ltr10_evolution/2026-11-14_annotation_min200/README.md)
and [configuration](../../../config/curation/annotation_segments/curation.yaml).
That extraction is complete; the benchmark results below remain specific to the
older v3 whole-copy dataset. New segment semantics, unknown-base handling, splits,
pairs, features and training have not yet been integrated into the v3 trainer.

**Question:** does pooling related primate LTR10 subfamilies improve prediction
of held-out LTR10C insertion loci compared with LTR10C-only training?

This is the requested `test/` experiment. Source data are linked through `data/`,
processing/training classes and CLIs are in `scripts/`, PyTorch models and
checkpoints in `model/`, and versioned YAML files in `config/`. Nothing has been
promoted to finalized `src/` analyses.

**Completed: v3 nine-species curation and full convolutional encoder.** The
corrected inventory contains 19,008 original annotation records, 17,289 reconciled
candidate copies and 8,778 copies passing whole-copy/native-context checks across
all nine subfamilies. Orthology is optional for admission; 2,050 admitted copies
lack resolved orthology. The explicit local LTR10A library audit recovers 1,421
modeling copies. Uncertain candidates remain in the inventory with reasons.
See the [current report](../../../results/reports/te_evolution/ltr10_prediction/revision_v3.md)
and [v3 processing note](../../processing/ltr10_evolution/2026-11-14_v3/README.md)
for the latest completed stages, counts, checks and limitations.

Preparation, four real-data pilots, nine full neural runs, M0 fitting, fixed-test
scoring and generation diagnostics all completed. Online W&B read-back verified
all 14 pilot/training runs. The focal test NLLs were M0 0.6888, M1 0.7578,
M2 1.2567 and M3 1.2432 bits/base. Under the fixed two-million-token budget,
pooling worsened LTR10C NLL by 0.4989 bits/base (paired 95% interval
0.4057–0.5991 worse). The Borzoi increment was inconclusive. Pooled training
received about one-eighth the focal token exposure; this result does not establish
convergence or settle pooling at a different budget. Free-running neural
termination/indel behavior remains a limitation.

The runnable configuration is [benchmark.v3.yaml](../../../config/models/sequence_prediction/benchmark.v3.yaml).
The phase runner logs each stage, stops on failure, preserves earlier versions,
verifies hashes before reusing completed artifacts and requires pilots before
full training. Commands from the repository root:

```bash
.venv/bin/python -u data/ltr10_evolution/processing/2026-11-14_v3/scripts/acquire.py
.venv/bin/python -u test/2026-11-13_ltr10_evolution/scripts/curate_library.py
.venv/bin/python -u data/ltr10_evolution/processing/2026-11-14_v3/scripts/acquire.py
.venv/bin/python -u test/2026-11-13_ltr10_evolution/scripts/run_v3.py prepare
.venv/bin/python -u test/2026-11-13_ltr10_evolution/scripts/run_v3.py pilot
# Inspect results/v3/full_training_settings.md before starting the full runs.
.venv/bin/python -u test/2026-11-13_ltr10_evolution/scripts/run_v3.py train
.venv/bin/python -u test/2026-11-13_ltr10_evolution/scripts/run_v3.py benchmark
.venv/bin/python test/2026-11-13_ltr10_evolution/scripts/verify_wandb_runs.py
.venv/bin/python test/2026-11-13_ltr10_evolution/scripts/report_v3.py --wandb
```

Source data are in `data/raw/nine_species_v3`, reusable outputs in
`data/processed/2026-11-14_v3`, checkpoints in `model/checkpoints/v3`, and stage logs
and benchmark tables in `results/v3`. The old `prepare` YAML section is retained
for legacy compatibility; schema 3 uses the `curation` section and the new curator.
Twenty-two software invariant tests pass. The full-convolution cache verifies
the pretrained checkpoint, native source mapping and compact-cache reconstruction.
The host RTX 5090 is available; a sandbox without GPU access falls back to CPU.

**Historical v2 restricted baseline.** The
4,197-copy dataset is an admission-filtered subset of 18,825 candidate records.
Its copy review was coupled to a four-copy tree requirement and excluded all
LTR10A copies. The v2 Borzoi branch uses only the first convolution. Those
results describe that specific subset, feature branch and token budget; they
do not settle the broader pooling or pretrained-encoder question.

Global online W&B authentication and metric read-back
passed, followed by real-data pilots, nine full neural training runs, the M0
baseline, fixed-test scoring and generation diagnostics. See the
[full report](../../../results/reports/te_evolution/ltr10_prediction/benchmark_report.md),
[pilot results](../../../results/models/sequence_prediction/pilot_report.md), and
[full settings](../../../results/models/sequence_prediction/full_training_settings.md).
Under the fixed two-million-token budget, pooling worsened focal LTR10C NLL by
0.0949 bits/base (paired 95% interval 0.0023–0.1950 worse). M0 performed best;
the Borzoi increment was inconclusive. This is a completed negative benchmark,
not a claim that pooling cannot help with a different exposure or budget.
Initial v1 artifacts remain debugging evidence and are excluded from comparison.

The [selection audit](../../processing/ltr10_evolution/2026-11-13_admission_audit/README.md)
now separates sequence QC, orthology, consensus coverage, end criteria and
four-copy review eligibility. Earlier-gate survivors need further biological
review before being used as complete targets; they are not automatically admitted.

The revised [convolution-only design](../../../config/models/sequence_prediction/revision_convolution.yaml) uses all
seven pretrained convolutions and frozen normalization statistics. The
[PyTorch implementation](model/borzoi_convolution.py) exposes pre-pooling features
from convolutions 4, 6 and 7, with strides 8/32/64, receptive fields 78/294/582 bp,
and 3,712 concatenated channels. The nucleotide path retains base-level spacing.
The convolutional tower has 28,458,400 frozen parameters; the existing small
encoder/decoder plus wider adapter has 1,420,038 trainable parameters. No Borzoi
attention, upsampling or output-head layers are included.

Independent TensorFlow/PyTorch comparisons passed at `atol=5e-5, rtol=5e-5` on
random odd/even fixtures and four real native contexts (human/chimpanzee, both
strands). Maximum absolute discrepancy was 0.000167847 over all fixtures.
Native source mapping, frozen normalization and finite decoder outputs passed;
The [receipt](../../../results/models/sequence_prediction/convolution_revision/verification.json)
contains source/checkpoint hashes and per-case errors. These are conversion and
interface checks, not training or evidence that deeper features improve prediction.

The earlier `revision_convolution.yaml` remains a design record. Use the runnable
v3 configuration and phase commands above for the corrected cohort and integrated
full-convolution cache. The commands below reproduce the historical v2 benchmark.

Convolution verification commands, from the repository root:

```bash
.venv/bin/python data/ltr10_evolution/processing/2026-11-13_admission_audit/scripts/fetch_convolution_contexts.py
TF_NUM_INTRAOP_THREADS=4 TF_NUM_INTEROP_THREADS=2 CUDA_VISIBLE_DEVICES='' test/2026-11-13_ltr10_evolution/.venv-borzoi/bin/python test/2026-11-13_ltr10_evolution/scripts/verify_convolution_tf.py --checkpoint data/ltr10_evolution/raw/borzoi/model0_best.h5 --contexts data/ltr10_evolution/raw/convolution_review_v3/native_contexts.json --output test/2026-11-13_ltr10_evolution/results/convolution_revision
.venv/bin/python test/2026-11-13_ltr10_evolution/scripts/verify_convolution.py --output test/2026-11-13_ltr10_evolution/results/convolution_revision
```

**Inputs:** retained UCSC primate sequences/annotations and reciprocal orthology
under `data/ltr10_primates`; nine explicitly allowlisted Dfam LTR10 terminal
consensuses; newly retrieved native flanks and neighboring repeats; official
Borzoi human fold-0 checkpoint. The prefix conversion is checked against
TensorFlow on synthetic test arrays and real forward/reverse-strand contexts.
Raw sequences and checkpoint files stay local; W&B receives settings and metrics.

Commands run from the repository root using its existing PyTorch environment:

```bash
.venv/bin/python -m pytest -q test/2026-11-13_ltr10_evolution/checks
.venv/bin/python test/2026-11-13_ltr10_evolution/scripts/workflow.py wandb-check
.venv/bin/python test/2026-11-13_ltr10_evolution/scripts/workflow.py prepare
.venv/bin/python test/2026-11-13_ltr10_evolution/scripts/workflow.py review-boundaries --groups-per-family 0
.venv/bin/python test/2026-11-13_ltr10_evolution/scripts/workflow.py prepare
.venv/bin/python test/2026-11-13_ltr10_evolution/scripts/workflow.py split
.venv/bin/python test/2026-11-13_ltr10_evolution/scripts/workflow.py tree
.venv/bin/python test/2026-11-13_ltr10_evolution/scripts/workflow.py pairs
.venv/bin/python test/2026-11-13_ltr10_evolution/scripts/workflow.py audit
.venv/bin/python test/2026-11-13_ltr10_evolution/scripts/workflow.py cache-features
.venv/bin/python test/2026-11-13_ltr10_evolution/scripts/workflow.py settings --model M2
```

The pilot uses `--config test/2026-11-13_ltr10_evolution/config/pilot.yaml` and
`train --pilot --model M1` (also M2/M3), seed 17. Its immutable boundary/context
snapshot is separate from the expanding full dataset. Full runs use
`train --model M1 --seed 17` for M1/M2/M3 and seeds 17/29/43, followed by
`baseline` and `benchmark`. Full runs require successful pilots. Existing
completed checkpoints and frozen pair manifests cannot be silently overwritten.

After the full data audit and feature cache finish, print the complete plan,
execute the resumable training suite, fit M0, score all models, and write the report:

```bash
.venv/bin/python test/2026-11-13_ltr10_evolution/scripts/run_training.py
.venv/bin/python -u test/2026-11-13_ltr10_evolution/scripts/run_training.py --execute
.venv/bin/python -u test/2026-11-13_ltr10_evolution/scripts/workflow.py baseline
.venv/bin/python -u test/2026-11-13_ltr10_evolution/scripts/workflow.py benchmark
.venv/bin/python -u test/2026-11-13_ltr10_evolution/scripts/workflow.py distance-check
.venv/bin/python test/2026-11-13_ltr10_evolution/scripts/reporting.py --wandb
```

The nine neural runs share the final manifests and validation schedule. The
suite checks successful pilots and the manifest audit before starting. A
completed run is reused only after checking configuration, input and checkpoint
hashes; an interrupted partial run is preserved for inspection. Frozen runs
should be reproduced in a new versioned output directory. Formatting uses
Ruff 0.17.5; all 15 software invariant tests pass. The shared distance-shuffle
manifest is generated before model-specific filtering. The explicit
`distance-check` stage rechecks this diagnostic from saved checkpoints; it does
not refit models or change primary scores.

See the [processing note](../../processing/ltr10_evolution/2026-11-13_v1/README.md)
for reference acquisition, numerical Borzoi validation and environment commands.
The [methods](../../../results/reports/te_evolution/ltr10_prediction/methods.md) define
grouping, boundaries, probability normalization and evaluation limits.
