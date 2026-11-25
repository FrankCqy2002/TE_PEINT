# LTR10 observed-region prediction across nine primates

**Status: complete.** The pilot, six full training runs, classical baseline,
shared test evaluation, generation diagnostics and independent audit all passed.
The [completion audit](../../../results/models/fragment/completion_audit.json) verifies 120 checks,
including all six online W&B summaries. No training worker remains active.

## Question and inputs

How well does one model predict held-out observed LTR10 regions across all
represented LTR10 sequences? The database contains **15,615 annotation segments
of at least 200 bases from nine primates**, including fragments. Sequences are
oriented to the repeat strand. Subfamily labels are metadata; orthology is not
an admission filter. These counts are not a census of complete biological insertions.

Shared inputs and processing records:

- [Curated sequences](../../../data/ltr10_evolution/processed/2026-11-14_annotation_min200).
- [Frozen folds, pairs and joint tree](../../../data/ltr10_evolution/processed/2026-11-14_fragment_model).
- [Processing note and exact preparation commands](../../processing/ltr10_evolution/2026-11-14_fragment_model/README.md).
- [Training configuration](../../../config/models/fragment/workflow.yaml), [scripts](.) and [model code](model).
- [Joint-tree figure](../../../results/models/fragment/selected_joint_tree.pdf) and [tree checks](../../../results/models/fragment/selected_tree_report.json).

## Model and training

The PyTorch model uses a 128-wide, two-layer source encoder and two-layer causal
DNA decoder with four attention heads. It predicts A/C/G/T in the **observed
region**, given the source interval, estimated tree distance and supplied target
length. There is no biological end token. Inputs contain LTR DNA with zero
padding, without neighboring genomic DNA.

The CNN variant adds features from all seven frozen pretrained Borzoi
convolutions, using three feature resolutions and a trainable adapter/gate.
It has **1,436,805 trainable parameters**, plus **28,458,400 frozen convolution
parameters**. The comparison without CNN has **961,540 trainable parameters**.
This comparison includes the additional adapter capacity, rather than isolating
pretraining alone. TensorFlow-to-PyTorch convolution agreement was verified.

Both variants used seeds 17/29/43, AdamW with learning rate 0.0003 and weight
decay 0.01, batch size 4, gradient clipping at 1, and float32 computation.
Each run processed just under 100 million target bases, with full validation
every 10 million. All six selected their final checkpoint and stopped at the
declared token ceiling. **Convergence is not established.**

The pilot took **27.410 minutes**, including its interrupted attempt and retry.
The campaign through this documentation update took **5.24 hours**, including
retries, baseline fitting, evaluation and reports, below the original 12-hour
limit. Full fits processed 599,998,176 target bases; the preserved discarded
full attempt processed another 40,001,365. No discarded weights initialized the
completed runs. Runtime varied with shared-machine load and cache loading.

## Findings

All models scored the same **35,704 directed test pairs**, covering **1,549 target
copies, 285 related target groups and nine species**. The primary average gives
equal weight to species, then groups, copies and partners. Lower bits/base is better.

| Model | Test bits/base |
| --- | ---: |
| Frozen Borzoi CNN features, mean of three seeds | 0.62735 |
| Without CNN features, mean of three seeds | 0.64452 |
| Fitted classical substitution/indel baseline | 1.44933 |

The CNN branch improved loss by **0.01717 bits/base**. All three paired seed
comparisons favored it (seed SD 0.00236). The approximate group-resampling 95%
interval is **0.01459 to 0.01956**, conditional on the observed three-seed average.
It does not include all training-seed, tree or remaining phylogenetic uncertainty.
The classical baseline optimizer converged and neither fitted rate hit its bound.

The 288 generated samples all matched their supplied lengths. Across 16 fixed
cases, mean edit fraction from the source was 30.84% for observed targets,
35.37% for CNN samples and 38.17% without CNN. Almost all edit alignments had
equally optimal alternatives. These results support observed-region prediction;
they do not establish calibrated evolutionary simulation, fitness or selection.

The joint tree includes held-out DNA and has substantial alignment/distance
uncertainty. Near-match retrieval was bounded. The simple baseline uses JC69,
uniform nucleotide frequencies and 256 weighted training pairs. Detailed limits,
all secondary strata and per-seed results remain in the reports.

## Reports and usable checkpoints

- [Main benchmark report](../../../results/reports/ltr10_evolution/observed_region_benchmark.html).
- [Sequence diagnostics and secondary results](../../../results/reports/ltr10_evolution/observed_region_diagnostics.html).
- [Complete learning curves and test comparison](../../../results/models/fragment/benchmark/training_comparison_complete.pdf).
- [Generation diagnostics](../../../results/models/fragment/benchmark/generation_diagnostics.pdf).
- [Per-run results and checkpoint paths](../../../results/models/fragment/full_training_results.json).
- [Per-pair scores, samples and provenance](../../../results/models/fragment/benchmark).
- [Online W&B benchmark](https://forge.coreweave.com/wandb/cqy0408-columbia-university/ltr10-evolution/runs/y7li20gk).

`best.pt` files are checksum-verified and selected only on validation loss.
The original traces are preserved; final validation points missing from those
traces are recovered from the saved checkpoints in
`results/benchmark/complete_validation_histories.json`. Applied training coverage
is independently replayed in `results/benchmark/applied_training_coverage.json`.
The detailed development history and preparation commands are preserved in
[the previous README](../../../results/models/fragment/source_snapshots/before_completed_summary/README.md).

## Commands

Run from the repository root with the existing `.venv`. The isolated TensorFlow
extraction environment remains `test/2026-11-13_ltr10_evolution/.venv-borzoi`.
These commands document the completed campaign; its original budget ledger and
source snapshots are preserved.

```bash
ltr_config=tests/2026-11-14_ltr10_fragment_model/config/workflow.yaml
.venv/bin/python tests/2026-11-14_ltr10_fragment_model/scripts/run_training.py --config "$ltr_config" pilot
.venv/bin/python tests/2026-11-14_ltr10_fragment_model/scripts/finish_campaign.py --config "$ltr_config"
.venv/bin/python tests/2026-11-14_ltr10_fragment_model/scripts/describe_completed.py --config "$ltr_config"
.venv/bin/python tests/2026-11-14_ltr10_fragment_model/scripts/report_diagnostics.py --config "$ltr_config"
.venv/bin/python tests/2026-11-14_ltr10_fragment_model/scripts/audit_completed.py --config "$ltr_config"
```

A real GPU prediction command passed with the first completed CNN checkpoint:

```bash
.venv/bin/python tests/2026-11-14_ltr10_fragment_model/scripts/predict.py \
  --config tests/2026-11-14_ltr10_fragment_model/config/workflow.yaml \
  --checkpoint tests/2026-11-14_ltr10_fragment_model/model/checkpoints/full_with_CNN_seed17_attempt2/best.pt \
  --source-id 'gorGor4|chrX:144633609-144634192|-' \
  --source-start 302 --source-end 583 --distance 0.5162071289999999 \
  --target-length 253 --samples 2 --seed 17 --device cuda:0 \
  --output tests/2026-11-14_ltr10_fragment_model/results/prediction_example.json
```

This interface check used a training-pair condition and is separate from the
held-out generation evidence. See [its verification](../../../results/models/fragment/prediction_example_verification.json).
