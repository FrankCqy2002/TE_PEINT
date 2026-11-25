# Borzoi as the only LTR10 source encoder

**Status: complete.** The pilot, three full fits, shared test evaluation and
generation diagnostics passed. The independent completion audit passed 122
checks, including online W&B read-back. This is an added comparison requested
after the original benchmark results were reported.

## Question and design

Can frozen Borzoi convolution features alone supply the source representation
needed to predict a related observed LTR10 region?

The architecture is source LTR DNA → frozen Borzoi convolutions → existing
projection/gate → existing causal DNA decoder. The separate source nucleotide
embedding path and both added source Transformer blocks are removed. The target
prefix still uses nucleotide embeddings. Source tokens provide padding masks;
their identities do not enter a trainable source embedding.

There are 1,040,261 trainable parameters and 28,458,400 frozen convolution
parameters. The projection, gate, decoder, region indicator, distance and supplied
target-length conditions match the original model. This comparison changes two
source components and total trainable capacity; it does not isolate pretraining.

## Inputs and fixed settings

- [Original completed experiment](../fragment/README.md).
- [Curated DNA](../../../data/ltr10_evolution/processed/2026-11-14_annotation_min200).
- [Shared folds, pairs, joint tree and features](../../../data/ltr10_evolution/processed/2026-11-14_fragment_model).
- [YAML configuration](../../../config/models/borzoi/workflow.yaml).
- Seeds 17/29/43; up to 100 million target bases per seed; batch size 4;
  AdamW learning rate 0.0003, weight decay 0.01, gradient clipping at 1.
- Same sampling weights, masks and validation/test pairs. Checkpoints are chosen
  on validation loss; no test-based hyperparameter selection.
- Same LTR-only inputs, explicit zero padding and frozen convolution cache.
- Six-hour ceiling for this addition, including the pilot and evaluation. The
  completed campaign used 5.2601 hours, so the combined active-campaign ceiling
  is 11.2601 hours. The completed campaign's absolute ledger is not restarted;
  the gap between completed work and this new request is not active compute.
- Pilot limit remains strictly below 30 minutes. All runs require online W&B.

## Pilot findings

The pilot completed in 57.68 seconds including verification and online W&B
write/read checks. Sixteen architecture checks passed. Over 256 optimization
steps, held-out pilot loss improved from 1.98547 to 1.82298 bits/base. A disposable
128-step real-batch check improved from 1.76755 to 0.28762 bits/base; its weights
were discarded. The measured projection for three full fits plus scoring was
4.38 hours, excluding generation/reporting, with substantial cache/load uncertainty.

## Reproduction

Run from the repository root with its existing `.venv`. The host GPU and network
access are needed. The persisted watchdog never resets deadlines on retries.

```bash
.venv/bin/python tests/2026-11-15_borzoi_only_source/scripts/run_training.py --config tests/2026-11-15_borzoi_only_source/config/workflow.yaml pilot
.venv/bin/python tests/2026-11-15_borzoi_only_source/scripts/run_training.py --config tests/2026-11-15_borzoi_only_source/config/workflow.yaml full
.venv/bin/python tests/2026-11-15_borzoi_only_source/scripts/run_training.py --config tests/2026-11-15_borzoi_only_source/config/workflow.yaml benchmark
```

The training runner and model are adapted from the original experiment, which
remains unchanged. Shared batching, feature verification, causal attention,
sampling and scoring implementations are imported read-only and pinned by SHA256.
The added trainer also records its final validation point and counts only
actually applied examples in its coverage counters.

The independent completion audit was run with:

```bash
.venv/bin/python tests/2026-11-15_borzoi_only_source/scripts/audit.py --config tests/2026-11-15_borzoi_only_source/config/workflow.yaml
```

## Completed findings

All three fits processed the same per-seed target-base counts as the original
models: 99,999,883; 99,999,624; and 99,999,581 bases. All selected their final
checkpoint and stopped at the token ceiling; convergence is not established.
The full training stage took 28.69 minutes. Test scoring, generation and report
creation took 1.48 minutes. Shared-machine cache and load effects make these
durations unsuitable for a controlled model-speed comparison.

All models score the same **35,704 directed test pairs**, with the same weighting
and masks. Values below are three-seed means for neural models; lower is better.

| Source architecture | Test bits/base |
| --- | ---: |
| Original nucleotide + Borzoi + source Transformer | 0.62735 |
| Nucleotide + source Transformer, without Borzoi | 0.64452 |
| **Borzoi-only source + DNA decoder** | **0.68215** |
| Fitted classical substitution/indel baseline | 1.44933 |

The Borzoi-only model is worse than the original hybrid by **0.05480 bits/base**;
the approximate two-endpoint group-resampling 95% interval is
**[0.04882, 0.06175]**, conditional on these three fitted seeds. All paired seeds
favor the original hybrid; the paired-seed difference SD is 0.00081. Borzoi-only
also underperforms the nucleotide model by 0.03763 bits/base. Removing both source
components therefore did not improve this benchmark under the matched token
budget. This does not establish which removed component accounts for the change.

On the fixed 256-pair distance diagnostic, unchanged distances outperformed zero,
shuffled and doubled distances for every seed. All **144 generated samples**
matched their supplied lengths. Across the same 16 generation conditions, their
mean edit fraction from the source was **40.50%**, compared with **30.84%** for
observed partners and **35.37%** for the original hybrid's samples. These small
diagnostic samples and potentially ambiguous edit alignments do not establish calibrated
evolutionary-event probabilities.

## Reports and artifacts

- [Standalone comparison report](../../../results/reports/ltr10_evolution/borzoi_only_source_benchmark.html).
- [Learning curves and test figure](../../../results/models/borzoi/benchmark/comparison.pdf).
- [Per-seed scores, contrasts and provenance](../../../results/models/borzoi/benchmark/report.json).
- [Completion audit](../../../results/models/borzoi/completion_audit.json).
- [Replay-verified training coverage](../../../results/models/borzoi/benchmark/applied_training_coverage.json).
- [Verified validation histories](../../../results/models/borzoi/benchmark/verified_validation_histories.json).
- [Training results and checkpoint paths](../../../results/models/borzoi/full_training_results.json).
- [Frozen evaluation plan](../../../results/models/borzoi/evaluation_plan.json).
- [Online W&B benchmark](https://forge.coreweave.com/wandb/cqy0408-columbia-university/ltr10-evolution/runs/w4s0ulnc).

The original six fits, score files and reports remain unchanged. Only this added
experiment's checkpoints, receipts and report were written.

## Interpretation limits

This is a post-hoc comparison on the existing test set, not a new prospective
benchmark. The supplied target length describes an observed region, not a full
biological LTR. The joint tree uses held-out DNA and has substantial alignment
uncertainty. Group resampling does not remove all phylogenetic dependence or
account for all training-seed uncertainty. Frozen pooled features do not retain
exact per-base identities merely because they are mapped back to base positions.
Likelihood and generated edit summaries are not measurements of fitness or
selection. A token-budget stop does not establish convergence.
