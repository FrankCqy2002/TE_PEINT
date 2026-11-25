# Frozen Evo 2 source encoder for LTR10 paired prediction

Question: does replacing the frozen pooled Borzoi source encoder with a frozen,
single-nucleotide Evo 2 encoder improve prediction of the observed partner DNA?

User decision: replace the source encoder and retain the distance-conditioned
DNA decoder. The corrected nine-primate dataset, frozen branch/cherry split,
target observation windows, balancing, width-256 adapter/Transformers, and
prediction task are inherited from the Borzoi experiment. No generation or later
biological interpretation stages are included.

The proposed checkpoint is `arcinstitute/evo2_7b_base`, revision
`074097e9dc788e8bfe045d6495b9f6153a7c6bfc`. Its 8,192-base context covers every
source record (maximum 1,219 bases), and its supported BF16 implementation is
appropriate for the local RTX 5090. A separate Python 3.12 environment prevents
dependency changes in the running Borzoi comparison.

Inputs: frozen copies/splits under `data/ltr10_evolution/processed/`; pretrained
Evo 2 source and weights under `data/evo2/`. Configuration belongs in `config/`,
model classes in `model/`, workflow code in `scripts/`, and receipts in `results/`.

Status: the user authorized convergence training with the current layer and
batch size 16 on 2026-11-17, after the verified pilot and runtime estimate.
The full-run configuration is `config/convergence.yaml`; its receipts use
`results/convergence/`, with checkpoints in `model/checkpoints/convergence/`.
The pilot configuration and all previous results remain preserved.
The user selected batch size 16 for training after capacity profiling.
The active configuration pads sources before Evo 2 and stops frozen inference at
the selected feature tensor, `blocks.28.mlp.l3`. New verification, matched timing,
and pilot receipts use `results/batch16_early_exit/`; see the results below.
The earlier complete-forward batch-16 pilot passed in 131.92 seconds, with
receipts retained under `results/batch16/` and a 40-file SHA-256-verified snapshot
of its implementation/configuration/results in `results/batch16_full_forward_snapshot/`.
AdamW learning rate remains 0.0003. The prior batch-4
right-padding pilot passed in 63.20 seconds; its results remain under
`results/right_padding/`. Its code, configuration, README, and receipts were
also preserved in `results/batch4_right_padding_snapshot/`, with all 41 copied
files verified against a SHA-256 manifest. The initial true-length pilot passed in
2 minutes 37 seconds; its code, configuration, and receipts are preserved under
`results/true_length_baseline/`, with a SHA-256 snapshot manifest. Historical
true-length results are also retained at their original `results/` paths.

An earlier full-GPU attempt exhausted available shared VRAM. A sequential CPU
offload implementation subsequently passed verification; that configuration and
its receipts are preserved in `results/verification_cpu_offload/`. After capacity
became available, the current configuration was switched to the native GPU path
and reverified to measure representative training speed. It waits for 19,000 MiB
free before loading. Offloading is retained as an explicitly configurable option,
without automatic fallback or changes to other jobs.

Before a full fit, run an online-W&B-verified pilot under 30 minutes, report its
settings and runtime estimate, and resolve any remaining modeling or compute
decisions. Neither the test set nor its scores select the feature layer or other
settings.

References:
- https://github.com/ArcInstitute/evo2
- https://huggingface.co/arcinstitute/evo2_7b_base
- https://github.com/ArcInstitute/evo2/blob/53f195997257c56c00e5ef8d33a54f5baad143a6/evo2/scoring.py

Commands from the repository root:

```bash
UV_CACHE_DIR=/mnt/storage/qc2358/CTDecoder_TP53/tests/2026-11-17_ltr10_evo2/.cache/uv UV_PYTHON_INSTALL_DIR=/mnt/storage/qc2358/CTDecoder_TP53/tests/2026-11-17_ltr10_evo2/.python uv venv --python 3.12 --managed-python tests/2026-11-17_ltr10_evo2/.venv
UV_CACHE_DIR=/mnt/storage/qc2358/CTDecoder_TP53/tests/2026-11-17_ltr10_evo2/.cache/uv uv pip install --python tests/2026-11-17_ltr10_evo2/.venv/bin/python torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
UV_CACHE_DIR=/mnt/storage/qc2358/CTDecoder_TP53/tests/2026-11-17_ltr10_evo2/.cache/uv uv pip install --python tests/2026-11-17_ltr10_evo2/.venv/bin/python ./data/evo2/raw/source/evo2 'torch==2.7.1+cu128' 'wandb==0.31.0' scipy h5py matplotlib pyyaml 'https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3%2Bcu12torch2.7cxx11abiTRUE-cp312-cp312-linux_x86_64.whl'
```

The actual workflow commands are:

```bash
tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-17_ltr10_evo2/scripts/workflow.py tracking
tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-17_ltr10_evo2/scripts/workflow.py padding
tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-17_ltr10_evo2/scripts/workflow.py verify
tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-17_ltr10_evo2/scripts/workflow.py pilot
tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-17_ltr10_evo2/scripts/compare_padding_pilots.py
```

Exact resolved packages are recorded in `config/environment.freeze.txt`. The
installed Vortex distribution is `vtx==1.1.0`; the separate clone under
`data/evo2/raw/source/vortex` was inspected for compatibility and is not imported
by the experiment. The numerical test enforces the official 7B-base forward-loss
reference with its published 0.001 tolerance. The `pilot` stage requires this
test to pass, verifies online W&B, trains a disposable width-256 adapter for 96
steps, evaluates a fixed 128-pair validation subset, and checks learning on a
fixed training batch. A 25-minute process-group watchdog bounds the pilot.
Verification/pilot waits up to 30 minutes for GPU capacity before starting its
stage watchdog; waiting time is recorded separately and no other job is stopped.

Initial feature choice: `blocks.28.mlp.l3`, the official intermediate-embedding
example, without test-set selection. Each nucleotide gets 4,096 features. A
trainable 4,096-to-256 projection replaces the old 3,712-to-256 projection. Source
masking replaces 15% of letters with N before Evo 2. There is no raw-letter
bypass, no target-length prediction, and no generation. The current
`padding_mode: batch_right` sends all 16 sources through Evo 2 together. Native
pad token 1 is appended on the right up to the longest real source in that batch,
as in the upstream scoring implementation. There is no left padding, BOS token,
positional shift, sequence truncation, or added genomic flank. Padding is distinct
from N, which hides observed bases for the source objective.

The original causal Evo 2 forward method is retained. Its public embedding API
does not take an attention mask; right padding follows all real positions.
After encoding, features at padded positions are explicitly set to zero and
excluded by the existing downstream source-attention/loss masks. Redundant
all-padding columns are trimmed before encoding. A longer real batch companion
can change low-precision arithmetic slightly, so exact invariance across batch
compositions is not claimed. `padding_mode: true_length` retains the original
comparison path, which groups sources by exact length before encoding.

A controlled comparison used 32 balanced training batches plus three length
stress batches, alternating which execution mode ran first. It tested clean and
15%-masked inputs. The encoder took 10.23 seconds with true lengths and 7.52
seconds with right padding: 1.36x speedup. Mean relative feature RMS difference
was 0.01391 (maximum per sequence 0.03751), with mean per-position cosine 0.999812.
The native next-base diagnostic scored 21,493 real target positions; padding
and transitions into padding were excluded. Mean loss changed from 1.553455 to
1.553461 bits/base; argmax agreement was 99.107%, and accuracy changed from
52.0495% to 51.9751%. These figures combine clean and masked diagnostic inputs.
For clean inputs alone, mean loss changed by +0.00009965 bits/base. The
predeclared 0.01-bit mean-loss regression guard passed; this engineering guard
is not a biological equivalence claim. Mixed-length padding-zero, redundant-pad,
and hidden-letter invariance checks also passed. No test sequence was evaluated.

Diagnostics, per-sequence differences, native scores, timings, and the exact
batch plan are saved under `results/right_padding/padding_*`. The matched
paired-task pilot below supports adopting right padding as the default execution
path. It does not establish exact numerical equivalence or equal convergence.

Evo 2 is mathematically causal, but its low-precision implementation is not
bitwise invariant to future source-base changes. A two-source diagnostic found a
0.00632 relative RMS change before a changed source base. Identical-input repeats
and masked-letter identity changes both gave exactly zero difference. Source
prefix invariance is recorded as a diagnostic, because the entire observed
source is allowed as input and the added source Transformers are bidirectional.
Hidden-letter invariance, padding invariance, and target decoder causality remain
mandatory checks; no source numerical threshold is relaxed to claim causality.
Reproduce the diagnostic with `scripts/diagnose_features.py` in this environment;
its measurements are saved in `results/feature_diagnostics.json`.

The original true-length disposable pilot passed in 157.31 seconds (160.45 seconds including the
workflow process). It trained 4,805,380 adapter/decoder parameters while keeping
6,481,059,584 Evo 2 parameters frozen. It used batch size 4, AdamW learning rate
0.0003, weight decay 0.01, gradient clipping 1.0, BF16, and seed 17. There were 96
balanced training steps, followed by 64 additional steps on a fixed training
batch as a software check. No pilot weights are reused for full training.

On the identical 128-pair validation subset (63,266 observed target bases),
balanced loss improved from 2.495749 to 1.857885 bits/base and balanced accuracy
from 25.53% to 37.72%. The fixed-batch mean loss over its last 16 steps was
0.70519 times the mean over its first 16 steps. Frozen-weight and gradient checks
passed. This establishes working optimization, not superiority over Borzoi,
branch-held-out generalization, or biological constraint prediction. The pilot
did not evaluate the test set.

The 96 sampled steps processed 183,604 target bases in 74.55 seconds: 2,462.84
target bases/second. Validation of 128 pairs took 18.84 seconds; the linearly
scaled full-validation estimate is 264.77 seconds. Peak training tensor memory
was 12.73 GiB (driver-visible usage can be larger because of reserved memory).

Processing the previous Borzoi full model's 750,000,878-base exposure, with
validation every five million target bases, is estimated at 95.62 hours, or
143.43 hours with a 1.5x margin. These are estimates for a reference workload,
not evidence that Evo 2 will converge after the same exposure. Shared-GPU
contention and length distribution affect the estimate. Full training has not
started; its compute allowance is pending the user's requested runtime review.

Receipts: `results/pilot.json`, `results/pilot_stage.json`,
`results/pilot_training_steps.tsv`, and `results/pilot_validation_scores.tsv`.
Online run: https://forge.coreweave.com/wandb/cqy0408-columbia-university/ltr10-evolution/runs/uj8pti69

The batch-4 right-padding pilot passed in 63.20 seconds (66.00 seconds including
the workflow process). It used the identical data hashes, validation indices,
sampling seed, batch size, optimizer, masking probability, objective, model
architecture, and number of training steps. The comparison script verifies these
conditions before reporting results. All 6,481,059,584 Evo 2 parameters remained
frozen; the fixed-batch loss ratio was 0.71103, passing the learning check.

| Measurement | True-length pilot | Right-padding pilot |
| --- | ---: | ---: |
| Initial validation bits/base | 2.495749 | 2.495773 |
| Final validation bits/base | 1.857885 | 1.860125 |
| Final validation accuracy | 37.72085% | 37.71700% |
| 96-step training time | 74.55 s | 23.86 s |
| Target bases/second | 2,462.84 | 7,696.12 |
| Peak training tensor memory | 12.73 GiB | 12.88 GiB |

Validation loss was 0.002240 bits/base (0.121%) higher after right-padding
training; accuracy differed by -0.00385 percentage points. This is small in this
single short pilot, but there is no claim of exactly unchanged predictive
performance, proven equivalence after convergence, or biological validation.
The test set remains untouched. Current upstream-reference loss is
0.35205078125; hidden-letter invariance, redundant-padding invariance, padded
feature exclusion, frozen-weight checks, and target causality all passed.

Observed whole-pilot training throughput was 3.125x the earlier pilot, but those
runs occurred at different times on a shared GPU. The controlled, interleaved
encoder-only comparison measured 1.36x; do not attribute the entire 3.125x to
padding. At the latest measured speed, the 750-million-base reference workload
including validation is estimated at 31.52 hours, or 47.29 hours with the 1.5x
margin. This remains a workload estimate, not an estimate of proven convergence.
The original historical estimate above is retained for provenance.

The batch-4 run, receipts, and paired validation differences are under
`results/right_padding/`, notably `pilot.json`, `padding_pilot_comparison.json`,
`paired_padding_validation.tsv`, and `tracking/pilot_online_readback.json`.
Online run: https://forge.coreweave.com/wandb/cqy0408-columbia-university/ltr10-evolution/runs/kwm13gtj
Full convergence training has not started; the user's compute-budget decision
remains pending after this implementation improvement.

Larger-batch profiling is implemented separately in `scripts/batch_benchmark.py`
and `config/batch_benchmark.yaml`; it does not change `train.batch_size` in the
workflow configuration. It first checks batches of 4, 8, 16, 32, and 64 on
repeated longest-source/longest-target training examples, then times three
rounds of 256 balanced training draws per size. Every size sees the same draws,
sorted within the existing 64-example length buckets. Candidate order changes
between rounds to reduce time-of-run bias on the shared GPU. Each trial has two
warmup steps excluded from timing. Encoder-only trials use the same masks for
each example across sizes; complete training trials use the original fresh
15% masking, objective, optimizer, and gradient clipping.

Complete-step timing uses disposable adapter/decoder weights, so larger batches
perform fewer optimizer updates for the same examples. It measures speed and
memory, not learning quality. No validation or test scores select a batch size;
no checkpoint is saved or reused. Online W&B write/read verification is required
before the first optimizer step. A separate 25-minute watchdog bounds this
benchmark, and GPU out-of-memory errors stop exploration of larger sizes.
The passed model/config verification receipts are checked before profiling.

```bash
tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-17_ltr10_evo2/scripts/batch_benchmark.py
```

The command stores plans, timings, memory measurements, source/data hashes, and
online tracking receipts in `results/batch_capacity/`. Completed results are
protected against overwrite; use a new output path in a separate benchmark YAML
for a repeat run.

The completed capacity benchmark took 491.52 seconds. Every passing size
processed the same 768 balanced training draws (366,629 observed target bases)
over three rounds, excluding warmup. Peak memory below includes both ordinary
and longest-training-example trials. PyTorch reservations include its allocator
cache; CUDA/context memory and other processes add to driver-visible usage.

| Batch | Complete-step target bases/s | Gain over batch 4 | Peak allocated GiB | Peak reserved GiB |
| --- | ---: | ---: | ---: | ---: |
| 4 | 7,506.5 | reference | 13.04 | 17.87 |
| 8 | 7,927.0 | 5.60% | 13.90 | 18.16 |
| 16 | 8,216.5 | 9.46% | 15.62 | 21.16 |
| 32 | 7,671.1 | 2.19% | 19.06 | 27.75 |
| 64 | out of memory in longest-source encoder test | — | — | — |

Batch 16 is the recommended next pilot candidate on this shared GPU. Batch 32
fits the tested training shapes but provides less headroom and little speed
benefit. The padded fraction of source tokens rose from 2.23% at batch 4 to
9.23% at 16 and 14.92% at 32. Encoder-only throughput improved by 4.46% at 16
relative to 4. Small timing differences, including occasional encoder-only
trials slower than complete training trials, reflect shared-GPU variability;
candidate order was varied, and timings are not isolated-hardware guarantees.

All completed optimizer trials had finite losses/gradients, excluded frozen
Evo 2 parameters from the optimizer, and left Evo 2 without gradients. The
batch-64 allocation failure was caught and its temporary allocations released;
subsequent trials completed. Online W&B preflight passed after a delayed summary
became visible. The benchmark's source/config hashes still matched at completion.
Run: https://forge.coreweave.com/wandb/cqy0408-columbia-university/ltr10-evolution/runs/lznbdmog

At the end of capacity profiling, `train.batch_size` was still 4; the user's
subsequent instruction selects 16 for training. A larger optimizer batch changes the number of
weight updates for a fixed number of examples, so this throughput benchmark is
not a learning-quality comparison or a new convergence estimate. Full training
has not started. The current model sends the same batch through Evo 2 and the
trainable decoder. Separately batching 16 masked sources through frozen Evo 2,
then making four decoder updates of 4 examples each, is possible because the
encoder weights do not change. It would require a feature-prefetch interface
that retains each example's mask with its features; it is not implemented here.
Clean cached features cannot substitute for the masked encoder outputs used by
the source reconstruction objective.

Detailed receipts: `results/batch_capacity/benchmark.json`, `summary.tsv`,
`plan.json`, and `tracking/benchmark_online_readback.json`. Previous batch-4
verification and pilot receipts remain intact.

Batch 16 is now the active training setting in `config/workflow.yaml`, following
the user's instruction. It applies to the frozen encoder batch and each
trainable decoder optimizer step. Model architecture, balancing, masking, seed,
learning rate, precision, gradient clipping, validation interval, and convergence
criteria are unchanged. That pilot's receipts use `results/batch16/` and the W&B group
`ltr10-2026-11-17-evo2-batch16`. The historical padding comparison script still
compares the two batch-4 pilots; its outputs reproduced byte-for-byte after
switching the active workflow to 16.

Batch-16 padding regression passed: native next-base mean loss changed by
+0.00001183 bits/base between true-length and padded encoding on its diagnostic
inputs. The official numerical reference remained 0.35205078125, and hidden-base
identity invariance, zero padded features, frozen/eval state, and decoder
causality checks passed. Online W&B's write/read preflight passed after retrying
the existing marker's delayed server-side readback.

The batch-16 learning pilot passed in 131.92 seconds (134.21 seconds including
the workflow process), comfortably within its 25-minute watchdog. It used 96
balanced optimizer steps, 1,536 sampled pairs, and 737,281 observed target bases.
Those steps took 92.57 seconds, or 7,964.71 target bases/second. The identical
128-pair validation subset used in the earlier pilots improved from 2.495786
to 1.834208 balanced bits/base; balanced base accuracy improved from 25.53% to
43.32%. The frozen 6,481,059,584 Evo 2 parameters remained unchanged and received
no gradients; 4,805,380 adapter/Transformer/decoder parameters were trainable.
Peak allocated GPU tensor memory was 15.62 GiB.

The separate software check still uses four fixed training examples for 64
steps, now explicitly recorded as `pilot.overfit_batch_size: 4`. It occurs after
final validation, is excluded from throughput estimates, and does not define
the balanced training batch size. Its final/initial window loss ratio was
0.76211, passing the existing 0.85 threshold. All pilot weights remain disposable.

This pilot used about four times the examples of the batch-4 pilot, while keeping
96 optimizer updates. It therefore establishes working batch-16 optimization,
not superiority at matched training exposure or equal convergence behavior.
No test scores were computed. Data hashes and validation indices match the prior
pilot, and code/config hashes remained unchanged throughout verification/training.

At the measured speed, the earlier Borzoi model's 750,000,878-target-base
reference workload, including validation every five million target bases, is
estimated at 30.60 hours, or 45.90 hours with the configured 1.5x margin.
Validation of 128 pairs took 7.59 seconds; the linearly scaled full-validation
estimate is 106.64 seconds. These remain estimates for that reference exposure;
the number of examples/updates needed for Evo 2 convergence is unknown. Shared
GPU load also affects runtime. Full convergence training has not started.

Receipts: `results/batch16/settings_change.json`, `implementation_checks.json`,
`padding_benchmark.json`, `pilot.json`, `pilot_stage.json`, and
`tracking/pilot_online_readback.json` within that directory.
Online pilot: https://forge.coreweave.com/wandb/cqy0408-columbia-university/ltr10-evolution/runs/wftx5m5g

## Stop frozen inference when the selected features are ready

The official intermediate-embedding API hooks `blocks.28.mlp.l3` but still runs
the rest of block 28, blocks 29–31, final normalization, and the native vocabulary
head. None of those later outputs enters our DNA decoder. The new
`model.evo2.feature_execution: stop_at_feature` path stops at the same hook using
a private control signal. It preserves every operation through that tensor and
removes its temporary hook on success or error. The `full_forward` path remains
available for numerical comparison and the official native-output test.
This eager implementation assumes one caller per encoder instance; it does not
claim support for concurrent calls or graph compilation. Full-GPU execution is
the configuration tested here; the optional CPU-offload route was not reprofiled.

All 6,481,059,584 frozen parameters remain registered and resident. This change
reduces computation after feature extraction; it does not shrink the checkpoint
or change the 4,805,380 trainable parameters. Dynamic source masks still require
fresh Evo 2 features: using cached unmasked features for masked-source training
would reveal the labels that training is supposed to reconstruct.

`scripts/feature_execution_benchmark.py` compares the two execution paths on
eight balanced training batches plus maximum-length and mixed extreme-length
batches, both clean and masked. It requires bitwise identical features, logits,
and loss, and compares trainable gradients (rtol 1e-5, atol 1e-6). It checks
actual module execution, hidden-label invariance, zero padded features, cleanup
after an injected unrelated error, and absence of frozen gradients. Only after
these checks does it time three rounds of identical 256-example training draws
per path, interleaving path order. Each timing excludes two warmup steps.
The complete optimizer timing resets adapter weights, RNG, and masking for each
path. This measures speed without changing the task or selecting on test scores.

Reproduce from the repository root, in order (the benchmark refuses to overwrite
a completed receipt; choose a new results directory for a deliberate repeat):

```bash
tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-17_ltr10_evo2/scripts/workflow.py tracking
tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-17_ltr10_evo2/scripts/workflow.py verify
tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-17_ltr10_evo2/scripts/workflow.py padding
tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-17_ltr10_evo2/scripts/workflow.py early_exit
tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-17_ltr10_evo2/scripts/workflow.py pilot
```

Online W&B write/read verification is required before optimizer timing or pilot
training. A delayed server-side summary can require retrying `tracking`, which
rechecks the same marker. The feature benchmark has a 15-minute watchdog; the
pilot retains its 25-minute watchdog. Source/config/data hashes connect checks,
timing, and pilot receipts. Batch 16, all training settings, dataset and split,
feature layer, arithmetic precision, and downstream architecture are unchanged.

The first timing attempt completed all timed rounds but failed an unnecessarily
strict 1e-6 check on mean losses after multiple optimizer updates. Its maximum
paired mean-loss difference was 0.00001302. The direct feature/logit/loss and
fixed-state gradient comparisons had all been exact. Repeating the unchanged
full-forward training path three times on identical inputs and seed produced
mean losses 2.87229052, 2.87229711, and 2.87227659 (range 0.00002052). Thus this
training backend itself is not bitwise reproducible across multi-update runs.
The final benchmark retains the strict direct numerical checks and reports
multi-update differences alongside same-path repeat controls. No feature or
gradient tolerance was relaxed. The original failed attempt, log, and exact
benchmark source are retained in `results/batch16_early_exit/initial_timing_attempt/`;
the separate control is recorded in `full_forward_repeat_control.json`.

The corrected benchmark passed in 214.08 seconds. Its execution trace entered
blocks 0–31 plus final norm/head for `full_forward`, and only blocks 0–28 for
`stop_at_feature`. All 20 clean/masked feature comparisons were bitwise equal;
the fixed-state training logits/loss were bitwise equal and the maximum gradient
difference was zero. Hook cleanup, unrelated-error propagation, masked-label
invariance, and padded-feature exclusion passed. The official native loss
remained 0.35205078125. The existing batch-16 padding regression also passed.

Each row below covers the same 768 training draws and 366,629 target bases over
three interleaved rounds. Warmup and same-path repeat controls are excluded.

| Measured work | Full forward, bases/s | Stop at feature, bases/s | Throughput gain |
| --- | ---: | ---: | ---: |
| Frozen encoder only | 10,552.97 | 11,639.45 | 10.30% |
| Complete optimizer steps | 10,379.93 | 11,393.46 | 9.76% |

The complete-step time decreased from 35.32 to 32.18 seconds, an 8.90% reduction.
Peak allocated tensors in the balanced training trials decreased from 15.00 to
14.92 GiB; peak allocator reservations were 21.17 GiB for both. The checkpoint
weights are still resident, so there is no major model-memory reduction.
Paired multi-update mean-loss differences in the final benchmark were 0, 0, and
0.000000685; the same-path repeat range was 0.000000551. These diagnostic values
can vary between GPU runs, as the preserved initial attempt demonstrates.

Receipt: `results/batch16_early_exit/feature_execution_benchmark.json` and
`feature_execution_summary.tsv`. Online run:
https://forge.coreweave.com/wandb/cqy0408-columbia-university/ltr10-evolution/runs/eztamsqn

The optimized batch-16 learning pilot passed. Its 96 optimizer updates processed
1,536 sampled pairs and 737,281 target bases in **64.60 seconds**
(11,413.75 target bases/s; 0.673 seconds/update). The complete pilot, including
validation and the separate fixed-batch software check, took **92.65 seconds**
(94.78 seconds for the workflow process). Peak allocated GPU tensors were
15.52 GiB. Frozen parameters remained unchanged and without gradients; the
fixed-batch learning-check loss ratio was 0.75676, below its 0.85 limit.

The same 128 validation examples improved from 2.495786 to **1.839937** balanced
bits/base, with final balanced base accuracy **43.3003%**. The historical
complete-forward batch-16 pilot reached 1.834208 bits/base and 43.3186% accuracy.
The final loss difference is +0.005729 bits/base; do not describe these trained
models as identical. Direct fixed-state features/logits/gradients were exact,
but repeated multi-update training is not bitwise reproducible on this backend.
This pilot is an implementation and speed check, not a learning-quality or
convergence comparison. Data/split hashes, model architecture, training settings,
validation indices, and per-step target-base counts matched the retained pilot.
Those comparisons are saved in `results/batch16_early_exit/pilot_comparison.json`.

At this measured speed, 10,195 sampled training pairs would take about 7.1 minutes
of optimizer work. The sampler uses replacement, so this is an equivalent draw
count, not an epoch visiting each pair once. The earlier Borzoi exposure of
750,000,878 target bases, including validation every five million bases, is now
estimated at **21.37 hours**, or **32.06 hours** with the 1.5x margin. The observed
128-pair validation took 5.33 seconds. These numbers do not establish how much
training Evo 2 needs to converge. The larger apparent improvement over the old
30.60-hour estimate also reflects different shared-GPU conditions; the controlled
benefit attributable to early stopping is the **9.76% throughput gain** above.

At the end of that pilot, no full convergence run had started, no pilot weights were reused, and no test
scores were computed. The current configuration keeps the verified early-stop
path and batch size 16. Online W&B used the existing global configuration.
Pilot receipt: `results/batch16_early_exit/pilot.json`; online readback receipts
are under that directory's `tracking/` folder. Online pilot:
https://forge.coreweave.com/wandb/cqy0408-columbia-university/ltr10-evolution/runs/kjw54a00

## Authorized convergence training

`scripts/full_training.py` reuses the previously tested convergence controller,
optimizer, sampler, evaluation, and restart-state implementation. A private
import receives the Evo 2 model factory; no Borzoi experiment code is edited.
The model and training settings must exactly match the passed batch-16 pilot.
Training starts from freshly initialized trainable weights with seed 17; the
two-step checkpoint-recovery check and earlier pilot weights are disposable.

The fixed settings are frozen Evo 2 7B-base features at `blocks.28.mlp.l3`, early
stopping of the encoder after that tensor, right-padded batches of 16, width 256,
two source and two target Transformer layers, and AdamW at learning rate 0.0003.
The existing nine-primate dataset, branch/cherry split, species/group balancing,
15% masked-source objective, and clean-source validation metric are retained.
All 1,799 validation directions are scored every five million observed target
bases. A meaningful improvement is 0.0001 balanced bits/base. Five validations
without such improvement halve the learning rate, down to 0.000003. Ten further
non-improving validations at that floor establish the configured convergence
condition. The absolute best validation checkpoint is retained independently of
this patience rule. There is no fixed token ceiling or wall-clock termination.
The 21.37-hour reference-workload estimate is not a stopping condition.

Before launch, `prepare` verifies the prior pilot, data/config/code hashes,
package versions, pinned checkpoint SHA-256, and online W&B write/read access.
It exercises the plateau controller and checks exact disk restoration of the
actual Evo model's trainable weights, AdamW moments, random states, sampler queue,
sampling counts, and controller state after two disposable optimizer steps.
Future GPU updates are not promised to replay bitwise, as established above.
Only trainable weights/buffers are saved; the frozen 13 GB checkpoint is linked
by its verified hash, avoiding repeated copies or repeated full-file hashing.

```bash
tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-17_ltr10_evo2/scripts/full_training.py prepare
tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-17_ltr10_evo2/scripts/full_training.py launch
```

The launcher starts a detached worker whose inherited file lock prevents a
duplicate run. It waits for GPU capacity without interrupting other processes.
Progress is written at step 1 and every 100 updates to `progress.json` and
`runs/full/training.jsonl`. Full validation updates `runs/full/receipt.json`,
`validation_history.json`, `full.pt` (best), and `full_last.pt` (restart).
An initial restart checkpoint is saved before the first training step. A hard
process termination can lose work since the last validation checkpoint; launch
again to restore its optimizer, sampler, and random state. Changed frozen source,
configuration, dependencies, or inputs are rejected on restart. Completed runs
are protected against relaunch. Training ends at the declared validation plateau;
layer searches, additional seeds, automatic test scoring, and interpretation
analyses are outside this launch.

The full run was launched on **2026-11-17 at 18:15 America/New_York**, PID
`564415`. Startup verification observed 100 completed optimizer steps and
767,752 target bases, with finite loss/gradients and no frozen encoder gradients.
The detached worker retained its duplicate-run lock after the launcher exited.
Its initial restart checkpoint was verified on disk (18.45 MiB, with frozen
weights excluded), and all 30 frozen source/configuration hashes matched.
The best trained checkpoint will first be written after a complete validation.
These are startup observations; consult `results/convergence/progress.json` and
`runs/full/receipt.json` for later progress and convergence status.

Online convergence run:
https://forge.coreweave.com/wandb/cqy0408-columbia-university/ltr10-evolution/runs/mgnsbxdm

The subsequent startup check observed 200 optimizer steps and 1,535,768 target
bases (135.17 seconds of the training loop). Live W&B readback verified the run
was `running`, its uploaded training metrics were present, and its configuration
matched the pinned batch size and feature layer. The receipt is
`results/convergence/tracking/training_online_readback.json`; W&B's server-side
summary initially lagged behind local progress, as in the earlier pilots.
