# Next Evo 2 run: clean sources, ordinary shuffling and rescaled distance

Question: train Evo 2's adapter/decoder on clean sources with target-only loss, ordinary shuffled training and a training-derived distance scale, while retaining the existing prediction benchmark.

Status: stopped at the user's request on November 19 after a KeyboardInterrupt at 13:13 America/New_York. The saved checkpoint contains 33,150 completed updates (51.9605 epochs). Training has not resumed, periodic reporting is disabled, and convergence has not been established. The latest independent test was at epoch 50: 0.427307 token-weighted and 0.430389 balanced bits/base. Best balanced validation was 0.224566 bits/base. Checkpoints and original worker exit records are preserved; see `results/convergence/interruption_2026-11-19.json`.

## November 19 checkpoint recovery

The original clean-source run's last logged update was 12,600; its last complete
restart checkpoint was update 12,292, with 95,004,272 target bases and 196,425 pair
draws. Progress stopped before a later host reboot; the original cause was not
recorded. No training was resumed during the user's intervening test-evaluation
request. The user subsequently instructed "continue training".

The restart checkpoint SHA-256 is
`0ebea1476599a41ffdf50b6d5f1ed0df3d0d88b587494f80ebb08164f25d8602`.
Code, configuration, input, package-version and checkpoint-identity checks passed.
Online W&B verification was refreshed. The existing recovery check still matches
the unchanged frozen protocol. The resumed worker restored the optimizer, RNG,
sampler queue/counts, validation history and stopping controller; it passed update
12,500 with finite target-only loss, zero masked bases and no frozen gradients.
The 308 updates logged after the last checkpoint must be replayed. Their original
trace and the old launch/monitor receipts were preserved before recovery under
`results/convergence/recovery_sessions/1795102199613684968/`.

Commands used from the repository root:

```bash
tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-18_ltr10_evo2_shuffled/scripts/full_training.py prepare
tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-18_ltr10_evo2_shuffled/scripts/full_training.py launch
```

The resumed session has a separate
[W&B run](https://forge.coreweave.com/wandb/cqy0408-columbia-university/ltr10-evolution/runs/gj3jepfm),
linked from the continuing training receipt's run history. Its run-level
initialization metadata identifies checkpoint recovery; scientific configuration
and its hash remain unchanged. The scheduled epoch-20 test is retained and is
independent of all training decisions. The separate user-requested test evaluation
did not select this recovery state or change the convergence rule.

The 15-minute monitor was restarted, with the first resumed report scheduled for
10:46:22 Eastern. Recovery details and launch PIDs are recorded in
[recovery receipt](../../../results/models/evo2_shuffled/convergence/recovery_latest.json).

Before that first report, the user changed the cadence to **30 minutes**. Only
the read-only observer was restarted with `--interval-seconds 1800`; the training
worker continued unchanged. Reports were scheduled for 11:01:22, 11:31:22,
and every 30 minutes thereafter, America/New_York, until training stopped.
No further periodic reports are scheduled. The change is recorded in
`results/convergence/monitor_interval_change.json` and `chat_reporting.json`.

## Full convergence run

The user explicitly requested this run after reviewing the pilot. Only the
authorization and launch-status metadata in `config/convergence.yaml` changed;
its model and training settings exactly match the successful pilot. CPU checks
were refreshed for the authorized configuration. The frozen protocol records
the verified dataset, code, configuration, package versions, pretrained
checkpoint hash, and pilot receipt. The GPU recovery check restored weights,
optimizer, RNG, sampler, and convergence-controller state exactly. Its two
disposable updates and the pilot weights are not reused for training.

Startup was checked through 200 real updates (0.314 epochs): losses were finite,
all logged updates had zero masked bases and no reconstruction loss, frozen
encoder gradients were absent, and the persistent worker and monitor remained
running. The initial restart checkpoint was written. The run's exact model and
training configuration and its step-100 metrics were independently read back
from online W&B; see [startup readback](../../../results/models/evo2_shuffled/convergence/online_start_readback.json).
This startup check is not a convergence result; consult the live files below.

Launch commands, from the repository root:

```bash
CUDA_VISIBLE_DEVICES='' tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-18_ltr10_evo2_shuffled/scripts/objective_checks.py
CUDA_VISIBLE_DEVICES='' tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-18_ltr10_evo2_shuffled/scripts/distance_scaling_checks.py
CUDA_VISIBLE_DEVICES='' tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-18_ltr10_evo2_shuffled/scripts/reporting_checks.py
tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-18_ltr10_evo2_shuffled/scripts/full_training.py prepare
tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-18_ltr10_evo2_shuffled/scripts/full_training.py launch
```

The persistent worker has a duplicate-run lock. It uses all 10,195 training rows
once per epoch, batch 16, AdamW at 3e-4 initially, and the pilot's frozen Evo 2
layer-14 features. It validates on all 1,799 validation pairs every 5,000,000
observed target bases (about 1.014 epochs). After five validation checks without
an improvement exceeding 0.0001 bits/base, it halves the learning rate down to
3e-6. It stops after ten such checks at that floor. There is no fixed wall-time
or target-base cap. Best and restart checkpoints are saved separately under
`model/checkpoints/convergence/`.

The fixed 3,012 test pairs are scored at epochs 10, 20, and so on, using the
current model. These scores do not affect checkpoints, learning rate, or
stopping. A separate monitor records a status snapshot every 900 seconds,
starting 15 minutes after launch; it does not control training or deliver chat
notifications. Its exact detached command and PID are recorded separately.

Live outputs: [W&B run](https://forge.coreweave.com/wandb/cqy0408-columbia-university/ltr10-evolution/runs/0cvil4uk),
[progress](../../../results/models/evo2_shuffled/convergence/progress.json),
[validation history](../../../results/models/evo2_shuffled/convergence/runs/full/validation_history.json),
[training receipt](../../../results/models/evo2_shuffled/convergence/runs/full/receipt.json),
[15-minute snapshots](../../../results/models/evo2_shuffled/convergence/status_snapshots.jsonl),
[monitor launch](../../../results/models/evo2_shuffled/convergence/monitor_launch.json),
[frozen protocol](../../../results/models/evo2_shuffled/convergence/frozen_protocol.json),
and [recovery check](../../../results/models/evo2_shuffled/convergence/restart_checks.json).

## Completed GPU pilot: November 18

The fresh adapter/decoder trained for 96 batch-16 updates on 1,536 shuffled
training pairs (15.1% of an epoch), followed by a separate 64-update learning
check on four training pairs. Validation was scored before that four-pair check.
Both phases used frozen Evo 2 features through `blocks.14.mlp.l3`, clean sources,
target-only loss, and distance divided by the training median. The pilot used
4,805,380 trainable parameters and 6,481,059,584 frozen parameters. Its weights
are disposable and are not saved for full training.

| Clean validation metric, same 128 pairs | Earlier masked pilot | New clean-source pilot |
| --- | ---: | ---: |
| Initial balanced bits/base | 2.489210 | 2.483944 |
| After 96 updates, balanced bits/base | 1.893179 | 1.871277 |
| After 96 updates, balanced base accuracy | 35.77% | 36.96% |

The input hashes and exact validation indices match. The 0.021902 bits/base
reduction relative to the earlier pilot is small. Masking, loss, sampling, and
distance scale changed together, so this comparison cannot isolate masking's
effect. Neither 96-step pilot estimates converged performance. No test pairs
were scored, and no full convergence run was started.

The worker completed in 122.4 seconds (132.2 seconds including process startup
and shutdown). Its 96 main training steps took 51.4 seconds for 747,367 target
bases, or 14,549 bases/second. The 10,195-row epoch contains 4,930,971 target bases
and 638 updates: approximately 5.7 minutes of training at this measured speed.
A full 1,799-pair validation is estimated at another 42 seconds. These are
short-run estimates on the shared RTX 5090, not a convergence-time prediction.
Peak allocated GPU memory was 14.95 GiB. The four-pair learning check reduced
mean target loss by 29.0% between its first and last 16 updates. Frozen encoder
weight samples were unchanged, the encoder had no gradients, and all 96 main
updates had finite target-only losses and zero masked bases.

The independent execution benchmark confirmed bitwise-equal selected features,
training logits, and loss when stopping at layer 14; maximum gradient difference
was 2.33e-10. Early exit gave a measured 1.89-fold training speedup over executing
the whole frozen encoder. The right-padding numerical check also passed.

Commands used, from the repository root, after the CPU checks below:

```bash
tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-18_ltr10_evo2_shuffled/scripts/workflow.py tracking
tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-18_ltr10_evo2_shuffled/scripts/workflow.py verify
tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-18_ltr10_evo2_shuffled/scripts/workflow.py padding
tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-18_ltr10_evo2_shuffled/scripts/workflow.py early_exit
tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-18_ltr10_evo2_shuffled/scripts/workflow.py pilot
```

Results: [pilot receipt](../../../results/models/evo2_shuffled/pilot/pilot.json),
[matched pilot comparison](../../../results/models/evo2_shuffled/pilot/pilot_comparison.json),
[per-step training trace](../../../results/models/evo2_shuffled/pilot/pilot_training_steps.tsv),
[per-pair validation scores](../../../results/models/evo2_shuffled/pilot/pilot_validation_scores.tsv),
[online metric readback](../../../results/models/evo2_shuffled/pilot/online_readback.json), and
[W&B run](https://forge.coreweave.com/wandb/cqy0408-columbia-university/ltr10-evolution/runs/g6wj306v).
The receipts retain input, code, configuration and checkpoint provenance.

## Inputs and choices

Reuse the fixed source dataset, branch split, cherry pair assignments, and pretrained checkpoint from the current block-14 experiment. The configurations retain frozen `evo2_7b_base` features at `blocks.14.mlp.l3`, early exit, batch 16, width 256, the same DNA decoder, optimizer and convergence rule. The user selected ordinary shuffling, distance rescaling and removal of source masking for the next run. The earlier diagnostic compared objective variants on validation rows; no new test evaluation selected this change.

`model.source_mask_probability: 0.0`, `train.source_reconstruction: false`, and
`train.objective: mean_per_example_target_CE` now define the next objective.
Every optimizer step receives the complete observed source sequence. Loss is
the cross-entropy per observed target base, averaged within each pair and then
across the shuffled batch. There is no source-reconstruction loss or source
output projection. The frozen encoder runs once per step, stopping at block 14.
Source-mask RNG draws have also been removed. Padding masks and causal target
attention remain necessary and are unchanged.

The local `CleanSourceTrainer` replaces the historical training helper in the
pilot, convergence loop, restart checks and runtime benchmarks. It explicitly
requests clean input. The model rejects requests to mask sources, and launch
guards reject inconsistent objective settings or stale check receipts. The
feature wrapper retains its optional `N`-replacement interface for standalone
diagnostics, but the training path never uses it. No historical run is resumed
under these changed settings.

`train.sampling: uniform_pairs_shuffled_without_replacement` controls the prepared run. The sampler visits all 10,195 directional training rows exactly once per epoch, reshuffles for each next epoch, performs no species/group reweighting and does not sort training examples by length. It uses a standard PyTorch `DataLoader(shuffle=True, drop_last=False)` to generate each epoch of row indices. An independent NumPy RNG supplies the loader seed; pending integer batches and RNG state are saved for exact recovery. No DNA or features are materialized by the loader.

There are 638 optimizer updates per epoch at batch 16: 637 full batches and one final batch of 3. Padding remains batch-dependent, with a single frozen Evo 2 forward that stops at the selected layer. Ordinary shuffling may require more padding than the old length buckets, so a new measured pilot is required before quoting runtime. The copied timing benchmark now uses the same ordinary shuffled ordering.

Validation and test still score their fixed pairs and use the agreed species/group-balanced averages, so the benchmark metric remains comparable. Test reporting remains independent of checkpoint selection, optimizer, learning-rate changes and stopping. Under full shuffled epochs, the first two scheduled test evaluations occur after updates 6,380 and 12,760: exactly epochs 10 and 20. The shuffled sampler's RNG, pending batches and draw counts fit the existing exact-restart interface. Live epoch counts include the partial final batches correctly.

PEINT references: [training loader](https://github.com/songlab-cal/peint/blob/cd145ec50e67f4cc526a8d556c3aca05d55012bd/peint/datasets/_training.py) and [fixed transition dataset](https://github.com/songlab-cal/peint/blob/cd145ec50e67f4cc526a8d556c3aca05d55012bd/peint/datasets/_torch_datasets.py).

## Distance scaling requested on November 18

The prepared model now uses `d_model = d_raw / 0.015178321`, a multiplier of
65.88343994042555. The denominator is the median of all 10,195 directed training
rows, with each row counted once, including zero distances. It matches the
ordinary shuffled loader rather than the historical species/group weights.
Neither validation/test sequences nor their performance determine this scale.
Both YAML files pin the statistic, row count, and training-manifest SHA-256;
`scripts/distance_scaling.py` independently recomputes and verifies them before
the pilot and before freezing a new full-run protocol.

Scaling happens exactly once, inside the model's distance embedding. The stored
tree distances and classical baseline continue to use substitutions per base.
The multiplier is saved as a non-trainable checkpoint buffer. Zero remains zero,
ordering is preserved, and no distance is clipped, centered, or log-transformed.
PEINT's existing geometric sine/cosine formula and the point where it enters the
decoder are retained. No learned distance projection or extra conditioning layer
has been introduced. The largest training distance becomes about 42.66; the
highest-frequency sinusoid can therefore cycle at the upper tail, while the
lower-frequency components remain distinct. This is a transparent initial
normalization, not a claim that the median is an optimal scale.

The CPU check uses the real training manifest for calibration and synthetic
features/DNA for the actual Transformer forward pass. It checks FP32 and BF16
equivalence to manual rescaling, legacy behavior at scale 1, unchanged raw
inputs, zero preservation, finite nonzero distance gradients, checkpoint
round-trip behavior, and rejection of stale calibration metadata. Its receipt
also records the change in embedding separation between zero and the median.
This does not establish improved prediction or learned evolutionary response;
those require a new pilot and validation comparison. Do not apply the new scale
to the old stopped checkpoint and call that a retrained model.

Both configured CPU checks passed. The RMS embedding difference between zero
and the training median increased from 0.000617707 to 0.040639520 (about 65.8
times). The full forward comparisons had zero maximum difference from manual
rescaling in FP32 and CPU BF16. Sampler/recovery and independent-reporting checks
also passed again after the implementation change. The subsequent GPU pilot
above exercised this scale during real training.

## Checks and reproduction

Use the existing environment from the repository root:

```bash
CUDA_VISIBLE_DEVICES='' tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-18_ltr10_evo2_shuffled/scripts/objective_checks.py
CUDA_VISIBLE_DEVICES='' tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-18_ltr10_evo2_shuffled/scripts/objective_checks.py --config tests/2026-11-18_ltr10_evo2_shuffled/config/workflow.yaml
CUDA_VISIBLE_DEVICES='' tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-18_ltr10_evo2_shuffled/scripts/distance_scaling_checks.py
CUDA_VISIBLE_DEVICES='' tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-18_ltr10_evo2_shuffled/scripts/distance_scaling_checks.py --config tests/2026-11-18_ltr10_evo2_shuffled/config/workflow.yaml
CUDA_VISIBLE_DEVICES='' tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-18_ltr10_evo2_shuffled/scripts/sampler_checks.py
CUDA_VISIBLE_DEVICES='' tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-18_ltr10_evo2_shuffled/scripts/reporting_checks.py
```

The sampler check verified all 20 complete epochs: every training row appears exactly once, every final 3-row batch is retained, successive epochs are reshuffled, and even pathological legacy weights do not change the draws. A mid-epoch restart reproduces draws exactly across more than two later epoch boundaries. The reporting check verifies the epoch-10 trigger and restart schedule, and shows that successful or deliberately failed reporting leaves the next CPU optimizer update, RNG streams and training controller exactly unchanged. These are software checks; no test DNA was scored and no biological result was produced.

The clean-source objective checks passed for both YAML configurations; receipts
are `results/pilot/objective_checks.json` and
`results/convergence/objective_checks.json`. The actual optimizer step exactly
matched an independent target-only AdamW update. Distance scaling, sampler
recovery and independent reporting checks were refreshed after this change.

Receipts: `results/convergence/distance_scaling_checks.json`, `results/pilot/distance_scaling_checks.json`, `results/convergence/sampler_checks.json` and `results/convergence/reporting_checks.json`. Training configurations: `config/workflow.yaml` (completed pilot) and `config/convergence.yaml` (authorized full run). `scope.full_training_authorized` is true only in the full configuration. The online W&B, feature, padding, early-exit, pilot and recovery checks passed before launch. Do not modify or resume the stopped balanced run under these new settings.

## Evidence behind the selected objective

The matched one-epoch diagnosis found that shuffling alone barely improves clean
validation (0.544479 to 0.538260), while clean target conditioning gives 0.299735
with reconstruction and 0.271113 without it. The unchanged classical comparator
is 0.250588 on those same 256 validation rows. The user has now selected the
clean-source, target-only variant. It is wired into both next-run configurations
and all optimizer entrypoints. Its synthetic CPU check verifies the exact
target-only loss and AdamW update against an independently calculated reference,
one frozen encoder call per step, no source projection, unchanged inputs and
frozen weights, no source-mask RNG, and preserved target causality. These are
software checks. The subsequent real-data GPU pilot and online W&B preflight
passed, as recorded above.

## What PEINT actually masks

The primary code at commit `cd145ec50e67f4cc526a8d556c3aca05d55012bd`
was checked directly on November 18:

1. Independently select each source amino acid with probability 0.15 and replace
   selected letters with ESM's special mask token **before** the frozen ESM
   encoder. PEINT's collator replaces every selected letter; it does not use an
   80/10/10 replacement mixture. Padding and boundary tokens are added afterward.
2. The added source Transformer layers reconstruct hidden source letters. The
   implementation also includes the source start/end symbols in that loss;
   unmasked source letters and padding are ignored.
3. The target is not randomly masked. A causal decoder sees the previous true
   target letters, the corrupted source representation, and distance, and
   predicts each next target letter and the end symbol.
4. Training adds the mean reconstruction loss and mean target-prediction loss
   with equal coefficients. Both use the frozen pretrained ESM output head.
5. The validation loader uses the same masking collator. Its reported main loss
   is target-prediction loss, with reconstruction reported separately. The
   public likelihood-scoring function encodes the supplied source without random
   masking. Thus masked training and clean likelihood evaluation are supported.

Sources: [collator](https://github.com/songlab-cal/peint/blob/cd145ec50e67f4cc526a8d556c3aca05d55012bd/peint/datasets/_torch_datasets.py),
[loaders](https://github.com/songlab-cal/peint/blob/cd145ec50e67f4cc526a8d556c3aca05d55012bd/peint/datasets/_training.py),
[losses](https://github.com/songlab-cal/peint/blob/cd145ec50e67f4cc526a8d556c3aca05d55012bd/peint/models/_training.py),
and [model/likelihood API](https://github.com/songlab-cal/peint/blob/cd145ec50e67f4cc526a8d556c3aca05d55012bd/peint/models/_transformer.py).

ESM is designed for masked-letter prediction, and PEINT's ESM2 implementation
retains native masking compensation: it zeros the mask-token embeddings and
rescales according to the actual masked fraction. See its
[ESM implementation](https://github.com/songlab-cal/peint/blob/cd145ec50e67f4cc526a8d556c3aca05d55012bd/peint/models/_flash_esm.py).
Our frozen Evo 2 is a causal DNA model; replacing letters with `N` does not
reproduce that machinery or its pretraining. Our output head is learned from
scratch. Similar added Transformer layers therefore do not establish equivalent
behavior under masking. The completed audit found large changes even at
unmasked Evo 2 feature positions, consistent with a representation mismatch;
this is evidence, not proof of a unique causal explanation.

Earlier comparison proposal, retained for context: clean-source target
prediction plus a separate masked-source reconstruction pass, versus the same
clean-source target model without reconstruction. Apply the new distance scale
and ordinary shuffling equally to both, and select with the fixed clean
validation metric. Mask before the frozen encoder for reconstruction; masking
clean contextual features afterward can leak the hidden source letters.
The existing one-epoch comparison favors the clean-only arm (0.271113 versus
0.299735 bits/base on the same 256 validation rows), so reconstruction remains
a hypothesis to test, not an established benefit. The user selected the
clean-source target-only arm first; a separate reconstruction arm is deferred.
