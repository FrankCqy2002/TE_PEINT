# Frozen Evo 2 block-14 LTR10 trial

Question: can a middle Evo 2 layer make the paired LTR10 predictor faster while retaining useful predictive performance?

Status: intentionally stopped by the user on 2026-11-18 at 15,003 completed updates (23.55 epoch-equivalents); it did not converge. The saved best validation checkpoint is at step 14,366. Historical code, configuration, weights and results are preserved. Diagnosis and ordinary-shuffle work are separate.

## Inputs and architecture

Use the existing 15,474-copy ACGT-only, primary-assembly LTR10 dataset, joint tree, and fixed PEINT-style branch/cherry split under `data/ltr10_evolution/processed/`. There are 10,195 directional training pairs, 1,799 validation pairs, and 3,012 test pairs. No split or curation changes.

Frozen `evo2_7b_base`, checkpoint revision `074097e9dc788e8bfe045d6495b9f6153a7c6bfc`, SHA-256 `d8a0e775a5d849921b8725837c6a3cbc71fa15e712f4189a2ed52ef955aad29b`. Select the feature in each YAML with:

```yaml
model:
  evo2:
    feature_layer: blocks.14.mlp.l3
    feature_execution: stop_at_feature
```

Block numbering starts at zero. Block 14 means the 15th block, with a 4,096-dimensional vector at each DNA base. The forward hook exits immediately at the selected MLP output: later blocks, final normalization and Evo 2 vocabulary output are skipped in training and evaluation. Original full execution is used only as a numerical reference during verification. Loading the full checkpoint still keeps its weights in GPU memory; depth reduction saves computation rather than removing stored weights.

Batch 16, width 256, two source and two target Transformer layers, fresh seed 17, AdamW learning rate 0.0003, weight decay 0.01, BF16, 15% random source masking before Evo 2. All trainable weights start fresh; no old-run or pilot weights initialize this trial. The pretrained encoder remains frozen. Training uses weighted replacement sampling; an epoch-equivalent is 10,195 sampled pairs rather than a guaranteed pass over every pair.

## Independent test reporting

Validation evaluates all 1,799 pairs after every 5 million target bases. Only clean-source balanced validation bits/base controls best checkpoint selection, learning-rate reductions and convergence. No fixed full-run time or token ceiling is imposed.

The current model evaluates all 3,012 test pairs at 10, 20, 30, ... epoch-equivalents. The first threshold is 101,950 draws, reached at update 6,372 (101,952 draws); the next is update 12,744. Test summaries are logged under `test_reporting/` in W&B, with per-pair files and receipts under `results/convergence/runs/full/test_reporting/step_*/`. These are observations of the current training weights, not test-selected checkpoints. They are never used to choose an architecture, change a parameter, adjust learning rate, select a checkpoint or stop training.

Test reporting uses inference mode and restores Python/NumPy/PyTorch CPU/CUDA random states plus every module's training/evaluation mode. The reporter has no optimizer, sampler or convergence controller reference. Reporting errors are recorded and training continues. The next report threshold and history are checkpointed together with training state to support recovery. The canonical history excludes orphan reports beyond the last committed restart checkpoint. Scheduled evaluation uses the same GPU between updates, so it adds elapsed time but no optimization steps.

## Reproduction

Run from the repository root using the verified existing environment `tests/2026-11-17_ltr10_evo2/.venv/bin/python` (Python 3.12.13; torch 2.7.1+cu128, evo2 0.6.0, vtx 1.1.0, flash-attn 2.8.3; exact versions also captured in receipts). Shared implementation files were copied into this experiment to keep the original run's frozen sources unchanged. Dataset and decoder dependencies remain pinned by SHA-256 in the full protocol. Downloads are shared, not copied.

```bash
tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-18_ltr10_evo2_layer14/scripts/reporting_checks.py
tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-18_ltr10_evo2_layer14/scripts/workflow.py tracking
tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-18_ltr10_evo2_layer14/scripts/workflow.py verify
tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-18_ltr10_evo2_layer14/scripts/workflow.py padding
tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-18_ltr10_evo2_layer14/scripts/workflow.py early_exit
tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-18_ltr10_evo2_layer14/scripts/workflow.py pilot
tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-18_ltr10_evo2_layer14/scripts/full_training.py prepare
tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-18_ltr10_evo2_layer14/scripts/full_training.py launch
```

Both entry points accept `--config /absolute/path/to/config.yaml`. To try another layer, create separate output directories and pilot/convergence YAMLs, set `model.evo2.feature_layer`, and rerun verification and pilot before freezing a training protocol. Do not edit a frozen run's source files or configuration. The pilot has a 25-minute watchdog and uses 96 balanced batch-16 updates, followed by a disposable four-pair learning check; it does not use test data. Online W&B is checked before optimization. The detached full worker has a file lock to prevent duplicate launch and saves recoverable optimizer/sampler/RNG/controller state.

## Findings

The reporting checks passed on CPU and GPU: successful and deliberately failed evaluations leave the next optimizer update, model parameters, optimizer state, sampler, RNG state and validation controller exactly equal to a control run without reporting. The trigger and restart schedule were verified using synthetic data only. Biological performance and measured timing will be added after the pilot.

Numerical verification passed: official native Evo 2 reference loss 0.35205078125; target-causality error zero. All 20 clean/masked comparisons returned exactly equal block-14 features under full versus shortened execution; fixed-state logits/loss were identical and maximum gradient difference was zero. The trace entered only blocks 0–14 in the shortened path. Right-padding regression passed (native loss difference 0.00001183 bits/base).

Matched timing across 768 identical training draws: full 32-block execution 35.09 s versus stopping at block 14 16.81 s, a 2.09× throughput improvement. This comparison measures execution savings at the same selected feature; it is not a learning-quality comparison between layers 14 and 28.

The block-14 pilot passed in 98.35 seconds. Its 96 balanced updates (737,281 target bases) took 35.59 seconds, versus 64.60 seconds in the earlier block-28 pilot: 1.81× throughput across separate runs. Training-only epoch-equivalent time is 3.94 minutes; adding scaled validation gives 4.57 minutes, before periodic test-report overhead. Initial/final 128-pair validation loss: 2.489210 → 1.893179 bits/base; block 28 reached 1.839937 in its pilot. This short pilot establishes learning and execution, not equal final quality. Fixed-batch loss ratio 0.8199; pretrained sampled weights unchanged and gradients absent.

Online W&B preflight and exact optimizer/sampler/RNG/controller checkpoint restoration passed before launching full training. Test-report isolation was verified separately on CPU and GPU. Full settings and source/input/software hashes are frozen in `results/convergence/frozen_protocol.json`.

Full worker PID 303077 started at 12:48 America/New_York on 2026-11-18. W&B: https://forge.coreweave.com/wandb/cqy0408-columbia-university/ltr10-evolution/runs/s79xx1nd . Best-validation weights are `model/checkpoints/convergence/full.pt`; recovery state is `full_last.pt`. Live local progress is `results/convergence/progress.json`. The active conversation monitors status at 15-minute intervals from launch; the next report time is recorded in `results/convergence/chat_monitor.json`.

The running W&B job was read back successfully with the correct block-14 setting, batch 16, configuration checksum, and uploaded training metrics. A separate `scripts/monitor_training.py` process polls liveness/progress every 30 seconds and writes `results/convergence/status_snapshots.jsonl` every 900 seconds. It never imports the model or modifies training. This observer was added after freezing training and records its own source hash in `monitor_status.json`; it is not a training dependency. Chat updates are delivered while the active session monitors its output.

At matched early exposure, block 14 is faster per update but has higher validation loss than block 28:

| Updates | Target bases seen | Block 14 bits/base | Block 28 bits/base |
| --- | --- | --- | --- |
| 652 | 5,003,691 | 1.665500 | 0.943370 |
| 1303 | 10,005,201 | 1.187151 | 0.675009 |

Both comparisons use all 1,799 validation pairs and matching training draws. This is an early learning comparison, not a conclusion about converged quality. The block-14 run continues under its frozen validation stopping rule; no test scores influenced this comparison or any training choice. Machine-readable results: `results/convergence/matched_layer_validation.json`.

The first real independent test report completed at update 6,372, after 101,952 sampled pairs (10.000196 epoch-equivalents). All 3,012 held-out pairs were scored in 61.35 seconds: balanced loss 1.343881 bits/base and accuracy 0.673528. Per-pair results are under `results/convergence/runs/full/test_reporting/step_000006372/`. Training subsequently passed update 6,600 with finite updates, frozen gradients absent, and learning rate unchanged at 0.0003. The test observation did not select weights or alter the validation controller. This is an intermediate current-model result, not a final benchmark.
