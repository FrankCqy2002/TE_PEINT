# LTR10 training to validation convergence

Question: does the existing LTR10 prediction model improve when optimization is
allowed to reach a validation plateau instead of stopping at 100 million bases?

Inputs: the unchanged corrected nine-primate copies and branch/cherry split under
`data/ltr10_evolution/processed/`; the pinned Borzoi checkpoint; model and dataset
code from `tests/2026-11-17_ltr10_constraint_model/`. Width 256 and seed 17 remain
fixed. Old results are preserved. No new architecture or split is selected here.

The previous checkpoints contain prediction weights only, so runs start afresh.
Each new last-state checkpoint includes AdamW moments, sampler queue/counts,
NumPy and CPU/GPU RNG state, validation history, and plateau-controller state.

The YAML defines the stopping rule before training: validation every 5 million
target bases; meaningful decrease greater than 0.0001 bits/base; halve learning
rate after five checks without such a decrease; minimum learning rate 0.000003;
stop after ten checks without improvement at that minimum. Always retain the
absolute best validation checkpoint. There is no target-token ceiling. Convergence
means this operational validation rule, not a demonstrated global optimum.

The total wall-time watchdog includes the previous 45.49-minute campaign and
stays below the user's 12-hour maximum. Exhausting time is reported as incomplete.
All four neural variants use the same rule, allowing different training exposure.
The test set never controls training or checkpoint selection. Earlier test results
were already seen; this is a documented optimization revision of that benchmark.

Commands from repository root:

```bash
.venv/bin/python tests/2026-11-17_ltr10_convergence/scripts/workflow.py pilot
.venv/bin/python tests/2026-11-17_ltr10_convergence/scripts/workflow.py plan
.venv/bin/python tests/2026-11-17_ltr10_convergence/scripts/workflow.py fit
.venv/bin/python tests/2026-11-17_ltr10_convergence/scripts/workflow.py score
.venv/bin/python tests/2026-11-17_ltr10_convergence/scripts/workflow.py maps
.venv/bin/python tests/2026-11-17_ltr10_convergence/scripts/workflow.py report
```

`all` executes the stages in order. Re-running `fit` resumes the last saved full
state or reuses a completed converged fit. Code/config hashes must match the frozen
protocol. No prior campaign file is overwritten.

Status: online W&B write/read verification, the disposable pilot, and GPU replay
checks passed. Full training is running. Restoring model/optimizer/sampler/RNG state
reproduced the next update with exactly zero parameter difference. Findings will be
written to `results/final_summary.json` and the HTML report after training and scoring.
Interactions, sequence organization, seed reliability, and biology remain deferred.

## User-requested interim inference

During training, the user requested a quick test-set inference. The standalone
`scripts/quick_inference.py` copied the current best weights to an immutable
snapshot and scored all 3,012 test directions in a separate GPU process. The
210,000,471-base checkpoint scored 0.704056 balanced bits/base (85.106% balanced
base accuracy), versus the previous capped result of 0.714239 and the classical
baseline of 0.375924. Total inference time was 9.03 seconds. Its receipt is at
`results/interim_test/1794946648812832159/receipt.json`.

A second user-requested inference scored the best checkpoint after 470,000,697
training bases on the same 3,012 test directions. Balanced test loss was 0.714081
bits/base and balanced base accuracy was 85.688%; checkpoint validation loss was
0.248111 bits/base. Total inference time was 8.76 seconds. Validation loss improved
since the first snapshot, but test loss worsened slightly, despite higher test
accuracy. The classical baseline remains lower at 0.375924 bits/base. Its receipt
is at `results/interim_test/1794947919113674890/receipt.json`.

`results/interim_test/latest.json` points to the most recent receipt; every run
retains its own snapshot, model/script/data hashes, and per-pair scores. These
interim test results do not change stopping, learning rates, or checkpoint
selection. Training remains controlled solely by validation loss.
