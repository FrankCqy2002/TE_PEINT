# Latest saved clean-source Evo 2 checkpoint: full test evaluation

Question: how does the latest saved checkpoint from the November 18 convergence
run score on the fixed 3,012 test pairs?

Inputs: the unchanged branch/cherry pair manifests and corrected nine-primate
copies, the frozen Evo 2 checkpoint, and the convergence run's `full_last.pt`.
The selection uses the latest restart checkpoint, independently of test scores.
The evaluator copies it into `model/snapshots/` before loading prediction weights.
It reuses the frozen model and evaluator: batch 16, clean observed sources,
scaled distance, observed target lengths, and both balanced and token-weighted
bits per base. Optimizer and stopping-controller state are not loaded into an
optimizer or modified. Individual scores and provenance are saved under
`results/<run>/`; `results/latest.json` points to the latest completed evaluation.

Command from the repository root:

```bash
tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-19_ltr10_latest_checkpoint_test/scripts/evaluate.py
```

Status: prepared. At inspection, the original worker was absent and the host had
rebooted at 22:27 Eastern on November 18. Training progress had last been written
around 18:48, earlier than that reboot; its original interruption reason was not
recorded. The last logged update was 12,600, but the last saved checkpoint was
update 12,292. This evaluation does not establish training convergence.
