# Why does the Evo 2 model trail the classical baseline?

Question: identify concrete implementation or learning failures behind the
observed test gap, and use ordinary shuffled training for subsequent experiments.

Inputs: the frozen nine-primate branch/cherry split; the train-fitted classical
baseline; the intentionally stopped block-14 run and its best validation weights.
The stopped run is preserved and will not be resumed. Diagnostic settings live
in `config/diagnosis.yaml`. New full convergence training is disabled here.

The diagnosis checks matched scoring, sampling exposure, train/validation/test
composition, source dependence, source-letter readability, copying, masking,
and attention correspondence. New classifiers fit training data only, select
their epoch using validation only, and use ordinary shuffled minibatches.
Tests used to investigate this failure are explicitly post hoc diagnostics;
they are no longer an untouched confirmation set for changes motivated by them.

Commands (from the repository root, using the existing Evo 2 environment):

```bash
tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-18_ltr10_evo2_diagnosis/scripts/audit_data.py
tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-18_ltr10_evo2_diagnosis/scripts/diagnose_model.py
tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-18_ltr10_evo2_diagnosis/scripts/score_validation_baseline.py
tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-18_ltr10_evo2_diagnosis/scripts/controlled_trial.py
```

Status: diagnosis and the matched one-epoch GPU trial completed successfully.
The stopped run remains stopped. No new full convergence run, biological
constraint interpretation, interaction discovery, or generation was performed.

## Initial measured findings

The classical result remains 0.375924 balanced bits/base on all 3,012 test rows.
The epoch-20 neural result is 1.214821 on the identical rows, observation regions,
distances, lengths, and weights. Uniform averaging gives 0.375712 and 1.215769:
changing the reporting weights does not explain the gap.

The stopped sampler had consumed 240,064 draws including one interrupted batch,
but had exposed only 9,028 of 10,195 training rows. Of the 1,167 unseen rows,
1,164 are LTR10C and three LTR10G; the rare LTR10F training rows were all seen.
This is a consequence of the approved species/group balancing, not evidence
that the sampler violated its former specification. Ordinary shuffling now uses
a standard PyTorch DataLoader and includes every row exactly once per epoch.

There are 3,008 LTR10F targets in 3,012 test pairs, compared with 16 in training
and six in validation. These annotation names describe the branch shift; they
are not used to filter, resplit, or train separate models. Test-pair median
aligned identity is still 98.36%, so the supplied source remains very informative.

Diagnostic model scores use the best validation weights at step 14,366 and 256
fixed random rows per fold, selected before predictions. They are not the full
epoch-20 test results. All entries below use the same 256 test rows and reapply
the same species/group weighting to that subset.

| Diagnostic condition | Test bits/base | Base accuracy |
| --- | ---: | ---: |
| Classical, existing fitted parameters | 0.355450 | not calculated |
| Neural, clean source | 1.167183 | 71.21% |
| Neural, 15% source masking as in training | 0.640622 | 85.22% |
| Neural, another row's source memory | 1.308057 | 67.80% |
| Neural, zero source memory | 1.388453 | 65.60% |
| Neural, distance set to zero | 1.168088 | 71.23% |

The same masking effect occurs on training (0.523419 to 0.298935) and validation
(0.544479 to 0.326933). This identifies a large mismatch between the masked
conditioning used in optimization and clean conditioning used in evaluation.
It does not justify hiding source letters at inference as the final solution.
The shuffled controlled trial separates clean target conditioning from the
auxiliary masked-source reconstruction task.

An exact-copy challenge replaces each target with its supplied source interval,
and sets distance to zero. Accuracy is 88.83% on training sources, 88.57% on
validation sources and 72.98% on test sources. This is a diagnostic of copying,
not the original paired benchmark and not a new claimed test score.

Separate linear classifiers fit 16,384 clean training-source positions and select
their epoch using 16,384 validation positions. Test source-letter accuracy is
94.20% from the raw block-14 MLP features, 75.50% after the learned projection,
and 66.04% after the source Transformers. This measures linear readability; it
does not prove irreversible information loss. Each classifier has 30 shuffled
epochs, standardized features using training statistics only, and a four-letter
output. The auxiliary readout does not update the DNA model or frozen backbone.

Attention inspection on 32 length-sorted sampled rows per fold shows that the
first decoder layer's average-head maximum points to the aligned source base for
64.50% of shared test positions; the second does so for 18.95% (75.40% within
two bases). Attention is distributed and heads can specialize, so these are
supporting diagnostics, not proof of which positions caused each prediction.

The current model is not PEINT with only its alphabet changed. In particular,
PEINT uses its pretrained model's final hidden states, token embeddings, and
language head; this experiment takes an intermediate Evo 2 MLP output, compresses
it from 4,096 to 256 dimensions, and learns its decoder embeddings and output
head from scratch. Source pretraining therefore does not guarantee a strong DNA
copying or evolutionary prediction model. References: [PEINT model source](https://github.com/songlab-cal/peint/blob/cd145ec50e67f4cc526a8d556c3aca05d55012bd/peint/models/_transformer.py)
and [distance embedding](https://github.com/songlab-cal/peint/blob/cd145ec50e67f4cc526a8d556c3aca05d55012bd/peint/models/_transformer_modules.py).

## Controlled trial specification

`config/controlled_trial.yaml` defines three arms, each initialized with exactly
the same stopped best weights and fresh AdamW (learning rate 0.0003, weight decay
0.01, gradient clipping 1). All use batch 16, BF16, seed 17, frozen block 14,
one complete ordinary shuffled epoch, and the same 256 clean validation rows.
They differ only in whether target conditioning is masked, and whether the
auxiliary masked-source reconstruction term is present. Targets, distance,
length metadata, example order and dropout draws are matched.

The shared frozen encoder computes one clean and one freshly masked feature
tensor per batch, reused by the three small trainable models. A guard rejects
any reuse with different source letters or masks. Clean features never replace
masked features. No test evaluation, checkpoint selection, convergence claim,
or full-training launch occurs in this controlled trial. Its 25-minute limit
is a diagnostic budget, not a revised convergence limit for future full runs.

Online W&B was verified by reading back the exact uploaded marker with a fresh
API instance after server visibility lag. Earlier preflight attempts exited
before model fitting; their logs are retained. Initial diagnostics completed in
190.7 seconds including checkpoint loading, inference, and the three classifiers.

## Controlled trial results

All three arms started at exactly 0.5444788764 balanced validation bits/base.
After 638 updates, each arm had seen all 10,195 pairs once, including the final
three-example batch, and 4,930,971 target bases. The same 256 clean validation
rows were scored at the end; no test predictions were made.

| Training arm | Validation bits/base | Base accuracy |
| --- | ---: | ---: |
| Masked target conditioning + reconstruction | 0.538260 | 87.97% |
| Clean target conditioning + separate masked reconstruction | 0.299735 | 93.89% |
| Clean target conditioning only | 0.271113 | 94.65% |
| Existing classical comparator, no refitting | 0.250588 | not calculated |

Keeping reconstruction fixed, clean target conditioning improves loss by
0.238525 bits/base. With clean target conditioning fixed, removing reconstruction
improves it by another 0.028622. Merely continuing the original objective with
shuffling changes loss only from 0.544479 to 0.538260 in this matched trial.
This provides controlled evidence for the conditioning mismatch as a major
problem; sampling alone is not a sufficient remedy.

All losses and gradients were finite; the frozen backbone was unchanged and
received no gradients. Total time was 712.1 seconds (11.87 minutes), including
570.5 seconds of optimization. This is the combined three-arm diagnostic time,
not a single-model epoch or convergence forecast. The saved arm checkpoints are
diagnostic outputs, not replacements for the historical checkpoint or authorized
starting weights for a new convergence run.

The next trial should use ordinary shuffled sampling and clean-source target
prediction. Target-only training is the simplest supported candidate from this
comparison. This recommendation uses validation only, but it is based on one
warm-started epoch and one seed; it is not proof of superior final test scores.
Fresh convergence training should retain the fixed split and evaluate source
copying and distance sensitivity explicitly. The original pilot's decreasing
loss was not sufficient to establish either property.

The prepared shuffled workflow remains guarded against full launch while its
production training objective is reconciled with this diagnosis. Its sampler
is the one actually exercised in this GPU comparison. The controlled-trial code
already implements all three explicitly named objective variants.

Build the written report and verify the completion artifacts with:

```bash
tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-18_ltr10_evo2_diagnosis/scripts/build_report.py
```

Written report: `reports/te_evolution/ltr10_prediction/2026-11-18_evo2_diagnosis.html`.
Detailed receipts: `results/model_diagnosis.json`, `results/data_audit.json`,
`results/controlled_trial/receipt.json`, and `results/completion_audit.json`.
