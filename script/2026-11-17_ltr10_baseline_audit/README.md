# LTR10 classical-baseline comparison audit

Question: do the classical baseline and the current neural checkpoint use the
same test records, target bases, distance/length information, and scoring weights?

Inputs: the frozen nine-primate branch split, original train-fitted classical
scores, and the latest immutable interim neural test snapshot from
`tests/2026-11-17_ltr10_convergence/results/interim_test/`. Input hashes and the
specific snapshot used are recorded in the audit receipt.

Run from the repository root:

```bash
.venv/bin/python tests/2026-11-17_ltr10_baseline_audit/scripts/audit.py
```

The audit checks every shared manifest field, independently reconstructs the
evaluation weights and loss units, reproduces the training-only baseline fitting
sample, and recalculates all classical test scores without refitting. An explicit
enumeration of short insertion/deletion/substitution paths checks the baseline's
probabilities independently of its forward recursion and length formula.

Outputs: `results/audit.json` and `results/pair_comparison.tsv`.

Status: passed in 17.34 seconds, using the neural snapshot after 470,000,697
training bases. All 3,012 directed pairs and 1,428,288 target bases match, including
every shared manifest field, source/target boundaries, distance, and evaluation
weight. All classical negative log probabilities were reproduced exactly (zero
maximum difference). Recomputed balanced losses are 0.3759237354 bits/base for
the classical model and 0.7140808121 for the neural model.

The 256 training-only draws used to fit the two baseline rates were reproduced
exactly; they cover 254 distinct training rows, with no fitted copy IDs in the test
set. Insertion and deletion rates are 0.0794829017 and 0.0795355656 per unit tree
distance, respectively. These are rate coefficients, not percentages of bases.
Independent enumeration checked 1,360 short sequence cases; maximum conditional
probability and normalization error was 1.78e-15. Zero-distance identity and
impossible-length checks passed. Rounding baseline distances to the neural
model's float32 precision changes any pair's score by at most 1.49e-8 bits/base.

Source representation is different: the baseline reads exact letters in the
supplied source interval; the neural model reads pooled Borzoi features of the
full observed source and an interval indicator. In 375 test directions the full
source includes bases outside that interval. The median extra source length is
zero and the maximum is 599 bases. Neither scoring function receives a fixed
internal alignment: the baseline sums possible alignments; the neural model uses
attention. The frozen alignment defines observation boundaries for both, and
provides categories for separate diagnostic summaries.

Both models condition on observed target length. The classical model explicitly
divides its joint sequence probability by the probability of that length; this
reduces its balanced loss by 0.118993 bits/base. The neural model is already a
distribution over fixed-length targets, with known length supplied and no EOS
prediction. Comparing the classical joint likelihood instead would change the
prediction task. The audited loss therefore retains length conditioning.

About 95.02% of scored target bases match the aligned source under the approved
evaluation weights. Exact copying with occasional changes is consequently a
strong comparator. The current neural model's inferior test loss is not explained
by a mismatch in test rows, scored bases, weighting, or numerical precision.
Whether pooled source features are the principal cause requires a separate
controlled model comparison. This audit does not establish a biological
constraint score or an independent neutral mutation model.

Training continues unchanged; this audit does not select checkpoints or fit any
test-set parameters. The only outputs are the audit receipt and comparison table.
