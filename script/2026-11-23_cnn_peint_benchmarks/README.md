# Does the CNN model predict held-out transitions and recover evolutionary distance?

Status: complete. All 3,012 test directions / 1,506 unordered pairs were scored.
The independent arithmetic, population and provenance audit passed. Final
figures use the refined distance estimates. Existing model weights, training
code/configuration, data, tree, and split were unchanged.

The user subsequently requested that Figure 2a include sequence-length changes.
The revised primary panel therefore scores the COMPLETE observed target DNA
and termination, using joint bits/base (lower is better). The original
shared-aligned-position comparison is retained as a diagnostic. This revision
uses the existing saved likelihoods; it requires no further GPU inference.

## Findings

| Benchmark | CNN | Classical comparator |
| --- | ---: | ---: |
| Revised Figure 2a: complete target + termination, joint bits/base, lower is better | 0.353486 | JC69 + indels: 0.467141 |
| Shared aligned bases diagnostic: geometric mean probability, higher is better | 0.794467 | JC69: 0.862393 |
| Distance recovery: Pearson correlation with tree distance | 0.771880 | Aligned JC69 estimate: 0.979931 |
| Distance recovery: Spearman rank correlation | 0.927455 | Aligned JC69 estimate: 0.993418 |
| Distance recovery: mean absolute error | 0.016106 | Aligned JC69 estimate: 0.004820 |

The CNN uses distance and broadly orders pairs by divergence, but it does not
outperform the alignment-informed substitution model in the PEINT-style
shared-base benchmark. The complete-sequence comparison asks a different
question: its classical transducer must sum over possible alignments and model
insertions, deletions and termination. Its poorer score should not be presented
as evidence that the CNN predicts substitutions better.

Replacing every CNN input distance with the training median worsens complete-
sequence joint bits/base from 0.353486 to 0.384133; using zero for every pair
gives 0.450250. These are inference ablations, not separately trained models.
Conditioning CNN base probabilities on an A/C/G/T output changes the shared-
site geometric mean only to 0.794638, so END normalization does not explain the
gap to aligned JC69. Uniform DNA scores 0.25.

All 1,506 pairs enter the distance correlations, including zero-distance pairs.
Restricting to the 1,390 positive-reference-distance pairs gives Pearson
0.762461 and Spearman 0.913809. No estimate hits the search upper bound or
exceeds the training maximum. Tiny inferred distances near zero are below
meaningful numerical resolution; exact-zero counts should not be interpreted
as biological categories. There are 126 identical observed crop pairs, 10 of
which have positive distances in the full-copy tree, so the cropped inputs do
not always uniquely determine the reference distance.

The successful full scoring pass took 196.77 seconds on an RTX 5090. Refining
all distance estimates from their saved global brackets took another 49.44
seconds. These exclude earlier numerical diagnostics, preparation and plotting.
Peak allocated GPU memory during the successful main run was 2,108.82 MiB.

Outputs:

- `figures/cnn_figure2ab_complete_sequence.png` and `.pdf`: revised primary figure.
- `figures/figure2a_complete_sequence.png` and `.pdf`: revised panel a alone.
- `figures/figure2b_distance_likelihood.png` and `.pdf`: example distance curves.
- `figures/figure2b_distance_recovery.png` and `.pdf`: all-pair distance recovery.
- `figures/complete_sequence_comparison.png` and `.pdf`: whole-sequence score
  with the additional fixed-distance control, also in joint bits/base.
- `figures/shared_aligned_site_diagnostic.png` and `.pdf`: original panel-a task.
- `figures/cnn_peint_figure2ab.png` and `.pdf`: original shared-site version,
  explicitly labeled as a diagnostic.
- `figures/distance_recovery_log_axes.png` and `.pdf`: low-distance detail.
- `results/observed_scores.tsv`: every original directed example and scores.
- `results/refined_distance_estimates.tsv`: final estimates, one per cherry.
- `results/distance_curves.npz`: original common-grid likelihood curves.
- `results/figure2a_complete_sequence_bins.tsv`: revised primary panel values,
  counts, summed joint log probabilities and descriptive bootstrap intervals.
- `results/summary.json`, `receipt.json`, `refinement_receipt.json`, `audit.json`:
  numerical results, configuration/provenance, runtime and verification.

This exploration adapts PEINT Figure 2a and 2b to the frozen CNN-based LTR10
model. It does not train or change the model, dataset, tree, split, or any
previous analysis. All new outputs stay in this directory.

Inputs: validation-selected evolution checkpoint at epoch 37 and its actual
pretraining checkpoint, the original 3,012 directed test rows (1,506 unordered
cherries), their frozen whole-cohort alignment, and the existing train-fitted
JC69 plus indel baseline. Paths and numerical choices are in
`config/benchmark.yaml`. The revised figure definition is separately recorded
in `config/figure.yaml`; the inference configuration remains unchanged.

PEINT reference: https://pmc.ncbi.nlm.nih.gov/articles/PMC12934657/
Upstream implementation checked on 2026-11-23:
- https://github.com/songlab-cal/peint-paper/blob/main/figures/figure2_ll_eval_esmc.py
- https://github.com/songlab-cal/peint/blob/main/peint/time_mle/t_mle.py

## Revised Figure 2a: complete variable-length targets

For the CNN, the probability is

`P(y, END | x, d) = [product over j of P(y_j | x, d, y_<j)] * P(END | x, d, y)`.

Every observed target base contributes, including inserted bases. END contributes
the probability of stopping at the observed boundary. Deletions are handled
implicitly by the model's probability of the shorter target; there is no
supplied alignment or list of deletion events. END refers to the end of the
observed segment, which need not be a full biological LTR.

The existing classical comparator is the normalized JC69-plus-indel transducer.
Its joint probability sums over possible alignments and already includes
termination. We use its frozen train-fitted parameters and its existing joint
test scores, without adding an extra END penalty or dividing by a target-length
probability. Pure aligned JC69 and the constant 0.25 DNA reference do not define
this variable-length comparison and remain in the shared-site diagnostic.

For each distance bin, the plotted value is

`joint bits/base = -sum_r log2 P(y_r, END | x_r, d_r) / sum_r length(y_r)`.

The denominator only standardizes reporting after scoring; it does NOT supply
the target length to either model or condition its likelihood on that length.
Both comparators score the same 3,012 directed examples and 1,428,288 target DNA
bases. No END tokens enter the denominator. The reported probability therefore
includes both sequence identity and observed length, rather than testing length
alone. Panel b is unchanged because its objective already includes complete
target sequences and termination in both directions.

## Original shared-position diagnostic

The original panel a uses the same alignment columns for every model: both source and target
must contain a known base within their already-frozen observed intervals.
It reports `exp(total log probability / number of scored bases)`, a geometric
mean. CNN predictions use the observed TARGET's own prefix, clean source DNA,
and native A/C/G/T/END normalization. END and gaps are not scored in this
shared-position panel. Classical comparators are DNA JC69 and uniform DNA
(0.25); protein WAG/LG are not applicable. A four-letter-conditioned CNN score
is saved as a normalization sensitivity check. This original diagnostic is
preserved separately from the revised complete-sequence panel.

## Panel b and evaluation population

Panel b maximizes `log P(y,END | x,d) + log P(x,END | y,d)` by varying only d.
This follows the released PEINT estimator's sum of sequence NLLs; the paper's
caption writes a sum of probabilities, which is a different objective. Both
directions count together as ONE cherry. Source features are cached, and
neither reference distance nor alignment is provided to the neural estimator.
The search starts with zero and 129 common logarithmic grid points from 1e-6
through 1.29506683, twice the TRAINING maximum. The main pass makes two local
grid refinements. A subsequent numerical audit identified one sharply peaked
pair whose initial estimate had 0.01548 higher NLL than its reference distance;
`scripts/refine.py` therefore refines ALL pairs with four rounds of nine points
from the same saved global brackets. It never seeds from the tree distance.
The final largest excess over reference-distance NLL is 2.13e-7. Maximum
distance change from the first pass is 0.001393; median change is 1.81e-5.
Boundary estimates and values beyond the training range are retained and
reported. A denser global-grid audit checks a fixed panel chosen before scores.
No gradient update, optimizer, generation, or checkpoint selection is used.

Important scope: this is a single LTR10 branch holdout, not PEINT's additional
unseen-family evaluation. 3,008 of 3,012 test source rows are LTR10F. Distances
come from the existing inferred tree, not known elapsed time. The tree was
constructed from the full cohort before splitting; recovering these distances
tests consistency with that tree's scale, not independent phylogenetic truth.
No equal-species or equal-group weights enter these PEINT-style benchmarks.
Any cherry-bootstrap intervals are descriptive, because cherries can still
share evolutionary history.

Panel-a bands are pointwise 95% intervals from 2,000 resamples of unordered
cherries. Each bin uses total joint bits divided by total target DNA bases in
the revised panel (geometric mean probability in the original diagnostic);
directions stay together
when resampling. The one distance bin containing a single pair is retained as
a labeled hollow marker rather than joined into a population curve. Full bin
counts are in `results/figure2a_complete_sequence_bins.tsv` and
`results/figure2a_shared_site_bins.tsv`. Distance bins are fixed
doubling intervals anchored to the pre-existing training median. No binning
uses model outcomes. Panel-b example pairs were selected by the 25th, 50th and
90th percentiles of reference distance before scoring, not by agreement with
the model. Their curves display relative FULL bidirectional likelihood, with
the actually evaluated refined maximum and reference point included; this is
an explicit display adaptation from PEINT's per-site likelihood illustration.

## Numerical validation

The main pass used float32 without TF32. The longest test intervals showed
batch-shape sensitivity in float32, so batches exceeding the training maximum
sequence length (804 bases) were evaluated in float64: 20 directions in total.
No test pairs were dropped. Cached and ordinary forward calculations agreed
exactly in the checked batches; double-precision long-fragment batch/single
differences were below 8e-15 in probability. The checked float32 batch agreed
with a float64 reference within 5e-7 in probability and 1.4e-6 in sequence NLL.
A 513-point positive-distance scan checked a prespecified 16-pair panel before
the final refinement. Its largest NLL improvement over the initial estimates
was 0.00535 nats. All initial and refined estimates and checks remain recorded.

`scripts/precision_check.py` and `results/precision_check.json` isolate the
initial long-fragment issue. The initial diagnostic folders/logs are retained
for provenance and are not read by the final figures. The new analysis uses
Python 3.12.13, PyTorch 2.7.1+cu128 and NumPy 2.5.5; exact model/data/code hashes
are in the receipts. The previous bfloat16 test report was 0.353705 joint bpb;
the present higher-precision rescore is 0.353486 with the same epoch-37 weights.

Commands, run from the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-23_cnn_peint_benchmarks/scripts/benchmark.py --pilot
PYTHONDONTWRITEBYTECODE=1 tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-23_cnn_peint_benchmarks/scripts/benchmark.py
PYTHONDONTWRITEBYTECODE=1 tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-23_cnn_peint_benchmarks/scripts/refine.py
MPLCONFIGDIR=/tmp/cnn_peint_matplotlib PYTHONDONTWRITEBYTECODE=1 tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-23_cnn_peint_benchmarks/scripts/plot.py
PYTHONDONTWRITEBYTECODE=1 tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-23_cnn_peint_benchmarks/scripts/audit.py
```
