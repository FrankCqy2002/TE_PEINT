# Source-only p53–TEAD distance pilot

Status: **completed, 2026-11-22**. This exploratory pilot asks whether the trained
model's local TEAD base preferences change with evolutionary distance, and
whether source-p53 substitutions affect those preferences. It does not generate
sequences or estimate full-motif survival probabilities.

## Inputs and source selection

The unchanged epoch-37 evolution checkpoint and pretrained components come from
`tests/2026-11-19_ltr10_cnn_pretraining/`. The original provenance-checking loader
verifies its configuration, training source code, checkpoint and frozen dataset
hashes. No training or original analysis files were modified.

The panel contains **24 unique natural source strings/copy IDs**, eight from
each frozen fold. Sources retain their existing model-input crop, TE orientation
and observed length (376–607 bp). No paired target, pair distance, alignment or
tree is used to select sources or supply model reference DNA. Training target
crops are read only to audit exact/reverse-complement training exposure.

Every source contains nonoverlapping matches to the existing 21-bp p53 model
`P53.H14CORE.0.P.B` (score >1.01961) and 13-bp TEAD1 model
`TEAD1.H14CORE.0.PSM.A` (score >3.52601). These are predicted motif matches, not
experimental binding measurements. Choose the strongest source p53 hit that
allows a nonoverlapping TEAD hit, then select a focal TEAD hit uniformly using
a deterministic DNA-hash-derived seed17 draw before model inference.

Selection balances signed spacing ranks within each fold, includes two rare
eligible LTR10F training sources, and avoids duplicate DNA/copy IDs across the
panel. All eight selected validation sources and all eight test sources lack
exact or reverse-complement matches to any training source or target crop.
This does not establish independence from related sequences. Spacing ranges
from −267 to +275 bp; signed spacing follows p53 orientation, whereas decoder
order always follows the original TE-oriented sequence. p53 precedes TEAD in
the reference for nine sources and follows it for fifteen.

Eight species are represented. Training sources span LTR10A/B1/B2/C/E/F,
validation B1/B2/C/D/E, and all eight test sources are LTR10F. Fold curves must
not be interpreted as controlled comparisons of identical sequence backgrounds.
Only three eligible unique F training source strings exist in the source-only
inventory; the p53/F context has limited training support.

Full selection counts, thresholds, exclusions, exposure checks and hashes:
`results/panel_receipt.json`. Exact inputs: `results/source_manifest.jsonl` and
`results/source_panel.tsv`.

## Fixed-reference calculation

At native TEAD position i, the calculation is

```text
q_i(b; z,d) = P_model(Y_i=b | source=z, distance=d,
                     preceding target DNA=ORIGINAL x[:i])
```

For the intact condition z=x. For a source substitution, z differs at one base,
but the decoder reference remains the original, unmodified x. No mutations
accumulate in that reference. This is a local fixed-context response, not a
sampled evolutionary trajectory and not a marginal distribution over future
motif sequences. p53 information may remain in the target prefix when p53
precedes TEAD, even after source-p53 perturbation.

The five distances are 0.0018872799, 0.00568609525, 0.015437859, 0.04262823075,
and 0.11871146. They retain the grid proposed before this source-only pilot,
derived from 5/25/50/75/95 percentiles of 4,542 motif-eligible positive training
rows. They are evolutionary distances, not years; support in the overall
training distribution does not establish dense support for the sparse F context.
The first distance is positive, not an identity/zero-time limit.

The model predicts A/C/G/T/END. The primary readout is the sum of the frozen
TEAD PWM weights times the four DNA probabilities, normalized per position by
their A/C/G/T sum. This is **local probability-weighted TEAD support**. It is not
a probability, and the raw-sequence motif threshold is not applied to this soft
score. Reverse-strand motifs reverse/complement the readout only, never the
model input or its causal order.

We separately save END probabilities and the original observed TEAD word's
bits per base calculated from the unnormalized five-way probabilities.

## Source controls and efficient inference

For every source, enumerate all 63 single-base changes in the 21-bp p53
footprint. Compute the p53 PWM change directly from the altered PWM cell.
The primary perturbation group contains changes with negative p53 score change;
the complementary group contains neutral/increasing changes. Lowering a PWM
score is not necessarily destroying the motif, and these groups are not matched
for altered position or base identity.

For ten sources, a 21-bp window mirrored across the focal TEAD center is inside
the observed crop and overlaps no detected p53 or TEAD motif. Enumerate its 63
single-base changes as a descriptive control. Fourteen controls are missing
(eleven out of bounds, two overlapping p53, one overlapping TEAD); they are
never replaced by zero effects. Mirror controls preserve absolute separation
but change side and need not match nucleotide composition. Comparisons of
p53 and control effects use exactly the same control-eligible sources: five
training, three validation, two test.

Inference is PyTorch float64, math attention, batch16, dropout/masking off,
TF32 off, on the RTX5090. Cache each source-variant encoding once across all
five distances. Feed only the original target prefix needed to reach the last
TEAD position and apply the positionwise output head only to its 13 positions.
Full-forward comparisons verify that these shortcuts preserve the probabilities.

There are **10,830 source-variant/distance evaluations**: 120 intact-reference,
7,560 source-p53 substitutions, and 3,150 mirror-control substitutions. Summed
source scoring/check time was **51.41 seconds**. The first two sources were a
14.16-second timing check; the full command reused their hash-verified maps and
took 37.30 seconds. These timings exclude initial model loading, selection and
plotting. The full invocation peaked at 1,031.08 MiB allocated GPU memory.

## Pilot findings

TEAD support at the largest distance is lower than at the smallest distance
for **23/24 sources**: 7/8 training, 8/8 validation, and 8/8 test. Median changes
in local PWM-score units are −2.109, −1.193 and −3.859, respectively. These
source-specific changes do not establish a motif-survival rate or an optimal
p53–TEAD spacing. The one increasing source is training source_004, LTR10B2,
at +27 bp relative to p53.

p53 perturbation effects are much smaller and mixed in sign. Define their sign
as intact-source support minus mean substituted-source support. At the largest
distance, median effects of p53-score-lowering substitutions are −0.00187
(training), −0.00949 (validation), and −0.00469 (test). Negative means that the
substituted sources slightly increase the TEAD readout in this fixed context.
The ten mirror-control comparisons do not show a consistent positive excess
for p53 perturbation. This pilot therefore does **not** establish that p53
preferentially maintains TEAD at a particular spacing.

The largest END probability anywhere in the saved focal predictions is
7.67e-5, so a large termination signal is not driving the DNA-normalized readout.
Test/F curves differ from development curves in sequence background and model
exposure as well as spacing; the small panel does not separate those effects.

## Figures and outputs

- `figures/source_distance_overview.png`: local TEAD support and source
  perturbation curves, separated by fold, with individual sources shown.
- `figures/source_distance_heatmap.png`: per-source changes from the smallest
  distance, ordered by physical spacing within folds. No row normalization.
- `figures/paired_mirror_controls.png`: compare p53 and mirrored perturbations
  using the same control-eligible source subsets.
- `figures/tead_base_probabilities.png`: individual A/C/G/T position readouts
  for the first preselected source in each fold.
- `figures/end_diagnostics.png` and `figures/observed_word_bpb.png`: separate
  termination and exact-word probability diagnostics.

All figures also have PDFs. `results/maps/` contains each source's metadata and
NPZ arrays: five-way focal probabilities, distances, source substitutions,
p53-score changes, soft motif scores, word bpb and END diagnostics.
`results/curves.tsv`, plot-generated tables and `results/plot_summary.json`
provide derived readouts. `results/inference_summary.json` contains the model,
data and analysis provenance plus numerical checks and measured runtime.

## Validation and reproduction

Seven independent CPU tests cover both motif strands, one-hot recovery of the
frozen motif score, high-END normalization, invalid probabilities, exact
single-base mutation construction/PWM changes, causal-prefix indexing, and
the actual scoring loop's unchanged reference and cache reuse.

Every real source passed cached/truncated/head-sliced versus full-model
comparisons at both distance extremes, plus padding, future-target causality
and production-batch/singleton checks. The maximum observed probability
discrepancy was **4.17e-15**. Plotting independently reconstructs all saved motif
scores from the original probabilities. The original model and frozen data
hashes are checked before/after inference.

From repository root:

```bash
tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-22_p53_tead_source_distance/scripts/prepare_panel.py
tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-22_p53_tead_source_distance/scripts/check_pilot.py
tests/2026-11-17_ltr10_evo2/.venv/bin/python -u tests/2026-11-22_p53_tead_source_distance/scripts/run_pilot.py --limit 2
tests/2026-11-17_ltr10_evo2/.venv/bin/python -u tests/2026-11-22_p53_tead_source_distance/scripts/run_pilot.py
tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-22_p53_tead_source_distance/scripts/plot_results.py
```

Parameters are in `config/pilot.yaml`; selection CLI defaults use seed17 and
eight sources per fold. Python3.12.13, Torch2.7.1+cu128, NumPy2.5.5,
Matplotlib3.11.2. Saved files are reusable only when their input, code,
configuration, motif and checkpoint fingerprints match.
