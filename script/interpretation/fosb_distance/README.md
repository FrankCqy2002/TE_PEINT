# FOSB +34–38 bp relative to p53: all-source distance response

Question: how does the frozen evolution model's support for the current
p53–FOSB spacing feature change with evolutionary distance across all available
matching source sequences? The user proposed FOSB as a possible positive case;
selection and comparators are defined without inspecting model predictions.

Status: preparation, GPU inference and aggregation complete, 22 November 2026.

## Inputs and selection

Current feature **C00088** is `FOSB.H14CORE.1.M.C`, width **11 bases**, same
orientation as p53, at inclusive signed center offsets **+34…+38 bp**. The
partner score must exceed **4.892665**. The FOSB matrix and threshold match
the current November 22 human spacing catalogue exactly. The p53 anchor uses
the unchanged previous evolution-pilot `P53.H14CORE.0.P.B` threshold
**>1.01961**, width 21. This p53 eligibility convention differs from the human
atlas's original anchor selection; the human count of 66 is not the input count
for this cross-primate analysis.

- Model: unchanged epoch 37 validation-selected CNN evolution checkpoint under
  `../2026-11-19_ltr10_cnn_pretraining/results/convergence/evolution/best.pt`.
- Dataset: `../../data/ltr10_evolution/processed/2026-11-16_no_alt/copies.jsonl`.
- Original source crops and metadata:
  `../../data/ltr10_evolution/processed/2026-11-16_branch_split/{train,validation,test}_pairs.tsv`.
- Current feature catalogue:
  `../../src/motif_grammar/spacing/2026-11-22_renormalized_mask_smoothing/results/features/unified_features.tsv`.
- Frozen scoring matrices:
  `../../src/te_evolution/ltr10c_evolution/config/frozen_grammar/motif_models.json`.

All 15,006 source rows are screened across every fold and subfamily. **2,223
source copies qualify**, corresponding to **2,120 exact-DNA-distinct inputs**,
**2,122 p53–FOSB site pairs**, **238 related groups**, and all nine species.
Two inputs have two qualifying anchors; every qualifying site is retained.
There are 2,090 unique LTR10C strings, 19 LTR10A, 6 LTR10B1, 3 LTR10E and 2 LTR10F.
Source lengths are 204–638 bases. Focal offsets are 36 (2,005 sites), 35 (47), 37 (28),
34 (21) and 38 (21). All focal sites are on the native source's plus strand.

Each exact source string is scored once, preserving every source row, copyID,
species, fold and related-group assignment. RC-equivalent strings would retain
their distinct native causal orientation for inference and be linked for
aggregation; none occur among this selected panel. Related groups connected by
exact/RC source DNA are joined across all frozen source rows before forming
exposure strata. No selected groups need merging here. The largest group has
1,155 unique inputs, making sequence-count weighting materially different from
equal-group weighting.

All 15,474 complete curated annotation records were separately scanned for an
eligibility audit: 2,277 carry the feature. Of these, 27 lose it in the existing
model crop and 27 have no model source pair. Those 54 records are listed in
`results/full_copy_fosb_audit.tsv`; inference preserves the original source-crop
convention instead of adding a separate full-annotation inference population.

Exposure is audited against **both source and target training strings**, including
reverse complements. There are 2,077 training-exposed unique inputs, 41 validation
inputs without an exact/RC training match, and 2 unmatched test inputs. The latter
two are LTR10F. The 41 validation inputs span 13 related groups, 10 of which also
occur in the training-exposed population. These are exposure diagnostics, not
independent phylogenetic holdouts or a newly established test benchmark.

## Calculation

The unmodified source x also provides the decoder prefix:

```text
q_i(b; d) = P_model(Y_i=b | source=x, distance=d, Y_<i=x_<i)
B_m(d) = -mean_{i in motif m} log2 q_i(x_i; d)
Delta B_m(d) = B_m(d) - B_m(d_lowest)
S_m(d) = sum_{i,b in ACGT} PWM_m(i,b) q_i(b;d) / sum_{c in ACGT} q_i(c;d)
```

Smaller DeltaB means less loss of support for the original motif letters.
S is a complementary probability-weighted PWM score; larger loss
`S(d_lowest)-S(d)` means weaker expected motif compatibility. B retains the
original five-way A/C/G/T/END probabilities; S conditions each next token on
being DNA. END probabilities are reported separately. Raw PWM scores are only
compared between sites scored with the same FOSB matrix.

Distances are fixed before scoring at 0.0018872799, 0.00568609525, 0.015437859,
0.04262823075 and 0.11871146, the same grid as the preceding pilots. Their units
are estimated substitutions per base, not calendar time. The lowest point is
positive and is not a zero-time identity limit.

This evaluates local conditional predictions under a fixed original prefix.
It does not generate descendant sequences, marginalize over mutated preceding
bases, or estimate the probability that a motif or spacing survives evolution.
The p53 sequence is present in the source; it is not experimentally perturbed
or clamped as an evolved descendant. No training is performed.

## Comparators and aggregation

Every qualifying focal source is retained even if neither comparator exists.
Optional comparisons use the same source, same p53 anchor and same distance:

1. **Other native FOSB spacings:** same-orientation FOSB hits within −250…+250,
   outside +34…+38, with footprints disjoint from p53 and every focal FOSB at that
   anchor. There are 65 sources with 67 such hits. This is a heterogeneous pool of
   spacings, not one alternative spacing feature or a proven neutral control.
2. **Current TEAD19 +80…+84:** C00445, same orientation around the same p53,
   nonoverlapping focal FOSB. There are 1,872 qualifying sources. Compare per-base
   original-letter loss changes, not raw FOSB versus TEAD PWM scores.

For the primary aggregate, average focal sites within each unique source,
then sources within each related group, then give the groups equal weight.
For comparisons, first form focal/control means within an anchor, then source,
then group. Positive `DeltaB_control-DeltaB_focal` favors FOSB at +34…+38.
Intervals use 5,000 pointwise related-group bootstrap draws, seed 17, and are
descriptive rather than a calibrated selection test. Exposure, species,
subfamily and fold are shown as diagnostics. Native source-word strength,
local sequence context, target position and edge distance remain potential
explanations for differences between natural motif sites.

## Results

The focal FOSB sites show increasing loss of model support with distance.
Across all 2,120 unique sources, with equal weight for 238 related groups:

| Distance | Increase in original-letter loss (bits/base) |
| ---: | ---: |
| 0.00188728 | 0 (reference point) |
| 0.00568610 | 0.003482 |
| 0.01543786 | 0.018457 |
| 0.04262823 | 0.059582 |
| 0.11871146 | 0.204437 |

At the largest distance, the descriptive 95% group interval is
[0.17966, 0.23014]. Equal weighting of species after equal weighting of groups
within each species gives 0.18922. The 43 sources without an exact/RC training
match give 0.15503 across 15 groups; they comprise 41 validation and two test
inputs and are not independent of the training phylogeny.

Within-source comparisons at the largest distance are:

| Comparator | Sources / groups | Focal DeltaB | Comparator DeltaB | Focal advantage and descriptive 95% interval |
| --- | ---: | ---: | ---: | --- |
| Native FOSB at other spacings | 65 / 23 | 0.286248 | 0.454116 | **+0.167868 [0.003488, 0.327428]** |
| TEAD19 +80…+84 | 1,872 / 191 | 0.180472 | 0.209030 | +0.028558 [−0.006606, 0.062627] |

Each row compares exactly the same sources and anchors for focal and comparator.
Its focal value therefore differs from the all-source mean. Positive advantage
favors FOSB at +34…+38. Fourteen of 23 group means favor focal FOSB over the
other-spacing FOSB pool; 96 of 191 favor it over TEAD. The first comparison is
encouraging model-based evidence, while the TEAD difference is inconclusive.
Intervals are pointwise exploratory summaries, not multiplicity-adjusted tests.

The same-FOSB PWM readout agrees in direction: focal support loss is 3.47382
versus 6.71942 for other spacings, a difference of 3.24560 PWM units with
descriptive interval [0.58060, 5.77525]. Those units are specific to this PWM
and do not measure a motif-survival probability.

Important qualifications for the apparently favorable FOSB comparison:

- **64 of the 65 sources are training-exposed.** Only one belongs to the
  no-exact-training-match validation set; this is not an independent validation
  of preferential preservation.
- Comparator spacings span −227…+247 bp and are pooled as an exploratory control.
  Initial source PWM strength differs (focal 6.258 versus comparator 5.723 by
  equal-group averaging), as does GC composition. Same-source matching does
  not isolate spacing from motif-word and local-context differences.
- In one source, `fosb_01560`, an off-spacing control for one p53 anchor is
  itself a focal FOSB for another p53 anchor. Excluding that source preserves
  the positive effect: +0.16375 bits/base. The primary cohort remains unchanged.
- Maximum END probability in this same-FOSB comparison is 0.000212618 for focal
  and 0.000206123 for controls. Its maximum per-position contribution to loss
  is approximately 0.000307 bits/base, far smaller than the observed contrast.
- No p53 removal, relocation of identical motif words, evolutionary sampling,
  or spacer-length changes were performed. Thus the result supports a learned
  difference between these native contexts, not a demonstrated causal spacing
  effect or biological selection.

Figures: [all-source aggregate](../../../results/interpretation/fosb_distance/figures/fosb_distance_aggregate.png),
[within-source comparisons](../../../results/interpretation/fosb_distance/figures/fosb_matched_controls.png), and
[motif-position probabilities](../../../results/interpretation/fosb_distance/figures/fosb_position_support.png), each also PDF.
Complete per-source/group curves, comparison covariates, spacing distributions,
exposure diagnostics and sensitivities are saved under `results/plot_*`.

## Reproduction and outputs

Run from the repository root. Preparation/plotting use the repository environment;
GPU inference uses the unchanged evolution-model environment.

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python tests/2026-11-22_p53_fosb_distance/scripts/prepare_panel.py
tests/2026-11-17_ltr10_evo2/.venv/bin/python -u tests/2026-11-22_p53_fosb_distance/scripts/run_inference.py
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python tests/2026-11-22_p53_fosb_distance/scripts/plot_results.py
```

- `config/pilot.yaml`: selection, distance, inference, controls and aggregation.
- `results/source_manifest.jsonl`, `sources.fa`, `source_features.tsv`,
  `source_provenance.tsv`: every selected input, motif site and duplicate provenance.
- `results/selection_receipt.json`, `full_copy_fosb_audit.tsv`: counts and input hashes.
- `results/maps/`: five-way full-source probabilities at every distance plus metadata.
- `results/feature_curves.tsv`: each motif site's scores and sequence/edge diagnostics.
- `results/inference_summary.json`: checkpoint/data hashes, runtime and numerical checks.
- `results/plot_*`: independently reconstructed readouts, aggregation and plot data.
- `figures/`: PNG/PDF summaries and motif-position readouts.

Inference uses the RTX 5090, float64, math attention, no TF32, dropout or masking.
Each unique source is encoded once and reused across all five distances. Every
source is compared with an ordinary full forward pass at the smallest and
largest distances. Existing dataset and trained-model provenance are checked
before scoring, and dataset hashes are rechecked at completion. Each completed
source is resumable only when all model/panel/config/script fingerprints match.

All **10,600 source/distance evaluations** completed in **154.09 seconds**
(152.63 seconds summed source scoring/checks), with peak allocated GPU memory
134.31 MiB. Maximum cached-versus-full probability discrepancy was
1.11e-16. Plotting reconstructed all 20,305 feature/distance rows from the saved
probabilities; maximum engine/plot metric discrepancy was 4.44e-16. The three
figures were visually inspected. Preparation/plotting used Python 3.13.12;
inference used Python 3.12.13 and PyTorch 2.7.1+cu128. Full versions and hashes
are in the corresponding receipts.

The independent audit passed and is recorded in
[independent_review.json](../../../results/interpretation/fosb_distance/independent_review.json). It checked the full
eligible sequence set and exposure provenance, all 2,120 maps, 5,842,980
probability rows, 4,061 motif instances, 20,305 feature/distance readouts,
9,685 primary source contrasts and 4,266 file hashes. Group means and bootstrap
intervals were independently reconstructed. No blocking issues remain.
