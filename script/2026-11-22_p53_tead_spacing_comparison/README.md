# Original p53–TEAD +80–85 bp feature versus other spacing features

Status: **completed exploratory pilot, 2026-11-22**. The requested controls are
other spacing patterns, not p53 removal. This analysis uses natural source DNA
and its own fixed reference, with no observed paired target, source edits,
generation, or model training.

## Question and definitions

Does the original feature U00832 retain greater local model support as
evolutionary distance increases than (1) the same TEAD motif at another native
separation from p53, and (2) a different partner motif relative to p53?

The focal feature is the **19-base** `TEAD1.H14CORE.2.S.C` model, direct relative
to p53, at inclusive signed center spacing **+80–85 bp**. This is the original
catalogued feature, not the 13-base TEAD model used in the preceding pilot.
Reuse the frozen p53 threshold >1.01961 and TEAD19 threshold >0. The TEAD19
cutoff is the historical positive-score convention; the raw HOCOMOCO 0.001
cutoff was −0.38259. Definitions come from
`src/te_evolution/ltr10c_evolution/config/frozen_grammar/`.

Comparators, chosen before inspecting these model predictions:

- Native TEAD19 at **+63 bp**, with no footprint overlap with the focal TEAD.
- **ZNF516 +198–204 bp**, feature U01579, direct, using the **10-base**
  `ZN516.H14CORE.0.S.C` model and its frozen threshold >3.46586.
- The catalogued TEAD19 **+89–93 bp**, U00833, as an overlap diagnostic. It
  shares ten bases with the focal TEAD in this cohort, so it is not an
  independent physical-site control.

Each comparison uses the same source and same fixed p53 anchor. These are
biological comparison features; they are not established neutral negatives.

## Cohorts and dependence

All sources are LTR10C and retain their original model-input crops. Selection
uses motif annotations and exposure metadata only, never neural predictions.

The main cohort comprises **all 28 validation source strings** carrying focal
TEAD, overlapping TEAD and ZNF516 around the same p53 anchor, with no exact or
reverse-complement match to any training source/target crop. They span all nine
species but only **seven related-sequence groups**; nineteen sources belong to
one group. Absence of an exact DNA match does not establish phylogenetic
independence. This is a validation cohort, not a final held-out test cohort;
the current test split contains no qualifying focal cases.

The native +63 comparison has **two training sources from one gorilla group**,
both comparing focal spacing85 to spacing63. Their loci are approximately
5.2 kb apart. They are an illustrative closely related context, not independent
replication. Twenty-three further scanned source strings were excluded because
their +63 and focal TEAD footprints overlapped by one or two bases. Exact 59 bp
examples around the same focal p53 were absent from the screened source cohort.

Thirty unique source strings/copy IDs enter inference. Selection, duplicate
exclusions, motif geometry, exposure audits and original row provenance are in
`results/panel_receipt.json`, `source_manifest.jsonl` and `source_features.tsv`.

## Calculation and primary comparison

For each source x and five fixed distances, compute

```text
q_i(b;d) = P_model(Y_i=b | x,d,Y_<i=x_<i).
B_m(d) = -mean over motif positions i of log2 q_i(x_i;d).
Delta B_m(d) = B_m(d) - B_m(d_lowest).
Focal advantage(d) = Delta B_comparator(d) - Delta B_focal(d).
```

Positive focal advantage means the original focal DNA letters lose less model
support than the comparison letters. Negative favors the comparator. Five-way
A/C/G/T/END probabilities are retained, without DNA-only renormalization for
this likelihood score. Bits per base provides common units across TEAD19 and
ZNF51610; it does not make different words, GC composition or motif degeneracy
identical. The lowest distance is positive, not a zero-time/identity limit.

The primary readout differs from the previous raw-PWM-only pilot because raw
PWM scales cannot be compared across different TF models. As a complementary
readout, the same TEAD PWM's probability-weighted support is compared between
TEAD spacings only. Its four-letter probabilities are normalized conditional
on the next token being DNA. No cross-TF comparison of raw PWM scores is made.

The distance grid remains fixed at 0.0018872799, 0.00568609525, 0.015437859,
0.04262823075 and 0.11871146. The original source/reference geometry never
changes. Consequently, this measures local support for motif letters at
existing spacings; **it does not estimate spacer-length survival** or prove
selection for a spacing optimum. Actual gap-retention evidence would require
observed comparative gap/indel states or probabilities over alternative gap
outcomes.

Within-source contrasts are first averaged within each recorded related group;
then groups receive equal weight. Descriptive pointwise intervals resample
groups 5,000 times with seed17. Seven groups provide limited uncertainty
information; there are no p-values, simultaneous bands or formal proof claims.
No interval is provided for the single-group native +63 bp comparison.

Same-source comparisons control whole-sequence background, length, species,
p53 anchor and distance. They do not fully control motif word/strength, local
GC/CpG, target position or the preceding decoder context. Those quantities are
recorded in `feature_curves.tsv`; score differences must not be attributed
solely to spacing.

## Results

At the largest distance, the equal-group mean increases in prediction loss are:

| Comparison | Focal DeltaB | Comparator DeltaB | Focal advantage | Descriptive 95% group interval |
| --- | ---: | ---: | ---: | --- |
| TEAD +63 | 0.21547 | 0.05249 | −0.16297 | Not estimated: one group |
| ZNF516 +198–204 | 0.23929 | 0.12575 | −0.11354 | −0.28008 to +0.03208 |
| Overlapping TEAD +89–93 | 0.23929 | 0.22806 | −0.01123 | −0.15775 to +0.15726 |

Values are bits/base increases relative to the lowest evaluated distance.
The two native +63 bp sources favor the comparator, with no independent replication.
Only two of seven validation group means favor focal TEAD over ZNF516 at the
largest distance; three of seven favor it over the overlapping TEAD. Both
validation comparison intervals include zero at every nonzero contrast
distance. Thus **this pilot does not demonstrate preferential preservation of
the focal +80–85 bp feature**.

The same-PWM secondary readout also fails to favor the focal spacing: its
largest-distance support loss exceeds the +63 control by 5.9478 PWM-score units
in the one group, and exceeds overlapping TEAD by 1.4104 units averaged equally
over seven groups. Starting motif strengths differ, so this remains a
complementary conditional readout rather than a calibrated retention test.

## Execution, checks and outputs

The unchanged epoch-37 CNN evolution checkpoint is loaded with strict
checkpoint/configuration/code/dataset provenance checks. PyTorch float64,
math attention, no random masking/dropout/TF32. Each source encoding is reused
across five distances; complete source-position probabilities are saved.

All **150 source/distance evaluations** completed on the RTX5090. Summed
source scoring and full-forward check time was **2.51 seconds**, excluding
model loading, CPU selection and plotting. Peak allocated GPU memory was
143.02 MiB. Each source was checked against ordinary full-model inference at
both distance extremes. Selection independently checked 118 motif witnesses;
plotting reconstructed every saved feature likelihood and PWM score directly
from the five-way probabilities.

- `figures/spacing_support_comparison.png`: primary common-unit feature curves.
- `figures/spacing_paired_advantage.png`: within-source focal advantages,
  related-group curves and descriptive uncertainty.
- `figures/spacing_same_pwm_secondary.png`: within-TEAD PWM support loss.

Each figure has a PDF. Raw probabilities and metadata are in `results/maps/`;
`feature_curves.tsv` contains all 440 feature/distance readouts;
`plot_source_contrasts.tsv` contains paired contrasts. `plot_summary.json`
contains aggregation definitions, group counts, findings and hashes.
`inference_summary.json` records model/source/configuration provenance and
numerical checks. The independent review is recorded separately.

Reproduce from repository root:

```bash
tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-22_p53_tead_spacing_comparison/scripts/prepare_panel.py
tests/2026-11-17_ltr10_evo2/.venv/bin/python -u tests/2026-11-22_p53_tead_spacing_comparison/scripts/run_pilot.py
tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-22_p53_tead_spacing_comparison/scripts/plot_results.py
```

Parameters: `config/pilot.yaml`. Python 3.12.13, Torch 2.7.1+cu128, NumPy 2.5.5,
Matplotlib 3.11.2. Code, exact source strings and features, frozen motif models,
model checkpoint, inputs and output arrays have recorded hashes.
