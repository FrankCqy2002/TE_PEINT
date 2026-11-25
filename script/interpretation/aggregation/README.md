# Exploratory pilot: aggregate p53-centered evolutionary-model sensitivity

Question: Do the source-mutation dependencies seen in individual held-out LTR10
pairs recur after averaging across pairs, and what do partner-spacing summaries
look like before choosing a final analysis protocol?

Status: **completed on 2026-11-22**. This is not a
confirmatory test or a finalized interpretation setting. Inspecting held-out
examples here makes this an exploratory use of that existing test cohort.

Inputs: unchanged model checkpoint and data from the Nov19 CNN pretraining /
evolution experiment, and the existing frozen p53 / TEAD1 motif models. The
Nov20 pilot's model loader and numerical checks are imported without changes.
No training, generation, input boundary extension, or motif relocation is run.

Provisional panel: 24 unordered pairs with corresponding p53 footprints and
positive tree distance, six randomly selected (seed 17) from each of four
equal-count distance strata among the eligible test pairs. Both directions are
evaluated. The original source/target crops, their true lengths, and observed
distances stay fixed; all three substitutions at every source position are
scored against the unchanged observed target prefixes.

Numerics: float64 model calculations, math attention, batch 16, no TF32, no
random masking, no gradients. Each map runs the earlier repeatability, padding,
target-causality and batch-versus-single checks with probability tolerance 1e-8.
All code/model/config and frozen-input hashes are verified or recorded.

Aggregation: orient display coordinates relative to corresponding p53 centers.
Within each unordered pair, average its two model directions only where both
have observed coordinate coverage. Then give each available pair equal weight.
Missing fragments are missing, not zero. Show coverage alongside raw averaged
maps and p53 profiles. The primary heatmap is not normalized or background
subtracted. A separate descriptive profile subtracts the non-p53 row median
from the p53-source mean, to expose broadly responsive target positions. This
is not a distance-matched control or a calibrated null model.

TEAD1 summaries keep the frozen PWM models separate, report 10-bp spacing bins
and contributing-pair counts, and average multiple hits within each pair/bin
before averaging across pairs. Show sparse observations directly; do not infer
significance or biological retention. Source/target direction, phylogenetic
relatedness and motif ascertainment remain relevant limitations.

Commands (from repository root):

```bash
tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-22_p53_aggregation_pilot/scripts/prepare_panel.py
tests/2026-11-17_ltr10_evo2/.venv/bin/python -u tests/2026-11-22_p53_aggregation_pilot/scripts/infer_panel.py
tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-22_p53_aggregation_pilot/scripts/aggregate_plot.py
tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-22_p53_aggregation_pilot/scripts/describe_results.py
tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-22_p53_aggregation_pilot/scripts/check_aggregation.py
```

## Completed panel and computation

The audit recovered 242 eligible positive-distance unordered pairs. The fixed
seed-17 draw selected **24 pairs / 48 directed predictions**, representing all
nine species. It contains 23 LTR10F–LTR10F pairs and one LTR10F–LTR10C pair.
Four equal-count distance strata contribute six pairs each. This is a small
distance-stratified pilot, not an equally weighted species survey. Source counts
by species and exact sampled rows are in `results/panel_receipt.json` and
`results/panel_pairs.tsv`.

All 48 source copies and strings are distinct. Observed input lengths range from
293 to 671 bp and selected distances from 0.002195579 to 0.134065237. Fourteen
pairs have p53 on the positive strand in the original TE-oriented model input;
ten have p53 on the negative strand. The full eligible cohort's existing related
groups form 166 connected dependency blocks; this draw spans 24 distinct blocks.
That grouping does not establish independence of all primate evolutionary history.

The frozen epoch-37 model evaluated **71,271 source substitutions**. Summed
per-map scoring and numerical-check time was **609.22 seconds (10.15 minutes)**
on the RTX 5090; this excludes initial model loading and figure generation.
The final process used at most 1,242.80 MiB allocated GPU memory. The first
foreground process exited with signal-related code 143 after 15 completed maps;
its cause was not recorded and there was no Python error in its log. Those maps
were validated, then reused by a background continuation with the identical
code, data, model, and settings. No model training was resumed or performed.
Execution details are recorded in `results/interruption_receipt.json`,
`results/launch_receipt.json`, and `results/inference_summary.json`.

Software: Python 3.12.13, PyTorch 2.7.1+cu128, NumPy 2.5.5, Matplotlib 3.11.2.
Inference and panel settings are in `config/pilot.yaml`. Additional display and
spacing-summary settings are recorded in `results/aggregation_protocol.json`
and the aggregation script; these agree with the current YAML settings.

## Figures and findings

- [Aggregate heatmaps, ±150 bp](../../../results/interpretation/aggregation/figures/aggregate_p53_zoom.png): mean five-way
  probability sensitivity, signed observed-base support, and contributing-pair
  coverage. The [full-range map](../../../results/interpretation/aggregation/figures/aggregate_heatmaps.png) preserves all
  observed coordinates. Source and target p53 centers are both zero. The
  primary map retains raw sensitivity; logarithmic colors are a display only.
- [P53-focused profiles, ±150 bp](../../../results/interpretation/aggregation/figures/aggregate_p53_profiles_zoom.png): bold
  curves are equal-pair means, faint curves are individual pairs. These include
  raw sensitivity, an unmatched row-median-subtracted diagnostic, signed support,
  and pair counts. [Full-range profiles](../../../results/interpretation/aggregation/figures/aggregate_p53_profiles.png) are
  also saved.
- [TEAD1 spacing summaries](../../../results/interpretation/aggregation/figures/aggregate_tead_spacing.png): each PWM model
  and relative motif orientation is shown separately, using fixed 10-bp bins.
- [Distance and prediction direction](../../../results/interpretation/aggregation/figures/aggregate_distance_direction.png)
  and [p53 strand / subfamily composition](../../../results/interpretation/aggregation/figures/aggregate_strand_subfamily.png)
  show whether pooled features vary across these factors. All PNGs also have PDF
  versions.

The dominant pattern is dependence between corresponding source and target
positions, consistent with sequence copying. Substitutions within the source
p53 footprint most strongly affect its corresponding target footprint: mean
sensitivity is 0.06514, with mean signed support +0.18181 bits per observed base
(averaged over single substitutions and target footprint positions). This is
not proof that the model has learned p53 binding or natural selection.

A smaller aggregate response persists at **+35 bp**: mean sensitivity 0.02851,
compared with an average outside-p53 row median of 0.00630. All 24 pairs cover
that position, but individual responses are heterogeneous: the median pair
sensitivity is only 0.00377. The mean is stronger for the 14 positive-strand
anchors (0.04342) than the ten negative-strand anchors (0.00762), so full coverage
does not imply a uniformly strong response across pairs. The signed effect at
+35 is +0.01120 bits, but +36 and +37 have
negative signed effects (−0.01018 and −0.02155 bits). Thus the neighboring
responses do not consistently favor the observed target letters. This is a
candidate pattern for future controlled analysis, not a preferred-spacing result.

All 24 bidirectional pairs cover offsets **−142 through +42 bp**. Beyond this
range, the contributing set changes; the coverage panel and profile counts
make that explicit. Distant homologous positions can also shift relative to
p53 because of indels, broadening the pooled copying diagonal without implying
additional long-range interactions.

The TEAD1 spacing tables contain 47 populated model/orientation/spacing bins,
each with only **one to three pairs**. For the primary TEAD1 model's same-strand
−90 to −80 bp bin, there is just **one pair** (both directions): mean sensitivity
0.01132 and mean signed support +0.002146 bits per motif base. These data do not
establish a preferred p53–TEAD1 spacing. The two PWM models are not independent
evidence, and only detected target motifs contribute to these summaries; motif
loss is not measured. Hits overlapping target p53 are audited but excluded from
the separate-partner spacing plots.

Excluding the cross-subfamily pair has little effect on the plotted aggregate.
Strand and distance strata show differences, but each also contains different
sequence backgrounds. They cannot isolate a causal effect of distance, strand,
or biological motif organization. Target prefixes stay observed throughout.

## Validation and provenance

Every directional map passed unchanged-input, padding, target-causality, and
batch-versus-single checks. The largest componentwise probability discrepancy
was **2.36e-14**. Seven independent synthetic tests checked asymmetric reverse
maps, negative-strand coordinates, missing coverage, equal pair weighting,
row-median calculations, incomplete-panel rejection, and hierarchical motif-hit
aggregation. These test computational mechanics, not biological claims.

An independent audit reconstructed 265 aggregate cells directly from raw
directional matrices, including 46 uncovered cells: counts matched exactly and
maximum numerical disagreement was 4.44e-16. It independently reproduced all
24 pair profiles and all 47 motif-bin means/counts. See
`results/independent_review.json`.

`results/selected_pairs.jsonl` preserves exact crops, anchors and alignment
coordinates. `results/maps/` contains the 48 float64 directional matrices and
metadata. `results/aggregated_maps.npz` stores unclipped means and coverage;
`results/pair_profiles.npz` stores individual pair curves. Machine-readable
summaries include `aggregate_profiles.tsv`, `partner_hits.tsv`,
`partner_pair_bins.tsv`, `partner_spacing.tsv`, and `findings.json`.

Model/checkpoint/config/input hashes are recorded in `inference_summary.json`;
all JSON and NPZ aggregation input hashes are in `aggregate_summary.json`.
The final analysis protocol remains **undecided**, as requested by the user.
