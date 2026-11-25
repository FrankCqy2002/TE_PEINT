# Pilot: p53-centered categorical Jacobians

Question: Which target positions depend on source positions around p53 in the
trained LTR10 evolutionary model? This pilot tests visualization and numerical
behavior on a few held-out pairs. It does not estimate natural selection or a
calibrated probability of motif retention.

Inputs: unchanged branch-holdout test pairs, observed cropped DNA, and the best
validation-selected checkpoint from `../2026-11-19_ltr10_cnn_pretraining/`.
The frozen p53 motif model and threshold are reused from
`../../src/te_evolution/ltr10c_evolution/config/frozen_grammar/motif_models.json`.
No target outside its frozen observed training/evaluation interval is added.

Method: for each source DNA position, evaluate all three alternative bases with
the original target prefixes and tree distance fixed. The five-way output is
A/C/G/T/END. Average the Euclidean probability difference across alternatives to
produce a target-position by source-position matrix; show terminal END separately.
Also retain signed log2 support for the observed target base (original minus
mutated). Positive signed values mean the original source better predicts that
base. Mutations are substitutions, not guaranteed motif-disrupting knockouts.

Evaluation uses clean sources, model evaluation mode, float64, math attention,
no TF32, batch 16,
and no gradients. Each mutant's source representations are recomputed. Controls
check batch/single agreement, unchanged-input repeatability, padding invariance,
and target causal masking. Source and target p53 anchors stay fixed after mutation.
The initial float32 attempt stopped on the second pair because batch-versus-single
probabilities differed by 5.97e-5, above the predeclared 2e-5 tolerance. Precision
diagnostics selected float64 math attention; all final maps are recomputed with
stricter 1e-8 probability and 1e-7 log-probability agreement tolerances. Model
parameters retain their exact trained values, represented at higher precision.
Display coordinates can change orientation without reverse-complementing model
inputs. Absent sequence is missing, not zero. Each pair keeps its natural length.

Commands (from repository root; GPU inference requires GPU access):

```bash
tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-20_p53_categorical_jacobian/scripts/select_pairs.py
tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-20_p53_categorical_jacobian/scripts/run_pilot.py
tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-20_p53_categorical_jacobian/scripts/summarize_results.py
tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-20_p53_categorical_jacobian/scripts/plot_results.py
```

Status: **completed, 2026-11-20**. No training or sequence generation was run.

## Selected examples and execution

The motif scan found 841 p53-positive observed test sequence crops, 277 distinct
unordered pairs with corresponding p53 sites, and 242 such pairs with positive
tree distance. Three distinct pairs were selected by minimum paired p53 PWM
score, then species/group diversity. Selection preceded model sensitivity
analysis. All six copies are held-out **LTR10F** records; the examples are
motif-enriched and not representative of the whole test set or other subfamilies.

| Pair | Source → target | Source → target length | Distance | Substitutions |
| --- | --- | --- | --- | --- |
| A | Crab-eating macaque → rhesus macaque | 612 → 584 bp | 0.002204322 | 1,836 |
| B | Green monkey → white-cheeked gibbon | 481 → 479 bp | 0.104449373 | 1,443 |
| C | Sumatran orangutan → gorilla | 510 → 506 bp | 0.038582609 | 1,530 |

The final scan evaluated **4,809 substitutions in 46.37 seconds** on an RTX
5090, including per-pair numerical checks and result writing, excluding initial
model loading, motif selection, plotting, and the earlier precision diagnostic.
Peak allocated GPU memory was 1,055.53 MiB. Model checkpoint: best validation,
evolution epoch 37. Inference used Python 3.12.13, PyTorch 2.7.1+cu128, NumPy
2.5.5; plots used Matplotlib 3.11.2. Initial motif selection used system Python
3.14.4 and NumPy 2.3.5; exact parameters/commands are in the selection receipt.

All final numerical checks passed: maximum probability discrepancy between
batch 16 and single-example scoring was **1.10e-14**; unchanged-input, trailing
padding, and future-target perturbation checks were zero to recorded precision.
Stored-array checks verify shapes, mutation averaging, probability normalization,
and consistency of the source-p53 profiles. See `results/array_checks.json`.
The exported sensitivity arrays use float32 storage after float64 scoring and
differencing; the original five-way reference probabilities retain float64.

## Results and interpretation

- [Full heatmaps, logarithmic scale](../../../results/interpretation/categorical_jacobian/figures/pilot_heatmaps_log.png) show both
  strong corresponding-position sensitivity and weaker distant responses.
  [Linear-scale maps](../../../results/interpretation/categorical_jacobian/figures/pilot_heatmaps.png) give the same values on a
  linear scale. All panels share a color scale; values above the pooled 99.5th
  percentile (0.2022) saturate. Exact display settings are recorded in
  `figures/plot_receipt.json`; the logarithmic floor is a display choice, not
  a significance threshold.
- [p53-focused profiles](../../../results/interpretation/categorical_jacobian/figures/pilot_p53_profiles.png) average all three
  substitutions at every source-p53 base. The left column shows magnitude; the
  right column shows signed support for the observed target base. Positive
  signed support means source mutations reduce that target base's probability.
  This is not a full-motif knockout or a calibrated retention score.
- Substituting source p53 changes predictions outside target p53. Mean sensitivity
  within target p53 is 0.0522, 0.0422, and 0.0562 for A/B/C; outside it the means
  are 0.00405, 0.00569, and 0.00374. Some individual distant positions respond
  much more strongly than those averages.
- Much of the off-diagonal pattern is horizontal: certain target positions
  respond to substitutions across many source positions. It should not be
  interpreted as localized p53–partner coupling without appropriate controls.
- In pair A, a strong predicted TEAD1 site is centered **81 bp upstream** of
  p53 in both sequences. Its mean sensitivity to source-p53 substitutions is
  0.01062. Its mean signed support is **−0.001905 bits per motif base**, with
  mixed effects across bases. This example does **not** demonstrate preferential
  retention of 81-bp spacing. This distance is also within the frozen CNN's
  273-bp receptive field, so a response can reflect local sequence processing.
- Cyan marks the fixed p53 site; gold marks both frozen TEAD1 PWM models' hits,
  including the less stringent secondary model. These are predicted sequence
  matches, not confirmed binding, and overlapping hits are not independent
  partner sites. Correspondence is required for the selected p53 anchors, but
  is not asserted for every gold partner annotation.

The three examples differ in distance, sequence, and species; their differences
cannot isolate an effect of distance. Observed target prefixes remain visible
to the causal decoder, so the maps measure additional source influence given
those prefixes. They are neither instantaneous evolutionary-rate maps nor
experimental evidence for regulatory interactions.

## Saved outputs

`results/selected_pairs.jsonl` contains exact model inputs, frozen-manifest row
identities, motif anchors, and alignment-coordinate maps. Selection provenance
and input hashes are in `results/selection_receipt.json`. Inference checkpoint,
code, configuration and data hashes are in `results/pilot_summary.json`.

Each `results/pair_*.npz` contains the rectangular sensitivity matrix, signed
support matrix, per-alternative scores, mean probability changes, reference
probabilities, and separate terminal-row sensitivities. Corresponding JSON
files hold metadata and numerical checks. Compact tables are
`results/pilot_pairs.tsv` and `results/partner_readouts.tsv`.

All figures also have PDF versions. The terminal prediction has its own figure:
[Terminal-row sensitivity](../../../results/interpretation/categorical_jacobian/figures/pilot_terminal_prediction.png). Its color or
profile measures the full five-way vector at the terminal row, rather than only
the END category.

Reference: CoSiNE Figure 3, https://pmc.ncbi.nlm.nih.gov/articles/PMC12976922/ .
CoSiNE measures rate-matrix sensitivity; this model supplies conditional
probabilities instead. Target prefixes can already contain motif information, so
weak source sensitivity does not establish absent within-sequence interactions.
