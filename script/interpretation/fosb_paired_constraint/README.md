# Paired p53–FOSB mutation-preference pilot

**Date:** 2026-11-23. **Status:** implemented, pilot completed and independently verified.

## Question

Does the frozen LTR10 model penalize mutations that weaken an FOSB motif more
strongly at its native +34–38 bp separation from p53 than when the same FOSB word
is moved to +60 or +90 bp? Does that difference depend on an intact p53 motif?
This is a controlled model interpretation experiment, not a marginal motif
survival probability, a simulation of descendants, or evidence of selection by
itself. END denotes the end of the recorded target segment.

## Inputs

- Original qualifying source crops and copy provenance:
  `../2026-11-22_p53_fosb_distance/results/source_manifest.jsonl`.
- Frozen p53 and FOSB matrices:
  `../../src/te_evolution/ltr10c_evolution/config/frozen_grammar/motif_models.json`.
- Joint nine-primate tree:
  `../../data/ltr10_evolution/processed/2026-11-16_joint_tree/selected_tree.nwk`.
- Validation-selected evolution checkpoint (epoch 37) and pretrained components:
  `../2026-11-19_ltr10_cnn_pretraining/results/convergence/`.

Existing data, training scripts/configuration and model weights are read-only
inputs. No new training, generation, or model selection occurs here.

## Prespecified design

Choose at most 12 backgrounds before evaluating the model. Require sources with
no exact or reverse-complement training match, then spread selected copies apart
on the existing tree. Retain at most one background per recorded related group.
This produces an interpretable diverse pilot panel, not a random population
sample or a claim of independent evolutionary replication. Eligibility requires
that every planned edit and control can be constructed.

Use one deterministic native p53/FOSB anchor per source. Retain the exact FOSB
word at all geometries. Relocate it by exchanging equal-length 11-base blocks,
preserving total length and nucleotide composition. Two background-block swap
controls leave the focal FOSB site in place. +60 and +90 bp are prespecified
exploratory comparators, not known biologically neutral spacings. Block swaps
also change surrounding context; the controls do not perfectly isolate spacing.
The relocated FOSB destination must not overlap any original p53 or FOSB match.

At each geometry compare intact p53, two distinct PWM-disrupting p53 edit sets,
and two background edit sets matched for substitution identities/count. The
same edits enter both the source and the corresponding reference target.
Disruption is defined by the recorded p53 matrix/threshold and is not a direct
measurement of protein binding. Background controls are not assumed neutral.

For each resulting source z, enumerate every FOSB single-base substitution
(11 positions × 3 alternatives = 33 targets) and the unchanged reference.
The source remains z for all 34 target likelihoods. Each candidate y receives
its **own** causal prefix, with inputs START+y and labels y+END:

    log2 P(y, END | z, d) = sum_i log2 P(y_i | z, d, y_<i)
                          + log2 P(END | z, d, y).

For mutation m, define its penalty C_m = log2 P(z|z,d) − log2 P(z^m|z,d),
including END in both terms. Positive means the unchanged endpoint is preferred.
This exact endpoint ratio conditions all other target letters to stay unchanged;
it does not integrate over every possible descendant.

Primary within-background summaries average mutations that lower the FOSB PWM
score, classified before inference. Save every mutation; show all-substitution
and nonweakening-mutation sensitivities separately. With C denoting the relevant
within-context mean:

    D(s,d) = C(p53 intact) − mean C(p53 disrupted)
    N(s,d) = C(p53 intact) − mean C(background edits)
    A(s,d) = D(s,d) − N(s,d).

Primary spacing contrast: A(native,d) − A(moved,d). Positive favors greater
p53-specific mutation penalty at the native spacing. Also report the unadjusted
D contrast and A(background-swap geometry,d) − A(moved,d), since neither edit
control is guaranteed neutral. Report high-minus-low-distance changes alongside
the distance curves; a static sequence preference alone does not establish a
learned evolutionary-distance response.

Retain the five distances from preceding pilots (estimated substitutions/base):
0.0018872799, 0.00568609525, 0.015437859, 0.04262823075, 0.11871146.
The first is positive, not a zero-time identity condition.

## Computation and verification

GPU inference uses the unchanged five-way A/C/G/T/END head, float64 math
attention, no dropout/masking/TF32, and batches of 16 target candidates. Cache
each source encoding across its candidates/distances; do not reuse decoder
states across changed causal prefixes. A pilot runtime cap is recorded in YAML.

Verify input/checkpoint/code hashes; original frozen source-row identity; exact
edit locations; motif-word preservation; the complete paired design; ordinary
full-forward versus cached/batched likelihoods; causality through each mutation
position; and DNA/END and changed-base/downstream likelihood decompositions.
All numerical tolerances and analysis definitions are recorded before scoring.

Figures show each selected background. No population-level pooled significance
test, equal-group weighting, or confidence interval is inferred from this pilot.
Training exposure remains visible, including the limitation that absence of an
exact training match does not imply absence of close relatives in training.

## Commands, findings and outputs

Run from `/mnt/storage/qc2358/CTDecoder_TP53`:

```bash
tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-23_p53_fosb_paired_constraint/scripts/prepare_panel.py
.venv/bin/python tests/2026-11-23_p53_fosb_paired_constraint/scripts/audit_results.py --design-only
.venv/bin/python tests/2026-11-23_p53_fosb_paired_constraint/scripts/plot_results.py --write-protocol
tests/2026-11-17_ltr10_evo2/.venv/bin/python -u tests/2026-11-23_p53_fosb_paired_constraint/scripts/run_inference.py > tests/2026-11-23_p53_fosb_paired_constraint/results/inference_console.log 2>&1
.venv/bin/python tests/2026-11-23_p53_fosb_paired_constraint/scripts/audit_collateral_motifs.py
.venv/bin/python tests/2026-11-23_p53_fosb_paired_constraint/scripts/plot_collateral_sensitivity.py --register
.venv/bin/python tests/2026-11-23_p53_fosb_paired_constraint/scripts/plot_results.py
.venv/bin/python tests/2026-11-23_p53_fosb_paired_constraint/scripts/plot_collateral_sensitivity.py
.venv/bin/python tests/2026-11-23_p53_fosb_paired_constraint/scripts/audit_results.py
```

The GPU command requires GPU access. Inference refuses to fall back silently to
CPU. Completed context files can be reused only when protocol, code, manifest,
checkpoint and output fingerprints match. Re-running panel preparation refuses
to overwrite a different frozen manifest. The same frozen panel and model must
be used for reproduction.

### Realized panel

All 43 exact/RC-training-unmatched sources were checked before prediction.
Seven had complete edit designs, representing six recorded related groups.
Thirty-four could not supply two p53-disrupting designs with at most three
substitutions that also removed **every overlapping** p53 PWM match; two were
too short for +90 bp. No candidate failed the destination-hit exclusion.
This is therefore a pilot of editable contexts, not a representative sample of
all p53/FOSB carriers. We retained one per group and did not supplement with
training-exposed sources.

| Background | Species | Subfamily | Source fold | Native spacing | Length | p53 edits per design |
| --- | --- | --- | --- | ---: | ---: | ---: |
| 01 | Rhesus macaque | LTR10C | Validation | +36 | 590 | 2 |
| 02 | Rhesus macaque | LTR10C | Validation | +38 | 370 | 2 |
| 03 | Chimpanzee | LTR10F | Test | +35 | 411 | 1 |
| 04 | Green monkey | LTR10C | Validation | +36 | 548 | 2 |
| 05 | Gorilla | LTR10F | Test | +36 | 442 | 1 |
| 06 | Green monkey | LTR10C | Validation | +36 | 562 | 3 |

All four validation backgrounds share their recorded related group with
training-exposed carriers in the original FOSB panel. The two test backgrounds
do not. Exact-match exclusion is not a claim of phylogenetic isolation.

The final panel has 150 edited source contexts and 25,500 candidate–distance
evaluations (34 endpoints × 5 distances × 150 contexts), plus numerical checks.
Panel construction took 1.09 seconds. The initial unscored mixed-exposure panel
was superseded before neural evaluation and retained only for provenance under
`results/preliminary_unscored_mixed_exposure/`; the active manifest and all
reported results use the six-background unmatched-only panel.

The independent design audit passed all 4,950 mutation definitions and their
matched controls. All 15 selected pairwise tree distances were independently
checked with Bio.Phylo; the maximum difference was 4.44e-16. Tree distances are
used for panel diversity without assigning an ancestral root.

### Additional motif-control audit

During independent design review, before inspecting the biological model
contrasts, we detected additional motif threshold crossings in four backgrounds.
An independent scalar PWM scanner records all events in
`results/collateral_motif_audit.tsv`, with rules and provenance in its JSON
companion. It compares each geometry against the original geometry, then each
p53 state against that geometry's intact-p53 source. Only the intended exact
FOSB relocation and overlapping p53 losses from the designated p53 disruption
are exempted. Changes to other motif calls remain flagged.

| Background | Additional motif change |
| --- | --- |
| 01 | Moving FOSB removes another p53 match that overlaps the original FOSB site. |
| 02 | One matched background SNP control creates a p53 match in three geometries. |
| 05 | Both p53 disruptions also remove another FOSB match inside the p53 footprint. |
| 06 | Moving FOSB to +90 creates another p53 match. |

The original six-background result remains the primary pilot output. A separate
design-QC sensitivity view contains **backgrounds 03 and 04 only**. Its eligibility
is determined from DNA/PWM annotations, not neural outcomes, and its registration
and separate plotting script are retained. This extension does not modify the
original manifest, score calculation, or frozen plot protocol. Passing this
screen does not imply biological neutrality: subthreshold motif scores, other
TF motifs, and local sequence context can still change.

Inference completed in **155.46 seconds** on an NVIDIA GeForce RTX 5090, using
**1,020.90 MiB** peak allocated GPU memory. All full-forward/cache, production
batch/single, independent-prefix, causality and null-contrast checks passed;
the maximum checked probability discrepancy was 0.0. The independent audit
verified all 24,750 mutation–distance contrasts against saved arrays and their
candidate hashes. The largest arithmetic residual was 4.91e-14 bits.

### Findings

**The pilot does not show a consistent native-spacing advantage.** At the
largest evaluated distance (0.11871146), the adjusted contrast favors native
spacing in three of six backgrounds versus +60 and in three of six versus +90.
Signs and magnitudes also depend on the edit-control definition. These are
descriptive observations in a selected panel, not population estimates.

| Background | Native minus +60, bits | Native minus +90, bits | Extra motif-hit audit |
| --- | ---: | ---: | --- |
| 01 | +0.0366 | +0.1312 | Flagged |
| 02 | +0.2974 | +0.6406 | Flagged |
| 03 | +0.0477 | +0.1548 | No unexpected p53/FOSB threshold crossings |
| 04 | −0.5289 | −0.1025 | No unexpected p53/FOSB threshold crossings |
| 05 | −0.1817 | −0.0125 | Flagged |
| 06 | −0.2290 | −0.0001 | Flagged |

Values are mean **bits per tested motif-weakening mutation**, not bits per base.
Positive means a larger p53-dependent mutation penalty at native spacing after
the matched-SNP edit adjustment. The two backgrounds passing the extra motif
screen disagree: chimpanzee LTR10F background 03 is positive; green-monkey
LTR10C background 04 is negative. The background-swap sensitivity keeps these
signs at the largest distance, although the magnitudes and distance curves
change. No general conservation conclusion follows from this pilot.

Whole-endpoint scores include downstream target compatibility. In background
04 versus +60, the −0.5289-bit contrast decomposes into +0.0396 at the mutated
base and −0.5685 over downstream DNA (END is negligible). Thus the principal
readout cannot be interpreted as an isolated substitution rate at the motif.
The largest absolute END contribution to any primary spacing contrast is only
4.73e-8 bits. Both complete and component-level results are retained.

The independent verifier exactly reproduced all primary contrast arithmetic
from the mutation table (maximum discrepancy 0.0). The plotted definitions and
subset-selection rules were fixed before inspecting biological score outcomes.
Display-only title/spacing adjustments are recorded separately; they do not
alter analytical definitions, selected backgrounds or scores.

- [All-background endpoint comparisons](../../../results/interpretation/fosb_paired_constraint/figures/paired_spacing_high_distance.png)
- [Per-background distance response](../../../results/interpretation/fosb_paired_constraint/figures/paired_spacing_distance_curves.png)
- [Intact/disrupted/background-edit penalties](../../../results/interpretation/fosb_paired_constraint/figures/paired_context_penalties.png)
- [Two-background motif-control sensitivity](../../../results/interpretation/fosb_paired_constraint/figures/paired_spacing_collateral_qc_subset.png)
- [Exact background identities](../../../results/interpretation/fosb_paired_constraint/selected_backgrounds.tsv)
- [All 24,750 mutation contrasts](../../../results/interpretation/fosb_paired_constraint/per_mutation_scores.tsv)
- [Paired spacing contrasts and decomposition](../../../results/interpretation/fosb_paired_constraint/spacing_contrasts_by_background.tsv)
- [Inference/provenance receipt](../../../results/interpretation/fosb_paired_constraint/inference_summary.json)
- [Independent audit](../../../results/interpretation/fosb_paired_constraint/independent_audit.json)
- [Collateral motif audit](../../../results/interpretation/fosb_paired_constraint/collateral_motif_audit.json)

Each figure also has a PDF companion. The outputs characterize the trained
model's conditional endpoint preferences; they do not estimate marginal motif
survival, fitness, binding, or evolutionary selection.
