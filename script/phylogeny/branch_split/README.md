# LTR10 branch holdout with PEINT cherry pairing

**Question:** How well can one pooled LTR10 model predict related sequences in a
held-out part of the joint tree? Freeze an approximately 80% development / 20%
test branch split, pair sequences using PEINT's recursive cherry procedure, and
reserve a random 15% of development examples for validation.

**Status (2026-11-16):** Split and difficulty diagnostics completed and independently
verified. No model was trained or evaluated on this split. The previous model
scores use the old dataset and cannot be attached to these new manifests.

## Inputs and choices

- All 15,474 retained, repeat-oriented DNA segments from nine primates in
  [the revised dataset](../../../data/ltr10_evolution/processed/2026-11-16_no_alt).
  The prior exclusions of unknown-base and `_alt` records are preserved.
- The saved [joint alignment and tree](../../../data/ltr10_evolution/processed/2026-11-16_joint_tree).
  The selected tree uses the existing 20% column-coverage rule. The 50% and 80%
  trees supply sensitivity checks; they do not choose or change the split.
- [Explicit YAML configuration](../../../config/phylogeny/branch_split/workflow.yaml). Seed 20261114, six CPU
  workers, no GPU training. All input and output hashes are recorded.
- [PEINT pairing source](https://github.com/songlab-cal/peint/blob/cd145ec50e67f4cc526a8d556c3aca05d55012bd/peint/datasets/_datasets.py)
  and [validation source](https://github.com/songlab-cal/peint/blob/cd145ec50e67f4cc526a8d556c3aca05d55012bd/peint/datasets/_training.py),
  pinned to commit `cd145ec50e67f4cc526a8d556c3aca05d55012bd`.
  We adopt PEINT's pairing and directed-example validation policy, with the
  user's requested 80/20 outer split instead of PEINT's approximately half split.

## What the workflow does

1. **Cut one branch.** Inspect every internal tree edge. Choose the edge whose
   smaller side contains the number of sequences closest to 20% of the total.
   Only counts determine the choice. A fixed ordering of tip-ID bitsets breaks
   ties. Species, subfamily labels, sequence similarity, branch support, and
   prediction results do not influence this choice.
2. **Pair within each side separately.** Start at the two cut endpoints. Working
   from the tips toward each endpoint, pair available leaves from adjacent child
   branches and pass an odd unmatched leaf upward. Preserve the input Newick
   child order, with the original parent last when rerooting. This is PEINT's
   recursive cherry rule. Each sequence has one partner at most. Each side has
   an odd number of sequences, so one sequence on each side remains unpaired.
   The root is a computational choice and does not imply an ancestor.
3. **Identify the observed region.** Use the full saved alignment, not only the
   columns used to infer the tree. The first and last columns containing a known
   base in both sequences anchor the region. Keep all internal observed bases,
   including insertions. Unshared ends do not become deletion targets. Require
   at least 150 jointly observed bases, as in the existing modeling protocol.
   Exclude zero-distance pairs with different observed strings because the
   existing evolutionary baseline cannot assign them positive probability.
   Do not invent a positive distance or search for replacement partners.
4. **Create both directions.** An eligible pair contributes `(x, y, d)` and
   `(y, x, d)`. The distance is the sum of the original tree-edge lengths between
   the tips. The model additionally receives the source-region coordinates and
   observed target length; this remains observed-region, length-conditioned
   prediction, without learning a complete biological length or EOS.
5. **Randomly assign validation examples.** Apply PyTorch `random_split` to the
   eligible directed development records with fractions 0.85 and 0.15. This
   follows PEINT's unit of splitting: the reverse direction may be in training.
   Test sequences never appear in either development fold.
6. **Assign weights.** Give each target species equal weight, then each related
   group within that species equal weight, then each target copy and partner.
   Rebuild groups from retained historical linkage and 95% similarity edges
   after checking that the underlying DNA is unchanged. Groups control weights,
   not branch membership. The older similarity-edge retrieval was not exhaustive.
7. **Measure difficulty without fitting a model.** Compare within-pair distances,
   aligned identity, observed target length, and gaps. Separately search every
   test sequence against all 11,718 copies that occur as source or target in
   actual optimizer-training examples. Search both DNA orientations, aligning
   the entire query to the best substring of each training sequence.

## Resulting sizes

| Stage | Development side | Test side |
| --- | ---: | ---: |
| Database sequences | 12,377 (79.99%) | 3,097 (20.01%) |
| Candidate unordered cherry pairs | 6,188 | 1,548 |
| Pairs below 150 shared bases | 109 | 11 |
| Zero-distance pairs with different observed strings | 82 | 31 |
| Eligible unordered pairs | 5,997 | 1,506 |
| Eligible directed examples | 11,994 | 3,012 |
| Unpaired sequence due to odd count | 1 | 1 |

The 11,994 development examples become **10,195 training** and **1,799 validation**
examples. The final test has **3,012 examples**. All nine species are represented
in each final fold. No database sequences are deleted: unpaired or ineligible
copies remain listed with their reason in `splits.tsv` and `cherry_pairs.tsv`.

The validation set has 1,523 examples whose reverse direction is in training;
3,046 source-or-target sequence IDs occur in both folds. Of its 1,799 targets,
1,525 (84.8%) have an exact DNA match somewhere in optimizer training, including
two additional matching copies. Validation therefore monitors optimization on
largely familiar DNA. It is not an independent estimate of branch generalization.

**Clarification after checking PEINT's public code:** the 84.8% figure counts
exposure in **either model role**, usually as a training **source**, not repeated
training targets. There are zero repeated directed ID pairs and zero validation
target IDs used as training target IDs. Of 1,799 validation targets, 1,523 occur
as training sources in the reverse direction. Exact full-copy DNA duplicates at
other IDs produce 99 matches to training targets (5.5%) and 1,525 matches to
training sources (84.8%). These are full-copy comparisons, not claims that the
cropped, scored target regions are identical examples.

PEINT's public code gives each leaf one cherry partner, emits both directions,
loads each direction as one dataset item, then uses `random_split` on those items.
It does not keep reverse directions together. With an 85/15 split, approximately
85% of validation directions are expected to have their reverse in training.
Our observed 1,523 is consistent with the expected 1,529.3. This is a consequence
of that validation policy, not evidence that the split implementation failed.
It does not measure PEINT's authors' actual historical overlap rate; their
original training transition collection is not included in the public deposit.
The branch holdout supplies the separate generalization test. Grouping directions
would be a stricter optional validation protocol, not a requirement for faithfully
following the published implementation.

The [role-specific audit](../../../results/phylogeny/branch_split/validation_overlap_roles.json) is reproducible:

```bash
.venv/bin/python tests/2026-11-16_ltr10_branch_split/scripts/audit_validation_overlap.py
```

## What the test measures

**The selected test branch is almost entirely LTR10F:** 3,090 of its 3,097 database
copies, and 3,008 of its 3,012 eligible targets, have that annotation. Labels were
not used to select it. Only 22 eligible development targets are labelled LTR10F
(16 training, six validation). This is a demanding test on one part of LTR10;
it cannot establish equal performance across every LTR10 subfamily.

The cut branch has SH-like local support **0.643**. Its exact membership is not
recovered in the 50% or 80% column-coverage trees. Their closest matching branches
require moving **35** and **86** tips, respectively. Thus the broad held-out group
is similar across these trees, while its exact boundary is uncertain. These
figures are sensitivity checks, not probabilities that the branch is correct.

| Difficulty measure | Training | Test |
| --- | ---: | ---: |
| Median within-pair tree distance, substitutions/base | 0.01518 | 0.01691 |
| 95th percentile within-pair distance | 0.14395 | 0.13846 |
| Median identity at jointly observed aligned bases | 98.57% | 98.36% |
| Median observed target-region length | 510 bases | 479.5 bases |
| 95th percentile internal alignment-gap bases | 30 | 95 |
| Maximum observed target-region length | 804 bases | 1,209 bases |

Every test-pair distance lies inside the training range; 3.98% fall outside the
training 5th–95th percentile interval. Similar distances do not make the sequences
familiar: the median full-query nearest-training edit similarity is **70.93%**
over all test copies (middle 90%: **67.88%–74.40%**). There are **no exact matches**;
two test copies exceed 95% similarity, of which one is an eligible target. The
median tree distance from a test copy to the nearest training copy is **0.28777**.

The edit similarity is `1 − minimum edits / full observed query length`.
Mismatches, inserted bases, and deleted bases each count as one edit. It is
directional when lengths differ and is not BLAST percent identity. We searched
every training reference, using an exact edit-distance bound rather than a
heuristic candidate screen. Search runtime was approximately 94 seconds on six
CPU workers. Validation targets use the same search definition.

Alignment gaps are observed differences in this alignment, not verified
biological insertion/deletion events. Test pairs have more such gaps, including
some target lengths and gap burdens beyond training. Later model results should
be reported by distance, length, and gap burden using the frozen test set.
Training-only distance-bin boundaries are saved in `distance_bins.json`.

![Test difficulty distributions](../../../results/phylogeny/branch_split/test_difficulty.png)

## Separation and limitations

- Test copy IDs are completely separate from training and validation IDs.
  Branch splitting does not guarantee separate insertion loci: 23 retained
  historical linkage edges, five same-assembly genomic-overlap edges, and nine
  previously retrieved high-similarity edges cross the branch. These are edge
  counts and can overlap. They are listed in `cross_branch_grouping_edges.tsv`;
  no records were moved or removed to hide them. Full-query similarity may miss
  short shared fragments within longer queries; the older containment audit
  supplies complementary evidence.
- Tree inference and alignment used all sequences before splitting, including
  test DNA. The benchmark is conditional on distances estimated using this whole
  collection. It is not a forecast using independently known evolutionary time.
- The two directions of a cherry are correlated. Later uncertainty calculations
  must not treat them as independent biological replicates. Retained related
  groups should also inform uncertainty reporting.
- This run creates data, not a training configuration for a new experiment.
  Before retraining, point the model workflow to these manifests, validate its
  source-feature cache against current DNA and padding, recheck online W&B, and
  report a pilot/settings within the agreed <30-minute pilot and <12-hour total
  compute limits. No new benchmark score is available yet.

## Reproduction and artifacts

Run from `/mnt/storage/qc2358/CTDecoder_TP53`:

```bash
.venv/bin/python data/ltr10_evolution/processing/2026-11-16_branch_split/scripts/build_split.py --config tests/2026-11-16_ltr10_branch_split/config/workflow.yaml
.venv/bin/python data/ltr10_evolution/processing/2026-11-16_branch_split/scripts/diagnose_split.py --config tests/2026-11-16_ltr10_branch_split/config/workflow.yaml
.venv/bin/python data/ltr10_evolution/processing/2026-11-16_branch_split/scripts/verify_split.py --config tests/2026-11-16_ltr10_branch_split/config/workflow.yaml
```

- [Frozen manifests and audit](../../../data/ltr10_evolution/processed/2026-11-16_branch_split).
- [Processing note and software details](../../processing/ltr10_evolution/2026-11-16_branch_split/README.md).
- [Machine-readable difficulty summary](../../../results/phylogeny/branch_split/difficulty_summary.json).
- [Per-sequence nearest-training search](../../../results/phylogeny/branch_split/nearest_training_sequence.tsv).
- [Independent verification](../../../results/phylogeny/branch_split/verification.json).
- [PDF figure](../../../results/phylogeny/branch_split/test_difficulty.pdf).

Verification independently reproduces the selected-edge size optimum and all
7,736 recursive pairs, checks all observed pair coordinates and exclusions,
compares 128 tree distances with BioPython path sums, reconstructs random
validation membership, checks species/group weights, and repeats ten nearest
sequence searches without pruning. Source DNA, tree, and earlier runs remain
unchanged. Re-running the builder verifies hashes instead of replacing a frozen
split under changed inputs or code.
