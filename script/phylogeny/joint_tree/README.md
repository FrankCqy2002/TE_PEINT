# Joint LTR10 phylogeny after unknown-base and alternative-record exclusions

**Question:** What joint LTR10 tree is obtained from the revised 15,474-segment,
nine-primate collection using the previously selected method?

**Inputs:** [Revised collection](../../../data/ltr10_evolution/processed/2026-11-16_no_alt).
All observed DNA is A/C/G/T, every segment is at least 200 bases, and `_alt`
records are excluded. Subfamily names remain descriptive metadata. Fragments
and identical sequences at distinct retained locations remain in the collection.

**Method:** Fresh MAFFT alignment and FastTree inference with the previous
six-thread/seed/settings protocol. The primary tree uses columns with observed
DNA in at least 20% of sequences; 50% and 80% versions assess sensitivity.
The diagram's root is for display only. Branch lengths describe estimated
substitutions per base, not time in years or known ancestral direction.

**Commands:** From the repository root:

```bash
.venv/bin/python -u data/ltr10_evolution/processing/2026-11-16_joint_tree/scripts/build_tree.py --config tests/2026-11-16_ltr10_joint_tree/config/workflow.yaml
.venv/bin/python data/ltr10_evolution/processing/2026-11-16_joint_tree/scripts/verify_tree.py --config tests/2026-11-16_ltr10_joint_tree/config/workflow.yaml
```

**Status:** Complete. The build and independent read-back audit both exited
successfully. All 15,474 tips are present exactly once, every ungapped DNA string
matches the input, all branch lengths are finite and nonnegative, and 24 sampled
distances match independent BioPython calculations in both tree-name formats.
Every recorded source/historical artifact checksum passed. The PNG was visually
reviewed for readable labels, legend and scale. The full build took 330.98 seconds
(5.52 minutes), excluding the subsequent independent read-back audit.

**Findings:** The complete alignment contains 15,058 columns and preserves
7,525,199 observed bases. Every coverage mask retains all 15,474 tips, with no
tip entirely lacking observed DNA.

| Known-DNA coverage required per column | Retained columns | Fewest observed bases per tip | Tips below 100 observed bases |
| --- | ---: | ---: | ---: |
| **20% — selected tree** | **692** | **97** | **1** |
| 50% — sensitivity check | 483 | 66 | 7 |
| 80% — sensitivity check | 232 | 13 | 621 |

The selected tree has median FastTree local support 0.895; 33.62% of internal
branches have local support at least 0.95. These values are not bootstrap
probabilities or proof of biological correctness. No sequence is removed for
weak placement or low coverage.

Across 2,000 fixed random pairs, distance-rank correlation is 0.790 between the
20% and 50% trees, 0.556 between the 20% and 80% trees, and 0.826 between the new
20% tree and the previous tree restricted to the same retained copy IDs.
These comparisons show substantial sensitivity despite broadly related distance
rankings. About 92.77% of the selected tree's strongly supported splits also
appear in the 50% tree. Exact deeper branch partitions are much less stable;
the full statistics are retained in `tree_sensitivity.json`. Exact partition
comparisons can also count rearrangements involving identical sequences and
zero-length branches. The sampled pairs are tree diagnostics, not training pairs.

**Interpretation:** This is a completed joint-tree reconstruction, not a
validated evolutionary ground truth. All three current trees share one alignment.
The earlier independent alignment/IQ-TREE diagnostic was not repeated on the new
cohort, and its historical uncertainty is not declared resolved. The inferred
root is arbitrary; the whole-cohort tree includes potential future test records.

**Artifacts:**

- [Configuration](../../../config/phylogeny/joint_tree/workflow.yaml).
- [Processing record](../../processing/ltr10_evolution/2026-11-16_joint_tree/README.md).
- [Shared tree/alignment artifacts](../../../data/ltr10_evolution/processed/2026-11-16_joint_tree).
- [Selected tree with readable species/copy names](../../../data/ltr10_evolution/processed/2026-11-16_joint_tree/selected_tree_copy_names.nwk).
- [Tree report](../../../results/phylogeny/joint_tree/tree_report.json).
- [Coverage and prior-tree sensitivity](../../../results/phylogeny/joint_tree/tree_sensitivity.json).
- [Independent verification](../../../results/phylogeny/joint_tree/verification.json).
- [Tree diagram](../../../results/phylogeny/joint_tree/selected_joint_tree.pdf).

No model training is part of this run. Earlier models and reported scores still
refer to their original 15,615-record input collection.

**Follow-up diagnostic:** The [column-coverage analysis](../column_coverage/README.md)
plots retained columns and per-sequence DNA across 106 cutoffs from 0% to 100%.
It uses this saved alignment and leaves the tree selection unchanged.

**Data split:** The [branch-split follow-up](../branch_split/README.md)
uses this selected tree for the agreed 80/20 holdout, PEINT cherry pairing,
random development validation, and pre-training difficulty diagnostics.
