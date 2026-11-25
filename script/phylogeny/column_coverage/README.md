# Column-coverage diagnostics for the joint LTR10 alignment

**Question:** How many alignment columns remain at each minimum coverage
percentage, and how much observed DNA remains for individual sequences?

**Inputs:** The existing [joint alignment](../../../data/ltr10_evolution/processed/2026-11-16_joint_tree/joint_alignment.fa)
and its tip metadata, from the revised nine-primate, 15,474-copy collection.
The alignment contains 15,058 columns and 7,525,199 observed DNA bases. The
existing 20%, 50%, and 80% column masks and per-copy counts provide independent
cross-checks. No source DNA, alignment, tree, or training artifact is modified.

**Method:** Count A/C/G/T entries in every column and divide by the total
15,474 sequences. Every copy has equal weight, matching the existing tree
workflow; this is not an equal-species calculation. Keep columns whose known-base
count is at least `ceil(threshold_percent * 15474 / 100)`. Evaluate every integer
percentage from 0 to 100, plus 0.01%, 0.05%, 0.1%, 0.2%, and 0.5%: 106 thresholds.
Zero percent is the unfiltered baseline. Coverage describes presence of known
DNA, not identity among bases or confidence in their alignment.

At every threshold, record the number of columns, total observed bases retained,
minimum/5th-percentile/median/maximum bases per copy, and copies with fewer than
100 bases or no bases. The 100-base flag is descriptive; it is not a validated
placement criterion and excludes no records. All copies remain represented in
the diagnostic, including those that would become all-gap under strict filters.

**Commands:** From the repository root:

```bash
.venv/bin/python tests/2026-11-16_ltr10_column_coverage/scripts/diagnose_coverage.py --config tests/2026-11-16_ltr10_column_coverage/config/diagnostic.yaml
```

**Findings:**

| Required coverage | Columns retained | All observed DNA retained | Minimum bases per copy | Copies with fewer than 100 bases |
| --- | ---: | ---: | ---: | ---: |
| 0% (no filter) | 15,058 | 100.00% | 200 | 0 |
| 1% | 1,264 | 98.42% | 124 | 0 |
| 5% | 930 | 96.91% | 104 | 0 |
| 10% | 787 | 94.69% | 103 | 0 |
| 20% (current tree) | 692 | 91.58% | 97 | 1 |
| 30% | 602 | 86.89% | 87 | 3 |
| 50% | 483 | 77.27% | 66 | 7 |
| 80% | 232 | 42.97% | 13 | 621 |
| 90% | 136 | 26.26% | 0 | 944 |
| 95% | 34 | 6.68% | 0 | 15,474 |
| 99% | 0 | 0.00% | 0 | 15,474 |

The sharp initial drop reflects many sparsely occupied columns: a 1% cutoff
removes 91.61% of columns but only 1.58% of observed DNA entries across all copies.
At 20%, just 4.60% of alignment columns remain, but those columns contain 91.58%
of all observed bases. Column retention therefore differs substantially from DNA
retention. The remaining curve does not uniquely establish 20% as an optimal
cutoff. Increasing the cutoff to 80% loses more than half of observed DNA and
leaves 621 copies with fewer than 100 bases. At 90%, 200 copies have no bases left.

These measurements describe available evidence. They do not establish that
sparse columns are errors, that retained columns are correctly aligned, or that
any particular tree is biologically correct. Rare genuine sequence features may
occur in sparse columns. Threshold interpretation should also consider the
[existing tree sensitivity results](../../../results/phylogeny/joint_tree/tree_sensitivity.json).
No automatic threshold selection or new tree inference is performed.

**Status and checks:** Complete; script exited successfully. All 15,474 ungapped
sequences match their recorded hashes and lengths. Column and per-sequence totals
agree at all 106 thresholds, counts decrease monotonically, and the 0% baseline
preserves every observed base. The 20%, 50%, and 80% masks match the saved masks
exactly, and every per-sequence count agrees with the original saved counts and
an independent direct boolean-slice calculation. Input and tree hashes remained
unchanged. Both PNG figures were visually reviewed for readable labels and
unclipped panels. Exact software versions, configuration/script/input/output
hashes, and selected numerical results are recorded in `results/summary.json`.

**Outputs:**

- [Coverage versus columns: PNG](../../../results/phylogeny/column_coverage/coverage_vs_columns.png) and [PDF](../../../results/phylogeny/column_coverage/coverage_vs_columns.pdf).
- [Coverage versus per-sequence evidence: PNG](../../../results/phylogeny/column_coverage/coverage_vs_sequence_evidence.png) and [PDF](../../../results/phylogeny/column_coverage/coverage_vs_sequence_evidence.pdf).
- [All 106 threshold summaries](../../../results/phylogeny/column_coverage/coverage_thresholds.tsv).
- [Coverage for every alignment column](../../../results/phylogeny/column_coverage/column_coverage.tsv), using zero-based indices.
- [Per-sequence coverage at existing tree cutoffs](../../../results/phylogeny/column_coverage/sequence_coverage_at_tree_thresholds.tsv).
- [Validation, provenance, versions, and selected results](../../../results/phylogeny/column_coverage/summary.json).
- [Configuration](../../../config/phylogeny/column_coverage/diagnostic.yaml) and [commented implementation](diagnose_coverage.py).
