# Current LTR10-supported spacing features

Question: which features from the latest matrix-factorization/spacing workflow
have LTR10 support, and which offer candidates for a larger evolution-model pilot?

Status: inventory and direct human-sequence recount complete, 22 November 2026.
This extracts existing statistical results and counts motif carriers. It does
not refit the factorization, change the evolution model, or rerun neural inference.

## Inputs and definition

- Current factorization: `../2026-11-18_p53_cpm3_in3_factorization/`, 142 profiles,
  38,928 nonoverlapping regions, 14 modules. The November 22 callout heatmap uses
  this fit. The historical 41,506-region model is a separate result.
- Current spacing catalogue:
  `../../src/motif_grammar/spacing/2026-11-22_renormalized_mask_smoothing/`,
  1,159 features and 2,590 passing feature/module pairs.
- Corresponding TE contribution tests:
  `../../src/motif_grammar/spacing/2026-11-22_renormalized_te_support/`,
  752,803 distinct tests, 99,999 random-removal controls, global BH correction.

A feature specifies a motif model, its orientation, and a range of signed
positions relative to a p53 center. A TE supports the feature when removing
p53-containing regions from that TE subfamily weakens the spacing pattern more
than removing the same number of randomly selected regions (positive delta-z,
global q<0.05). **Strict support** requires that same subfamily to support it
in every module where the feature passes. Partial support is exported separately.
This is evidence of contribution to human spacing profiles, not an evolutionary
conservation test or proof of TF occupancy.

Use exact annotation names LTR10A, B, B1, B2, C, D, E, F, G. Prefix matching
would erroneously include unrelated repeats such as LTR108e_Mam.

## Findings

| Subfamily | Supported in any passing module | Supported in every passing module |
| --- | ---: | ---: |
| LTR10C | 273 | 260 |
| LTR10D | 4 | 1 |
| LTR10E | 2 | 0 |
| LTR10B2 | 1 | 0 |
| Other collection members | 0 | 0 |
| Unique feature union | **280** | **261** |

The 261 strict features use 248 directional PWM identities. Many can describe
overlapping DNA in the same loci, so feature count is not independent sample
size. Of 260 LTR10C features, 214 pass only M12 and 42 pass M05 and M12.
M05 is squamous/mammary epithelial; M12 is pancreatic acinar/gastric. The single
strict LTR10D feature is C00723, ZNF317 direct at −102…−98, in M04.

Useful LTR10C examples (all strict):

| Current ID | Motif model | Orientation | Current interval (bp) | Modules |
| --- | --- | --- | --- | --- |
| C00445 | TEAD1.H14CORE.2.S.C, 19 bases | direct | +80…+84 | M05,M12 |
| C00446 | TEAD1.H14CORE.2.S.C, 19 bases | direct | +89…+93 | M05,M12 |
| C00442 | TEAD1.H14CORE.0.PSM.A, 13 bases | direct | −85…−78 | M12 |
| C00443 | TEAD1.H14CORE.0.PSM.A, 13 bases | direct | +84…+88 | M12 |
| C00088 | FOSB.H14CORE.1.M.C | direct | +34…+38 | M12 |
| C00106 | GABPA.H14CORE.0.PSM.A_RC | RC | +99…+103 | M12 |
| C00412 | SPI1.H14CORE.0.P.B_RC | RC | +47…+51 | M12 |
| C00413 | SPI1.H14CORE.0.P.B_RC | RC | +52…+56 | M12 |
| C00414 | SPI1.H14CORE.0.P.B_RC | RC | +99…+104 | M05,M12 |
| C00825 | ZN516.H14CORE.0.S.C | direct | +199…+203 | M12 |
| C00826 | ZN516.H14CORE.0.S.C_RC | RC | +197…+201 | M12 |

Direct/RC specify orientation relative to strand-oriented p53, not chromosome
strand. Positive/negative positions are measured in that same p53 direction.

**The current focal interval is +80…+84**, whereas our pilot used historical
U00832 at +80…+85. The TEAD19 matrix and center convention are identical; this
is a new catalogue interval, not a coordinate correction. Keep the prior pilot
as originally defined. There is **no +63 TEAD feature** in the current catalogue;
that comparison arose from naturally occurring sites in the evolution dataset.
Absence from this human catalogue does not establish neutrality or poor retention.

## Available sequence counts and interpretation

The current human atlas contains 128 LTR10-contained p53 anchors, including
93 LTR10C. It is a human accessibility-selected collection, not the nine-primate
evolution dataset. For example, the core table's 288 local-hit anchors for
C00445 include non-LTR10 sequences. They must not be called 288 LTR10 examples.
Likewise, a removal group's size includes anchors without the focal partner hit.

The companion CPU scan counts actual feature-positive LTR10 anchors and flags
whether each partner motif lies inside the same annotated repeat. This boundary
flag matters because our neural model receives only observed TE sequence.
Those human counts do not establish independent evolutionary examples or
membership in the current model crops; that requires a separate mapping.

Actual LTR10C anchor counts (out of 93) from the CPU scan are:

| Feature | Human LTR10C anchors with an interval hit |
| --- | ---: |
| TEAD19 +80…+84 | 64 |
| TEAD19 +89…+93 | 61 |
| TEAD13 −85…−78 | 56 |
| TEAD13 +84…+88 | 60 |
| FOSB +34…+38 | 66 |
| SPI1 RC +47…+51 | 76 |
| SPI1 RC +52…+56 | 71 |
| SPI1 RC +99…+104 | 65 |
| GABPA RC +99…+103 | 59 |
| ZNF516 +199…+203 | 40 |
| ZNF516 RC +197…+201 | 33 |

All partner footprints listed above lie inside the same annotated LTR10 repeat
as their p53 anchor. Counts include qualifying atlas anchors regardless of module;
the exports also give counts restricted to passing modules. One anchor can carry
several features, so these counts cannot be summed to obtain independent sequences.

The scan reproduces the existing condition `score > p=0.001 threshold AND score >0`.
It independently verifies all 191,104 candidate calls, including negative calls,
using direct letter-weight sums. Maximum FP32 score discrepancy is 2.697e-6.
All 13,671 positive motif placements were also checked against genomic DNA in the
correct orientation. There are 12,253 feature/anchor presences, of which 12,140
have at least one hit inside the annotated repeat. The scan used CPU only.

Two supported features have no above-threshold local LTR10 hits: C00232 MYBL2
(strict) and C00523 ZBED5 RC (partial). This is possible because the original
removal statistic sums positive PWM scores, including scores below the local-hit
threshold. A supported aggregate feature is not automatically a confirmed motif
occurrence. Direct carrier counts should therefore precede model-panel selection.

For a larger model pilot, use this current list to inventory motif carriers
across the nine-primate sources before selecting a panel. The previous requirement
that a source contain several features around the same p53 anchor greatly reduced
the candidate pool. Separate feature cohorts may increase coverage, but they
require matching motif strength, source background, distance, and related groups
before attributing a difference to spacing. Overlapping motif calls must not be
counted as independent controls. Training/validation/test exposure remains relevant.

## Outputs and reproduction

- [Full strict list with actual carrier counts](../../../results/interpretation/feature_inventory/ltr10_features_strict_support_with_anchor_counts.tsv): 261 features.
- [Any support](../../../results/interpretation/feature_inventory/ltr10_features_any_support.tsv): 280 features.
- [Partial only](../../../results/interpretation/feature_inventory/ltr10_features_partial_only.tsv): 19 features.
- [Per-module statistical evidence](../../../results/interpretation/feature_inventory/ltr10_significant_module_evidence.tsv).
- [Selected examples](../../../results/interpretation/feature_inventory/selected_features_for_review.tsv).
- [Selected examples with carrier counts](../../../results/interpretation/feature_inventory/selected_features_with_anchor_counts.tsv).
- [All human carrier counts](../../../results/interpretation/feature_inventory/anchor_hit_counts.tsv),
  [genomic hit ledger](../../../results/interpretation/feature_inventory/anchor_hit_ledger.tsv.gz), and
  [source anchors](../../../results/interpretation/feature_inventory/anchor_hit_source_anchors.tsv).
- [Subfamily counts](../../../results/interpretation/feature_inventory/subfamily_summary.tsv).
- [Historical/current correspondence](../../../results/interpretation/feature_inventory/historical_feature_correspondence.tsv).
- [Provenance](../../../results/interpretation/feature_inventory/inventory_receipt.json): exact inputs, outputs, software,
  configuration, and script hashes.

Run from the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python tests/2026-11-22_ltr10_current_feature_inventory/scripts/build_inventory.py
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python tests/2026-11-22_ltr10_current_feature_inventory/scripts/count_anchor_hits.py
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python tests/2026-11-22_ltr10_current_feature_inventory/scripts/build_inventory.py --with-anchor-counts
```

The extraction independently reconstructs strict support from module-level
significance, then checks it against the saved panel summary. A separate review
confirmed all support module sets, motif identities, coordinates, catalogue
memberships, historical correspondences, and inventory hashes. Existing
scientific result files are read only.

The scan's separate `results/anchor_hit_receipt.json` records software and input/
output hashes. It reuses the earlier whole-genome hash provenance and checks
current FASTA size, rather than claiming to rehash the entire 3.15-GB reference;
each fetched 535-base context has a new sequence hash. Exact commands above use
the existing repository environment (Python 3.13.12, pandas 3.0.5, NumPy 2.5.1,
PyTorch 2.11.0+cu128, pysam 0.24.0); CUDA was not used for this inventory.
