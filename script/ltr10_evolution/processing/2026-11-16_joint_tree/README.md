# Joint LTR10 tree from the revised nine-primate collection

- **Purpose and date:** 2026-11-16. Rebuild the joint alignment and phylogenetic
  tree from the 15,474-record collection after excluding 39 unknown-base records
  and 102 human alternative-assembly records from the original cohort.
- **Source and inputs:** `data/ltr10_evolution/processed/2026-11-16_no_alt/`.
  Every source output checksum is verified. Download URLs, retrieval times and
  native genome verification remain in the curation provenance chain; no new
  biological data are downloaded. Retained copies remain annotation segments,
  including fragments, rather than reconstructed complete insertions.
- **Samples and references:** Nine primates, using hg38, panTro6, panPan2,
  gorGor4, ponAbe3, nomLeu3, rheMac10, macFas5 and chlSab2. Original zero-based,
  half-open genome coordinates and repeat-oriented DNA are preserved. Historical
  RepeatMasker/library releases are not recorded. Subfamily and species labels
  annotate outputs but do not constrain the alignment or tree topology.
- **Software:** Repository `.venv` with BioPython, NumPy, SciPy, PyYAML and
  matplotlib; existing MAFFT and FastTree binaries. Exact versions are written
  to `software_versions.json`; script, executable and input fingerprints are
  recorded in the preparation and external-stage receipts.
- **Parameters:** Inherit the previous protocol: six threads, seed 20261114,
  MAFFT `--nuc --retree 2 --maxiterate 0`, and FastTree `-nt -gtr -gamma`.
  Select columns containing known DNA in at least 20% of records for the main
  tree; repeat with 50% and 80% for sensitivity diagnostics. These masks remove
  columns only; all 15,474 records remain in each tree. FastTree uses GTR/CAT20
  topology inference and Gamma20 branch-length rescaling, not GTR+G4. Gaps are
  missing data, not a fifth nucleotide. No outgroup or ancestral root is supplied.
  Keep all native sequence bases in the full alignment. The old tree does not
  initialize the new inference. Compare the new tree to the old tree on matching
  retained copy IDs, with 2,000 reproducible randomly sampled distance pairs.

Run from `/mnt/storage/qc2358/CTDecoder_TP53`:

```bash
.venv/bin/python -u data/ltr10_evolution/processing/2026-11-16_joint_tree/scripts/build_tree.py --config tests/2026-11-16_ltr10_joint_tree/config/workflow.yaml
.venv/bin/python data/ltr10_evolution/processing/2026-11-16_joint_tree/scripts/verify_tree.py --config tests/2026-11-16_ltr10_joint_tree/config/workflow.yaml
```

- **Outputs:** Shared artifacts under
  `data/ltr10_evolution/processed/2026-11-16_joint_tree/`: full alignment,
  coverage-masked alignments, all three inferred trees, selected tree, selected
  tree with species/copy labels, tip metadata, observed-base counts, exact column
  maps and receipts. Figures, sampled distances and checks are under
  `tests/2026-11-16_ltr10_joint_tree/results/`.
- **Checks and limitations:** Verify membership, sequence preservation, column
  mappings, finite nonnegative branch lengths and the retained DNA evidence for
  every tip. Independently recompute coverage masks and compare saved distances
  with BioPython's direct tree distances. Recheck source and historical artifact
  hashes after completion. Coverage-mask diagnostics share one alignment and do
  not establish biological ground truth. The previous independent alignment and
  IQ-TREE panel are not rerun or relabelled as current-cohort validation. Future
  held-out sequences participate in this whole-cohort preprocessing, as before.

**Scope:** Tree preparation only. No training, feature extraction, split or
training-pair construction is performed. All prior datasets, trees and completed
benchmark artifacts remain unchanged. Final counts and verification status are
reported in the linked experiment README and machine-readable reports.

**Status and findings:** Complete. The full alignment has 15,058 columns; the
20%/50%/80% masks retain 692/483/232 columns, respectively. All trees contain
15,474 tips. The main tree's minimum observed coverage is 97 bases, with one tip
below 100. The build took 330.98 seconds. Independent read-back verified all
original strings, recomputed all masks, checked names and branch lengths, and
matched 24 distances using a separate path-summation implementation. Historical
and input artifacts passed their recorded checksums.

Distance-rank correlations across 2,000 diagnostic pairs are 0.790 (20% versus
50%), 0.556 (20% versus 80%), and 0.826 (new versus previous tree on retained
copies). These values and changes in branch partitions preserve a clear warning
that biological placements are sensitive to alignment-column choices. No
biological-ground-truth claim is made. See the
[experiment findings](../../../../tests/2026-11-16_ltr10_joint_tree/README.md) and
[independent verification](../../../../tests/2026-11-16_ltr10_joint_tree/results/verification.json).

The FastTree version-command banner records the environment's default thread
count; actual inference uses six threads, set explicitly by `OMP_NUM_THREADS`
and confirmed in the inference stderr logs and stage receipts.
