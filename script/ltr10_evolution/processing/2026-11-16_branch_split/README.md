# LTR10 branch split and cherry-pair processing

- **Purpose and date:** 2026-11-16; freeze a single-edge approximately 80/20
  development/test split of the revised nine-primate LTR10 tree, use PEINT
  recursive cherry pairs, and sample 15% of directed development records for
  validation. Produce pre-training difficulty measurements.
- **Source and inputs:** `../../processed/2026-11-16_no_alt/copies.jsonl` and its
  receipt; `../../processed/2026-11-16_joint_tree/{tips.tsv,joint_alignment.fa,
  selected_tree.nwk,joint_occ50.nwk,joint_occ80.nwk}`; prior retained grouping
  evidence and tip sequence hashes from `../../processed/2026-11-14_fragment_model/`.
  Local paths are relative to this note. No downloads occurred in this run.
  Input hashes are in `../../processed/2026-11-16_branch_split/split_receipt.json`.
- **Samples and references:** 15,474 repeat-oriented DNA segments, all A/C/G/T
  and at least 200 bases, from chlSab2, gorGor4, hg38, macFas5, rheMac10, nomLeu3,
  panPan2, panTro6, and ponAbe3. Native sequence coordinates in pair manifests
  are zero-based, half-open. Genome coordinates and original annotations are
  retained in the source database. Annotation/library historical version details
  are inherited from the source notes; unknown versions are not recorded.
- **Software:** Existing `.venv`; Python 3.13.12, BioPython 1.88, NumPy 2.5.1,
  PyTorch 2.11.0+cu128, PyYAML 6.0.3, Edlib 1.3.9.post1. PyTorch is used only for
  seeded random splitting; this run does not use a GPU. Plotting uses the existing
  Matplotlib environment. Package list is saved with the frozen manifests.
- **Parameters:** [YAML](../../../../tests/2026-11-16_ltr10_branch_split/config/workflow.yaml)
  records all policies: target test fraction 0.20, random validation fraction
  0.15 of eligible development directions, seed 20261114, six CPU workers,
  minimum shared known bases 150, 95% retained containment edges for group weights,
  existing selected-tree coverage 20%, 50/80% sensitivity trees. Tree edges are
  selected by leaf counts only. Newick child order is preserved, with original
  parent last after rerooting. PEINT source pinned at
  `cd145ec50e67f4cc526a8d556c3aca05d55012bd`; cited in the exploration report.
  No models, tree parameters, or annotation thresholds are fitted in this run.

Commands are run from `/mnt/storage/qc2358/CTDecoder_TP53`:

```bash
.venv/bin/python data/ltr10_evolution/processing/2026-11-16_branch_split/scripts/build_split.py --config tests/2026-11-16_ltr10_branch_split/config/workflow.yaml
.venv/bin/python data/ltr10_evolution/processing/2026-11-16_branch_split/scripts/diagnose_split.py --config tests/2026-11-16_ltr10_branch_split/config/workflow.yaml
.venv/bin/python data/ltr10_evolution/processing/2026-11-16_branch_split/scripts/verify_split.py --config tests/2026-11-16_ltr10_branch_split/config/workflow.yaml
```

- **Outputs:** `../../processed/2026-11-16_branch_split/` contains all-copy outer
  memberships, all candidate cherries and reasons, three eligible directed-pair
  TSVs, cut subtrees, branch audit, composition, cross-branch grouping edges,
  training-only distance bins, software versions, and checksummed receipts.
  The diagnostic TSVs, JSON, PNG/PDF, and verification report are under
  `../../../../tests/2026-11-16_ltr10_branch_split/results/`. No source data are
  duplicated or removed. Old manifests and benchmark runs are unchanged.
- **Checks:** 12,377 development copies and 3,097 test copies; 10,195 training,
  1,799 validation, and 3,012 test directed examples. All nine species occur in
  every fold. All 7,736 candidate-pair coordinate definitions were independently
  checked; 233 pairs are ineligible and one copy on each side remains unpaired.
  128 independent distance checks, deterministic validation reconstruction,
  weight checks, and ten unbounded exhaustive nearest-sequence checks pass.
- **Limitations:** The test branch is almost entirely LTR10F; local support is
  0.643 and exact boundary varies under alternate column masks. Random validation
  intentionally shares sequences/reverse examples with training. There are no
  exact full-sequence test/training matches, but some historical locus/overlap/
  short-fragment similarity links cross the cut. Whole-data tree and alignment
  were used before splitting. Raw alignment gaps are not verified evolutionary
  events. The old containment candidate search was not exhaustive; the new
  directed, full-query edit-distance search is exhaustive. No new neural result
  or claim of broad subfamily generalization follows from this preprocessing.

See the [plain-language workflow and numerical report](../../../../tests/2026-11-16_ltr10_branch_split/README.md).
