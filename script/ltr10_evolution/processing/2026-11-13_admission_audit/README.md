# Audit of LTR10 benchmark admission

- **Purpose and date:** reconstruct the restrictive v2 selection funnel after
  user review on 13 November 2026. This run audits stored decisions; it does not
  admit new copies, change splits, or train models.
- **Inputs:** `data/ltr10_evolution/processed/2026-11-13_v2/` candidate records,
  boundary proposals, accepted copies and data audit. Exact input and script
  hashes are in the output receipt. Original public download provenance is in
  the preceding `2026-11-13_v1` processing note; historical annotation-library
  versions remain not recorded.
- **Samples:** the same nine primate assemblies and nine allowlisted LTR10
  subfamilies as v2. Coordinates remain zero-based, half-open.
- **Software:** Python standard library; runtime version recorded in the receipt.
- **Parameters:** reproduce existing sequence exclusions, orthology requirement,
  consensus exclusions, annotation-end tolerance of two bases, and minimum four
  eligible copies per orthology locus. No new biological thresholds are fitted.

Run from `/mnt/storage/qc2358/CTDecoder_TP53`:

```bash
.venv/bin/python data/ltr10_evolution/processing/2026-11-13_admission_audit/scripts/audit_selection.py --source data/ltr10_evolution/processed/2026-11-13_v2 --output data/ltr10_evolution/processed/2026-11-13_admission_audit
```

- **Outputs:** `selection_funnel.tsv` (counts per subfamily at successive gates)
  and `selection_audit.json` (overlapping exclusion flags, provenance and checks)
  in `data/ltr10_evolution/processed/2026-11-13_admission_audit/`.
- **Findings:** LTR10A decreases from 2,614 candidates to 2,354 after sequence QC,
  1,631 after orthology, 167 after consensus criteria, 42 after annotation-end
  criteria, five in loci with four eligible copies, and zero accepted. Copy
  boundary review was coupled to tree eligibility. Consensus coverage also
  penalizes internal deletions, so it is not an independent end-confidence test.
- **QC and limitations:** accepted IDs and total candidate count must exactly
  match the stored v2 dataset/audit. The audit does not establish which excluded
  copies have trustworthy ends or pair distances. No rejected copy has been
  silently reclassified as a valid training target.

This run also supplies four native sequence fixtures for verifying the proposed
deeper convolutional encoder. `scripts/fetch_convolution_contexts.py` selects the
first accepted human and chimpanzee copy on each strand, fetches 512 bp of native
context on each side from UCSC, and verifies the oriented source against retained
DNA. Raw responses are cached with hashes; source URLs and coordinates are in
`data/ltr10_evolution/raw/convolution_review_v3/native_contexts.json`. These four
copies are numerical/coordinate fixtures, not a revised training cohort.

```bash
.venv/bin/python data/ltr10_evolution/processing/2026-11-13_admission_audit/scripts/fetch_convolution_contexts.py
```

The experiment README records independent TensorFlow and PyTorch verification
commands and software versions. No new training or W&B run was started here.
