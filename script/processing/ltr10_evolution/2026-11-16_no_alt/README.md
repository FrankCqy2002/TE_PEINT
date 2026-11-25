# LTR10 collection with known bases and no alternative assembly records

- **Purpose and date:** 2026-11-16. Apply the user's preference for one assembly
  representation by excluding `_alt` records and retaining non-alt records.
- **Source and inputs:** `data/ltr10_evolution/processed/2026-11-16_acgt_only/`.
  All parent output checksums are verified before and after processing. Original
  downloads, extraction and independent genome verification remain documented in
  the parent provenance chain back to `2026-11-14_annotation_min200`. Nothing is
  downloaded in this run; historical source files are preserved.
- **Samples and references:** Same nine species and assemblies (hg38, panTro6,
  panPan2, gorGor4, ponAbe3, nomLeu3, rheMac10, macFas5, chlSab2). DNA remains
  repeat-oriented, with original zero-based half-open genomic coordinates.
  Historical annotation-library versions are not recorded.
- **Software:** Repository `.venv` Python and PyYAML. Versions, commands and
  script/configuration/helper fingerprints are recorded in `receipt.json`.
- **Parameters:** Exclude whole records whose chromosome name ends in `_alt`.
  Keep all other contigs, including unplaced/unlocalized sequences. The previous
  exclusion of all unknown-base records and minimum 200-base length remain in
  force. Do not trim sequences, merge loci, impose orthology requirements, or
  remove identical sequences occurring at different non-alt locations. No random
  sampling or parallel processing is used.

Run from `/mnt/storage/qc2358/CTDecoder_TP53`:

```bash
.venv/bin/python data/ltr10_evolution/processing/2026-11-16_no_alt/scripts/filter_sequences.py --config data/ltr10_evolution/processing/2026-11-16_no_alt/config/curation.yaml
```

- **Outputs:** `data/ltr10_evolution/processed/2026-11-16_no_alt/` contains the
  filtered `copies.jsonl`, `sequences.fa`, `segments.tsv`, exact-sequence group
  memberships/sizes, species counts, `exclusions.tsv`, QC, provenance and updated
  training contract. Exclusions list this run's alternative records only; the
  39 unknown-base exclusions remain in the parent's exclusion table.
- **Checks and limitations:** Verified counts are 15,576 input, 102 excluded
  human `_alt` records, and 15,474 retained across nine species. Human records
  decrease from 1,904 to 1,802. Other species counts do not change. This is an
  assembly-label policy, not a proof that all excluded sequences are identical
  to retained sequences or individually matched to primary counterparts. It can
  omit alternative-specific variation. Retained records and sequences must be
  exactly unchanged; no unknown bases or `_alt` records may remain.

**Status:** Complete. Independent read-back [validation](../../../../results/processing/ltr10_evolution/2026-11-16_no_alt/validation.json) passed:
the new records are exactly the parent minus its 102 `_alt` records; FASTA,
exclusions, species counts and exact-sequence group sizes agree. Every saved
output checksum for the original collection, ACGT-only parent and new collection
passed. All nine species remain; 15,474 records contain only known DNA bases.

**Scope:** This collection supersedes the ACGT-only version as input for the
next preparation run. The completed benchmark, tree, splits, pairs and model
checkpoints remain associated with the original 15,615-record collection.
No tree or training is rebuilt here. Before another fit, downstream artifacts
must be versioned for this revised cohort; old receipts must not be reused as
if they described this dataset.
