# LTR10 annotation segments of at least 200 bases

- **Purpose and date:** 2026-11-14. Apply the human sequence-collection strategy
  from Ivancevic et al. Figure 1e independently to nine primate genomes. Keep
  annotated fragments instead of requiring verified whole-repeat boundaries.
- **Source and inputs:** cached complete UCSC `rmsk.txt.gz` tables and matching
  genome FASTA/twoBit files under `../../raw/nine_species_v3/<assembly>/`.
  `source_manifest.json` preserves the download URLs, retrieval times, byte
  counts and source checksums from acquisition. The current compressed annotation
  checksum is verified. Every extracted string is independently checked against
  the original twoBit genome. Genome source hashes are inherited from acquisition;
  this run does not rehash the complete twoBit files.
- **Assemblies:** hg38, panTro6, panPan2, gorGor4, ponAbe3, nomLeu3, rheMac10,
  macFas5 and chlSab2. Historical RepeatMasker/library versions for these tracks
  are not recorded. This follows the paper's strategy; it does not claim that
  all species were annotated with its human Dfam 2.0 / RepeatMasker 4.0.6 release.
- **Software:** repository `.venv`, Python with pysam and BioPython; exact package
  versions, command, configuration/script hashes, and timing are in `receipt.json`.
  Python performs the same strand-aware extraction and >=200 length test as the
  paper's bedtools/VSEARCH steps. It does not run VSEARCH or reannotate genomes.
- **Membership:** explicit LTR10A, B, B1, B2, C, D, E, F, G annotation names identify
  the LTR10 collection. Labels remain metadata; all records have homology group
  `LTR10`. Inclusion still depends on existing LTR10 annotation, not de novo discovery.
- **Parameters:** minimum length 200 bases, inclusive; no maximum length;
  four workers. Preserve original zero-based, half-open genomic intervals and
  orient minus-strand DNA once. Do not merge fragments, extend boundaries, enforce
  consensus coverage/identity, require orthology, or require known repeat ends.
  Exact duplicate intervals would be consolidated with provenance; identical
  strings at different loci are retained. No duplicate intervals were found.
  Unknown DNA letters, alternate/patch regions, and incomplete/unknown native
  context remain as flags. Optional +/-512-base context is extracted without
  affecting admission. Invalid coordinates or unavailable reference sequence
  cannot produce a sequence and are recorded in the exclusion table.

Run from `/mnt/storage/qc2358/CTDecoder_TP53`:

```bash
.venv/bin/python -u data/ltr10_evolution/processing/2026-11-14_annotation_min200/scripts/curate.py --config tests/2026-11-14_ltr10_annotation_segments/config/curation.yaml
.venv/bin/python -m pytest -q tests/2026-11-14_ltr10_annotation_segments/scripts/test_curation.py
```

- **Outputs:** `../../processed/2026-11-14_annotation_min200/` contains
  `sequences.fa`, `copies.jsonl`, `segments.tsv`, `source_contexts.json`,
  `counts_by_species.tsv`, `exclusions.tsv`, exact/reverse-complement sequence
  groups, original annotations, prior-v3 flags, source provenance, and QC receipts.
  Previous datasets, splits, tree distances, features and trained models remain
  versioned artifacts; this new collection has not yet been used for training.
- **Counts:** 19,008 annotation rows; 15,668 rows at least 200 bp; 15,615 extracted
  segments. The 53 length-qualified extraction failures have unavailable contigs.
  There are 3,340 shorter rows. Exclusion reasons overlap: the 70 unavailable-contig
  flags include 17 already below 200 bases. No count should sum overlapping reasons.
  Human contributes 1,904 extracted segments. These are annotation segments, not
  a reconstructed count of complete biological insertions.
- **Retained variation:** lengths 200–1,806 bases, median 505; 39 segments contain
  unknown DNA letters; 102 lie on identified alternate/patch contigs. Native context
  contains unknown bases for 636 segments and is short at contig edges for 53.
  These flags do not exclude segments. 6,835 retained segments have no associated
  accepted v3 candidate; old merged/corrected copies and new annotation segments
  are different counting units.
- **Checks:** all 15,615 extracted segments exactly match the independent twoBit
  source in the correct strand. The context substring matches each segment.
  Three tests check the inclusive 200-base threshold, retention of uncertain
  context and unknown letters, reverse-strand extraction, and invalid coordinates.
- **Training meaning:** a target is the observed annotated segment. Its stop
  marker will mean the end of that record, not proof of an ancestral or biological
  LTR endpoint. Unknown positions must be preserved and omitted from target loss;
  they must not be filled with reference DNA. Overlapping/duplicate/related loci
  and alternate haplotypes must be grouped when making new splits. Usable sequence
  overlap and distance evidence still determine pairs; matching subfamily names
  are not required. These downstream changes are recorded in `training_contract.json`
  and are not implemented by this extraction-only run. Existing v3 training and
  feature code must not be assumed to support the new unknown-base contract.
- **Limits:** this broader set includes partial copies, annotation-boundary errors,
  assembly ambiguities and uneven annotation sensitivity across species. The earlier
  8,778-copy tree audit does not validate a tree on this new collection. No new tree,
  split, pair manifest, CNN cache, pilot, or full training was run in this step.
- **Reference:** [Ivancevic et al., Science Advances (2024), Figure 1e and
  Evolutionary analysis of LTR10 sequences](https://doi.org/10.1126/sciadv.ado1218).
  The authors' pooling/alignment/PCA is distinct from their consensus-sequence tree.

**Status:** curation and native-sequence checks complete; downstream modeling
requires a newly versioned split/pair workflow and the recorded segment semantics.
