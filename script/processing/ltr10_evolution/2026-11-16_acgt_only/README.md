# LTR10 collection containing known DNA bases only

- **Purpose and date:** 2026-11-16. Exclude the entire annotation segment whenever
  its observed DNA contains an unknown base, as requested by the user. Keep
  fragments of at least 200 bases and retain alternative-region records.
- **Source and inputs:** The completed `2026-11-14_annotation_min200` collection
  under `data/ltr10_evolution/processed/`. Its receipt and every recorded output
  checksum are verified before filtering and again after writing. Download URLs,
  retrieval times and genome checksums remain in the parent source manifest;
  this run downloads nothing.
- **Samples and references:** Same nine species and assemblies as the parent:
  hg38, panTro6, panPan2, gorGor4, ponAbe3, nomLeu3, rheMac10, macFas5, chlSab2.
  Genomic coordinates remain zero-based, half-open; DNA remains repeat-oriented.
  Historical annotation-library versions are not recorded. Existing annotations
  and independent genome-sequence verification are inherited unchanged.
- **Software:** Repository `.venv` Python and PyYAML; exact versions, invocation,
  configuration/script fingerprints and output checksums are in `receipt.json`.
- **Parameters:** Retain only observed strings containing A/C/G/T. Remove whole
  records containing N (or any other unknown symbol); do not trim, fill, stitch,
  realign or deduplicate strings. Minimum inherited length is 200 bases. Retain
  alternative regions with their flags. No random sampling or parallel processing.

Run from `/mnt/storage/qc2358/CTDecoder_TP53`:

```bash
.venv/bin/python data/ltr10_evolution/processing/2026-11-16_acgt_only/scripts/filter_sequences.py --config data/ltr10_evolution/processing/2026-11-16_acgt_only/config/curation.yaml
```

- **Outputs:** `data/ltr10_evolution/processed/2026-11-16_acgt_only/` contains
  `copies.jsonl`, `sequences.fa`, `segments.tsv`, `exact_sequence_groups.tsv`,
  `exclusions.tsv`, species counts, QC, provenance and the updated training
  contract. Exclusions describe this filtering step; the parent's extraction
  exclusions remain in the parent directory. Native-context sequences are not
  copied because the model uses only observed LTR DNA.
- **Checks and limitations:** Verified transition is 15,615 to 15,576 records,
  excluding 39 N-containing segments (1,334 unknown bases). Exclusions are
  green monkey 24, gibbon 9, gorilla 4, bonobo 2. All 102 alternative-region
  records remain; their chromosome names all carry `_alt`, with no `_fix` or
  `_hap` members in the flagged set. This naming check is not an independent
  assembly-quality assessment. Retained sequence/metadata bytes, FASTA membership,
  minimum length, species counts and the absence of unknown bases are checked.

**Status:** Complete. An independent read-back check passed; see
[validation.json](../../../../results/processing/ltr10_evolution/2026-11-16_acgt_only/validation.json). The retained records exactly equal the
ACGT-only subset of the original collection, their FASTA strings agree, the
exclusion list is the exact complement, all 102 alternative records remain,
and every parent and new output checksum passed. No model training was run.

**Scope:** This is the revised input collection for future preparation. The
completed benchmark, its 15,615-tip tree, splits, pairs and checkpoints retain
their original inputs and results. No new tree or training has been run. Before
using this subset for another fit, create a new downstream preparation version;
do not silently reuse the old cohort's tree/pair receipts. Whether to rebuild or
otherwise derive the next tree/splits remains a separate documented decision.
