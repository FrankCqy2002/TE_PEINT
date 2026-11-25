# Orthology and alignment inputs for the pair catalogue

Processing note reconstructed from retained source/receipts on 11 November 2026.
Historical dates, commands or versions absent from those records are **not recorded**.

## Sources, inputs and references

The frozen assembly/copy/ortholog tables and reciprocal mappings under
`data/ltr10_primates/processed/`; source chains and collection receipts under
`raw/`; 375 human-centered groups, 2,588 sequences and ten represented species.
`processed/orthologs/alignments/` contains one retained alignment per group.

## Processing and parameters

Human interval length strictly >250 bp with a chimpanzee ortholog; include
available other species. Historical alignment command recorded in
`historical_collection/scripts/23_ltr10c_grammar_statistics/prepare.py`:
MAFFT 7.526, `--localpair --maxiterate 1000 --thread 1` (L-INS-i). Coordinates are
0-based half-open; sequences are LTR-oriented. Downstream comparison QC requires
≥200 aligned A/C/G/T columns, ≥60% coverage of both sequences and ≥65% identity.
The 422 grammar features and 392 oriented PWMs remain frozen; motif thresholds
and centers are stored in `src/te_evolution/ltr10c_evolution/config/frozen_grammar/`.

## Software and commands

Current [verification software](../../../../../CTDecoder_TP53/reports/cleanup/te_migration/verification_software.json) describe migration validation only, not an inferred
historical environment. Project dependency files are `pyproject.toml`/`uv.lock`.
Commands below run from repository root; dataset processing commands write their
named outputs. For a new processing run, create a run-specific note and record
the actual command, date and versions using `data/PROCESSING_NOTE_TEMPLATE.md`.

```bash
# Historical internal alignment command (INPUT.fa/OUTPUT.fa are per-group files):
data/software/mafft_ltr10/mafft-linux64/mafft.bat --localpair --maxiterate 1000 --thread 1 INPUT.fa > OUTPUT.fa
# Current full technical validation from repository root:
.venv/bin/python src/te_evolution/ltr10c_evolution/scripts/validate_pair_record.py
```

## Outputs, QC and limits

Reusable alignments and copy/group metadata remain under `processed/orthologs/`.
All original hashes match. Current validation reproduces the old occurrence
matrix and TEAD conditional-spacing reference. No new alignment or ancestral
inference was run during cleanup; exact original shell invocation beyond the
recorded internal MAFFT command is not recorded.
