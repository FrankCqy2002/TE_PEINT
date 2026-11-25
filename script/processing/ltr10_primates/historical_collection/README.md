# Historical public LTR10 sequence collection

Processing note reconstructed from retained source/receipts on 11 November 2026.
Historical dates, commands or versions absent from those records are **not recorded**.

## Sources, inputs and references

Public UCSC assembly sequence, RepeatMasker annotations and liftOver chains;
assembly-specific source URLs, retrieval receipts and hashes are retained under
`data/ltr10_primates/raw/`. Human hg38 is the reference. Collected species include
chimpanzee, bonobo, gorilla, orangutan, gibbon, rhesus, crab-eating macaque,
baboon, vervet and exploratory additional assemblies. Keep actual assembly IDs.
The main cohort has ten represented species; unavailable marmoset is not a loss.

## Processing and parameters

Historical collection and candidate-selection code is frozen in this run's
`scripts/`. Additional legacy method sources in `tests/` were removed with user approval; these historical recipes already required a new run setup and are not current entry points. FASTA orientation, assembly
coordinates, reciprocal orthology tables, source annotations and discovery
matrices were retained rather than recollected. The relevant script/receipt
contains run-specific thresholds; unknown historical invocation/package details
are not recorded. PCA's retained FASTA uses a strict >200 bp length selection.
The current pair catalogue separately requires human >250 bp plus chimpanzee.

## Software and commands

Current [verification software](../../../../../CTDecoder_TP53/reports/cleanup/te_migration/verification_software.json) describe migration validation only, not an inferred
historical environment. Project dependency files are `pyproject.toml`/`uv.lock`.
Commands below run from repository root; dataset processing commands write their
named outputs. For a new processing run, create a run-specific note and record
the actual command, date and versions using `data/PROCESSING_NOTE_TEMPLATE.md`.

```bash
No historical download command was executed or reconstructed during migration.
Historical scripts are preserved as evidence; their obsolete paths predate this
migration and require an explicit new run setup before reuse.
```

## Outputs, QC and limits

Raw public records in `data/ltr10_primates/raw/`; reusable FASTA/orthology/metadata
under `processed/`; scientific discovery/PCA outputs under `src/te_evolution/`.
Checks: all original retained files match SHA-256. No source download refreshed.
