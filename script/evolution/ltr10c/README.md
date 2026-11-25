# LTR10C homologous pairs and sequence events

Current evidence: 375 ortholog groups, 2,588 sequences, 422 candidate grammars,
138,704 pair records and 1,011,246 species-state rows. The event catalogue links
70,841 spacing comparisons to 782 aligned indel candidates, plus 12,622
substitution candidates. Shared changes are not independent evolutionary events.

- [Current report](../../../results/reports/te_evolution/ltr10c_evolution/current_report.md)
- [Event catalogue and examples](../../../results/reports/te_evolution/ltr10c_evolution/event_catalogue.md)
- [Pair-record methods](../../../results/reports/te_evolution/ltr10c_evolution/methods.md)
- [Event methods](../../../results/reports/te_evolution/ltr10c_evolution/event_catalogue_methods.md)
- [Alignment/data processing](../../processing/ltr10_primates/orthology_and_alignment/README.md)

`scripts/` contains the active builders, validators and figure generators.
`config/frozen_grammar/` holds the original motif models/features. Results live
in `results/pair_record/`, `results/event_catalogue/`, and `results/figures/`.
The shared alignments/orthology and public references are in `data/ltr10_primates/`.
The previous TEAD statistical pilot remains under `tests/` because the current
pair validator uses it as a regression reference.

From repository root (these commands write their named result directories):

```bash
.venv/bin/python src/te_evolution/ltr10c_evolution/scripts/build_pair_record.py
.venv/bin/python src/te_evolution/ltr10c_evolution/scripts/validate_pair_record.py
.venv/bin/python src/te_evolution/ltr10c_evolution/scripts/summarize_pair_record.py
.venv/bin/python src/te_evolution/ltr10c_evolution/scripts/build_event_catalogue.py
.venv/bin/python src/te_evolution/ltr10c_evolution/scripts/validate_event_catalogue.py
.venv/bin/python src/te_evolution/ltr10c_evolution/scripts/check_event_alignments.py
.venv/bin/python src/te_evolution/ltr10c_evolution/scripts/summarize_event_catalogue.py
```

Python dependencies: NumPy, pandas, Biopython, MOODS and Matplotlib; use the
project `.venv`. For verification, `TE_REBUILD_ROOT` redirects result paths to
a repository-shaped directory containing copied prerequisite outputs; see
[Removed exploratory item — cleanup record](../../../../CTDecoder_TP53/reports/cleanup/tests_archive_removal/README.md).
Historical input hashes and provenance are retained unchanged; the path helper
resolves their original locations in memory. No re-fitting or new evolutionary
inference was performed during migration.
