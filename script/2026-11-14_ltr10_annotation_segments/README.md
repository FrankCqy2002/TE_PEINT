# Broad annotation-based LTR10 collection

**Question:** how much sequence can be retained by using the paper's simple
annotation -> strand-aware extraction -> minimum 200 bases strategy across nine
primates, without whole-copy or orthology admission gates?

**Inputs:** the cached species-specific UCSC RepeatMasker tables and reference
genomes at `data/ltr10_evolution/raw/nine_species_v3/`. The original annotation
names identify LTR10 membership and remain metadata rather than tree constraints.

**Commands**, from `/mnt/storage/qc2358/CTDecoder_TP53`:

```bash
.venv/bin/python -u data/ltr10_evolution/processing/2026-11-14_annotation_min200/scripts/curate.py --config tests/2026-11-14_ltr10_annotation_segments/config/curation.yaml
.venv/bin/python -m pytest -q tests/2026-11-14_ltr10_annotation_segments/scripts/test_curation.py
```

**Findings:** 15,615 native annotation segments retained, from 15,668 annotations
at least 200 bases long. Fifty-three qualifying annotations have no extractable
reference contig. All retained strings independently match the original twoBit
genomes. Thirty-nine contain unknown letters, which are preserved. No terminal,
consensus-coverage, orthology, or Borzoi-context gate is used. Three tests pass.

**Outputs:** shared dataset at
`data/ltr10_evolution/processed/2026-11-14_annotation_min200/`. Full methods and QC
are in [the processing note](../../data/ltr10_evolution/processing/2026-11-14_annotation_min200/README.md).

**Status:** collection complete. This step changes the sequence unit to the
annotated segment; the next training workflow needs new splits, pairs, a joint
tree, context handling and masked unknown-target positions. Its stop marker must
mean end of the observed annotation, not a verified biological repeat end. The
new dataset is not a drop-in replacement for the old v3 whole-copy benchmark.
No new training or tree inference has been run on this version.
