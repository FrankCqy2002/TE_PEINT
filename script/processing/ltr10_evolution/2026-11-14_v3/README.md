# Nine-species LTR10 curation and sequence-prediction revision

- **Purpose/date:** 2026-11-14. Build an inclusive LTR10 inventory and a separate
  endpoint-supported modeling subset without requiring human orthology.
- **Inputs:** the nine UCSC assemblies hg38, panTro6, panPan2, gorGor4, ponAbe3,
  nomLeu3, rheMac10, macFas5 and chlSab2. Public twoBit and complete rmsk tables
  are downloaded under `../../raw/nine_species_v3/<assembly>/`; each download
  has its exact URL, retrieval timestamp, byte count and SHA-256 receipt.
  FASTA conversion restores uppercase sequence and preserves assembly N blocks.
  Historical source tables/sequences remain under `data/ltr10_primates`.
- **References:** the nine explicit Dfam LTR10 model accessions in the experiment
  membership YAML, plus an explicitly local LTR10A family-model variant supported
  by a 50-locus native-flank alignment. The original Dfam model is retained.
  Historical RepeatMasker library releases are **not recorded**. This workflow
  performs consistent model-based reassessment and supplementary BLAST discovery;
  it does not claim a fresh whole-genome RepeatMasker annotation.
- **Software/configuration:** Python environment at repository `.venv`;
  `test/2026-11-13_ltr10_evolution/config/benchmark.v3.yaml` contains parameters.
  Search receipts record BLAST versions and exact commands. Tree receipts record
  MAFFT/FastTree commands, executable hashes, input hashes and alignment masks.
  The full convolution-only Borzoi implementation was independently compared
  with TensorFlow; its verification receipt and checkpoint hash are checked again
  before feature extraction.
- **Coordinates:** zero-based half-open genomic coordinates, sequences oriented
  in the TE direction. Every modeled sequence is contiguous native genomic DNA.
  Original annotations and original IDs are retained alongside proposed bounds.

Run from `/mnt/storage/qc2358/CTDecoder_TP53`:

```bash
.venv/bin/python -u data/ltr10_evolution/processing/2026-11-14_v3/scripts/acquire.py
.venv/bin/python -u test/2026-11-13_ltr10_evolution/scripts/curate_library.py
# Repeat discovery after the local LTR10A model is registered.
.venv/bin/python -u data/ltr10_evolution/processing/2026-11-14_v3/scripts/acquire.py
.venv/bin/python -m pytest -q test/2026-11-13_ltr10_evolution/checks
.venv/bin/python -u test/2026-11-13_ltr10_evolution/scripts/workflow.py curate --config test/2026-11-13_ltr10_evolution/config/benchmark.v3.yaml
.venv/bin/python -u test/2026-11-13_ltr10_evolution/scripts/workflow.py split --config test/2026-11-13_ltr10_evolution/config/benchmark.v3.yaml
.venv/bin/python -u test/2026-11-13_ltr10_evolution/scripts/workflow.py tree --config test/2026-11-13_ltr10_evolution/config/benchmark.v3.yaml
.venv/bin/python -u test/2026-11-13_ltr10_evolution/scripts/workflow.py pairs --config test/2026-11-13_ltr10_evolution/config/benchmark.v3.yaml
.venv/bin/python -u test/2026-11-13_ltr10_evolution/scripts/workflow.py audit --config test/2026-11-13_ltr10_evolution/config/benchmark.v3.yaml
.venv/bin/python -u test/2026-11-13_ltr10_evolution/scripts/workflow.py cache-features --config test/2026-11-13_ltr10_evolution/config/benchmark.v3.yaml
.venv/bin/python -u test/2026-11-13_ltr10_evolution/scripts/workflow.py wandb-check --config test/2026-11-13_ltr10_evolution/config/benchmark.v3.yaml
```

- **Curation:** every annotation or discovery candidate is assessed independently.
  Comparative scoring supports family assignment; original labels remain available.
  Terminal anchors, independent local alignment and gap-penalty sensitivity check
  endpoints. Unknown assembly sequence, competing/nested repeats and ambiguous
  boundaries remain in the inventory with reasons. Internal consensus deletions
  do not themselves disqualify a copy. Compatible adjacent fragments are considered
  together while retaining all intervening genomic DNA.
- **Library audit:** 50 high-scoring human LTR10A annotations, separated by at least
  20 kb, are aligned with 150-bp native flanks. Majority-occupied columns define
  the consensus; terminal core support and loss of similarity in flanks support
  the variant. This is an empirical model, not an ancestral reconstruction. It
  fixes neither biological sequence nor observed target length. The accepted model,
  candidate alignments, boundary support and rule are under `curated_library/`.
- **Splitting:** connect known orthology, known/possible provirus links, shared
  original annotations, exact/reverse-complement duplicates, native-context
  overlaps and confirmed >=98% global edit identity. Missing orthology is optional
  metadata. Freeze approximately 80/10/10 folds over the full inventory. Within
  folds, deterministic disjoint bundles of eight connected groups permit paralog
  comparisons and block resampling; no insertion group is divided across bundles.
- **Trees/pairs:** same-subfamily MAFFT alignments and FastTree GTR+CAT20 topology
  with Gamma20 branch rescaling. This is not GTR+G4. Columns with <20% ACGT occupancy
  are excluded from tree inference only; target strings remain complete. Distances
  are tree-path substitutions/base and use transductive preprocessing. Sampling
  is bounded to four nominated partners/source, with both directions retained.
  Known orthologs, confirmed within-assembly paralogs and unresolved homologs are
  reported separately. Window-neighbor switches are descriptive mosaic flags.
- **Outputs:** `../../processed/2026-11-14_v3/` contains inventory, accepted copies,
  contexts, exclusions, counts, grouping edges, frozen splits/pairs, trees, audits
  and compact CNN features. Versioned neural outputs use `model/checkpoints/v3`
  and `results/v3` under the experiment. Earlier v2 artifacts are retained.
- **Checks/limitations:** automated boundary evidence is not manual validation;
  candidate discovery is not an exhaustive sensitivity guarantee. Fragmented
  assemblies and uncertain ends cause ascertainment bias. Family-model construction,
  similarity grouping and tree distances use unsupervised full-cohort information.
  Related clades can remain across folds; this tests new loci in represented
  families, not unseen species or unseen clades. The initial sandbox lacked GPU
  access; a host check verified an RTX 5090 for online pilots/training.
  Actual counts, timings and run status are in the generated receipts.

- **Curation result:** 19,008 annotation records; 17,289 reconciled candidate
  copies; 8,778 whole-copy/native-context candidates admitted to modeling.
  All nine families are present, including 1,421 LTR10A copies. Orthology is
  unresolved for 2,050 admitted copies. Internal deletions occur in 4,907 copies;
  1,106 have <90% consensus coverage. No discovery-only copy passed whole-copy QC.
  These counts describe this annotation inventory and modeling subset, not a
  complete biological genome-wide copy census.
- **Debugging record:** the independent local-alignment requirement prevented
  false terminal recovery into random flanks. A gappy LTR10A alignment required
  support windows over majority-occupied columns; the final local model is 561 bp.
  The first single-threaded all-versus-all BLAST was interrupted and replaced by
  indexed, six-thread MegaBLAST retrieval with exact global edit-identity
  confirmation. Stage history retains the interrupted attempt. The search change
  does not relax the >=98% whole-copy grouping rule.
  Online W&B upload succeeded, but exact float timestamp comparison caused a
  false read-back failure. The preflight now round-trips a unique string marker;
  online authentication, upload and read-back subsequently passed. Failed
  preflights now return a failing workflow stage before any training can start.

Logged orchestration and downstream commands:

```bash
.venv/bin/python -u test/2026-11-13_ltr10_evolution/scripts/run_v3.py prepare
.venv/bin/python -u test/2026-11-13_ltr10_evolution/scripts/workflow.py baseline --pilot --config test/2026-11-13_ltr10_evolution/config/benchmark.v3.yaml
.venv/bin/python -u test/2026-11-13_ltr10_evolution/scripts/run_v3.py pilot
# Report pilot results/settings before this command.
.venv/bin/python -u test/2026-11-13_ltr10_evolution/scripts/run_v3.py train
.venv/bin/python -u test/2026-11-13_ltr10_evolution/scripts/run_v3.py benchmark
.venv/bin/python test/2026-11-13_ltr10_evolution/scripts/verify_wandb_runs.py
.venv/bin/python test/2026-11-13_ltr10_evolution/scripts/report_v3.py --wandb
```

See the [current report](../../../../results/reports/te_evolution/ltr10_prediction/revision_v3.md)
for the latest completed downstream stages. An existing frozen output cannot be
repurposed with different inputs/settings; use a new versioned output directory.

**Final status: complete.** The admitted split contains 7,013/922/843
train/validation/test copies, producing 42,878/5,638/5,100 directed pairs.
Native-sequence/alignment and grouping audits passed; 8,738 paired sources have
verified full-convolution caches. All four pilots, nine full neural runs, the
256-pair M0 fit and fixed-test/sampling diagnostics completed. Twenty-two software
checks passed. Online W&B read-back confirmed all 14 pilot/training runs; the
final numerical comparison was also logged online. The focal comparison uses
1,096 directions (548 unordered pairs), three seeds and 15 prespecified bundles.
Model results and scientific limitations are detailed in the report; execution
success does not imply that pooling or pretrained features improve prediction.

Methods informing this revision: [LTR7](https://doi.org/10.7554/eLife.76257),
[MER11](https://doi.org/10.1126/sciadv.ads9164),
[LTR10](https://doi.org/10.1126/sciadv.ado1218),
[mammalian library curation](https://doi.org/10.1126/science.abn1430).
