# Fragment-aware LTR10 preparation

- **Purpose and date:** 2026-11-14. Build diagnostics and reproducible inputs for
  all-LTR10 sequence prediction without treating annotation cuts as real ends.
- **Inputs:** `../../processed/2026-11-14_annotation_min200/copies.jsonl` and
  historical `../../processed/2026-11-14_v3/candidates.jsonl` for grouping links.
  The previous curation independently verified every sequence against its genome.
  Historical annotation-library releases remain not recorded.
- **Assemblies:** hg38, panTro6, panPan2, gorGor4, ponAbe3, nomLeu3, rheMac10,
  macFas5, chlSab2. Coordinates remain zero-based, half-open, oriented by TE strand.
- **Software and parameters:** repository `.venv`; BLAST, MAFFT, FastTree and
  BioPython. Exact external commands, executable hashes, input/output hashes and
  timings are stored in stage receipts. Diagnostic grids and their status are in
  `../../../../tests/2026-11-14_ltr10_fragment_model/config/workflow.yaml`.
- **Commands:** see the experiment README at
  `../../../../tests/2026-11-14_ltr10_fragment_model/README.md`.
- **Outputs:** `../../processed/2026-11-14_fragment_model/`. Preserve all curated
  segments, including unknown bases. Genomic flanks do not enter neural features.
- **QC:** shorter-string containment replaces global full-copy similarity for
  leakage checks. N may match any base only in conservative grouping; it does not
  supply evidence for evolutionary distance. Historical orthology is a grouping
  aid, never an admission filter. Subfamily labels do not constrain the joint tree.
- **Limits/status:** final split/pair manifests are frozen; the pilot passed and
  full training has been launched. Tree sensitivity is evidence to inspect, not proof of reliable
  homology or independent ancestry. BLAST candidate retrieval is not exhaustive.

## Completed run and observed limitations

Preparation retains 15,615 records (7,594,354 bases), including 39 records with N.
The full MAFFT FFT-NS-2 alignment has 16,375 columns and preserves the original
ungapped strings. FastTree masks retain 720 / 458 / 246 columns at 20% / 50% / 80%
known-base occupancy. All full-cohort tips retain at least one known base under
these masks; 3 / 9 / 597 tips have fewer than 100 known bases, respectively.

BLAST 2.16.0+ retrieved 3,618,080 unique unordered nonself comparison candidates.
Edlib 1.3.9.post1 performs exact infix unit-edit alignment at a bounded distance;
its results are tested against BioPython 1.88. The upper-bound similarity formula
is `1 - edit_distance / known_bases_in_shorter_string`. Both orientations are
checked. A 95% threshold gives 2,846 connected groups, including historical
locus links, exact/RC duplicates and overlapping genomic intervals. The largest
component has 1,716 records. Split previews are diagnostics only.

The independent panel uses label-independent farthest-first selection on
normalized 4-mer counts, excluding words with N, and MAFFT L-INS-i with up to
1,000 iterations. IQ-TREE 2.4.0 uses GTR+F+G4, 1,000 ultrafast bootstrap replicates,
1,000 SH-aLRT replicates and bootstrap NNI refinement. Its first invocation
correctly failed because four masked rows had no observed bases. A separate
`subset_occ50_informative.fa` and output prefix preserve that failed attempt's
logs and omit those four rows only from this diagnostic comparison. All records
remain in the database. The 80% panel mask leaves only 40 columns and 29 rows
without observed bases; comparisons omit uninformative rows in either input.

Median paired-position agreement between alignments is 42.0%; full-cohort versus
independent-panel distance rank correlation is 0.191. The panel deliberately
emphasizes diversity and is not representative of prevalence. Neither tree is
validated as ground truth. Full-data preprocessing includes future held-out
records and must be disclosed as such in any eventual benchmark.

The LTR-only CNN cache is verified numerically against TensorFlow and by all
payload hashes. Feature generation is CPU inference, not model training. A
fresh global online W&B write/read preflight also passed at this preparation
stage. Training had not started when those preparation receipts were written.
The later pilot and full-run status are recorded below and in the experiment
README; the historical receipts remain unchanged.

Software versions are in `../../processed/2026-11-14_fragment_model/software_versions.json`.
External stage receipts record exact commands, executable and input/output
hashes, six threads, seed 20261114, and elapsed time. The experiment's
`results/preparation_receipt.json` pins all source and imported implementation
files. Source downloads and historical annotation releases are inherited from
the prior curation; this run downloads no additional biological data. Unknown
historical library details remain **not recorded**.

## Joint tree accepted on 2026-11-15

The user requested proceeding with a joint tree including fragments and accepted
the reported alignment uncertainty. Select the existing `joint_occ20.nwk`: it
retains all 15,615 copies and 720 columns, providing the most observed columns
among the three already tested masks. This is a column mask, not a fragment
admission filter. Gaps and unknown nucleotides are missing data for tree
inference. The complete original alignment remains available for observed-region
definition and no sequence is removed from the database.

```bash
.venv/bin/python data/ltr10_evolution/processing/2026-11-14_fragment_model/scripts/select_tree.py --config tests/2026-11-14_ltr10_fragment_model/config/workflow.yaml
```

This command verifies the original inference receipts, input sequence preservation,
column mapping, tip membership and branch lengths. It writes `selected_tree.nwk`,
`selected_tree_copy_names.nwk` (species and genomic copy IDs), and
`tree_integrity.json` under the processed run. Reports and a PNG/PDF tree figure
go under the experiment's `results/`. Original uncertainty diagnostics remain
unchanged. The tree is accepted for the benchmark, not validated as evolutionary
ground truth. No additional alignment-agreement threshold blocks its use.

The training campaign must take strictly less than 12 hours;
the pilot must take strictly less than 30 minutes within that total. These
decisions are recorded in the experiment YAML. A shared deadline and independent
worker watchdog enforce both limits. The pilot completed in 27.410 minutes,
including an interrupted attempt and retry; full training follows separately.

## Frozen folds and pairs on 2026-11-15

```bash
.venv/bin/python data/ltr10_evolution/processing/2026-11-14_fragment_model/scripts/freeze_pairs.py --config tests/2026-11-14_ltr10_fragment_model/config/workflow.yaml
```

Use 95% shorter-sequence containment groups and the seeded 80/10/10 grouped
allocation. All recorded grouping and selected near-identity edges remain within
folds. Copies: 12,513 / 1,551 / 1,551; related groups: 2,273 / 287 / 286.
Construct candidates afresh within each fold, using eight local leaf-order
neighbors and eight seeded uniform candidates per copy (duplicates removed).
Leaf order is not asserted to give exact nearest genetic neighbors.

Pairs require at least 150 shared known bases. The selected joint-tree distance
is used unchanged. Differing observed regions at exact zero distance are excluded
because they are incompatible with the normalized baseline; no epsilon is added.
Distance sensitivity is reported without a separate admission filter. Primary
validation/test DNA must be known; ambiguous examples may enter masked training.

Directed pair counts are 289,336 / 35,242 / 35,704, covering 12,510 / 1,544 /
1,549 copies across all nine species. The remaining 3 / 7 / 2 copies stay in the
database. `partner_coverage.tsv` and `pair_exclusions.tsv` document this bounded
search. `split_audit.json` and `pair_audit.json` pin source and artifact hashes;
the source DNA, tree, configuration and exact weighting remain reproducible.

## Training handoff and storage revision on 2026-11-15

The pilot passed in 27.410 minutes, including its interrupted attempt. The first
full run was deliberately stopped after 40,001,365 target bases because shared
CPU contention made completion within the original deadline uncertain. Its
checkpoint, trace and source snapshot remain intact. A verified storage revision
expands the existing compact CNN arrays on the GPU using the same recorded
nucleotide indices. No DNA, split, pair, tree, distance, mask, model or YAML file
changed. All 52 software checks passed; real inputs and forward outputs matched
exactly, and gradient differences matched the original float32 repeat variation.

The six full runs restarted from scratch with the same original campaign
deadline. Initial validation on all 35,242 pairs reproduced every aggregate
exactly (2.0372139345549938 bits/base). The experiment stores this evidence in
`results/staging_runtime_confirmation.json`, the runtime verification in
`results/device_staging_verification.json`, and live state in
`results/campaign_process.json`. These training records supplement the data
provenance; they do not turn the joint tree into biological ground truth.

## Completed training benchmark on 2026-11-15

All six full runs, the training-only classical fit and the fixed-test benchmark
completed successfully under the original deadline. The pilot including its retry
took 27.410 minutes; the campaign through the final documentation update took
5.24 hours. The independent completion audit passed 120 checks, including
online W&B summaries and identical test-pair membership for all seven fits.

On 35,704 directed held-out pairs, the three-seed averages were 0.62735 bits/base
with frozen Borzoi convolution features and 0.64452 without them; the classical
baseline scored 1.44933. The paired improvement was 0.01717 bits/base, with an
approximate group-resampling 95% interval of 0.01459–0.01956 conditional on the
observed seed average. All full runs stopped at the declared target-base ceiling,
not demonstrated convergence. Generated sequences matched supplied lengths but
were more edited than observed targets in the small fixed diagnostic sample.

The main report and diagnostic companion are in
`reports/ltr10_evolution/observed_region_benchmark.html` and
`reports/ltr10_evolution/observed_region_diagnostics.html`; checks, exact scores,
checkpoints and reproduction commands are linked from
`tests/2026-11-14_ltr10_fragment_model/README.md`. Data, tree, folds and pair
manifests remain unchanged. The accepted tree uncertainty is still a limitation.
