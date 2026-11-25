# Can LTR10 copies be analyzed in one tree?

Question: do the nine-species sequences support a joint phylogeny when existing
subfamily names are used only as annotations? Check the old separate trees, the
new joint tree, alignment coverage, branch support, and sensitivity to alignment
and inference choices. Also verify the human sequence collection in Figure 1e
of Ivancevic et al. (2024), doi:10.1126/sciadv.ado1218.

Inputs: the 8,778 accepted native sequences and nine separate trees in
`data/ltr10_evolution/processed/2026-11-14_v3/`. No training set is overwritten.
The joint input still inherits the earlier reference-based curation; this is
not a fresh or label-independent survey of every genomic LTR10 candidate.

Run from `/mnt/storage/qc2358/CTDecoder_TP53`:

```bash
.venv/bin/python -u data/ltr10_evolution/processing/2026-11-14_joint_phylogeny/scripts/build.py --config tests/2026-11-14_ltr10_joint_phylogeny/config/audit.yaml --stage all
.venv/bin/python -m pytest -q tests/2026-11-14_ltr10_joint_phylogeny/scripts/test_audit.py
.venv/bin/python -u tests/2026-11-14_ltr10_joint_phylogeny/scripts/audit.py --config tests/2026-11-14_ltr10_joint_phylogeny/config/audit.yaml
.venv/bin/python tests/2026-11-14_ltr10_joint_phylogeny/scripts/report.py
```

Outputs: reusable alignments, tip identities, trees, and command receipts under
`data/ltr10_evolution/processed/2026-11-14_joint_phylogeny/`; diagnostic tables,
JSON, PNG/PDF figures in this exploration's `results/`; written report at
`reports/te_evolution/ltr10_prediction/joint_phylogeny/index.html`.

Methods: joint MAFFT FFT-NS-2; FastTree GTR+CAT20 with Gamma20 branch rescaling;
20%, 50%, and 80% observed-base column occupancy thresholds. Sequence-derived
ordering and all original loci retained, including identical strings. Select
256 distinct sequences by farthest-first normalized 4-mer distance, without
subfamily labels; independently align with MAFFT L-INS-i and infer IQ-TREE
GTR+F+G4 with 1,000 UFBoot replicates, bootstrap NNI refinement, and 1,000 SH-aLRT
replicates. This subset enriches diversity and is not a prevalence sample.

Interpretation: the Newick root is arbitrary; these are unrooted sequence trees.
FastTree's local support is not a whole-tree bootstrap. Alignment occupancy
does not itself measure homology confidence. Short sequences, tandem repeats,
uncertain homology, and possible recombination limit evolutionary inference.
Trees do not prove a direct ancestor-descendant relationship or calendar ages.

Status: see `results/completion.json` for completed stages, hashes, and findings.
