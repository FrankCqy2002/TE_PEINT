# Joint LTR10 phylogeny and audit — 2026-11-14

- **Purpose:** infer one sequence-based tree without imposing the nine annotation
  groups, and compare it with existing per-subfamily trees.
- **Inputs:** all 8,778 modeled copies in `../../processed/2026-11-14_v3/copies.jsonl`.
  Preserve exact native strings and all copy IDs. `input_manifest.json` records
  input SHA-256, configuration, counts, and limitations. The source is retained.
- **Genomes:** hg38, panTro6, panPan2, gorGor4, ponAbe3, nomLeu3, rheMac10, macFas5,
  chlSab2. Sequence orientation and coordinates inherit v3 curation. Historical
  annotation-library releases are not recorded. Family labels are not supplied
  as topology constraints, but prior curation depended on family references.
- **Software:** repository `.venv`; MAFFT 7.526; FastTree 2.2.0, double precision,
  OpenMP; IQ-TREE 2.4.0. Python package versions are in the completion receipt.
- **Parameters:** six threads; seed 20261114; MAFFT --nuc --retree 2 --maxiterate 0;
  mask columns below 20%, 50%, or 80% ACGT occupancy; FastTree -nt -gtr -gamma.
  A 256-distinct-sequence farthest-first 4-mer panel uses MAFFT --localpair
  --maxiterate 1000, then FastTree sensitivity trees and IQ-TREE -m GTR+F+G4
  -B 1000 --alrt 1000 -bnni. The panel selection uses no family labels.
- **Outputs:** `../../processed/2026-11-14_joint_phylogeny/`; full observed FASTA,
  alignments, zero-based column masks, tip metadata, unrooted Newick trees,
  stdout/stderr, exact command arrays, input/output hashes, and run times.
  Branch lengths are expected substitutions per base; support scales differ
  between FastTree local support and IQ-TREE SH-aLRT/UFBoot.

Run from `/mnt/storage/qc2358/CTDecoder_TP53`:

```bash
.venv/bin/python -u data/ltr10_evolution/processing/2026-11-14_joint_phylogeny/scripts/build.py --config tests/2026-11-14_ltr10_joint_phylogeny/config/audit.yaml --stage all
.venv/bin/python -m pytest -q tests/2026-11-14_ltr10_joint_phylogeny/scripts/test_audit.py
.venv/bin/python -u tests/2026-11-14_ltr10_joint_phylogeny/scripts/audit.py --config tests/2026-11-14_ltr10_joint_phylogeny/config/audit.yaml
.venv/bin/python tests/2026-11-14_ltr10_joint_phylogeny/scripts/report.py
```

- **Checks:** validate exact alignment sequence preservation; unique and complete
  tree tips; finite nonnegative branches; quantify support and alignment coverage;
  compare unrooted bipartitions, induced family trees, and 5,000 fixed sampled
  pair distances. Unit checks compare path sums and induced topology against
  BioPython, and verify rerooting invariance. No retraining is included.
- **Limitations:** 8,778 is the previous whole-copy/native-context subset, not
  all LTR10 DNA. There are 187 candidates with ambiguous-family flags, including
  31 excluded solely by that flag. They are not included in this fixed-cohort
  comparison. No outgroup is justified. Occupancy masking and local support do
  not establish reliable deep evolutionary distances. Independent IQ-TREE
  analysis covers only the diversity panel. No formal recombination test was run.
- **Literature:** open-access article XML and download receipt at
  `../../raw/literature/ado1218/`. Retrieved from
  `https://www.ebi.ac.uk/europepmc/webservices/rest/PMC466953/fullTextXML`.
  Figure 1e uses Dfam 2.0/RepeatMasker 4.0.6 hg38 coordinates, strand-aware
  bedtools extraction, VSEARCH minimum 200 bp, MUSCLE alignment, and Jalview PCA.
  Its separate FastTree analysis used subfamily consensus sequences. The supplied
  plotting script reads a precomputed Jalview CSV; it does not reconstruct the
  original coordinate or sequence list. The paper's reported 2,331 LTR10 records
  should not be treated as a verified post-filter Figure 1e point count.
- **References:** [MAFFT](https://mafft.cbrc.jp/alignment/software/),
  [FastTree](https://morgannprice.github.io/fasttree/),
  [IQ-TREE](https://iqtree.github.io/doc/),
  [Ivancevic et al.](https://doi.org/10.1126/sciadv.ado1218),
  [authors' code](https://github.com/atmaivancevic/ERV_cancer_enhancers).
