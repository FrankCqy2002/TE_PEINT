# Audit of the current LTR10 training samples

Question: exactly how do the retained annotation records become the samples used
by the stopped clean-source Evo 2 run, including every filter, crop, and split?

Status: complete. All record-lineage, tree-pair, region, split and CPU batch
checks passed, with 75 frozen artifacts verified before and after the audit;
see [audit.json](../../../results/curation/sample_audit/audit.json). No training is started, no model is loaded, and
no existing dataset, split, model, configuration, or historical receipt is edited.

The important finding is that the trained task is prediction of a selected
target interval, conditional on the full observed source, a source-region
indicator, tree distance, and observed target length. It is not simply a pair
of two complete annotation strings plus distance. Target bases outside the
selected interval are absent from the decoder's input and loss.

## Inputs and verification

- Retained records: `data/ltr10_evolution/processed/2026-11-16_no_alt/copies.jsonl`.
- Tree and full alignment: `data/ltr10_evolution/processed/2026-11-16_joint_tree/`.
- Frozen pairs: `data/ltr10_evolution/processed/2026-11-16_branch_split/`.
- Actual run: `tests/2026-11-18_ltr10_evo2_shuffled/config/convergence.yaml`, its
  frozen protocol, stopped-run receipt, model, sampler and training helpers.
- Historical extraction and filtering receipts: the annotation-min200,
  ACGT-only and no-alt processing directories.

The audit checks hashes against the actual run and split receipts, reconstructs
all 7,736 candidate pair distances and alignment windows, reproduces the tree
cut and recursive pairing order, reproduces the validation split, and calls
the production dataset's CPU batch method for all 15,006 directed examples.
Two fresh sampler epochs verify every training row is visited once and the
last partial batch is retained. Input hashes are checked again after auditing.

The original whole-genome extraction is not repeated. Its historical QC is
distinguished from the new checks of retained records, pairs and tensors.

## 1. Annotation records and source filtering

The original collection queried cached UCSC RepeatMasker tracks for LTR10A,
LTR10B, LTR10B1, LTR10B2, LTR10C, LTR10D, LTR10E, LTR10F and LTR10G. Assemblies
are hg38, panTro6, panPan2, gorGor4, ponAbe3, nomLeu3, rheMac10, macFas5 and chlSab2.
Historical annotation-library releases are not recorded; these are not claimed
to be uniformly reannotated genomes.

Of 19,008 annotation rows, 15,668 were at least 200 bases. Of these, 53 could not
be extracted because the referenced contig was unavailable, leaving 15,615.
The other 3,340 rows were too short. These sequential counts avoid double-counting
17 unavailable-contig flags on records that were already too short.

Minus-strand records were reverse-complemented once into repeat orientation.
The intervals were not extended, joined into longer repeats, or repaired with
consensus DNA. Exact duplicate annotation intervals would have been collapsed,
but none occurred. Identical strings at distinct loci were retained.

Subsequent user-selected filters removed 39 records with non-ACGT DNA, then 102
records on contigs ending in `_alt`, leaving 15,474. The latter rule is a contig
policy, not a verified one-to-one matching of each alternative record to a primary
copy. Retained records and sequences were unchanged. Other contigs were retained.
No orthology, repeat completeness, subfamily-specific identity, or historical
v3 admission requirement filtered this collection. All remaining biological
endpoints are marked unverified in the metadata.

## 2. Alignment, tree, and the outer split

All 15,474 records participated in the joint MAFFT alignment and tree inference,
including eventual validation/test records. The full alignment has 15,058
columns and preserves every ungapped input sequence. The primary FastTree used
692 columns containing DNA in at least 20% of records. These tree-only column
masks do not remove those bases from neural samples. Pair windows below use the
full alignment, not the 692-column tree alignment.

An internal tree edge was selected solely to put approximately 20% of leaves on
the smaller side. Ties used a deterministic tip-bitset order. There were 12,377
development copies and 3,097 test copies. Related groups, subfamily labels and
species labels did not veto the cut. The test branch is almost entirely LTR10F:
3,008 of the 3,012 retained directed test targets carry that annotation. Thus this
is one branch holdout, not a balanced holdout of every LTR10 subfamily.

## 3. One fixed tree-selected partner per paired copy

Pairing is performed separately inside the development and test components.
Traverse the tree from the tips upward. At each node, pair unmatched leaves
coming from adjacent child subtrees; pass any final unmatched leaf upward.
The input Newick child order determines ordering, with the old parent visited
last after rerooting. This is the selected recursive cherry algorithm, not a
search over all nearest DNA matches. Some pairs are formed higher in the tree
after their initial unmatched tips are passed upward.

Each copy gets at most one partner. The odd copy remaining on each side has no
partner. Candidate counts are 6,188 development and 1,548 test unordered pairs.
Distance is the sum of the full selected tree's branch lengths between the two
tips, in substitutions per base. It is not raw percent mismatch, elapsed years,
or a fitted neural label. Both members are observed copies, not an inferred
ancestor/descendant pair. Same-species and differently annotated subfamily pairs
are permitted. Training has 1,032 same-species directions and 139 directions
whose subfamily labels differ.

## 4. The paired interval and pair filters

For each candidate pair, find alignment columns containing A/C/G/T in both
sequences. They need not contain the same letter. The first and last such
columns define one continuous interval. Include all native bases within it,
including internal mismatches and insertions; gap characters are not model
tokens. This removes only terminal portions outside the anchored interval.

There are two eligibility gates, applied to all folds, including training:

| Exclusion | Development pairs | Test pairs | Total |
| --- | ---: | ---: | ---: |
| Fewer than 150 shared columns with known DNA in both copies | 109 | 11 | 120 |
| Tree distance exactly zero but the retained DNA strings differ | 82 | 31 | 113 |

The second gate compares ungapped strings within the selected region, not full
annotation strings. Zero-distance pairs with identical retained strings remain;
there are 791 such training directions. There is no additional percent-identity
cutoff or same-subfamily requirement. Rejected pairs are not assigned replacement
partners. Their 466 copies remain in the database/tree but are not prediction
examples; the two unpaired copies also remain.

The original >=200-base criterion is not reapplied after selecting a region.
There are 15 training, two validation and three test targets shorter than 200
bases. Target length ranges are 157–804, 182–676 and 152–1,209, respectively.

## 5. Two directions, followed by random validation selection

Each eligible pair becomes A-to-B and B-to-A records with the same distance.
This reverses the conditioning roles, not the DNA strand. The directions use
the corresponding swapped source/target intervals.

| Stage | Development | Test |
| --- | ---: | ---: |
| Copies before pairing | 12,377 | 3,097 |
| Candidate unordered pairs | 6,188 | 1,548 |
| Eligible unordered pairs | 5,997 | 1,506 |
| Eligible directed examples | 11,994 | 3,012 |

PyTorch random_split assigns 85%/15% of the directed development examples with
seed 20261114: 10,195 training and 1,799 validation. Direction selection happens
after filtering. The held-out test set remains 3,012 directed examples.

There are 1,523 validation examples whose reverse direction is in training
(84.66%). No validation target copy ID is itself a training target copy ID, but
those 1,523 target IDs are training sources. The folds share 3,046 IDs when both
roles are considered. Across different copy IDs, 123 validation scored target
strings exactly match a scored training target string (6.84%). This is distinct
from the historical 99 matches when comparing whole annotation strings.
No test copy ID occurs in either development role. Similarity/group links can
still cross the test cut; sequence-disjoint IDs do not establish independence
at every evolutionary level. The all-cohort tree/alignment must be disclosed.

## 6. What the current neural model actually receives

For a row `(source_id, target_id, source_start, source_end, target_start,
target_end, distance)`, the production loader makes:

```python
x = copies[source_id]["sequence"]                  # full observed annotation
y = copies[target_id]["sequence"][target_start:target_end]
region = zeros(len(x))
region[source_start:source_end] = 1
```

The source-region indicator is an extra learned feature, not an attention mask
that hides the rest of the observed source. The source encoder can access DNA
outside that region. No genomic flanks enter the encoder. Historical separately
stored +/-512-base contexts are unused.

The target is physically sliced: omitted terminal bases do not supply preceding
target context and do not contribute target loss. The decoder receives a learned
START vector and then the preceding true target base at each position. It predicts
the next A/C/G/T. A projection of log(1 + observed target length) is supplied at
every decoder position. No EOS token or unknown full-length sequence is modeled.
The source region and distance are derived using both records through the
alignment/tree, so the model is explicitly conditional on that information.

Distance remains raw in the dataset and is divided by the training median
0.015178321 only inside the neural distance embedding. There is no clipping or
floor for small distances. Species, subfamily and group IDs are metadata, not
model input tensors. Actual batch keys are source, target, region and distance.

## 7. Cropping counts and magnitude

| Target treatment | Training | Validation | Test |
| --- | ---: | ---: | ---: |
| Uncropped | 8,493 | 1,506 | 2,637 |
| Beginning only | 750 | 134 | 137 |
| End only | 777 | 138 | 210 |
| Both ends | 175 | 21 | 28 |
| Any cropping | 1,702 | 293 | 375 |

Training targets originally contain 5,021,388 bases across these rows; 90,417
bases (1.8006%) are excluded, leaving 4,930,971 scored bases per complete epoch.
The largest individual training crop removes 398 bases. Some differences are
small, but the count does not mean every crop is negligible.

For train_pairs.tsv line 31, source `nomLeu3|chr9:104159415-104159899|+` has 484
bases and target `ponAbe3|chr10:13195349-13196004|+` has 655. The saved target slice
is `[177:655]`, i.e. one-based target bases 178–655, length 478. The first 177
target bases align opposite source gaps. That is why the pipeline selects the
interval; it does not prove whether those gaps represent missing annotation,
true evolution, or alignment error.

Every row's original length, crop coordinates and omitted-base counts are in
[all_target_crops.tsv](../../../results/curation/sample_audit/all_target_crops.tsv).

## 8. Current sampling, padding, loss, and baseline distinction

The stopped November 18 clean-source Evo 2 run uses ordinary shuffling without
replacement, seed 17, batch size 16. Each complete epoch visits the same 10,195
fixed directional rows once: 637 batches of 16 and one batch of three. There
is no length bucketing, random re-pairing, random reverse complementation,
random source masking, or masked-source reconstruction loss in this run.

Source and target are right-padded to their respective batch maximum lengths.
The adapter maps A/C/G/T to native Evo 2 tokens; source padding becomes Evo 2's
pad token. Padded source features are zeroed and masked from attention. Target
padding has no loss. No extra sequence truncation occurs in the loader or the
Evo 2 wrapper; inputs beyond the configured context would raise an error.

Loss is target cross-entropy averaged within each example, then averaged across
the batch. Saved species/group weights are not used for training sampling or
this training loss. They are used for the balanced validation/test summaries;
token-weighted summaries count each scored target base equally.

The classical comparator uses the same retained target region and raw distance,
but receives only `source[source_start:source_end]`. Its source input is therefore
not identical to the neural model's full observed source plus region indicator.
The existing comparator also conditions on observed target length. This audit
does not recompute baseline likelihoods or alter the benchmark.

## Commands and limits

Run from `/mnt/storage/qc2358/CTDecoder_TP53`:

```bash
CUDA_VISIBLE_DEVICES='' tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-19_ltr10_sample_construction_audit/scripts/audit.py
```

[audit.json](../../../results/curation/sample_audit/audit.json) contains computed counts and check outcomes;
[provenance.json](../../../results/curation/sample_audit/provenance.json) records input/code hashes, runtime and
the exact command. The checks establish what the pipeline does and that its
frozen artifacts agree. They do not establish correct biological alignments,
complete annotations, calibrated evolutionary distances, or that each historical
implementation choice was separately agreed with the user.
