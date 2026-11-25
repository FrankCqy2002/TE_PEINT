# LTR10 branch prediction and mutation sensitivity

Question: can a small PEINT-inspired DNA model predict related LTR10 sequences
on the agreed held-out branch, and what single-base changes affect its predictions?
This exploration supersedes the architecture and split of earlier training runs.
Those earlier results must not be mixed with this benchmark.

## Completed findings

The authorized prediction and single-substitution stages completed. Online W&B
verification passed. Width 256 was selected using validation only. All four
neural models received the same 209,004 weighted example draws, totaling
100,001,322 target bases and covering 8,990 distinct directed training rows.
The models reached their token ceiling; convergence was not established.

Held-out, species/group-balanced bits per base (lower is better):

| Model | Test bits/base |
| --- | ---: |
| Classical substitution/indel comparator | 0.375924 |
| Full pretrained model | 0.714239 |
| Pretrained Borzoi plus decoder, without source Transformer | 0.762778 |
| Full model with random frozen CNN | 0.907916 |
| Full pretrained model without distance input | 0.711593 |

**The neural model has not met the predictive benchmark.** Pretraining and the
added source layers help overall neural likelihood in this run, but the classical
model performs better, and distance conditioning gives no observed test benefit.
The 17,343 single-substitution scores across 12 targets are diagnostic sensitivity
maps, not established evolutionary constraint. Deferred analyses were not run.

The pilot took 15.7 seconds; the campaign through final mutation scoring took
38.8 minutes, including the preserved software-recovery interval. Artifact
verification passed for the common test manifests, checkpoint hashes, matched
draws, likelihood arithmetic, mutation coordinates, outputs and budget accounting.
See [the final report](../../../results/reports/te_evolution/ltr10_prediction/2026-11-17_branch_prediction.html)
and `results/output_audit.json`.

## Scope and status

Authorized: the online W&B preflight, a disposable pilot under 30 minutes,
validation-based width selection, matched prediction comparisons, and raw
single-substitution sensitivity maps. One seed (17) is used in this stage.

**Deferred, and disabled in YAML:** interaction discovery, sequence organization,
seed/distance reliability studies, external biological relevance, and calibrated
constraint. `scripts/deferred_analysis.py` prepares guarded interfaces for these
stages but the workflow has no CLI stage that executes them. No generation code
is included. Seeds 29 and 43 are recorded for later work, not scheduled now.

Current machine-readable progress is in `results/campaign.json`; passed pilot
measurements go to `results/pilot.json`, the frozen training settings to
`results/frozen_protocol.json`, and completed outputs to
`results/final_summary.json`. Missing receipts mean the corresponding stage has
not completed. Results are never fabricated from the pilot or older runs.

## Inputs

- Corrected records: `../../data/ltr10_evolution/processed/2026-11-16_no_alt/copies.jsonl`
  (15,474 observed LTR10 copies, nine primates, A/C/G/T only).
- Frozen branch/cherry pairs: `../../data/ltr10_evolution/processed/2026-11-16_branch_split/`
  (10,195 training, 1,799 validation, 3,012 test directions).
- Joint alignment: `../../data/ltr10_evolution/processed/2026-11-16_joint_tree/`.
- Real frozen checkpoint: `../../data/ltr10_evolution/raw/borzoi/model0_best.h5`.
  SHA256: `7661c8d8541ae39293b1bf25392a4ec7b97b76114be5ddf82764644c3094eb9f`.

Preparation verifies the saved split hashes and coordinate intervals; it does
not alter the data, choose another test branch, or create another split. The
mutation panel is chosen before training by seeded hash order, cycling through
target species and retaining one direction per cherry.

## Architecture and objective

`model/network.py` defines the model classes. Source DNA is one-hot encoded.
Fifteen percent of observed source positions are replaced by `[.25,.25,.25,.25]`
before the frozen CNN on each training draw; external padding is `[0,0,0,0]`.
The seven pretrained Borzoi convolution layers and their normalization statistics
remain frozen. Taps 3, 5, 6 have 896/1280/1536 channels and strides 8/32/64.
The 384-base zero margin on each side follows from the receptive fields and
pooling geometry. No genomic flank enters the model. Clean feature caches are
not reused for dynamically masked training examples.

The 3,712 channels project to width 128 or 256. Two source Transformer blocks
feed two causal decoder blocks, paired by depth. There are 4 or 8 attention
heads, four-times-width feed-forward layers, RoPE, and dropout 0.1. There is no
separate raw-source nucleotide path. A learned source-region indicator marks
the shared observation interval. The decoder receives previous target DNA
through a four-channel linear projection plus a START vector; it receives
observed target length through a log1p-length projection. Neither the current
nor future target enters its causal prediction. The output is A/C/G/T only.
No EOS or complete biological length is modeled.

The fixed distance features are exactly PEINT's geometric frequencies from
1e-5 to 0.25, applied as sin/cos(distance × frequency), without distance
rescaling, and added only to the decoder. They can change very little at short
tree distances. The independently trained no-distance control tests their
predictive value under this specification.

Each draw is balanced by target species, then related group, copy and partner.
Target cross entropy is averaged over bases within each example, then across
examples. Masked-source reconstruction is averaged separately and added with
equal weight, using the same trainable four-base output head. This avoids
silently giving long sequences more species/group weight. AdamW uses learning
rate 3e-4, weight decay .01, batch size 4, and gradient clipping 1.0.
Training uses BF16; losses are accumulated in float32.

Width selection uses equal 5-million-target-base training allowances and clean
validation NLL. Each final variant starts fresh. Validation runs every five
million processed target bases; the best clean-source balanced validation score
selects the checkpoint. The full-run ceiling is at most 100 million target
bases, reduced if the pilot timing requires it. Validation patience is five
checks. Neither ceiling nor patience proves convergence.

Comparators:

1. Full pretrained model.
2. Frozen Borzoi features plus projection and decoder, with no added source layers.
3. Same full model with random frozen convolutions; all pretrained BN tensors are
   reset too. Trainable initialization and sample order use the same seed.
4. Same full model trained without distance features.
5. Normalized JC69 substitution/geometric insertion/deletion model, fitted to
   256 fixed weighted training draws using L-BFGS-B, maximum 30 iterations.

All neural models use the source masking objective and supplied fragment metadata.
The classical comparator integrates all alignments and conditions on the exact
target length. It is not a neutral mutation background or a biological fitness
model. No comparator sees test scores during fitting or width selection.

## Commands

Run from the repository root using the existing `.venv`. GPU/network stages need
access to the host GPU and online W&B. Global W&B configuration and login are
inherited; no key belongs in this directory or in a command line.

```bash
.venv/bin/python tests/2026-11-17_ltr10_constraint_model/scripts/workflow.py prepare
.venv/bin/python tests/2026-11-17_ltr10_constraint_model/scripts/workflow.py checks
.venv/bin/python tests/2026-11-17_ltr10_constraint_model/scripts/workflow.py pilot
.venv/bin/python tests/2026-11-17_ltr10_constraint_model/scripts/workflow.py plan
# Report pilot measurements and frozen settings before starting these stages.
.venv/bin/python tests/2026-11-17_ltr10_constraint_model/scripts/workflow.py fit
.venv/bin/python tests/2026-11-17_ltr10_constraint_model/scripts/workflow.py baseline
.venv/bin/python tests/2026-11-17_ltr10_constraint_model/scripts/workflow.py score
.venv/bin/python tests/2026-11-17_ltr10_constraint_model/scripts/workflow.py maps
.venv/bin/python tests/2026-11-17_ltr10_constraint_model/scripts/workflow.py report
.venv/bin/python tests/2026-11-17_ltr10_constraint_model/scripts/audit_outputs.py
```

The pilot first verifies online authentication and a W&B write/read round trip.
It then performs CUDA checks, disposable real-data runs at both widths, and a
small fixed-batch learning check. The pilot has a hard 25-minute deadline; the
whole campaign has a hard 11.5-hour deadline, both below the user's limits.
Retries retain the original deadline. A parent process terminates the complete
child process group on timeout. The driver hashes code/configuration before the
main runs, refuses altered sources, and preserves partial receipts on failures.

Implementation correction during this campaign: the random-CNN initializer was
changed to seed only the CPU generator, so it cannot also change the CUDA training
stream. The random-feature training had not started. Completed width screens and
the full model were unaffected and retained; the briefly interrupted
`features_only` attempt was archived and restarted. The original protocol is
preserved in `results/protocol_revisions/01_initial.json`, with the recovery
receipt and the CPU/CUDA seed-isolation check in `results/`. The campaign deadline
was not reset. This was a software correction, not a result-based model change.

For an independent future repeat, use a new YAML with distinct results and
checkpoint paths. Do not erase the existing ledger or overwrite the experiment.
Checkpoints contain trainable state plus the pinned frozen checkpoint hash.

## Outputs and interpretation

`results/benchmark/` contains identical-manifest per-pair likelihoods, comparisons,
base-category diagnostics, predictive strata and validation curves. Equal
species/group bits per observed target base is primary; token-weighted scores
are also reported. Different aligned bases and target insertion positions are
reported separately so unchanged-base accuracy cannot conceal poor predictions
of differences. Deletions contribute through sequence likelihood but have no
target-position loss to tabulate.

`results/mutations/` contains three substitutions per observed target base on the
12-condition panel, heatmaps, reference sequences and a receipt. Every score is
the change in **full target-sequence** negative log probability at fixed source,
distance and target length. Later target-prefix effects are included. Float32
without TF32 is used for these differences; batching is checked against a direct
single-candidate calculation. Positive scores mean lower model probability.
These are source-dependent mutation-sensitivity maps, not intrinsic fitness or
calibrated evolutionary-constraint maps.

The final HTML report is generated under `../../reports/te_evolution/ltr10_prediction/`.
The split is transductive: alignment/tree distances use the complete cohort.
Validation may have a reverse training direction. The held-out branch is nearly
all LTR10F, with much lower similarity to training copies than within-pair
similarity. One branch and one seed do not establish generalization across all
LTR10 groups. No biological validation or reliability conclusions are claimed.

## Reused implementations and reference

The verified Borzoi convolution loader and W&B tracker are imported read-only
from `../../test/2026-11-13_ltr10_evolution/`. The normalized transducer and the
species/group weighting implementation are imported read-only from
`../2026-11-14_ltr10_fragment_model/`. Their hashes join the run protocol.

PEINT source is pinned to commit `cd145ec50e67f4cc526a8d556c3aca05d55012bd`:
https://github.com/songlab-cal/peint/blob/cd145ec50e67f4cc526a8d556c3aca05d55012bd/peint/models/_transformer.py
and `_transformer_modules.py` in the same directory. This DNA adaptation retains
layer pairing and masking, but replaces ESM2 with frozen Borzoi convolutions,
uses a trainable DNA head, supplies observed fragment length, and selects with
clean validation sources. It is not an exact PEINT reproduction.
