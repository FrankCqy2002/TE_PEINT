# LTR10 CNN with masked-source training

Question: can a small trainable CNN support masked-source learning and conditional
DNA prediction, while using the existing selected intervals and no target-length
feature?

Status: model, data loader, objectives and CPU implementation checks are ready.
All checks passed. The user subsequently requested the revised classical
baseline only; its train-only rate fit and test benchmark completed successfully
under `results/baseline_joint/`. No CNN optimizer updates, GPU training, or
changes to the stopped Evo 2 experiment have been performed. This directory
does not yet contain a CNN pilot/convergence training launcher.

## Inputs and scope

- Observed sequences: `data/ltr10_evolution/processed/2026-11-16_no_alt/copies.jsonl`.
- Fixed pairs: `data/ltr10_evolution/processed/2026-11-16_branch_split/`.
- The existing split receipt verifies sequence and pair hashes. It is checked
  before the records are read, and the inputs are checked again after validation.
- Training/validation/test remain 10,195 / 1,799 / 3,012 directed examples.
  No filtering, pairing, split, direction, distance, or evaluation weight changes.
- Source and target are BOTH sliced using their existing manifest coordinates.
  The previous model instead received the entire observed source annotation.
- Internal insertions/deletions remain. Among training rows, 4,438 have unequal
  cropped lengths; the model does not assume that position i in one partner is
  necessarily position i in the other.
- The source interval was selected using the alignment of BOTH partners. This
  is an observed-interval benchmark, not unconditional full-LTR inference.
- Sequence ends remain biologically unverified. END means the selected observed
  target interval ended, including boundaries chosen during preprocessing.

## Architecture

Implementation: `model/network.py`; proposed settings: `config/workflow.yaml`.
All 2,551,301 model parameters are trainable, initialized from scratch.

1. Source input: A/C/G/T one-hot plus an explicit MASK channel. Visible bases
   have one DNA channel set to 1 and MASK=0. A hidden base has all four DNA
   channels set to 0 and MASK=1. Padding has all five channels set to 0.
2. CNN: 128 channels, first kernel width 21, then eight width-3 convolutions
   with dilation 2, 4, 8, 16, 32, 64, 128, 256. ReLU and residual additions.
   This gives a maximum receptive-field span of 1,041 positions. The fifth
   input channel increases the originally proposed 405,120 convolution
   parameters to 407,808. No pooling or downsampling merges positions.
3. Preserve length with symmetric zero padding. Explicitly zero padded feature
   positions after EVERY convolution so a longer batch companion cannot change
   real sequence-edge features. This differs from ChromBPNet's valid convolutions
   and is necessary for short LTR fragments.
4. Project each 128-feature source position to 256 features and normalize it.
   The CNN is the entire source encoder; there are no extra source Transformers.
5. Two causal decoder blocks, width 256, eight attention heads, 1,024-unit
   feed-forward sublayers, dropout 0.1, RoPE attention. Each block attends to
   the same final source features. No pretrained encoder/head is used or frozen.
6. Target prefix: START followed by earlier DNA letters, with trainable DNA
   projections. The decoder cannot see the letter it is currently predicting.
   There is no target-length embedding or source-region indicator. Tensor
   padding masks are bookkeeping, not a length supplied as a predictor feature.
7. Distance: the existing raw tree distance divided once by the training median
   0.015178321000000002, then the existing geometric sine/cosine embedding is
   added to decoder inputs. The scale is verified from training rows only.
8. Output: a shared trainable linear head. Target prediction uses five classes
   A/C/G/T/END. Source reconstruction reuses the four DNA rows and normalizes
   over A/C/G/T only. The target and source tasks therefore share DNA readout
   weights but do not give padding a probability class.

The architecture borrows the convolution pattern from
[ChromBPNet's official code](https://github.com/kundajelab/chrombpnet/blob/master/chrombpnet/training/models/chrombpnet_with_bias_model.py).
It uses neither accessibility-trained weights nor accessibility output heads.
The causal decoder follows the existing experiment's RoPE/pre-norm code.
It retains PEINT's conditional prediction idea, but is not an exact PEINT
reproduction: PEINT reuses pretrained frozen embeddings and a language head,
and pairs added source/decoder Transformer layers. This model trains a CNN
source encoder and DNA head from scratch.

## Masking and objectives

Initial configurable settings, not yet validated by a training pilot:

- Independently hide each observed SOURCE base with probability 0.15. Draw new
  masks for each training batch. Replace every selected letter with MASK;
  there is no unchanged-letter or random-letter replacement mixture.
- Perform masking before any source convolution. Never mask PAD or extend the
  source beyond its selected interval. The original hidden letters are available
  to the reconstruction loss only, not to the encoder.
- The target is not randomly masked. Causal attention and a one-position shift
  prevent future-target leakage. For target ACG, input is START/A/C/G and labels
  are A/C/G/END. END contributes one additional prediction per example.
- Target loss: average cross-entropy over DNA plus END within each example,
  then average examples. Reconstruction loss: average cross-entropy over hidden
  source positions within each example, then average examples. An example with
  no selected mask contributes zero reconstruction loss.
- Total loss = target loss + lambda * reconstruction loss; initial lambda=1.
  The two terms are separately normalized. This preserves the earlier
  per-example training normalization; it is not PEINT's batch-token averaging.
- Evaluation uses clean source DNA, without the reconstruction term. Clean
  scoring is the main benchmark; any masked-source evaluation must be named
  separately. Model `.eval()` disables corruption by default; callers can also
  set `mask_source=False` explicitly. Deliberately supplied masks override the
  automatic draw for implementation diagnostics.
- Ordinary shuffled DataLoader, batch 16, without replacement or dropped final
  batch: 638 updates per prospective epoch, with three examples in the last
  batch. Masking does not change the fixed partners or create new sequence rows.

With clean input, the model's interval score is

`p(y, END | x, d) = product_i p(y_i | y_<i, x, d) * p(END | y, x, d)`.

Source reconstruction is an auxiliary training objective; it is not another
factor in this target likelihood. During masked training, x in the conditional
prediction term is replaced by its corrupted version. The model must still be
tested on clean sources; valid mask handling does not establish that masking
improves prediction.

## Scoring and decisions before a pilot

The score utility deliberately reports separate quantities:

- DNA conditional bits: normalize over A/C/G/T at each target base. This is
  conditional on continuing, and is not the joint variable-length likelihood.
- Five-way DNA bits: score each base under A/C/G/T/END, including the competing
  probability of ending prematurely.
- END bits: the cost of ending after the observed final base.
- Joint bits: five-way DNA bits plus END bits. Divide by the number of actual
  DNA bases when reporting joint bits per base; END is not an extra DNA base.

The user requested a single headline metric. It is now `joint_bpb`: total
negative joint log probability in bits divided by the total number of target
DNA bases. Every DNA base has equal weight. Termination contributes to the
numerator but is not an extra DNA base in the denominator. Species/group
reweighting is disabled. CNN checkpoint selection is configured to use this
same metric on clean-source validation, never on test. The four internal score
components above remain available for software checks; they are not competing
headline benchmark metrics.

The old classical scoring entry returned a target-length-conditioned score.
The underlying transducer also implements joint sequence probability, including
implicit termination. `scripts/classical.py` uses that joint probability without
a target-length denominator or an extra END penalty. It refits the two positive
insertion/deletion rates on ALL 10,195 training rows, using mean per-pair joint
NLL/(target length + 1), matching the CNN target-loss normalization. It keeps
JC69 substitution at raw tree distance and uniform inserted-base frequencies.
The new fitted rates are fixed before scoring all 3,012 test rows. This changes
both the probability definition and the fitting population from the historical
baseline (256 weighted draws); its old test score is not the new comparison.

Baseline command, run only after the online tracking check:

```bash
tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-19_ltr10_cnn_masked/scripts/verify_tracking.py
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-19_ltr10_cnn_masked/scripts/classical.py --config tests/2026-11-19_ltr10_cnn_masked/config/workflow.yaml --baseline-config tests/2026-11-19_ltr10_cnn_masked/config/baseline.yaml --authorize-fit
```

The runner refuses to overwrite its output directory, requires a verified
online W&B connection, and writes input/code/configuration hashes. Rates must
converge before it starts test scoring. The endpoint returned empty run summaries
during preflight, so `verify_tracking.py` confirmed the actual uploaded diagnostic
scalar via the same finished run's history instead. This is an online read/write
verification, not an offline fallback.

Completed result (2026-11-19): **0.4671410481 joint bits per base**, over all
3,012 test directions and 1,428,288 target DNA bases. All 10,195 training
directions entered each fitting objective. L-BFGS-B reported projected-gradient
convergence after five iterations / 18 objective evaluations (312.35 seconds).
Fitted insertion/deletion rates are 0.1815621157 and 0.2103146412; test scoring
took 5.25 seconds. No test outcome was used to fit or choose rates.

Artifacts: `results/baseline_joint/fit.json`, `test_scores.tsv`, `summary.json`,
and `audit.json`. The audit verifies all saved row identities/lengths/distances,
the aggregate, frozen input/source hashes, and numerical re-scoring of selected
rows. Synthetic probability checks are in `results/classical_checks.json`.
Run `scripts/audit_baseline.py` with the same Python environment to reproduce
the completed-result audit.

[Online baseline run](https://forge.coreweave.com/wandb/cqy0408-columbia-university/ltr10-evolution/runs/0og7wm1a).

A future pilot must check online W&B first, use a wall-clock cap below
30 minutes, verify learning on a small batch, check clean-source prediction,
and report the actual runtime and settings before a full convergence run.
The 15% rate and lambda=1 are exposed initial proposals rather than validated
optima. No performance or speed improvement is claimed from CPU checks.
Generation, interaction analysis and biological-relevance analysis remain
outside this implementation's scope.

## Commands and findings

Run from repository root:

```bash
CUDA_VISIBLE_DEVICES='' tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-19_ltr10_cnn_masked/scripts/check.py
```

Environment: Python 3.12.13, PyTorch 2.7.1+cu128; checks run entirely on CPU.
Results: `results/implementation_checks.json`, including settings/code/input
hashes, elapsed time, dimensions and per-check findings. Input provenance is
rechecked after the script finishes. These results are software checks, not
training or held-out performance measurements.

Verified:

- All pair counts and reverse-direction interval identities remain consistent.
- The discussed example is 484 source bases and 478 target bases.
- Shuffling visits every fixed training row once and changes order next epoch.
- Changing an already hidden source letter cannot change model outputs.
- Future target letters and target labels cannot affect earlier predictions.
- Predictions for a shared prefix do not depend on later target length.
- Extra batch padding does not change real-position predictions or losses.
- Gradient flow reaches the CNN, projection, decoder and shared output head.
- Reconstruction gradients are zero at all unmasked and padded positions.
- A zero-mask draw has a finite objective and zero auxiliary loss.
- END is counted exactly once, and DNA/joint score units are kept distinct.
- Forward passes on real training rows, including the source length extremes,
  have the expected shapes and finite losses. These software checks score no
  test predictions; the separately requested classical benchmark does.

## PEINT comparison checked before CNN training

Reference: published ESM2 path at PEINT commit
`cd145ec50e67f4cc526a8d556c3aca05d55012bd`.

| Component | PEINT | Implemented CNN experiment |
| --- | --- | --- |
| Distance | Dataset floors raw distance at 0.005; no median scaling | Divide raw distance by training median; preserve zero |
| Distance features | Fixed geometric sine/cosine, added to initial target features | Same functional form, applied to rescaled distance |
| Target letter features | Frozen pretrained ESM2 lookup, width 640 | Trainable one-hot projection, width 256 |
| Source backbone | Frozen ESM2-150M | Trainable CNN |
| Added source Transformers | Five | Zero |
| Added decoder Transformers | Five, paired by depth with source Transformers | Two, both reading final CNN features |
| Output head | Frozen pretrained ESM2 head tied to native embeddings | Trainable linear DNA/END head |

A one-hot projection is mathematically an embedding lookup: multiplying the
one-hot vector by a matrix selects one column. Changing to an Embedding module
would not supply the pretrained knowledge that PEINT has. Freezing randomly
initialized DNA embeddings would not reproduce PEINT's setup.

The distance rescaling is our explicit DNA-task adaptation. At the training
median, the maximum phase is 0.25 radians; without rescaling it would be about
0.003795 radians. Retaining the existing scale is the recommended initial choice,
with clean validation diagnostics needed to establish whether distance is used.

The largest topology difference is the absence of source Transformer blocks.
If the user chooses closer PEINT layer matching, the proposed change is TWO
source Transformer blocks, paired with the two decoder blocks. Decoder 1 would
attend to source layer 1, decoder 2 to source layer 2, and reconstruction would
use source layer 2. At width 256 this would add 1,579,520 parameters, bringing
the model to 4,130,821. This is a proposal: the implemented network remains the
2,551,301-parameter CNN-only source encoder, pending architecture review.

Primary implementation references:

- [PEINT distance floor](https://github.com/songlab-cal/peint/blob/cd145ec50e67f4cc526a8d556c3aca05d55012bd/peint/datasets/_torch_datasets.py#L75-L88).
- [PEINT distance features](https://github.com/songlab-cal/peint/blob/cd145ec50e67f4cc526a8d556c3aca05d55012bd/peint/models/_transformer_modules.py#L91-L109).
- [PEINT frozen embeddings/head](https://github.com/songlab-cal/peint/blob/cd145ec50e67f4cc526a8d556c3aca05d55012bd/peint/models/_transformer.py#L150-L181).
- [PEINT source/decoder depth pairing](https://github.com/songlab-cal/peint/blob/cd145ec50e67f4cc526a8d556c3aca05d55012bd/peint/models/_transformer.py#L513-L531).
- [PEINT released model configuration](https://github.com/songlab-cal/peint/blob/cd145ec50e67f4cc526a8d556c3aca05d55012bd/README.md#L232-L244).
