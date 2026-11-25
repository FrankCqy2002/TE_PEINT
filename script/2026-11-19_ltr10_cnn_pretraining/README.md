# Masked CNN pretraining before conditional LTR10 evolution modeling

Question: can a shallow DNA CNN first learn masked-base reconstruction, then
provide frozen token embeddings, source features and a prediction head for
a smaller PEINT-style evolutionary model?

Status: both model stages, their losses and data views passed CPU checks and a
batch-16 GPU forward/backward check. The user authorized training on November 19
and then requested a more permissive stopping rule. The launchers implement the
bounded pilot followed by fresh pretraining and evolution training. Actual run
status and scientific results are recorded under `results/pilot/` and
`results/convergence/`; software checks are not trained-model performance.
Existing CNN/Evo 2 experiments and the completed classical baseline are preserved.

The real GPU pilot passed: one complete 10,195-example epoch per stage (638
batches at batch size 16). Pretraining validation improved from 2.926259 to
0.921633 masked-DNA bits/base; evolution validation improved from 3.437042 to
0.627544 joint bits/base. The latter stage used the frozen pilot-pretrained
backbone. These are pilot validation results, not test performance. Its training
epoch took 64.80 seconds, excluding startup, validation and checkpoint/reporting
overhead. The first pretraining epoch took 131.64 seconds including cold library
loading during its first backward pass; that is not a steady-state speed estimate.
The combined pilot finished in under 12 minutes. See `results/pilot/workflow.json`
and the stage-specific `metrics.jsonl` files for exact timing and provenance.

The full workflow was launched from fresh seed-17 weights after the pilot.
`results/convergence/launch.json` records its process and exact command;
`results/convergence/workflow.json` and each stage's `status.json` contain the
current state. Pretraining completes first, then its best validation checkpoint
is transferred to the evolution stage automatically. This launch is not a claim
that either full stage has already converged.

## Inputs, configuration and reproduction

- Shared sequences: `data/ltr10_evolution/processed/2026-11-16_no_alt/copies.jsonl`.
- Existing fixed pairs: `data/ltr10_evolution/processed/2026-11-16_branch_split/`.
- Configuration: `config/workflow.yaml`.
- Model and objectives: `model/network.py`.
- Source-only pretraining and existing evolutionary data loaders:
  `scripts/dataset.py`.
- Existing joint classical baseline:
  `tests/2026-11-19_ltr10_cnn_masked/results/baseline_joint/`.

Run from repository root:

```bash
CUDA_VISIBLE_DEVICES='' tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-19_ltr10_cnn_pretraining/scripts/prepare.py
CUDA_VISIBLE_DEVICES='' tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-19_ltr10_cnn_pretraining/scripts/check.py
```

Both commands are CPU-only, with no optimizer updates. Receipts are
`results/preparation.json` and `results/implementation_checks.json`; they record
software versions, input/config/code hashes and check outcomes. The prepared
validation exclusion manifest contains IDs/coordinates/hashes, not duplicate DNA.

## Stage 1: learn native DNA representations

The existing source intervals have training lengths 157–804 bases, median 510
and 95th percentile 603. All 10,195 original training-source rows are retained,
including repeated DNA strings at distinct loci (9,759 distinct strings).
Training targets and test sequences are not added to this pretraining corpus.

The source-only loader returns exactly two tensors: clean source IDs (the
reconstruction labels) and a boolean hidden mask. It supplies no evolutionary
targets or distances. Each observed source base is hidden independently with
probability 0.15, redrawn each training batch. PAD cannot be hidden. The model
then adds START before the first base and END immediately after the last base,
before any batch padding. START and END remain visible and are reconstruction
labels; they are never randomly masked.

Architecture:

1. One trainable eight-row, 256-feature table represents A/C/G/T/END/PAD/START/MASK
   (IDs 0 through 7 in that order). Lookup is equivalent to multiplying an
   eight-channel one-hot vector by this matrix. Hidden DNA letters are replaced
   by the MASK row BEFORE the CNN. Padding features are zero.
2. A width-21 convolution projects 256 input features to 128 channels, followed
   by ReLU. Six residual width-3 convolutions use dilations 2,4,8,16,32,64.
   All convolutions preserve length and zero invalid padding positions after
   every layer. There is no pooling, downsampling, or CNN dropout.
3. A position-wise 128-to-256 projection and LayerNorm produce source features.
4. A native readout transforms features through Linear(256,256), GELU and
   LayerNorm, then uses ALL EIGHT ROWS OF THE SAME INPUT EMBEDDING TABLE as its
   output weights, plus eight learned biases. There is no separately initialized
   target embedding or separate output matrix.

With embedding table E, hidden source input x_tilde and a head transform f,

`H = CNN(E[x_tilde])`

`q(s_j | x_tilde) = softmax_8(E f(H_j) + b)`, where
`s = [START, x_1, ..., x_n, END]`.

For each source, the loss sums cross-entropy over its K deliberately hidden DNA
bases AND its two visible boundary tokens, then divides by K+2. It averages
those per-source losses across the batch. A zero-DNA-mask draw still contributes
the two boundary labels. Other visible DNA and PAD positions do not contribute
reconstruction loss. Both the embeddings and full output head receive pretraining
along with the CNN. Boundary reconstruction follows PEINT's source-collator
behavior; it does not itself teach autoregressive stopping.

Raw source tensors have shape B by L, with L the longest DNA interval in a
batch. Packed CNN inputs and source features have L+2 positions. Shorter rows
place END after their actual DNA, then PAD to the batch width. No original DNA
is removed or added by this packing.

The receptive-field span is `21 + 2*(2+4+8+16+32+64) = 273` positions (radius
136). This captures local context; it does not make every CNN feature depend
on the entire roughly 500-base sequence. Global source attention is added in
stage 2. Although this CNN is shallower than the prior eight-block design,
its first convolution now consumes 256 learned features instead of five raw
channels. Shallower therefore does not mean fewer parameters in this change.

All **1,085,832 stage-1 parameters are trainable**. This is LTR10-specific
pretraining on the current training partition, not a broadly pretrained genome
foundation model.

## Pretraining validation

The original validation sources are used only for evaluating/checkpointing the
masked-source task. Exclude validation sources whose DNA exactly matches a
training source in either orientation. This excludes 124 rows (all exact
orientation matches; zero additional reverse-complement-only matches), leaving
1,675 validation sources and 807,941 source bases. The exclusion affects ONLY
this stage-1 validation view. Original pair manifests and stage-2 validation
remain unchanged.

Validation masks are fixed across checkpoints, keyed by seed 17, source ID,
interval and DNA hash. They currently cover 120,993 DNA bases and do not depend
on batch size/order or consume global training RNG state. Pretraining checkpoint
selection is masked DNA reconstruction bits per masked DNA base, excluding the
3,350 boundary labels from both numerator and denominator. Boundary losses are
recorded separately, so easy boundary reconstruction cannot determine checkpoint
selection. This is a stage-1 training diagnostic, not a second evolutionary test
metric.

The original split has close relatives and reverse directions across
training/validation; this policy does not claim an independent evolutionary
holdout. In particular, 1,523 original validation source IDs are training-target
IDs. Stage 1 reads training SOURCES ONLY, but the already-approved stage-2
pairing retains its known cross-role overlap. The shared reader verifies test
record integrity; the source-only pretrainer exposes no test loader and uses
no test DNA in corpus selection, training or checkpoint selection.

## Stage 2: learn distance-conditioned prediction

The user explicitly selected freezing all pretrained components in this first
trial. Freeze the CNN, complete eight-token table, projection/normalization and
complete native readout, INCLUDING START and END parameters. Load actual
stage-1 weights; production construction rejects random
weights and zero-step pretraining receipts. The eventual workflow must verify
checkpoint dataset/config provenance as well as the loader's architecture and
positive-step checks.

Train three source Transformer blocks and three causal decoder blocks, width 256,
eight attention heads, feed-forward width 1024, dropout 0.1 and RoPE attention.
Source layers 1, 2 and 3 feed decoder layers 1, 2 and 3 respectively.

`H0 = frozen_CNN(frozen_E[x_tilde])`

`Hk = SourceTransformer_k(H{k-1})`, with normalized outputs as decoder memories.

`Z0_i = frozen_E[y_{i-1}] + distance_embedding(d)` for preceding DNA letters.

`Zk = Decoder_k(Z{k-1}, normalized_Hk)` for k=1,2,3.

At the first target position, the frozen pretrained START row replaces a
previous DNA letter. The decoder input is `[START, y_1, ..., y_m]`; its labels
are `[y_1, ..., y_m, END]`. Distance keeps the existing training-median scaling and fixed
geometric sine/cosine embedding. No target-length feature or source-region
indicator is introduced. Both source and target use their existing selected
intervals; internal insertions/deletions remain.

The target's final normalized decoder features pass through the frozen native
head transform. Its five target logits use rows A/C/G/T/END of the frozen
pretrained table and biases. Softmax over these five logits defines legal target
emissions. This is a restriction of the shared head, not a new output head;
START, PAD and MASK cannot be emitted as target letters. Source reconstruction
still uses all eight logits. This target normalization is an explicit adaptation:
PEINT's training uses its full vocabulary, while its generation restricts legal
emissions. We retain the DNA-plus-END target probability task used by the joint
classical baseline.

There are no new trainable START/END vectors or heads in stage 2. Its trainable
decoder learns hidden states that the frozen head classifies as END at the
appropriate point. Thus frozen END output weights do not prevent learning when
to stop. Stage-1 boundary reconstruction does not establish that behavior by itself.
END means the selected observed interval ends, not that a full biological LTR
ends. There is no extra length penalty outside the model's softmax.

The phase-2 objective retains the prior approved masked-source setting:

- Fresh 15% source masking during training.
- Causal target DNA-plus-END cross-entropy, normalized within each pair.
- Auxiliary source reconstruction with coefficient 1.0, separately normalized
  over hidden source DNA plus visible START/END within each pair (K+2 labels).
- Source reconstruction reads the FINAL TRAINABLE SOURCE TRANSFORMER OUTPUT.
  It therefore trains those Transformers even though CNN/head weights are frozen.
- Clean-source evolutionary validation and test; no reconstruction term enters
  the reported target likelihood.

Only the frozen CNN forward runs without autograd. The frozen head remains in
the computation graph so gradients reach the new Transformers. Freezing a
parameter is different from preventing derivatives with respect to its input.

Stage 2 has **5,530,624 trainable + 1,085,832 frozen = 6,616,456 total parameters**.
The trainable portion consists of the source/decoder Transformers and their norms.
Source and target embeddings and output weights are the same frozen pretrained
parameters, including the boundary-token rows.

## Evaluation, checks and work before running

The only evolutionary headline metric remains `joint_bpb`: total negative
target log probability in bits, INCLUDING termination, divided by actual DNA
base count. The original 10,195/1,799/3,012 evolutionary split is unchanged.
The existing classical result **0.4671410481 joint_bpb** remains applicable to
this same observed-region task; architecture changes do not require refitting it.

CPU checks passed with explicitly marked random software-test weights:

- Stage-1 embedding/CNN/head gradients are nonzero, including START/END; the
  native readout uses the exact complete input embedding table.
- START/END are packed at the true sequence boundaries, stay visible, and
  contribute positive reconstruction labels; masking applies only to DNA.
- Hidden source letters cannot leak through embedding or convolution.
- Zero-DNA-mask loss contains boundary reconstruction; other visible DNA and
  PAD logits have no reconstruction gradient. DNA-only validation statistics
  exclude boundary losses.
- Production construction rejects random/zero-step pretrained checkpoints.
- Stage-2 target DNA and START embeddings and END output weights equal the
  frozen stage-1 table exactly; there are no separate boundary parameters.
- Each decoder receives the corresponding source Transformer layer's memory.
- Automatic training-mode calls redraw source masks and enable reconstruction;
  evaluation-mode calls use clean source DNA.
- Auxiliary reconstruction trains all three source Transformers through the frozen
  head; END loss trains decoder states through the frozen native END readout.
  Pretrained parameters receive
  no gradients and remain unchanged; the frozen backbone remains in eval mode.
- Future target letters and final target length cannot influence a shared prefix.
- Padding does not change valid predictions or losses.
- END enters the single joint score exactly once.
- Both stages run on actual training rows with finite losses; no held-out
  performance was measured.

The authorized execution first verifies online global W&B and runs one epoch
of each stage in a combined pilot capped at 25 minutes. Both stages must improve
their validation metric relative to initialization. Pilot weights are discarded
before full pretraining starts with seed 17. After pretraining stops, its best
checkpoint supplies the frozen components for full evolution training.

Both stages use AdamW, batch 16, learning rate 0.0003, weight decay 0.01,
gradient clipping at 1.0, and CUDA bfloat16 operations with float32 losses.
Validation runs after every complete epoch. Following the user's correction,
an improvement of at least 0.001 bits/base resets the stopping counter; five
validation epochs without such improvement stop that stage. Halve the learning
rate after three stale validations without resetting the stopping counter.
There is no requirement to reach the minimum learning rate and no fixed full-run
wall-clock cap. Checkpoint selection independently keeps the absolute lowest
validation metric, even for improvements smaller than the stopping threshold.

Evolution test scoring uses clean sources every ten epochs and on the best
validation checkpoint when training stops. Test results never affect checkpoint
selection, learning rates, stage transitions or stopping. The pilot does not
score the test set. Periodic checkpoints retain optimizer/sampling/random state;
an interruption saves state and requires explicit resumption. Logs contain a
status snapshot every 30 minutes. No software-check command starts training.

Launch commands (run only in the authorized GPU/network environment):

```bash
tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-19_ltr10_cnn_pretraining/scripts/tracking.py --preflight
tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-19_ltr10_cnn_pretraining/scripts/workflow.py --mode pilot
tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-19_ltr10_cnn_pretraining/scripts/workflow.py --mode full
```

Primary design reference: [PEINT pretrained embeddings/head and paired source/
decoder Transformers](https://github.com/songlab-cal/peint/blob/cd145ec50e67f4cc526a8d556c3aca05d55012bd/peint/models/_transformer.py).
The visible, supervised source boundaries and shifted target boundaries follow
[PEINT's collator](https://github.com/songlab-cal/peint/blob/cd145ec50e67f4cc526a8d556c3aca05d55012bd/peint/datasets/_torch_datasets.py#L148-L165).
Convolution patterns are adapted from
[ChromBPNet](https://github.com/kundajelab/chrombpnet/blob/master/chrombpnet/training/models/chrombpnet_with_bias_model.py).
This model pretrains its own smaller DNA components; it does not claim to
reproduce PEINT's protein pretrained model or ChromBPNet accessibility outputs.
