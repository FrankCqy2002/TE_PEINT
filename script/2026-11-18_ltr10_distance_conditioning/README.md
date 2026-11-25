# Source masking and distance conditioning

Question: why did source masking harm clean-input performance in this model,
and how is evolutionary distance represented and used by the decoder?

Inputs: the original stopped block-14 model, the one-epoch clean-source diagnostic
checkpoint, the frozen pair dataset and the existing pretrained Evo 2 weights.
Settings are explicit in `config/audit.yaml`. This is read-only inference on
128 fixed validation pairs: no training, test evaluation or checkpoint selection.

The audit traces distance from its stored float value to sinusoidal encoding,
decoder addition, layer normalization and Q/K/V projection; it measures output
sensitivity over an explicit distance grid and compares BF16 with FP32 decoding
using the same source memories. It also measures how source masking changes
features at positions whose actual DNA letter was not hidden.

Run from the repository root:

```bash
tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-18_ltr10_distance_conditioning/scripts/audit.py
```

Status: completed. The inference audit took 89.3 seconds and updated no weights.
The old training run remains stopped and its code, configuration and checkpoints
remain unchanged. The earlier observation does not imply that masked training
requires masked validation or testing.

Primary code references: [PEINT time encoding](https://github.com/songlab-cal/peint/blob/cd145ec50e67f4cc526a8d556c3aca05d55012bd/peint/models/_transformer_modules.py),
[PEINT decoder conditioning](https://github.com/songlab-cal/peint/blob/cd145ec50e67f4cc526a8d556c3aca05d55012bd/peint/models/_transformer.py),
[PEINT data and masking](https://github.com/songlab-cal/peint/blob/cd145ec50e67f4cc526a8d556c3aca05d55012bd/peint/datasets/_torch_datasets.py).
Evo 2's locally pinned upstream README documents autoregressive pretraining.

## Findings

Distance reaches the model as float32 and has nonzero gradients to prediction
loss. Its 256-value encoding consists of cosine/sine pairs with fixed frequencies
from 1e-5 to 0.25. It is added once to the previous-target-letter and length
embeddings before both decoder blocks. There is no learned distance-specific
projection or explicit per-block distance condition; downstream weights can
nevertheless learn to use a fixed encoding.

At the training median distance 0.015178, the largest phase is 0.003795 radians.
The embedding differs from zero distance by RMS 0.000618 and relative norm
0.0874%. This is a small varying signal compared with the near-constant cosine
part. Neither layer normalization nor BF16 entirely erases it. Repeating
decoding in FP32 with identical source memories leaves weak distance use intact.

Original checkpoint, same 128 clean validation pairs, balanced bits/base:

| Distance input | BF16 | FP32 |
| --- | ---: | ---: |
| Observed | 0.567150 | 0.567158 |
| Zero | 0.567805 | 0.567859 |
| Permuted within batch | 0.567514 | 0.567546 |
| All 0.65 (approximately training maximum) | 0.568705 | 0.568633 |

The 0.65 intervention changes mean probability total variation by 2.26% and
argmax letters at 1.90% of positions. The effect is weak, not identically zero.
At zero versus observed distances, mean probability total variation is 0.196%.
After the clean-source diagnostic training epoch, observed versus zero losses
are 0.268556 and 0.269583; fixing masking has not established useful distance use.

Masking has a much larger effect on the frozen features. At 15% masking, even
unmasked positions have mean feature cosine 0.103 versus clean features, with
97.6% below 0.9. On the same validation pairs, the original model scores 0.567150
with clean sources and 0.323488 with masked sources; the clean-source-trained
checkpoint scores 0.268556 with clean sources and 0.353522 with masked sources.
The reversed preference supports adaptation to the respective input-feature
distributions. It does not establish that denoising or masked reconstruction is
intrinsically harmful. The earlier comparison showed a large improvement with
clean target conditioning while retaining a separate reconstruction task.

PEINT uses the same sinusoidal frequency range and an input addition. Its data
loader also clamps time to at least 0.005; ours preserves actual near-zero
distances. PEINT's training module uses the same masking collator in training
and validation, which evaluates that masked task. This does not require masking
a clean conditional-prediction benchmark. Its transition writer stores the
summed branch lengths without multiplying them by a scale.

A better-scaled distance input and learned projection, optionally supplied again
inside each decoder block, are candidates for controlled training comparisons.
A matching model trained without distance is needed to establish a useful
contribution. Scale and architecture were not changed in this audit. Small
distances and redundant information in source/target prefixes can also make
distance easy to ignore; the audit does not prove a unique cause.

Generate the figure and written report from the saved measurements:

```bash
MPLCONFIGDIR=/tmp/ltr10-distance-matplotlib tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-18_ltr10_distance_conditioning/scripts/report.py
```

Report: `reports/te_evolution/ltr10_prediction/2026-11-18_distance_conditioning.html`.
Figures: `results/conditioning_diagnostics.png` and `.pdf`. Numeric evidence:
`results/static_distance.json`, `summary.json`, `stage_trace.json`,
`mask_feature_change.json`, `distance_gradients.json`, and `receipt.json`.
