# Can the attribution screen cover training, validation and test pairs?

Status: completed exploratory timing/numerical pilot, 2026-11-22. No training or
all-pair biological screen was launched. Candidate inference settings have not
replaced the accepted double-precision aggregation analysis.

## Inputs and reproduction

The unchanged epoch-37 CNN evolution checkpoint, model code and frozen pair
manifests are loaded through the strict provenance-checking Nov20 adapter.
References are the accepted Nov22 double-precision maps. The three examples
are the shortest, middle and longest sources in that 48-direction panel:
`pair_005_d0` (293/293 source/target bases), `pair_021_d1` (500/526), and
`pair_017_d0` (671/616). Selection uses source length, not attribution results.

Run from the repository root:

```bash
tests/2026-11-17_ltr10_evo2/.venv/bin/python -u tests/2026-11-22_p53_inference_speed/scripts/benchmark.py > tests/2026-11-22_p53_inference_speed/results/console.log 2>&1
```

Settings: `config/benchmark.yaml`. Outputs: `results/benchmark.json` contains
per-example timings, complete-map error summaries, p53-profile comparisons,
checkpoint/input/source/reference hashes, software versions, GPU and memory.
`results/summary.json` contains derived runtime estimates and limitations.
Hardware: RTX 5090, 32,607 MiB. Python 3.12.13, Torch 2.7.1+cu128, NumPy 2.5.5.

## What was measured

For each source position, score all three alternative DNA bases with the same
observed target prefixes and evolutionary distance. Every target position is
scored together in one forward pass. The heatmap is the mean of three L2
probability differences across A/C/G/T/END; signed support uses the observed
target base's log-probability difference. These definitions do not change.

All five modes use identical vectorized accumulation. Reductions are performed
in double precision to isolate forward-pass precision changes. Each shape is
warmed up before timing; CUDA is synchronized at both ends. Timings include the
reference prediction, transfers and reductions, but exclude loading, warmup,
per-map QC, output files and aggregation. Each example/mode is timed once, so
small differences should not be interpreted as established performance gains.

An additional targeted run scores only the 21 source-p53 positions (63 single
mutations), retaining every target position. It is compared to those same
columns in the complete map. This provides the raw p53 influence profile,
not the complete square heatmap, non-p53 background, or reciprocal
partner-to-p53 sensitivity.

## Findings

| Mode | Full maps for the same 3 examples | Speed relative to double/batch 16 | Maximum absolute heatmap difference from saved double precision |
| --- | ---: | ---: | ---: |
| Double precision, math attention, batch 16 | 37.96 s | 1.00× | 4.44e-16 |
| Double precision, math attention, batch 64 | 37.04 s | 1.03× | 4.44e-16 |
| Single precision, math attention, batch 16 | 4.76 s | 7.97× | 4.98e-5 |
| Single precision, math attention, batch 64 | 4.81 s | 7.90× | 4.98e-5 |
| Single precision, default accelerated attention, batch 64 | 2.87 s | 13.25× | 9.40e-5 |

Increasing batch size alone did little. In single/math/batch16, the maximum
p53-profile error was 1.30e-5; maximum signed-support error was 8.35e-5 bits.
For accelerated attention these maxima were 2.38e-5 and 1.60e-4 bits. Strong
features can be screened much faster, but values near these numerical scales
must not be called biological effects without higher-precision verification.
These empirical errors are not certified bounds for other sequences.

The targeted p53 run took 1.506 s total in double/batch16 and reproduced its
full-map columns exactly in these three examples. In single/math/batch16 it
took 0.193 s; accelerated single/batch64 took 0.119 s. Single-precision targeted
versus full-map results differ slightly because batch composition changes
floating-point computation. All source context and target positions remain
present: only the list of mutated source positions is reduced.

## Whole-cohort cost estimate

Frozen manifests contain 10,195 training, 1,799 validation and 3,012 test
directions: 15,006 directions / 7,503 unordered pairs. Their source crops total
7,221,767 bases, requiring **21,665,301** substitutions for complete maps.
The previous 48-map run took 609.22 s for 71,271 substitutions (including its
per-map QC). Extrapolating that rate gives 35.12/6.15/10.17 hours for
training/validation/test, or **51.44 GPU-hours** total.

Applying the paired timing ratios above gives roughly **6.5 hours** with
single/math attention or **3.9 hours** with accelerated single precision.
These are estimates, not measured whole-cohort runtimes. The benchmark covers
only three selected test examples; full-cohort sources reach 1,209 bases, and
source/target length, repeated QC, disk output, GPU load and aggregation affect
runtime. The short benchmark does not justify a guaranteed completion time.

A p53-only analysis needs 63 substitutions per anchor rather than about 1,500
for a 500-base source. It can screen all eligible p53-bearing examples from
every split much more cheaply. Cohort eligibility and control-site choices
must be specified before treating this as a final analysis; fragments without
an anchor cannot be centered on that anchor, and extra anchors/control sites
add work. Restricting both partners to motif-positive examples would not by
itself measure motif loss or evolutionary retention.

## Recommended next implementation choices

- Preserve complete maps if all-position interaction discovery is required;
  use a validated single-precision screening mode and double precision to
  confirm weak effects and selected findings.
- If the question is specifically p53-to-surrounding-sequence influence,
  compute p53 columns directly. Compute other source columns only for
  explicitly chosen controls or reciprocal questions.
- Avoid repeated singleton QC for identical check mutants; cache unique
  checks while retaining the full production-batch comparison. Keep cheap
  finite/probability checks on every map and validate shapes/settings separately.
- Keep split labels. There are 1,523 unordered pairs spanning training and
  validation; combining directions must not relabel training data as held out.
  A combined exploratory atlas can average each unordered pair once, while
  reporting train-only, mixed-development, validation-only and test-only groups.

The model, dataset, accepted maps and scientific aggregation protocol were not
modified. The final scope and precision policy remain to be selected.
