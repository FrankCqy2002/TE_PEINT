# GTR baseline with aligned endpoints

Question: what is the test likelihood after replacing JC69 with training-fitted
GTR and conditioning the indel model on the two known aligned crop endpoints?
Status: complete. Training-only fitting converged and all numerical audits passed.

## Test result

| Model | Joint bits per target DNA base (lower is better) |
| --- | ---: |
| Previous JC69 baseline, unrestricted endpoints | 0.4671410481 |
| New GTR baseline, aligned endpoints | **0.4562744547** |
| Existing pretrained-CNN evolution model | 0.3537047481 |

The new baseline scored 651,691.3283075638 joint bits across 3,012 pairs and
1,428,288 target DNA bases. It reduces loss by 2.3262% relative to the previous
baseline. The existing CNN's loss is 22.4798% lower than the new baseline.
The baseline difference combines GTR and endpoint conditioning, not just GTR.

Full results: `results/fit/summary.json`; per-pair probabilities:
`results/fit/test_scores.tsv`; fitted parameters: `results/fit/fit.json`.
The final independent arithmetic/row-identity check is `results/final_audit.json`.

Inputs are the unchanged 2026-11-16 branch-split manifests and no-alt copies,
read with the current CNN's own frozen-pair loader. Fit all 10,195 directed
training rows. Score the same 3,012 test rows, totaling 1,428,288 target bases.
No validation/test parameter fitting, sequence subsampling, or group weights.

For source x and target y (both at least two bases), the likelihood is
P(y_first | x_first, d) times the variable-length interior transducer probability
times P(y_last | x_last, d). GTR substitutions use exp(Qd), with equilibrium
mean substitution rate one and unchanged raw tree distances. Five relative
exchangeabilities (GT fixed to one), three frequency logits, and two indel rates
are jointly fitted: ten free parameters. Inserted bases remain uniform A/C/G/T,
as in the previous comparator; this is independent of GTR base frequencies.

For each interior source base, insert a geometric number of bases, then delete
the source base or emit its substituted base. A final interior insertion slot
precedes the last anchor. If r=1-exp(-lambda*d) and s=exp(-mu*d), insertion count
K has probability (1-r)r^K, and source survival has probability s. For original
source length n there are n-2 deletable bases and n-1 insertion slots. No bases
are inserted outside the two anchors, neither anchor can be deleted, and both
can substitute. The interior length remains random. All interior edit paths
are summed, without an alignment band or conditioning on target length.

The fit minimizes mean joint NLL/(target DNA length+1), as in the previous
baseline and CNN target loss. The reported single metric is total joint bits
divided by total target DNA bases. Termination is already part of the
transducer likelihood; no separate END penalty is added.

This baseline explicitly uses known endpoint correspondence. The CNN receives
the same cropped strings but does not enforce this correspondence, so the
models' structural conditioning is not identical. Improvement over the old
baseline combines GTR and boundary changes; it is not a GTR-only ablation.
GTR has no context dependence or site-rate mixture. Indels retain the previous
simple geometric-insertion/independent-deletion design, not a full indel CTMC.

Commands from repository root:

```bash
g++ -O3 -std=c++17 -fPIC -shared tests/2026-11-24_ltr10_gtr_anchored_baseline/model/forward.cpp -o tests/2026-11-24_ltr10_gtr_anchored_baseline/build/forward.so
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-24_ltr10_gtr_anchored_baseline/scripts/check_model.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 tests/2026-11-17_ltr10_evo2/.venv/bin/python tests/2026-11-24_ltr10_gtr_anchored_baseline/scripts/run.py --authorize-fit
```

The runner requires a fresh online W&B write/read verification before fitting.
Only configurations, scalar metrics and hashes are logged. Fitting uses six CPU
threads and analytic gradients. Final native forward/backward arithmetic is
entirely in log space; independent NumPy log-space scoring checks every training
and test likelihood using six separate processes. Results and receipts are under `results/`;
previous baselines, model checkpoints, and shared data are not edited.

## Fitted parameters

Initial joint fitting converged in 19 iterations / 21 objective evaluations
(131.8304 seconds). A full log-space convergence check took 22.0634 seconds and
required zero additional optimizer steps: the same parameters already satisfied
the stopping rule. The maximum absolute gradient was 5.34e-8, below the
predeclared 1e-7 threshold; no parameter reached an optimization bound. The
minimized training objective was 0.19785006937263103 nats per target symbol,
averaged over pairs. The final configuration records the training-only warm
start and its archived fit path. Nothing was selected using test likelihoods.

| Relative exchangeability | Value |
| --- | ---: |
| AC | 0.981119838 |
| AG | 5.991380776 |
| AT | 0.538586322 |
| CG | 1.533215168 |
| CT | 4.153582583 |
| GT (reference) | 1.000000000 |

Fitted GTR frequencies in A/C/G/T order are
`[0.2571017875, 0.2492624629, 0.1828845079, 0.3107512418]`.
Insertion rate is `0.1818494514`; deletion rate is `0.2104521464`.
These rates multiply the raw tree distance. For i != j, form R_ij = r_ij*pi_j,
R_ii = -sum(j != i) R_ij, then Q = R / [-sum_i pi_i R_ii]. The exact normalized
Q and full-precision parameters are in `results/fit/fit.json`.

Online tracking:
[final GTR baseline run](https://forge.coreweave.com/wandb/cqy0408-columbia-university/ltr10-evolution/runs/nh6wd416),
[initial fitting run](https://forge.coreweave.com/wandb/cqy0408-columbia-university/ltr10-evolution/runs/d2dhu38v).
The preflight upload succeeded but the server summary appeared late; a fresh
API read verified its exact marker before fitting began. The unsuccessful
early read-back attempt is preserved under `results/preflight_delayed_attempt/`.

All 15,006 existing pair rows passed an additional alignment audit: the first
and last bases of the two cropped strings occupy identical MSA columns.
Endpoint identity is not required. See `results/endpoint_audit.json` for counts
and alignment/input hashes. That check validates the already specified crop
rule; it does not fit parameters or select evaluation pairs.

## Numerical verification and development record

- Exhaustive tiny-sequence enumeration plus analytic omitted-length tails
  verified normalization. Matrix exponentials, Frechet derivatives, the JC69
  limit, zero-distance identity behavior, and finite-difference gradients passed.
- Final C++ log-space likelihoods agreed with independent NumPy likelihoods
  on all 10,195 training rows (maximum absolute log error 1.666e-10) and all
  3,012 test rows (8.777e-11), below the predeclared 1e-7 tolerance.
- The initial scaled-probability scoring path differed by up to 3.892e-6 in log
  probability on training data. It was not accepted for the final benchmark.
  The final configuration uses full log-space arithmetic for both fitting and
  scoring, and the saved parameters passed the convergence check unchanged.
- The first Python reference audit used threads and was slow because of
  interpreter contention. Only its post-fit audit was stopped; the saved fit
  was retained. `scripts/complete.py` reran that audit with six processes and
  exposed the discrepancy above. The final `scripts/run.py` uses process
  workers for the independent reference and threads for native likelihoods.
- The initial fit, failed audit, logs, and exact source snapshot are retained in
  `results/scaled_arithmetic_attempt/`. No test scores were produced by that
  attempt. The final log-space convergence/audit/test run took 91.4894 seconds,
  excluding earlier development and the initial optimizer run.
- In the final fit trace, the inherited `log_fallbacks` field counts rows using
  log arithmetic (all 9,404 positive-distance training pairs); it does not mean
  those rows failed. The other 791 rows use the exact zero-distance identity.

Compiler: g++ (Ubuntu 15.2.0-16ubuntu1) 15.2.0. Python, NumPy and SciPy versions
are recorded in `results/fit/fit.json`. Commands refuse to overwrite an existing
fit directory; retain the recorded results when reproducing in a new exploration.
