# Partially Informed Swarm (Exp2-PI, Exp3-PI)

In the partially informed setting only a fraction p of the agents know the
goal (doc §4.5). The others never see the goal or its radius; they can only
follow their neighbors through alignment and cohesion. Exp2-PI (doc §8.2)
trains the fixed and adaptive rules at one p and tests every rule across p.
Exp3-PI repeats Exp3 (amortized warm starts) at that p.

`partially_informed.sh` runs the whole protocol at one training p:
phase 1 (the 5-D fixed rule and its ablations), the fully informed (FI)
controls, phase 2 (the 25-D adaptive rule), the test sweep over p and Exp3
at p. It only calls the existing commands (`optimizer.run`,
`optimizer.run_adaptive`, `experiments.pi_evaluate` and `phase3.sh`), so
every run is an ordinary run folder.

Contents:
1. Quick start
2. What the script runs
3. Options
4. Conventions
5. Output
6. A quick run on the real data
7. Tests

---

## 1. Quick start

Build the datasets first (`pi_train`, `pi_val`, `pi_test_id`, `pi_test_ood`,
`exp2_train`, `val_id`, and for Exp3 the `exp3_*` splits) and keep
`configs/frozen.yaml`, which holds the PI feature centering `mu_z_pi`:

```bash
python -m experiments.build_datasets
```

A smoke run (one seed, 60 evaluations per fixed rule, 120 s for the adaptive
rule, tested at p = 1 and 0.2, Exp3 with `phase3.sh --quick`):

```bash
./partially_informed.sh --quick
```

The full protocol at p = 0.2 (the doc's setting), or at another p:

```bash
./partially_informed.sh
```

```bash
./partially_informed.sh --p 0.5
```

Re-test the runs of an earlier invocation (for example with other test p),
or add a stage to it, by passing its tag:

```bash
TEST_PS="1 0.5 0.2 0.1 0.05" ./partially_informed.sh --stages test --tag pi0.2_20261130-120000
```

Add Exp3 to an invocation made before the `exp3` stage existed, or run only
Exp2-PI:

```bash
./partially_informed.sh --stages exp3 --tag pi0.2_20261130-120000
```

```bash
./partially_informed.sh --stages pi,fi,adaptive,test
```

The script prints one line per run; the full output of every command goes to
`results/partially_informed/<tag>.log`. Draw the results with
`python -m visualization.results --pi-tag <tag>` ([visualization.md](visualization.md)).

## 2. What the script runs

| Stage | Rules | Runs (defaults) | Budget per run |
|---|---|---|---|
| `pi` | Fixed-5, Fixed-4 without alignment, Fixed-4 without cohesion, Fixed-3 (neither), trained at p on `pi_train` (M = 32), validated on `pi_val` at p | 4 masks × 3 seeds = 12 | 300 CMA-ES evaluations (Exp1) |
| `fi` | The same four masks at p = 1 on `exp2_train` (M = 32), validated on `val_id`: the FI controls of the ablation | 12 | 300 evaluations |
| `adaptive` | Adaptive-25 at p on `pi_train`, CMA-ES on the hard simulator, warm-started from the best PI Fixed-5 rule | 3 start points | 900 s (B_run) |
| `test` | Every rule above, the FI adaptive transfer baseline and the hand-tuned rule, tested at p ∈ {1, 0.5, 0.2, 0.1} on `pi_test_id` and `pi_test_ood` (50 episodes each); also at 2T for p ≤ 0.2 | one evaluation command | — |
| `exp3` | Exp3 at p: θ_U^PI is the adaptive run with the best validation success-and-collision-free rate (ties: lower task loss); `phase3.sh --p <p>` from it: per-map solves on `exp3_train`, the model g(ψ), fine-tuning and the oracle on `exp3_test_interp` and `exp3_test_extrap`, every step at p | one `phase3.sh` invocation | as Exp3 (about 7 h; `EXP3_MVP=1` about 4 h) |

How this follows the doc's Exp2-PI design:

- **Train.** The fixed rules reuse the Exp1 optimizer and budget, the
  adaptive rule the Exp2 optimizer and B_run. There is one protocol, not the
  2×3 matrix: `P2_METHOD` / `P2_SIM`, CMA-ES on the hard simulator by
  default.
- **Baselines.** The FI rules tested at p < 1 are the FI→PI transfer
  baselines. An FI adaptive rule is tested with the uninformed goal-distance
  feature γ = 0 and γ = 1, because γ = 0 also means "arrived" to a rule
  trained fully informed (doc §4.5).
- **Ablations.** The single-behavior ablations (no alignment, no cohesion)
  are retrained at p and, with the same protocol, at p = 1. The summary
  compares their gaps to Fixed-5 (H6). Fixed-3 is the lower-bound check.
- **Test.** Every p uses the same maps, initial states and nested informed
  masks (the first n_I agents of a fixed per-episode order), so comparisons
  across p and across rules are paired. p ≤ 0.2 is also tested at 2T, to tell
  "cannot navigate" from "not enough time"; the main numbers stay at T.
- **Exp3 at p.** The same Exp3 maps and episodes, at p: only the informed
  agents see the goal in the solves, the fine-tuning, the oracle and the
  evaluation episodes, and the features use μ_z^PI. θ_U is the Exp2-PI rule,
  so the comparison of U-0, A-0 and the fine-tuned starts is the Exp3
  question asked of a partially informed swarm. The horizon stays T.
- **Not in the script.** The optional Adaptive-20 ablations, the 30-D variant
  with the informed flag as a feature, the largest-connected-component
  metric and the statistical tests.

## 3. Options

Command-line flags:

| Flag | Meaning |
|---|---|
| `--p` | Training informed fraction, in (0, 1) (default 0.2) |
| `--tag` | Tag of this invocation; every run is tagged `<tag>_<stage>[_<mask>]`. Default `pi<p>_<timestamp>` |
| `--stages` | Comma-separated subset of `pi,fi,adaptive,test,exp3` (default all) |
| `--quick` | Smoke-run defaults: `SEEDS=0`, `STARTS=1`, `EVALS=60`, `P2_SECONDS=120`, `TEST_PS="1 0.2"`, and `phase3.sh --quick` |

Environment variables (defaults in brackets):

| Variable | Meaning |
|---|---|
| `SEEDS` [0 1 2], `EVALS` [300] | Seeds and evaluation budget of every fixed-rule run |
| `MASKS` [full no_alignment no_cohesion no_alignment_cohesion] | Fixed-rule masks for the `pi`, `fi` and `test` stages |
| `STARTS` [1 2 3] | Adaptive start points; start i runs with seed i (start 1 is the warm start, 2 and 3 are perturbed) |
| `P2_SECONDS` [900], `P2_EVALS` | Adaptive budget: wall-clock seconds, or evaluations instead |
| `P2_METHOD` [cmaes], `P2_SIM` [hard] | The adaptive protocol (`run_adaptive --method / --sim`) |
| `SAFETY_WEIGHT` [config, 100] | Collision, obstacle and boundary weights of every training run, fixed and adaptive (`--safety-weight`) |
| `TEST_PS` [1 0.5 0.2 0.1], `TEST_SPLITS` [pi_test_id,pi_test_ood], `LONG_P_MAX` [0.2] | Test fractions, splits, and the largest p also tested at 2T (negative: never) |
| `PI_TRAIN` [pi_train], `PI_VAL` [pi_val], `FI_TRAIN` [exp2_train], `FI_VAL` [val_id] | Training and validation splits |
| `FI_ADAPTIVE_RUN` | The FI adaptive run used as transfer baseline. Default: the newest p = 1 run of the `P2_METHOD_P2_SIM` cell with the same safety weight; `none` skips it |
| `HORIZON`, `DATA_DIR`, `DATA_CONFIG`, `RESULTS_ROOT` [results], `PYTHON` [.venv/bin/python] | Passed through to every command (`HORIZON` only for quick looks) |
| `EXP3_TEST_SPLITS` [exp3_test_interp exp3_test_extrap], `EXP3_STAGES` [all], `EXP3_MVP` [0] | Exp3's test splits, a subset of `phase3.sh`'s stages, and `--mvp` (16 interpolation test maps) |
| `TRAIN_SPLIT`, `VAL_SPLIT`, `TRAIN_MAPS`, `VAL_MAPS`, `TEST_MAPS`, `MUS`, `LAMBDAS`, `B_MAP`, `SOLVE_SIGMA0`, `SIGMAS`, `METHODS`, `BUDGETS`, `ORACLE_BUDGET` | `phase3.sh`'s own options, read from the environment ([optimizer_phase3.md](optimizer_phase3.md)) |

The script is safe to edit while it runs: its body is one function that bash
parses before starting.

## 4. Conventions

- **Warm start.** b_F* for the adaptive runs is the PI Fixed-5 run with the
  highest validation success-and-collision-free rate (ties: lower task loss),
  passed explicitly with `--init`.
- **`--init auto` matches p and the safety weight.** `run_adaptive --init
  auto` takes the newest full-mask phase-1 CMA-ES run trained with the same p
  and safety weight, and for p = 1 it prefers a run on the Exp1 split
  (`exp1_train`). A PI run is never the warm start of an FI run, and an
  Exp1 rule trained with other safety weights is never the warm start of a
  run with the current ones.
- **Feature centering.** An adaptive rule keeps the μ_z of its own training
  data at every test p: `mu_z_pi` if it was trained with p < 1, else
  `mu_z_fi` (doc §4.5). `optimizer.eval` follows the same rule now; before,
  it picked μ_z from the evaluation p. `mu_z_pi` is frozen from `pi_train` at
  p = 0.2. For another training p it is only approximately centered, which is
  harmless: A(z − μ_z) + b is a reparametrization of A z + b', and the warm
  start (A = 0) does not depend on μ_z.
- **The goal-distance feature of uninformed agents.** γ = 0 for every
  PI-trained rule (its training convention); FI adaptive rules are tested
  with both 0 and 1. Fixed rules do not read γ, so they are tested once.
  `optimizer.eval --gamma-missing 1` renders the γ = 1 case.
- **Safety weight.** `SAFETY_WEIGHT` changes the training loss of every run,
  fixed and adaptive (`optimizer.run --safety-weight` is new). Validation and
  test metrics, task loss included, always use the config weights.

## 5. Output

The training runs are ordinary run folders, kept in the tag's own results
folder apart from the Exp1 / Exp2 runs:

```text
results/partially_informed/<tag>/optimizer/cmaes/<timestamp>_seed<S>_<tag>_pi_<mask>/   phase 1 at p
results/partially_informed/<tag>/optimizer/cmaes/<timestamp>_seed<S>_<tag>_fi_<mask>/   FI controls
results/partially_informed/<tag>/optimizer_phase2/cmaes_hard/<timestamp>_seed<i>_start<i>_<tag>_adaptive/
results/partially_informed/<tag>/b_F_star.txt        the warm start (best PI Fixed-5 run)
results/partially_informed/<tag>/fi_adaptive.txt     the FI adaptive transfer baseline of the test stage
results/partially_informed/<tag>/theta_U.txt         Exp3's theta_U (best adaptive run)
results/partially_informed/<tag>/optimizer_phase3/   Exp3 at p: solves, models, finetune, oracle, report
results/partially_informed/<tag>/experiments/<tag>_exp3/   phase3.sh's record: model.txt, finetune_*.txt, summary.md, log.txt
results/partially_informed/<tag>.log                                                    output of every command
```

So they never become "the latest run" of `optimizer.eval`, `optimizer.compare`
or `run_adaptive --init auto`. To look at them with those commands, point
`--results-root` at the tag's folder, for example:

```bash
python -m optimizer.eval --results-root results/partially_informed/pi0.2_20261130-120000 --method cmaes_hard --train-p 0.2 --hand-tuned
```

Tags created before this layout kept their runs in the shared folders; the
script still finds them there by tag.

The test sweep (`python -m experiments.pi_evaluate`, which also runs on its
own with `--runs`) writes `results/partially_informed/<timestamp>_<tag>/`:

| File | Content |
|---|---|
| `results.csv` | One row per rule, split, p, horizon and γ: success-and-collision-free, success, collision-free, arrival (overall, informed, uninformed), deadlock, contacts per episode, completion time, task loss, and the actual informed fraction n_I/N |
| `summary.md` | Per split: success-and-collision-free, arrival and uninformed arrival per rule and p (mean ± standard deviation over seeds or starts); arrival at T → 2T; the ablation gaps (Fixed-5 minus each ablation) at the PI training p and at p = 1 |
| `arrival_curves.png` | Overall and uninformed arrival over 2T for p ≤ 0.2 (PI and FI Fixed-5 and Adaptive-25, the hand-tuned rule) |
| `curves.npz` | The mean arrival curves of every evaluation |

## 6. A quick run on the real data

`./partially_informed.sh --quick` (tag `pi0.2_quick`) ran before
the default safety weights went from 10 to 100, so every run here used 10. It
took 11 min on the 4-core development container: 47 s per 60-evaluation fixed-rule run
(compile and validation included), 2.5 min for the 120 s adaptive run and
2.3 min for the test sweep. At the default budgets the full protocol takes
about 2–2.5 hours: 24 fixed-rule runs of about 3 min, 3 adaptive runs of
about 15.5 min, and a test sweep of about 12 min.

The FI adaptive transfer baseline was found automatically: the `matrix180`
CMA-ES hard run of the phase-2 guide (section 10.2), which matched the safety
weight 10. With the new default the script looks for an FI run trained at 100. The numbers below are
from `pi_test_id` at p = 0.2 (6 of 30 agents informed). They are one seed at
a fifth of the fixed-rule budget and 13% of the adaptive one, so read them as
a check that the pipeline measures something, not as results.

| Rule | Arrival at T | Uninformed arrival | Arrival at 2T | Succ. & coll.-free | Succ. & coll.-free at p = 1 |
|---|---|---|---|---|---|
| PI Fixed-5 | 0.87 | 0.85 | 0.91 | **0.52** | 0.36 |
| PI Fixed-4 no alignment | 0.27 | 0.10 | 0.36 | 0.00 | 0.36 |
| PI Fixed-4 no cohesion | 0.34 | 0.18 | 0.34 | 0.00 | 0.32 |
| PI Fixed-3 | 0.22 | 0.03 | 0.22 | 0.00 | 0.34 |
| PI Adaptive-25 | **0.91** | **0.90** | 0.92 | 0.26 | 0.20 |
| FI Fixed-5 (transfer) | 0.45 | 0.45 | 0.86 | 0.24 | 0.40 |
| FI Adaptive-25, γ = 0 (transfer) | 0.37 | 0.23 | 0.44 | 0.00 | 0.42 |
| FI Adaptive-25, γ = 1 (transfer) | 0.40 | 0.27 | 0.44 | 0.00 | — |
| Hand-tuned | 0.32 | 0.16 | 0.41 | 0.02 | 0.44 |

- **Training at p matters.** The PI Fixed-5 and Adaptive-25 rules bring
  85–90% of the uninformed agents to the goal; the transferred FI rules 23–45%, the hand-tuned rule
  16%. The PI Fixed-5 rule raised cohesion to 3.5 and alignment to 3.2 (of 4).
- **Both single ablations break PI navigation.** Without alignment or
  without cohesion, arrival falls by 0.54–0.61 at p = 0.2. With full
  information the same ablations cost at most 0.12. This is the H6 pattern,
  measured on one seed.
- **The FI fixed rule is slow, not lost.** Its arrival rises from 0.45 at T
  to 0.86 at 2T. The FI adaptive rule stays near 0.44 even at 2T; γ = 1 helps
  it only slightly (0.37 → 0.40 at T).
- **Collisions again.** PI Adaptive-25 arrives fastest but is collision-free
  less often than PI Fixed-5 (0.26 vs 0.52), the pattern of the phase-2
  guide (section 10.3); `SAFETY_WEIGHT` applies its remedy to every run.

## 7. Tests

```bash
python -m pytest tests/optimizer/phase2/test_partially_informed.py
```

| Test | Covers |
|---|---|
| `test_eval_keeps_the_training_centering` | a PI adaptive rule evaluated at p = 1 keeps `mu_z_pi` |
| `test_eval_gamma_missing` | `optimizer.eval --gamma-missing 1` equals a direct evaluation with γ = 1 |
| `test_auto_warm_start_matches_p` | `--init auto` takes the same p, prefers the Exp1 split for p = 1, ignores masked runs, falls back to the hand-tuned rule |
| `test_phase1_safety_weight` | `optimizer.run --safety-weight` and the comparison's fairness check |
| `test_pi_evaluate_sweep` | the rows of the sweep (2T only for p ≤ the threshold, both γ only for FI adaptive rules at p < 1), values equal direct evaluations, the summary order and files |
| `test_ablation_gaps` | the PI and FI gaps |
| `test_script_end_to_end` | the script on a 4-map split: run names and p, the warm start from the PI Fixed-5 run, the summary, the log, invalid p; the `exp3` stage: θ_U^PI chosen on validation, `phase3.sh --p` inside the tag's folder, p recorded by the solves and the model, `TEST_SPLITS` kept from `phase3.sh` |
