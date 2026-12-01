# Running the Experiments: `phase1.sh`, `phase2.sh`, `partially_informed.sh`, `phase3.sh`

Four scripts at the project root run the design doc's experiment protocols
(§8.2) from training to test tables:

| Script | Experiment | What it runs |
|---|---|---|
| `phase1.sh` | Exp1, the 5-D fixed rule | Random search, BO, CMA-ES and Diffusion Evolution × 5 seeds, the 3-D CMA-ES ablation × 5, the test comparison, b_F* |
| `phase2.sh` | Exp2, the 25-D adaptive rule | The 2×3 optimizer × smoothing matrix × 3 start points, Time-25 and H3 with the chosen protocol, tests on ID / OOD / Scale, θ_U |
| `partially_informed.sh` | Exp2-PI, Exp3-PI | The fixed rule and its ablations at an informed fraction p, the FI controls, the adaptive rule at p, the test sweep over p, and Exp3 at p (`phase3.sh --p`) ([its own guide](partially_informed.md)) |
| `phase3.sh` | Exp3, amortized warm starts | Per-map solves on 96 training maps, the ridge model g(ψ), fine-tuning U-0 / A-0 / FT-cold / FT-U / FT-A on the test maps, the oracle, the report ([phase-3 guide](optimizer_phase3.md)) |

They only call the existing commands (`optimizer.run`, `optimizer.run_adaptive`,
`optimizer.compare`, `experiments.pi_evaluate`, `optimizer.run_amortized`), so
every run is an ordinary run folder.

Contents:
1. Before you start
2. The order and the hand-overs
3. `phase1.sh`
4. `phase2.sh`
5. `partially_informed.sh`
6. `phase3.sh`
7. Reading the results
8. Long runs, resuming and re-testing
9. Tests
10. Not covered yet

---

## 1. Before you start

Build the datasets once, and keep `configs/frozen.yaml` (the hand-tuned rule
and the feature centering μ_z):

```bash
python -m experiments.build_datasets
```

Three settings apply to every script:

- **Safety weights.** The training loss uses `configs/base.yaml`
  (λ_c = λ_o = λ_b = 100). `SAFETY_WEIGHT=<value>` overrides them for every
  run of an invocation. Run all three experiments with the same value: Exp2's
  warm start and Exp2-PI's transfer baseline are looked up by safety weight.
- **The budget B_run** of the 25-D runs (`B_RUN` in `phase2.sh`, 900 s by
  default) should come from a benchmark on the machine that runs them
  (`python -m experiments.benchmark`). The estimates below are for the 4-core
  development container (CPU).
- **Quick runs.** Every script takes `--quick` for a smoke run with small
  budgets. Run it once before a full run to check data and setup.

## 2. The order and the hand-overs

```text
phase1.sh                    -> results/experiments/<exp1 tag>/b_F_star.txt   (the best Exp1 rule)
phase2.sh --exp1-tag <tag>   -> results/experiments/<exp2 tag>/theta_U.txt    (the best adaptive rule)
partially_informed.sh        <- FI_ADAPTIVE_RUN=$(cat results/experiments/<exp2 tag>/theta_U.txt)
                                (its exp3 stage runs phase3.sh --p from its own theta_U^PI)
phase3.sh --exp2-tag <tag>   <- theta_U.txt: the universal rule the per-map solves start from
analyze.sh                   <- reads the Exp1 / Exp2 invocations and the PI test sweep: the gap, Figures 4 and 9
```

- **b_F\*** is the Exp1 run with the best validation success-and-collision-free
  rate (ties: lower validation task loss) among the full-mask runs of every
  method. `phase2.sh --exp1-tag` warm-starts every 25-D run from it (start 1
  is (A = 0, b_F\*); starts 2 and 3 are fixed perturbations of it).
- **θ_U** is the Exp2 matrix run with the best validation
  success-and-collision-free rate. It is the FI adaptive rule for the Exp2-PI
  transfer baseline (and for Exp3).
- Every choice uses validation data only; the test splits are evaluated
  afterwards and never select anything.

A complete sequence:

```bash
./phase1.sh --tag exp1_main
```

```bash
./phase2.sh --exp1-tag exp1_main --tag exp2_main
```

```bash
FI_ADAPTIVE_RUN=$(cat results/experiments/exp2_main/theta_U.txt) ./partially_informed.sh
```

```bash
./phase3.sh --exp2-tag exp2_main --tag exp3_main
```

## 3. `phase1.sh`

```bash
./phase1.sh --quick
```

```bash
./phase1.sh
```

```bash
METHODS="cmaes bo" SEEDS="0 1 2" ./phase1.sh --tag exp1_cmaes_bo
```

**Stages** (`--stages`, comma-separated, default `runs,ablation,test`):

| Stage | Runs (defaults) | Budget per run |
|---|---|---|
| `runs` | Random search, BO, CMA-ES and Diffusion Evolution × seeds 0–4 on `exp1_train` (M = 16), each validated on `val_id` | 300 evaluations (Exp1) |
| `ablation` | CMA-ES with the 3-D mask `no_alignment_cohesion` × the same seeds | 300 evaluations |
| `test` | `optimizer.compare` on all runs of the tag, evaluated fresh on `test_id` (100 episodes); then b_F\* | — |

**Time with the defaults:** about 1.3 hours. Per seed, BO takes about
7.5 min, each other method about 1.7 min. The ablation adds about 8 min, the
test about 2 min.

**Options** (environment variables, defaults in brackets):

| Variable | Meaning |
|---|---|
| `METHODS` [random bo cmaes diffevo] | Methods of the `runs` stage |
| `SEEDS` [0 1 2 3 4], `EVALS` [300] | Seeds and evaluation budget of every run |
| `ABLATION_MASKS` [no_alignment_cohesion] | Masks of the CMA-ES ablation (also `no_alignment`, `no_cohesion`) |
| `SPLIT` [exp1_train], `VALIDATE` [val_id], `TEST_SPLITS` [test_id] | Training, validation and test splits (`TEST_SPLITS` space- or comma-separated) |
| `SAFETY_WEIGHT`, `HORIZON`, `DATA_DIR`, `DATA_CONFIG`, `RESULTS_ROOT` [results], `PYTHON` [.venv/bin/python] | Passed to every command (`HORIZON` only for quick looks) |

`--quick` sets `SEEDS=0` and `EVALS=40`.

**Output:**

```text
results/optimizer/<method>/<timestamp>_seed<S>_<tag>/                           the runs (the standard Exp1 location)
results/optimizer/cmaes/<timestamp>_seed<S>_<tag>_no_alignment_cohesion/        the ablation
results/optimizer/compare/<timestamp>_<tag>_<split>/                            one comparison per test split
results/experiments/<tag>/log.txt, runs.txt, summary.md, b_F_star.txt
```

The runs stay in the standard location on purpose, so `optimizer.eval
--method cmaes` and `run_adaptive --init auto` find them.

## 4. `phase2.sh`

```bash
./phase2.sh --quick --exp1-tag exp1_main
```

```bash
./phase2.sh --exp1-tag exp1_main
```

```bash
CELLS="cmaes:hard lbfgsb:hard lbfgsb:fixed_soft lbfgsb:continuation" B_RUN=600 ./phase2.sh --exp1-tag exp1_main
```

**Stages** (`--stages`, default `matrix,time,h3,test`):

| Stage | Runs (defaults) | Budget per run |
|---|---|---|
| `matrix` | The cells in `CELLS` × start points 1–3 (start i with seed i) on `exp2_train` (M = 32), checkpoints on `val_id` | `B_RUN` = 900 s |
| `time` | Time-25 × the same starts, with the protocol: the matrix cell with the best mean validation success-and-collision-free rate over its starts (or `PROTOCOL`) | 900 s |
| `h3` | The protocol trained on `exp2_train_single_bottleneck` (32 episodes of one bottleneck map), the H3 single-map control | 900 s |
| `test` | `optimizer.compare` on all runs of the tag, once per test split: `test_id`, `test_ood` and the six `test_scale_n{20,50,100}_{fixed_area,fixed_density}` splits; then θ_U | — |

The cells run in the doc's priority order: A (CMA-ES hard), D (L-BFGS-B hard),
E (L-BFGS-B fixed soft), F (L-BFGS-B continuation), then B and C (CMA-ES fixed
soft and continuation). If you stop after the first 12 runs, the doc's
minimum matrix is complete.

**Time with the defaults:** about 6–7 hours. That is 24 runs of about
15.5 min each (budget plus compile, checkpoints and validation) and about
30 min of tests. L-BFGS-B cells often stop early (section 10.2 of the
[phase-2 guide](optimizer_phase2.md)). With only A, D, E, F and no Time-25 or
H3 (`CELLS=... --stages matrix,test`), about 3 hours.

**Options:**

| Variable / flag | Meaning |
|---|---|
| `--exp1-tag` | Warm start b_F\* from `results/experiments/<tag>/b_F_star.txt` (written by `phase1.sh`) |
| `INIT` [auto] | b_F\* without `--exp1-tag`: `auto` (the newest full-mask Exp1 CMA-ES run with p = 1 and the same safety weight), `hand`, or a phase-1 run folder |
| `CELLS` [all six, A D E F first] | `method:schedule` pairs; schedules `hard`, `fixed_soft`, `continuation`, `horizon` |
| `STARTS` [1 2 3] | Start points; start i runs with seed i |
| `B_RUN` [900], `EVALS` | Wall-clock seconds per run, or an evaluation budget instead |
| `PROTOCOL` | `method:schedule` for the `time` and `h3` stages (default: chosen from the matrix on validation) |
| `SPLIT` [exp2_train], `VALIDATE` [val_id], `H3_SPLIT` [exp2_train_single_bottleneck], `TEST_SPLITS` | Splits |
| `SAFETY_WEIGHT`, `HORIZON`, `DATA_DIR`, `DATA_CONFIG`, `RESULTS_ROOT`, `PYTHON` | As in `phase1.sh` |

`--quick` sets `CELLS="cmaes:hard lbfgsb:hard"`, `STARTS=1`, `B_RUN=60` and
`TEST_SPLITS=test_id`.

**Output:**

```text
results/optimizer_phase2/<cell>/<timestamp>_seed<i>_start<i>_<tag>_matrix/      the matrix
results/optimizer_phase2/<cell>_time/<timestamp>_seed<i>_start<i>_<tag>_time/   Time-25
results/optimizer_phase2/<cell>/<timestamp>_seed<i>_start<i>_<tag>_h3/          H3 (single map)
results/optimizer/compare/<timestamp>_<tag>_<split>/                            one comparison per test split
results/experiments/<tag>/log.txt, runs.txt, summary.md, protocol.txt, theta_U.txt
```

## 5. `partially_informed.sh`

Exp2-PI at one training informed fraction p, with phase 1, its ablations,
the FI controls, phase 2 and the test sweep over p, then Exp3 at p (the
`exp3` stage: `phase3.sh --p` from the best adaptive rule trained at p). See
[partially_informed.md](partially_informed.md). Pass θ_U from `phase2.sh` as
the adaptive transfer baseline:

```bash
FI_ADAPTIVE_RUN=$(cat results/experiments/exp2_main/theta_U.txt) ./partially_informed.sh
```

```bash
for p in 0.5 0.2 0.1; do STARTS=1 ./partially_informed.sh --p $p; done
```

Add Exp3 to an earlier invocation, or skip it:

```bash
./partially_informed.sh --stages exp3 --tag pi0.2_20261130-120000
```

```bash
./partially_informed.sh --stages pi,fi,adaptive,test
```

## 6. `phase3.sh`

Exp3 on top of θ_U. It runs six stages: `solve` (96 training maps), `fit` (λ_W
on validation), `sigma` (optional σ₀ selection), `finetune`, `oracle` and
`report`. Each per-map stage resumes when rerun with the same `--tag`.

- **Time:** about 7 h with the defaults, about 4 h with `--mvp` (16
  interpolation test maps).
- **Details:** stages, options, outputs and the method definitions are in the
  [phase-3 guide](optimizer_phase3.md), sections 2–10.

## 7. Reading the results

For figures and animations of all three phases at once (convergence and
wall-clock plots, test metrics, trajectories, side-by-side animations, the
four-panel demo), see [visualization.md](visualization.md):

```bash
python -m visualization.results --exp1-tag exp1_main --exp2-tag exp2_main --exp3-tag exp3_main
```

The same for a `partially_informed.sh` invocation, at its p:

```bash
python -m visualization.results --pi-tag pi0.2_20261201-120000
```

The generalization gap (train vs T-ID / T-OOD / T-Scale, and H3), Figure 4 with
T-Scale and Figure 9 (arrival vs p) come from `analyze.sh`
([analysis.md](analysis.md)):

```bash
./analyze.sh --exp1-tag exp1_main --exp2-tag exp2_main --pi-tag pi0.2_main
```

`results/experiments/<tag>/summary.md` lists the comparison of every test
split and the selections (b_F\*, protocol, θ_U). Each comparison folder
holds:

| File | Content |
|---|---|
| `comparison.md` | One row per run (method or cell, seed / start), then **mean ± standard deviation per method or cell**. Runs of one cell on different training splits (H3) are separate groups, e.g. `cmaes_continuation (exp2_train_single_bottleneck)` |
| `comparison.csv`, `comparison_groups.csv`, `comparison.json` | The same tables as data |
| `convergence.png` (Exp1) | Best-so-far training loss vs evaluations and vs wall-clock, one thin line per run, colored by method; the ablation dashed |
| `checkpoints.png` (Exp2) | Hard validation loss at the checkpoints over wall-clock, one line per run |

What the columns mean:

- **Exp1 rows** also show the weights each run found (sep, ali, coh, goal, obs)
  and the hand-tuned rule's training loss under the run's own settings, which
  "Evals to beat hand-tuned" uses.
- **Exp2 rows** show the validation loss of the start and of the selected
  checkpoint, ‖A‖ and the gradient calls.
- **Quality columns** come from the fresh evaluation on the test split:
  success-and-collision-free (the primary metric), success, collision-free,
  contacts per episode, arrival, task loss, minimum clearance, completion
  time.
- **`warm_start`** is the Fixed-5 rule b_F\* (start 1 of the first cell);
  **`hand_tuned`** is the hand-tuned rule.

## 8. Long runs, resuming and re-testing

- **In the background.** Run a long script with its output in a file, and
  follow `results/experiments/<tag>/log.txt` for every command's output:

  ```bash
  nohup ./phase2.sh --exp1-tag exp1_main --tag exp2_main > phase2.out 2>&1 &
  ```

- **Tags.** Every run carries the invocation's tag (default
  `exp1_<timestamp>` / `exp2_<timestamp>`), so later stages and re-tests find
  exactly that invocation's runs. Pass `--tag` to continue one: for example
  `--stages time,h3,test` after an interrupted `phase2.sh`. A rerun of a
  stage adds runs; it does not replace earlier ones.
- **Re-test** with other splits, or after adding runs:

  ```bash
  TEST_SPLITS="test_id test_ood" ./phase2.sh --stages test --tag exp2_main
  ```

- **Editing while running is safe.** Each script's body is one function that
  bash parses before starting, so editing the file cannot change a run in
  progress.
- **On failure** the script stops and prints the failing command; its full
  output is at the end of `log.txt`.

## 9. Tests

```bash
python -m pytest tests/scripts
```

`tests/scripts/test_phase_scripts.py` runs both scripts on 4-map, 8-agent
splits with T = 30 (about 1.5 min). It checks:

- **`phase1.sh`:** run names, b_F\* chosen on validation among the full-mask
  runs, and the comparison with per-method groups and weights.
- **`phase2.sh`:** the warm start from b_F\*, start = seed, the protocol, the
  Time-25 and H3 runs, θ_U, and the groups with H3 kept apart.
- **Both:** the options and errors, and the group statistics.

## 10. Not covered yet

- Exp2's landscape diagnostics: 1-D loss slices and gradient variance vs T, as
  a script.
- Paired statistical tests (Wilcoxon signed-rank or paired bootstrap)
  between methods.
- Exp3's objective-based amortization ablation and the optional Fixed-map row
  (phase-3 guide, section 13), and the remaining report figures.
