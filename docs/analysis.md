# Analysis: Generalization Gap, Figures 4 and 9, Loss and Success Curves, p-Sweep

`analyze.sh` reads finished experiments and adds results that the phase scripts don't produce:

- **the generalization gap** (doc §8.3): every Exp1 and Exp2 rule on its own training split vs the
  test splits, per T-ID, T-OOD and T-Scale, with the **H3** comparison (multi-map vs single-map
  training);
- **Figure 4** (doc §11): Fixed-5, Adaptive-25 and Time-25 on T-ID, T-OOD and T-Scale (N = 20 / 50 /
  100 at fixed area and at fixed density);
- **Figure 9** (doc §11, Exp2-PI): overall and uninformed arrival vs the tested informed fraction p,
  for every rule of a partially informed invocation, at T and 2T;
- **loss and success along optimization** (`progress`): for every method of Phases 1–3, the test loss,
  success rate and success-and-collision-free rate of the rule the optimizer holds at each point of
  its run, vs evaluations (rollouts) and vs wall-clock;
- **loss and success over simulation time** (`timeline`): for each method's selected rule, the task
  loss, success rate and collision-free share at every time t of an episode;
- **success vs the training p** (`psweep`): across partially informed invocations at different
  training informed fractions, every rule type tested at the p it was trained at.

It only reads runs and never changes them; the phase scripts and `partially_informed.sh` are
unchanged. The work is done by `python -m experiments.analyze`, which also runs on its own.

Contents:
1. Quick start
2. What it computes
3. The figures and files
4. Options
5. Run time
6. Tests

---

## 1. Quick start

After `phase1.sh`, `phase2.sh` and `partially_informed.sh` (see [experiments.md](experiments.md)):

```bash
./analyze.sh --exp1-tag exp1_main --exp2-tag exp2_main --exp3-tag exp3_main --pi-tag pi0.2_main
```

Without tags it takes the newest `exp1_*`, `exp2_*` and `exp3_*` invocations, the newest partially
informed test sweep (Figure 9) and every partially informed invocation (the p-sweep); a stage whose
inputs don't exist is skipped with a note:

```bash
./analyze.sh
```

Only one stage, or a smoke run (each group's selected run only, T-ID, T-OOD and the N = 20 scale
splits):

```bash
./analyze.sh --stages pi --pi-tag pi0.2_20261201-120000
```

```bash
./analyze.sh --stages progress,timeline --exp1-tag exp1_main --exp2-tag exp2_main --exp3-tag exp3_main
```

```bash
./analyze.sh --stages psweep --pi-tags pi0.5_20261201-090000,pi0.2_20261201-120000,pi0.1_20261202-080000
```

```bash
./analyze.sh --quick --exp1-tag exp1_main --exp2-tag exp2_main
```

The output goes to `results/analysis/<timestamp>_analysis/`; open its `index.md` first. Every
evaluation is cached there, so an interrupted run resumes, and a later run redraws without simulating:

```bash
./analyze.sh --exp1-tag exp1_main --exp2-tag exp2_main --from results/analysis/<timestamp>_analysis
```

## 2. What it computes

### Generalization gap (`generalization` stage)

| | |
|---|---|
| Rules | every run of the Exp1 invocation (each method × seed, the ablations) and of the Exp2 invocation (each cell × start, Time-25, H3); `SCOPE=selected` keeps only each group's selected run (best validation success-and-collision-free rate, ties: task loss) |
| Train | the hard task loss and success-and-collision-free rate of the run's rule on **its own training split** (`exp1_train`, `exp2_train`, or the single bottleneck map for H3), at the training horizon |
| Test | the same on T-ID (`test_id`), T-OOD (`test_ood`) and T-Scale (the six `test_scale_n{20,50,100}_{fixed_area,fixed_density}` splits), each at its own horizon |
| Gap | **task loss: test − train** (positive: worse on the test set) and **success-and-collision-free: train − test** (positive: a drop), per run and test split; T-Scale also as the mean over the scale splits. Groups report the median over runs and the range |
| H3 | within the protocol cell of Time-25 and H3 (`protocol.txt`): the multi-map runs (on `exp2_train`) next to the H3 runs (on one bottleneck map), gaps and test values side by side. H3 expects the smaller gap for multi-map training. The single map is one scenario, easier or harder than the test mixture, so its gap also reflects that difference; the test values compare directly |

- The rules are evaluated exactly as in the phase scripts: hard simulator, every agent informed, the
  frozen feature centering μ_z^FI, and Time-25 keeps its training clock at other horizons.
- The training value is not the optimizer's training loss: it has no regularizer (λ_R) and is
  evaluated on the same simulator as the tests, so train and test are comparable.

### Figure 4 (`generalization` stage)

The three controllers of the doc's Figure 4, from the same evaluations. Adaptive-25 and Time-25
come from the same protocol cell (the one `phase2.sh` chose for Time-25 and H3, `protocol.txt`), so
they differ in the controller only, not in the optimizer or budget:

| Controller | Runs |
|---|---|
| Fixed-5 | the Exp1 CMA-ES runs (every seed; b_F* is one of them) |
| Adaptive-25 | the runs of the protocol cell (every start; usually θ_U's cell) |
| Time-25 | the Time-25 runs (every start) |
| hand-tuned | reference, dashed |

Without `protocol.txt` the cell comes from the Time-25 / H3 group names, else θ_U's cell.

### Figure 9 (`pi` stage)

The test sweep that `partially_informed.sh`'s `test` stage wrote
(`results/partially_informed/<timestamp>_<tag>/results.csv`, from `experiments.pi_evaluate`) holds every
rule at every tested p, on the same maps, initial states and nested informed sets. Figure 9 plots
it; nothing is re-simulated.

- **Rules:** the four masks and the adaptive rule trained at p (solid), the same rules trained at p = 1
  (dashed: the FI Fixed-5 and FI θ_U transfer baselines, the FI ablation controls), and the hand-tuned
  rule. The FI adaptive rule appears twice, with the uninformed goal distance γ = 0 (dashed) and γ = 1
  (dotted).
- **Values:** the median over seeds / starts, with the IQR (three runs or more) or min–max as the
  whisker. At p ≤ the sweep's `LONG_P_MAX` (0.2) the 2T value is drawn hollow, joined to the T value.
- **Uninformed arrival** is undefined at p = 1 (nobody is uninformed).

### Loss and success along optimization (`progress` stage)

What would each method hand over if it were stopped earlier? For every run, the rule it holds at a
checkpoint is tested on `PROGRESS_SPLIT` (test_id), hard simulator, every agent informed:

| Phase | Checkpoints per run | The rule at a checkpoint |
|---|---|---|
| 1 (every method × seed, the ablations) | `PROGRESS_POINTS` (10) evaluation counts k on a geometric grid from 1 to the budget | the best rule of the first k evaluations (on the training loss) |
| 2 (every cell × start, Time-25, H3) | up to `PROGRESS_POINTS` of the run's validation checkpoints | the rule the run would return then: the best validation checkpoint so far |
| 3 (FT-cold, FT-U, FT-A per test map) | the fine-tuning budgets (0, 200, 800, 3200 rollouts) | the best rule within the budget, as recorded; scored on the map's held-out evaluation episodes, so nothing is re-simulated |

- **Curves:** test task loss, success rate and success-and-collision-free rate, vs evaluations
  (Phase 3: rollouts) and vs wall-clock seconds (compilation excluded; Phase 2 also excludes its
  validation checkpoints). The median over seeds / starts / maps with the spread; a run holds its last
  value until the group's last run ends. The task loss axis is logarithmic (the first random rules of
  Phase 1 can be a hundred times worse than the final ones).
- **Steps and markers:** Phases 1 and 2 are steps (the rule a run holds changes only when a better one
  is found); a marker sits at each checkpoint (its median position over runs), the points actually
  tested. Phase 3 joins its few budgets with straight lines. A batch method whose evaluations finish
  together (one Diffusion Evolution generation) shows as markers at one wall-clock time.
- **References:** the hand-tuned rule (Phases 1, 2) and the zero-shot starts U-0, A-0 (Phase 3), dashed.
- **Cost:** one test evaluation per distinct rule: checkpoints at which a run's best rule has not
  changed share one cached evaluation.
- Unlike the training curves of `visualization.results`, every method here is scored on the same test
  episodes with the same task loss, so the schedules of Phase 2 compare directly.

### Loss and success over simulation time (`timeline` stage)

Each method's selected rule (Phase 1: every method's best seed; Phase 2: every group's best start;
Phase 3: U-0, A-0 and the fine-tuned rules at the largest budget, and the oracle, per test map) and the
hand-tuned rule, over an episode:

| Curve | At time t |
|---|---|
| task loss | the task loss of the episode cut after t steps (the goal term at t, the other terms over steps 1..t); at T it is the task loss |
| success rate | the share of episodes whose arrival fraction is at least the success threshold (0.95) at t |
| collision-free | the share of episodes without any contact so far |

Phases 1 and 2 run on `TIMELINE_SPLIT` (test_id); Phase 3 on the test maps' evaluation episodes, pooled
over maps. `timeline/summary.md` lists each rule's final values and when it reaches 50 % and 90 % of
its final success rate.

### Success vs the training p (`psweep` stage)

One `partially_informed.sh` invocation trains every rule at one p. The p-sweep puts several of them
side by side (by default every invocation found; `--pi-tags` picks them), each rule tested at the p it
was trained at, on `PSWEEP_SPLITS` (pi_test_id, pi_test_ood):

| Training p | Rules |
|---|---|
| each invocation's p | Fixed-5, Fixed-4 without alignment, Fixed-4 without cohesion, Fixed-3 (every seed), Adaptive-25 (every start) |
| 1 | the invocations' FI controls (the same masks trained at p = 1) and their FI adaptive baseline |
| every p | the hand-tuned rule (not trained; tested at each p) |
| Exp3 test maps | U-0, A-0, FT-U and FT-A at the largest budget, from each invocation's `exp3` stage at its p and the fully informed Exp3 (`--exp3-tag`) at p = 1, on the maps' evaluation episodes |

Medians over seeds / starts / maps with the spread; success rate (top) and success-and-collision-free
(bottom). Invocations at the same p are pooled. Figure 9 is the other direction: one invocation's
rules at every tested p.

## 3. The figures and files

`results/analysis/<timestamp>_<tag>/`:

| File | What it shows |
|---|---|
| `index.md` | every section that was run, with every figure and table |
| `generalization/gap.png` | the generalization gap per group (rows) and test set: one dot per run, a large dot at the median; 0 = no gap. Left: task loss test − train; right: success-and-collision-free train − test |
| `generalization/gap.md` | the gap table per group (median and range), and every group on every test split |
| `generalization/h3.md` | H3: multi-map vs single-map gap per test set |
| `generalization/fig4_tests.png` | **Figure 4.** Left: T-ID and T-OOD; middle and right: T-Scale over N, at fixed area and at fixed density, with the T-ID point (N = 30) hollow on both. Top: success-and-collision-free (the primary metric), bottom: task loss |
| `generalization/gap.csv` | every run on its training split and on every test split (task loss, success and collision-free rates, arrival) with the gaps |
| `generalization/evaluations.json` | the cached evaluations (resume / redraw) |
| `pi/fig9_<split>.png` | **Figure 9**, one per test split. Top: arrival of all agents; bottom: uninformed arrival; x: the tested p. Left: rules trained at p; right: rules trained at p = 1 and the hand-tuned rule. The dotted vertical line is the training p |
| `pi/fig9.csv`, `pi/summary.md` | the medians and spreads behind Figure 9, and a table of arrival / uninformed arrival per rule and p |
| `progress/progress_phase1.png`, `progress_phase2.png` | Phases 1 and 2: test task loss, success rate and success-and-collision-free (rows) of each method's best-so-far rule vs evaluations (left) and wall-clock (right); dashed: hand-tuned |
| `progress/progress_phase3_<split>.png` | Phase 3 per test split: the same for FT-cold / FT-U / FT-A vs the fine-tuning budget and seconds; dashed: U-0, A-0 |
| `progress/progress.csv` | every checkpoint of every run |
| `timeline/timeline.png` | rows: task loss of the cut episode, success rate, collision-free share over t; columns: Phase 1, 2, 3 |
| `timeline/timeline.csv`, `timeline/summary.md` | the curves; each rule's final values and time to 50 % / 90 % of its final success |
| `psweep/psweep.png` | success rate (top) and success-and-collision-free (bottom) vs the training p, one column per test split and one for the Exp3 test maps (its own legend) |
| `psweep/psweep.csv`, `psweep/summary.md` | every point (rule type, p, run); a table of success rate per rule type and p |
| `log.txt` | the full output of every command |

The rest of the doc's Figure 9 is already written by the sweep itself, in its folder:
`arrival_curves.png` (arrival over time up to 2T) and `summary.md` (the ablation gaps PI vs FI). The
side-by-side animations come from `python -m visualization.results --pi-tag <tag>`
([visualization.md](visualization.md)).

## 4. Options

| Flag | Meaning (default) |
|---|---|
| `--exp1-tag`, `--exp2-tag`, `--exp3-tag` | the `phase1.sh` / `phase2.sh` / `phase3.sh` invocations (the newest `exp1_*`, `exp2_*`, `exp3_*`) |
| `--pi-tag` | the `partially_informed.sh` invocation whose test sweep Figure 9 shows (the newest sweep) |
| `--pi-tags` | the `partially_informed.sh` invocations of the p-sweep, comma-separated (every one found) |
| `--stages` | any of `generalization,progress,timeline,pi,psweep` (all) |
| `--tag` | output folder suffix (`analysis`) |
| `--from` | an earlier analysis folder: evaluate only what is missing there, then redraw |
| `--quick` | `SCOPE=selected`, only the two N = 20 scale splits, `PROGRESS_POINTS=4` |

| Variable | Meaning [default] |
|---|---|
| `SCOPE` [all] | `all`: every seed and start; `selected`: each group's selected run |
| `ID_SPLITS` [test_id], `OOD_SPLITS` [test_ood], `SCALE_SPLITS` [the six scale splits] | the test splits per test set. N and the size setting of a scale split come from `configs/data.yaml` |
| `PROGRESS_SPLIT` [test_id], `PROGRESS_POINTS` [10] | the test split and the checkpoints per run of the `progress` stage |
| `TIMELINE_SPLIT` [test_id] | the test split of the `timeline` stage (Phases 1, 2) |
| `PSWEEP_SPLITS` [pi_test_id pi_test_ood] | the test splits of the `psweep` stage |
| `HORIZON`, `DATA_DIR`, `DATA_CONFIG`, `RESULTS_ROOT` [results], `PYTHON` [.venv/bin/python] | passed through (`HORIZON` only for quick looks) |

The Python command takes the same settings:

```bash
python -m experiments.analyze generalization --exp1-tag exp1_main --exp2-tag exp2_main --out results/analysis/mine
```

```bash
python -m experiments.analyze pi --pi-tag pi0.2_main --out results/analysis/mine
```

```bash
python -m experiments.analyze progress --exp1-tag exp1_main --exp2-tag exp2_main --exp3-tag exp3_main --out results/analysis/mine
```

```bash
python -m experiments.analyze psweep --pi-tags pi0.5_main,pi0.2_main,pi0.1_main --out results/analysis/mine
```

## 5. Run time

Measured on a 4-core CPU container:

| What | Time |
|---|---|
| `generalization`, per run: its training split and the eight test splits (T-ID and T-OOD with 100 episodes, six scale splits with 50 episodes, N up to 100) | about 43 s |
| `generalization`, `SCOPE=selected` on 10 groups (a small Exp1 + Exp2) | 7.5 min |
| `generalization`, `SCOPE=all` on the same 20 runs | about 14.5 min |
| a redraw with `--from` (every evaluation cached) | 1 s |
| `pi` (reads the sweep, no simulation) | seconds |
| `progress`: one rule on test_id (100 episodes, 30 agents) | about 3 s |
| `progress` on a small Exp1 (10 runs, budget 40) + Exp2 (10 runs) + Exp3: 161 checkpoints, 68 distinct rules | about 4 min (8.6 min when every checkpoint was evaluated) |
| `timeline` on the same invocations: 67 rules (Phase 3: every map's rules on its evaluation episodes) | about 1.3 min |
| `psweep`, one `partially_informed.sh` invocation (42 rule × split evaluations) | about 70 s |

A full Exp1 (25 runs) and Exp2 (24 runs) at `SCOPE=all` takes about 35–40 min; the N = 100 scale
splits are the most expensive. `--quick` or `SCOPE=selected` cut it to one run per group. `progress`
costs one test evaluation per distinct best-so-far rule: at most `PROGRESS_POINTS` per run, usually
fewer (a run's best rule changes less and less often), so about 10–15 min for a full Exp1 + Exp2;
`PROGRESS_POINTS=5` halves it.

## 6. Tests

```bash
python -m pytest tests/analysis
```

`tests/analysis/test_analyze.py` (about 2 min) builds tiny splits (8 agents; scale-like splits with 6
and 12 agents at fixed area and fixed density), tiny Exp1 and Exp2 runs and a partially informed test
sweep, and checks:

- every file and the index with both sections;
- the gaps equal test − train and train − test, the training value equals a direct evaluation on
  the training split, H3 uses its own training split, the scale splits carry N and the setting from
  the data config, and every seed / start is evaluated;
- resuming from the cache evaluates nothing, `SCOPE=selected` keeps one run per group, a stage
  without inputs is skipped;
- Figure 9's medians equal the sweep's rows, both γ lines of the FI adaptive rule include p = 1,
  2T only where the sweep has it;
- `analyze.sh` end to end: tags, `--from` resume, a missing tag fails, no inputs is a skip, unknown
  options;
- progress: the geometric checkpoints, the best-so-far rule of Phase 1 and the best validation
  checkpoint of Phase 2, values equal to direct evaluations, Phase 3 at its budgets;
- timeline: the curves end at the task loss, success and collision-free rates of a direct
  evaluation (and `swarm.metrics.timeline` matches `evaluate` at T in `tests/simulation`);
- p-sweep: two invocations at p = 0.5 and 0.25 laid out like `partially_informed.sh`'s, the masks at
  their p and the FI controls at 1, values equal to a direct evaluation at the training p, the Exp3
  points, an unknown tag skipped.
