# Visualizing the Results (Exp1 / Exp2 / Exp3, fully and partially informed)

`python -m visualization.results` turns the outputs of `phase1.sh`,
`phase2.sh` and `phase3.sh`, or of one `partially_informed.sh` invocation,
into figures and animations:

- **convergence plots and wall-clock plots** for every method of every phase;
- **test-metric figures, learned weights, trajectories and side-by-side
  animations** of every method's selected rule on the same test episodes;
- **the design doc's four-panel demo:** hand-tuned → Exp1 → Exp2 → Exp3.

By default everything is fully informed (p = 1) and runs trained at p < 1 are
left out. `--pi-tag` draws one `partially_informed.sh` invocation instead, at
its informed fraction p (for example 0.2), with the same figures: section 6.

Contents:
1. Quick start
2. Inputs: which runs and which rules
3. The figures
4. Reading the figures
5. Options
6. Partially informed (p = 0.2)
7. Run time
8. Tests

---

## 1. Quick start

After the phase scripts (see [experiments.md](experiments.md)):

```bash
python -m visualization.results --exp1-tag exp1_main --exp2-tag exp2_main --exp3-tag exp3_main
```

Without tags, the newest `exp1_*`, `exp2_*` and `exp3_*` invocations are used,
and a phase without results is skipped:

```bash
python -m visualization.results
```

Figures only (no GIFs), and only some phases:

```bash
python -m visualization.results --phases 1,2 --no-animate
```

The episodes the rules found hardest, two per scenario type:

```bash
python -m visualization.results --pick hardest --per-scenario 2
```

The output goes to `results/figures/<timestamp>[_tag]/`; open its `index.md`
first.

A partially informed invocation (section 6), after `partially_informed.sh`:

```bash
python -m visualization.results --pi-tag pi0.2_20261201-120000
```

## 2. Inputs: which runs and which rules

| Phase | Read from `results/experiments/<tag>/` | Runs | Selected rule per group |
|---|---|---|---|
| Exp1 | `runs.txt` | every method × seed, grouped by method; the CMA-ES ablations are their own groups | the seed with the best validation success-and-collision-free rate (ties: lower task loss) |
| Exp2 | `runs.txt`, `theta_U.txt` | every cell × start, grouped by cell; Time-25 and H3 (single-map) runs are their own groups | the start chosen the same way; θ_U is marked. The warm start b_F* (start 1's fixed rule) is shown as Fixed-5 |
| Exp3 | `model.txt`, `finetune_<split>.txt`, `oracle_<split>.txt` | the fine-tuning and oracle records of every test map, and the model's per-map solves | per test map: U-0, A-0, FT-cold, FT-U and FT-A at the largest budget, and the oracle |

- **Selection uses validation results only**, the same rule the phase scripts
  apply (b_F*, θ_U).
- **The test splits are evaluated now:** every run of Exp1 and Exp2 on
  `--splits` (default `test_id`, `test_ood`). Exp3 needs no new evaluation:
  its fine-tuning records already hold the evaluation-episode metrics.
- **Runs trained with p < 1** are skipped.

## 3. The figures

`results/figures/<timestamp>[_tag]/`:

| File | What it shows |
|---|---|
| `phase1/convergence.png` | best-so-far training loss vs evaluations, one line per method (median over seeds, band = spread), hand-tuned training loss dashed (doc Figure 2, left) |
| `phase1/wallclock.png` | the same vs wall-clock seconds (compilation excluded), and a bar per method: optimization and JIT compile time per run (doc Figure 2, right) |
| `phase1/test_metrics.png` | success-and-collision-free, success, collision-free and task loss on each test split: one dot per seed, a large dot at the median; hand-tuned dashed |
| `phase1/weights.png` | the five behavior weights each method found, one dot per seed, the selected seed ringed, hand-tuned dashed: do the methods agree? |
| `phase1/trajectories.png` | every method's selected rule on the same test episodes (one per scenario type): paths, arrivals (dark) and non-arrivals (red), arrival fraction and contacts |
| `phase1/animations/*.gif` | the same episodes animated side by side, one panel per method |
| `phase2/convergence.png` | each cell's own training objective (best so far per stage) vs evaluations, one line per start, broken at the stage switches (dotted). Not comparable across schedules: each optimizes its own η |
| `phase2/wallclock.png` | the comparable curve, hard validation loss at the checkpoints vs wall-clock (median over starts), and the time per run: optimization, compile, validation checkpoints (doc Figure 3) |
| `phase2/test_metrics.png` | every cell, Time-25 and H3 on the test splits, one dot per start; hand-tuned and b_F* dashed (doc Figure 4) |
| `phase2/weights_heatmap.png` | θ_U's five weights over density ρ and obstacle distance o, for γ = 0 (at or past the goal) and γ = 1 (far), κ at its mean (doc Figure 7) |
| `phase2/trajectories.png`, `phase2/animations/` | hand-tuned, b_F*, and every group's selected rule on the same episodes |
| `phase3/convergence.png` | per-map solves (training maps) and fine-tuning (each test split): best-so-far adaptation objective vs rollouts, relative to θ_U's objective on the same map (dashed level 1), median over maps with IQR |
| `phase3/wallclock.png` | the same vs wall-clock seconds, and the minutes per step: all per-map solves, fine-tuning per map and method, the oracle per map |
| `phase3/test_metrics.png` | evaluation-episode task loss and success-and-collision-free vs fine-tuning budget, per split: FT-cold / FT-U / FT-A as median dots with IQR whiskers, U-0 and A-0 as dashed levels, the oracle dotted (doc Figure 5) |
| `phase3/gaps.png` | Δ_U vs Δ_A per test map; below the diagonal the amortized start is closer to the oracle (doc Figure 6) |
| `phase3/trajectories.png`, `phase3/animations/` | U-0, A-0, FT-cold, FT-U, FT-A and the oracle on one evaluation episode of a test map per scenario type |
| `demo/demo_<split>_map<id>.gif` | the doc's main demo: hand-tuned, Exp1's b_F*, θ_U and Exp3's FT-A on the same Exp3 test episode |
| `index.md` | every figure with a one-line description, and per phase a table: rule, run folder, how it was selected |
| `metrics.json` | every test evaluation behind the figures (overall metrics per run and split) |

The Exp3 convergence and wall-clock curves need the search traces (the
objective and time of every evaluation) that `optimizer.run_amortized` records
since the `eval` branch, and the fine-tuning and oracle times. Folders made
before that show a note instead of curves, and only the solves get a bar; the
other Exp3 figures work either way. To get the curves, rerun `phase3.sh` on
this branch with a **new** `--tag`: rerunning with the same tag resumes the
earlier folders and skips the maps already done, so it would not add traces.

## 4. Reading the figures

- **Colours follow the entity, in the palette's fixed order.**
  - Exp1: CMA-ES blue, BO orange, Diffusion Evolution aqua, random search gray
    (a baseline). The ablations are dashed, in CMA-ES blue.
  - Exp2: colour = schedule (hard blue, fixed soft orange, continuation aqua,
    horizon yellow), and L-BFGS-B dashed, so six cells need three hues.
    Time-25 is violet, H3 magenta.
  - Exp3: colour = start point (θ_U orange, g(ψ) blue, hand-tuned aqua);
    dashed = zero-shot (U-0, A-0), solid = fine-tuned.
  - References are always gray and dashed: hand-tuned, b_F*, oracle.
- **Bands.** Curves over several runs show the median and the interquartile
  range (min–max for two runs). A curve starts once every run has its first
  value, and a finished run keeps its final best value until the group's last
  run ends, so the median never jumps because runs start or end at different
  times.
- **Zoomed axes.** The convergence y-axes are zoomed on the converged range
  (Exp2: every stage's best; Exp3: the medians); the first, much worse
  evaluations and very wide bands run off the top.
- **Animations.** Agents are coloured by their dominant behavior (legend at
  the bottom). Each panel shows its arrival fraction and contacts so far in
  its lower-left corner; the clock (top left) is shared.
- **Exp3 gaps.** The two test splits differ by marker shape, in gray: in Exp3,
  blue and orange mean the start points A and U.

## 5. Options

| Option | Meaning (default) |
|---|---|
| `--exp1-tag`, `--exp2-tag`, `--exp3-tag` | the phase-script invocations (default: the newest `exp1_*`, `exp2_*`, `exp3_*`) |
| `--pi-tag` | draw this `partially_informed.sh` invocation (or `newest`) at its p instead (section 6) |
| `--long` | with `--pi-tag`: test and animate Exp1-PI / Exp2-PI at 2T |
| `--phases` | which phases to draw (1,2,3) |
| `--splits` | test splits of the Exp1 / Exp2 metrics (`test_id,test_ood`; with `--pi-tag` `pi_test_id,pi_test_ood`; the scale splits work too, at a larger cost) |
| `--anim-split` | split of the Exp1 / Exp2 episodes shown (`test_id`; with `--pi-tag` `pi_test_id`) |
| `--per-scenario`, `--pick` | episodes (Exp3: maps) per scenario type (1), and which: `first`, `hardest` or `median` by the mean task loss of the rules shown (first) |
| `--no-animate`, `--format`, `--stride`, `--fps` | skip the GIFs; gif or mp4 (needs ffmpeg); steps per frame (5); frames per second (15) |
| `--horizon` | override every split's T (quick looks only) |
| `--tag`, `--results-root`, `--data-dir`, `--data-config` | output folder suffix and locations (data: the runs' own) |

The animation helper is reusable: `visualization.animate.animate_grid(trajectories, titles, episode, sim, path)`
plays several rules on one episode side by side.

## 6. Partially informed (p = 0.2)

Only a fraction p of the agents see the goal; the others follow their
neighbors ([partially_informed.md](partially_informed.md)). One
`partially_informed.sh` invocation at p holds Exp1-PI, Exp2-PI and Exp3-PI.
To get one at p = 0.2, with every stage (about a day with the defaults):

```bash
./partially_informed.sh --p 0.2
```

```bash
python -m visualization.results --pi-tag pi0.2_<timestamp>
```

`--pi-tag newest` takes the newest invocation. The figures, folders and
`index.md` are the ones of sections 3 and 4, at p:

| Phase | Runs (in `results/partially_informed/<tag>/`) | What changes |
|---|---|---|
| Exp1-PI | the four masks trained at p (Fixed-5, Fixed-4 without alignment, Fixed-4 without cohesion, Fixed-3) × seeds, and the same masks trained at p = 1 (the FI controls) | **Convergence and wall-clock:** the runs at p in one panel and the FI controls in a second panel with its own y-axis, since they optimize another objective; the bars hold both. **Test metrics:** every seed of both, tested at p. **Weights:** both. **Trajectories / animations:** hand-tuned, each mask's selected rule and the FI Fixed-5 control |
| Exp2-PI | the adaptive runs at p × starts; θ_U^PI (`theta_U.txt`) is marked | **Test metrics:** every start at p, and the FI θ_U (`fi_adaptive.txt`) as transfer baseline with the uninformed goal distance γ = 0 and γ = 1; dashed lines for the hand-tuned rule and the PI warm start b_F* (`b_F_star.txt`). **Heatmap:** θ_U^PI with the PI centering μ_z^PI (γ = 0 also means "uninformed"). **Animations:** hand-tuned, b_F*, θ_U^PI, FI θ_U at γ = 0 and 1 |
| Exp3-PI | `experiments/<tag>_exp3/` from the `exp3` stage | everything as Exp3, every step at p; the demo is hand-tuned → PI b_F* → θ_U^PI → Exp3-PI FT-A |

- **Every test is at p**, with each rule's own feature centering (μ_z^PI for
  rules trained at p, μ_z^FI for the FI ones), on the same maps and nested
  informed sets as `experiments.pi_evaluate`. The test metrics add the
  arrival of the uninformed agents.
- **2T.** `--long` tests and animates Exp1-PI and Exp2-PI at twice the
  horizon, the sweep's check for p ≤ 0.2 ("cannot navigate" vs "not enough
  time"). Exp3-PI stays at T.
- **Informed agents** are outlined in black in the animations; in the
  trajectory figures their paths have the contrasting colour.
- **Earlier invocations.** A tag made before the `exp3` stage has no Exp3-PI
  (add it with `./partially_informed.sh --stages exp3 --tag <tag>`). Without
  `b_F_star.txt`, `theta_U.txt` or `fi_adaptive.txt` the same selections are
  made here: the best validation run, and the FI adaptive run of the tag's
  test sweep.

## 7. Run time

Measured on a 4-core CPU container, on small real invocations:

- Exp1: 10 runs (4 methods and the Fixed-3 ablation × 2 seeds);
- Exp2: 10 runs (3 cells, Time-25 and H3, × 2 starts);
- Exp3: `--quick` (8 training maps, 4 + 4 test maps).

The test splits have 100 episodes each, with 30 agents.

| What | Time |
|---|---|
| everything, with animations (14 GIFs and 2 demos) | 7.6 min |
| Exp1 + Exp2 figures, `--no-animate` | 5.0 min |
| Exp3 alone, with animations | 2 min |
| one animation (81 frames at `--stride 5`) | about 20 s |
| `--pi-tag`, a `partially_informed.sh --quick` invocation at p = 0.2 (16 fixed-rule runs, 2 adaptive runs, Exp3 `--quick`), with animations; the `pi_test_*` splits have 50 episodes each | 5.5 min |

- **The test evaluation dominates.** Every Exp1 / Exp2 run and the reference
  rules are evaluated on each `--splits` split, roughly 13 s per run for both
  splits here, so the time grows with the number of runs. Exp3 needs no new
  evaluation; it only simulates the episodes it shows.
- **Speeding it up:**
  - `--no-animate` skips the GIFs;
  - `--splits test_id` evaluates one split;
  - `--stride 10` halves the animation frames;
  - `--phases` draws only some phases.

## 8. Tests

```bash
python -m pytest tests/visualization
```

`tests/visualization/test_results.py` (about 4 min) builds tiny runs of all
three phases (8 agents, T = 30), and runs `partially_informed.sh` at p = 0.5
on them with every stage. It checks:

- every figure, animation and the demo are written, in both modes; `index.md`
  and `metrics.json` are complete;
- the run grouping, the rules selected on validation, and the exclusion of
  p < 1 runs;
- Exp3 traces and per-map rules; the hold-until-end curves, episode picking
  and tag lookup;
- partially informed: the masks, the FI controls, the selections (b_F*,
  θ_U^PI, the FI baseline), Exp3 at p, and test metrics equal to direct
  evaluations at p (with the PI centering, γ = 0 and 1 for the FI baseline).
