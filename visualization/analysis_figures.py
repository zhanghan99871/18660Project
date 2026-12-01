"""Figures of experiments.analyze: the generalization gap, Figure 4 (with T-Scale), Figure 9, the loss and
success curves along optimization (progress) and over simulation time (timeline), and the p-sweep.

Same conventions as visualization.figures (dataviz skill): hue = entity in the palette's fixed order,
references in gray and dashed, one y-axis per panel, legends always, text in text inks. A value over
several runs is the median with a whisker: the interquartile range for three runs or more, else
min-max.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import ticker  # noqa: E402

from visualization.collect import REFERENCE  # noqa: E402
from visualization.figures import SURFACE, TEXT, TEXT_2, fig_legend, save, style  # noqa: E402

SETTING_NAMES = {"fixed_area": "fixed area", "fixed_density": "fixed density"}


def log_loss_axis(ax) -> None:
    """A logarithmic task-loss axis with plain tick labels (1, 2, 5 per decade): a failing rule can sit
    orders of magnitude above the rest."""
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(ticker.LogLocator(subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(ticker.NullFormatter())


def spread(vals) -> tuple[float, float, float]:
    """(median, low, high) of finite values: IQR for three or more, else min-max (NaN if none)."""
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)], dtype=np.float64)
    if v.size == 0:
        return np.nan, np.nan, np.nan
    lo, hi = np.percentile(v, [25, 75]) if v.size >= 3 else (v.min(), v.max())
    return float(np.median(v)), float(lo), float(hi)


def _point(ax, x, med, lo, hi, color, hollow=False, ms=7):
    ax.vlines([x], [lo], [hi], color=color, lw=2, alpha=0.55, zorder=2)
    ax.plot([x], [med], ls="", marker="o", ms=ms, color=color, mfc=SURFACE if hollow else color,
            mec=color if hollow else SURFACE, mew=1.5, zorder=3)


# --------------------------------------------------------------------------- #
# The generalization gap
# --------------------------------------------------------------------------- #
GAP_METRICS = (("task_loss_gap", "task loss: test − train"), ("scf_drop", "success & coll.-free: train − test"))


def gap_figure(groups: list[tuple[str, str, list[dict]]], sets: list[str], path: Path) -> Path:
    """Per group (rows) and test set: one dot per run, a large dot at the median; 0 = no gap.

    groups: (name, colour, [per run {set: {"task_loss_gap": .., "scf_drop": ..}}]).
    """
    names = [g[0] for g in groups]
    panels = [(key, label, s) for key, label in GAP_METRICS for s in sets]
    fig, axes = plt.subplots(1, len(panels), figsize=(2.5 * len(panels) + 2.6, 0.42 * len(names) + 2.0),
                             squeeze=False)
    y = np.arange(len(names))[::-1]
    for j, (ax, (key, label, s)) in enumerate(zip(axes[0], panels)):
        for yi, (name, color, runs) in zip(y, groups):
            vals = [r[s][key] for r in runs if s in r and np.isfinite(r[s][key])]
            if not vals:
                continue
            ax.scatter(vals, [yi] * len(vals), s=14, color=color, alpha=0.55, linewidths=0, zorder=3)
            ax.scatter([np.median(vals)], [yi], s=60, color=color, edgecolors=SURFACE, linewidths=2, zorder=4)
        ax.axvline(0.0, color=REFERENCE, lw=1, zorder=2)
        ax.set_yticks(y, names if j == 0 else [""] * len(names), fontsize=8, color=TEXT)
        ax.set_ylim(-0.6, len(names) - 0.4)
        short = "task loss" if key == "task_loss_gap" else "s&cf"
        style(ax, label if j % len(sets) == 0 else "", title=f"{s}: {short}")
    rows = fig_legend(fig, [plt.Line2D([], [], ls="", marker="o", color=TEXT_2, ms=4),
                            plt.Line2D([], [], ls="", marker="o", color=TEXT_2, ms=8),
                            plt.Line2D([], [], color=REFERENCE, lw=1)],
                      ["one run", "median over runs", "no gap"], ncol=3)
    fig.suptitle("Generalization gap: task loss test − train and success-and-collision-free train − test "
                 "(right of 0: worse on the test set; T-Scale: mean over the scale splits)", color=TEXT, fontsize=10)
    return save(fig, path, rows + 1)


# --------------------------------------------------------------------------- #
# Figure 4: controllers on T-ID, T-OOD and T-Scale
# --------------------------------------------------------------------------- #
FIG4_METRICS = (("success_and_collision_free", "success & collision-free"), ("task_loss", "task loss"))


def fig4_tests(controllers: list[tuple[str, str, list[dict]]], hand: dict | None, id_split: str | None,
               ood_split: str | None, scale: list[tuple[str, int, str]], id_n: int | None, path: Path) -> Path:
    """Figure 4: each controller on T-ID and T-OOD (left) and over N on the scale splits, per size setting.

    controllers: (name, colour, [per run {split: overall metrics}]); hand: {split: overall} (dashed).
    scale: (split, N, setting). The T-ID point (N = id_n) also sits on each scale panel, hollow.
    """
    settings = [s for s in ("fixed_area", "fixed_density") if any(x[2] == s for x in scale)]
    cats = [s for s in (id_split, ood_split) if s]
    ncols = 1 + len(settings)
    fig, axes = plt.subplots(2, ncols, figsize=(3.2 + 4.4 * len(settings), 7.2), squeeze=False,
                             gridspec_kw={"width_ratios": [0.75] + [1.0] * len(settings)})
    k_mid = (len(controllers) - 1) / 2
    for i, (key, label) in enumerate(FIG4_METRICS):
        ax = axes[i, 0]
        for k, (name, color, runs) in enumerate(controllers):
            for c, split in enumerate(cats):
                med, lo, hi = spread([r[split][key] for r in runs if split in r])
                if np.isfinite(med):
                    _point(ax, c + (k - k_mid) * 0.14, med, lo, hi, color)
        if hand:
            for c, split in enumerate(cats):
                if split in hand:
                    ax.hlines(hand[split][key], c - 0.4, c + 0.4, color=REFERENCE, lw=1.2, ls=(0, (4, 3)))
        ax.set_xticks(range(len(cats)), ["T-ID" if s == id_split else "T-OOD" for s in cats])
        ax.set_xlim(-0.6, len(cats) - 0.4)
        style(ax, "", label, f"T-ID and T-OOD: {label}")
        for j, setting in enumerate(settings, 1):
            ax = axes[i, j]
            pts = sorted([(n, split) for split, n, s in scale if s == setting]
                         + ([(id_n, id_split)] if id_split and id_n else []))
            ns = [n for n, _ in pts]
            for k, (name, color, runs) in enumerate(controllers):
                stats = [spread([r[split][key] for r in runs if split in r]) for _, split in pts]
                xs = np.asarray(ns, dtype=float) * (1 + (k - k_mid) * 0.035)       # a small dodge on the log axis
                ax.plot(xs, [s[0] for s in stats], color=color, lw=1.4, alpha=0.8)
                for x, (n, split), (med, lo, hi) in zip(xs, pts, stats):
                    if np.isfinite(med):
                        _point(ax, x, med, lo, hi, color, hollow=split == id_split)
            if hand:
                hv = [hand[split][key] if split in hand else np.nan for _, split in pts]
                ax.plot(ns, hv, color=REFERENCE, lw=1.2, ls=(0, (4, 3)))
            ax.set_xscale("log")
            ax.set_xticks(ns, [f"{n}" + (" (T-ID)" if split == id_split else "") for n, split in pts])
            ax.minorticks_off()
            style(ax, "swarm size N" if i == 1 else "", "", f"T-Scale, {SETTING_NAMES.get(setting, setting)}: {label}")
        if key != "task_loss":
            for ax in axes[i]:
                ax.set_ylim(-0.04, 1.04)
    handles = [plt.Line2D([], [], color=c, lw=1.4, marker="o", ms=6, mec=SURFACE) for _, c, _ in controllers]
    labels = [f"{n} ({len(runs)} run{'s' if len(runs) != 1 else ''})" for n, _, runs in controllers]
    if hand:
        handles.append(plt.Line2D([], [], color=REFERENCE, lw=1.2, ls=(0, (4, 3))))
        labels.append("hand-tuned")
    handles.append(plt.Line2D([], [], ls="", marker="o", ms=6, mfc=SURFACE, mec=TEXT_2))
    labels.append("hollow: the T-ID point (N of T-ID)")
    rows = fig_legend(fig, handles, labels, ncol=3)
    fig.suptitle("Figure 4: controllers on T-ID, T-OOD and T-Scale (median over runs, whisker: spread)",
                 color=TEXT, fontsize=11)
    return save(fig, path, rows + 1)


# --------------------------------------------------------------------------- #
# Figure 9: arrival vs the informed fraction
# --------------------------------------------------------------------------- #
FIG9_METRICS = (("arrival", "arrival (all agents)"), ("arrival_uninformed", "uninformed arrival"))
COLUMNS = (("pi", "rules trained at p = {p}"), ("fi", "rules trained at p = 1 (transfer, controls)"))


def fig9(stats: list[dict], split: str, train_p: float | None, path: Path) -> Path:
    """Overall and uninformed arrival vs the tested p, for every rule of a test sweep, on one split.

    stats: experiments.analyze.aggregate rows. Columns: rules trained at p | rules trained at p = 1;
    the hand-tuned rule in both. Filled markers at T, hollow at 2T. x: the tested p (categorical).
    """
    rows = [s for s in stats if s["split"] == split]
    ps = sorted({s["p"] for s in rows})
    xpos = {p: i for i, p in enumerate(ps)}
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.6), squeeze=False, sharex=True)
    for j, (column, title) in enumerate(COLUMNS):
        names = list(dict.fromkeys(s["rule"] for s in rows if s["column"] in (column, "ref")))
        for i, (key, label) in enumerate(FIG9_METRICS):
            ax = axes[i, j]
            for k, name in enumerate(names):
                own = [s for s in rows if s["rule"] == name]
                color, ls = own[0]["color"], own[0]["ls"]
                dx = (k - (len(names) - 1) / 2) * 0.05
                main = sorted((s for s in own if not s["long"]), key=lambda s: s["p"])
                xs = [xpos[s["p"]] + dx for s in main]
                meds = [s[f"{key}_median"] for s in main]
                ax.plot(xs, meds, color=color, ls=ls, lw=1.6, label=name if i == 0 else None)
                for x, s in zip(xs, main):
                    if np.isfinite(s[f"{key}_median"]):
                        _point(ax, x, s[f"{key}_median"], s[f"{key}_lo"], s[f"{key}_hi"], color, ms=6)
                at_t = {s["p"]: s[f"{key}_median"] for s in main}
                for s in (s for s in own if s["long"]):            # 2T: hollow, joined to the same rule's T point
                    med = s[f"{key}_median"]
                    if np.isfinite(med):
                        x = xpos[s["p"]] + dx
                        if np.isfinite(at_t.get(s["p"], np.nan)):
                            ax.plot([x, x], [at_t[s["p"]], med], color=color, lw=1, ls=(0, (1, 1.5)), zorder=2)
                        _point(ax, x, med, s[f"{key}_lo"], s[f"{key}_hi"], color, hollow=True, ms=6)
            if train_p is not None and train_p in xpos:
                ax.axvline(xpos[train_p], color=TEXT_2, lw=0.8, ls=(0, (2, 3)), zorder=1)
            ax.set_ylim(-0.04, 1.04)
            ax.set_xticks(range(len(ps)), [f"{p:g}" for p in ps])
            ax.set_xlim(-0.5, len(ps) - 0.3)
            fmt = f"{train_p:g}" if train_p is not None else "p"
            style(ax, "tested informed fraction p" if i == 1 else "", label, title.format(p=fmt))
    handles, labels = {}, []
    for ax in axes[0]:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            if lab not in handles:
                handles[lab] = h
                labels.append(lab)
    extra = [(plt.Line2D([], [], ls=(0, (1, 1.5)), marker="o", ms=6, mfc=SURFACE, mec=TEXT_2, color=TEXT_2),
              "hollow: at 2T (joined to T)"),
             (plt.Line2D([], [], color=TEXT_2, lw=0.8, ls=(0, (2, 3))), "dotted: the training p")]
    rows_n = fig_legend(fig, list(handles.values()) + [e[0] for e in extra], labels + [e[1] for e in extra], ncol=3)
    fig.suptitle(f"Figure 9 ({split}): arrival vs the informed fraction p (median over runs, whisker: spread)",
                 color=TEXT, fontsize=11)
    return save(fig, path, rows_n)


# --------------------------------------------------------------------------- #
# Loss and success along optimization (progress)
# --------------------------------------------------------------------------- #
PROGRESS_METRICS = (("task_loss", "test task loss"), ("success_rate", "success rate"),
                    ("success_and_collision_free", "success & collision-free"))


def _linear_on_grid(x, y, grid, until: float) -> np.ndarray:
    """Straight lines between the points, the last value held until `until`; NaN outside [x[0], until]."""
    x, y, grid = np.asarray(x, float), np.asarray(y, float), np.asarray(grid, float)
    out = np.interp(grid, x, y)
    return np.where((grid < x[0] * (1 - 1e-9)) | (grid > until * (1 + 1e-9)), np.nan, out)


def progress_figure(groups: list, refs: list, path: Path, title: str, x_label: str, steps: bool = True) -> Path:
    """Rows: test task loss (log), success rate, success-and-collision-free; columns: vs effort, vs wall-clock.

    groups: (name, colour, line style, [per run {"evals": [..], "seconds": [..], metric: [..]}]): the median
    over runs with the spread, each run holding its value until the group's last run ends (figures.band).
    steps: the best-so-far rule holds between checkpoints (Phases 1, 2); else straight lines between the
    points (Phase 3's few fine-tuning budgets). A marker sits at each checkpoint (its median position over runs),
    so a run whose evaluations all finish at once (one generation) still shows.
    refs: (name, colour, line style, {metric: value} or None), horizontal.
    """
    from visualization.figures import band, on_grid

    xs = (("evals", x_label), ("seconds", "wall-clock seconds (compile excluded)"))
    fig, axes = plt.subplots(len(PROGRESS_METRICS), len(xs), figsize=(11.5, 9.0), squeeze=False)
    for j, (xk, xlabel) in enumerate(xs):
        for i, (mk, mlabel) in enumerate(PROGRESS_METRICS):
            ax = axes[i, j]
            for name, color, ls, curves in groups:
                end = max(max(c[xk]) for c in curves)
                k = min(len(c[xk]) for c in curves)
                marks = np.median(np.array([c[xk][:k] for c in curves], dtype=np.float64), axis=0)
                grid = np.union1d(np.linspace(0, end if end > 0 else 1.0, 240), marks)
                read = on_grid if steps else _linear_on_grid
                rows = np.vstack([read(c[xk], c[mk], grid, end) for c in curves])
                med = band(ax, grid, rows, color, ls, name if (i, j) == (0, 0) else None, lw=1.8)
                at = med[np.searchsorted(grid, marks)]
                ax.plot(marks, at, ls="", marker="o", ms=4, color=color, mec=SURFACE, mew=0.8, zorder=3)
            for name, color, ls, values in refs:
                if values is not None:
                    ax.axhline(values[mk], color=color, lw=1.2, ls=(0, (4, 3)) if ls == "--" else ls,
                               label=name if (i, j) == (0, 0) else None)
            if mk == "task_loss":
                log_loss_axis(ax)
            else:
                ax.set_ylim(-0.04, 1.04)
            style(ax, xlabel if i == len(PROGRESS_METRICS) - 1 else "", mlabel if j == 0 else "",
                  f"{mlabel} vs {'effort' if xk == 'evals' else 'wall-clock'}")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    rows_n = fig_legend(fig, handles, labels, ncol=3)
    fig.suptitle(title, color=TEXT, fontsize=10)
    return save(fig, path, rows_n)


# --------------------------------------------------------------------------- #
# Loss and success over simulation time (timeline)
# --------------------------------------------------------------------------- #
TIMELINE_METRICS = (("loss", "task loss of the episode cut at t"), ("success", "success rate at t"),
                    ("collision_free", "no contact so far"))


def timeline_figure(columns: list, path: Path) -> Path:
    """Rows: truncated task loss, success rate, collision-free share over t; one column per phase.

    columns: (title, [(rule name, colour, line style, curve {"t", "loss", "success", "collision_free"})]).
    The loss axis is logarithmic: a failing rule (an ablation) can sit an order of magnitude above the rest.
    Each column's legend sits under it.
    """
    longest = max(len(entries) for _, entries in columns)
    fig, axes = plt.subplots(len(TIMELINE_METRICS), len(columns), figsize=(4.6 * len(columns) + 0.6,
                                                                         8.4 + 0.17 * longest), squeeze=False,
                             sharex="col")
    for j, (title, entries) in enumerate(columns):
        for i, (mk, mlabel) in enumerate(TIMELINE_METRICS):
            ax = axes[i, j]
            for name, color, ls, c in entries:
                ax.plot(c["t"], c[mk], color=color, lw=1.8, ls=(0, (4, 3)) if ls == "--" else ls, label=name)
            if mk == "loss":
                log_loss_axis(ax)
            else:
                ax.set_ylim(-0.04, 1.04)
            style(ax, "simulation time t (s)" if i == len(TIMELINE_METRICS) - 1 else "", mlabel if j == 0 else "",
                  title if i == 0 else "")
        handles, labels = axes[0, j].get_legend_handles_labels()
        axes[-1, j].legend(handles, labels, frameon=False, fontsize=7.5, labelcolor=TEXT, loc="upper center",
                           bbox_to_anchor=(0.5, -0.25), ncol=2)
    fig.suptitle("Over simulation time: each method's selected rule (mean over test episodes)", color=TEXT,
                 fontsize=11)
    return save(fig, path)


# --------------------------------------------------------------------------- #
# Success vs the training informed fraction (psweep)
# --------------------------------------------------------------------------- #
PSWEEP_METRICS = (("success_rate", "success rate"), ("success_and_collision_free", "success & collision-free"))


def psweep_figure(points: list[dict], columns: list[tuple[str, str, bool]], styles: dict, path: Path) -> Path:
    """Rows: success rate and success-and-collision-free; columns: test splits (and the Exp3 test maps).

    points: {"type", "p", "split", metric, ...} (one per run, seed, start or map); x: the training p, every
    rule tested at its own p; a line per rule type through the medians, whiskers: the spread. A column whose
    rule types differ from the others (own_legend, e.g. Exp3, which reuses the start-point hues) gets its
    own legend in the panel instead of the shared one, so one colour never names two things.
    """
    fig, axes = plt.subplots(len(PSWEEP_METRICS), len(columns), figsize=(4.4 * len(columns) + 0.8, 7.2),
                             squeeze=False)
    handles = {}
    for j, (split, title, own_legend) in enumerate(columns):
        own = {}
        mine = [pt for pt in points if pt["split"] == split]
        kinds = list(dict.fromkeys(pt["type"] for pt in mine))
        ps = sorted({pt["p"] for pt in mine})
        for i, (mk, mlabel) in enumerate(PSWEEP_METRICS):
            ax = axes[i, j]
            for k, kind in enumerate(kinds):
                color, ls = styles.get(kind, (TEXT_2, "-"))
                stats = [(p, *spread([pt[mk] for pt in mine if pt["type"] == kind and pt["p"] == p])) for p in ps]
                stats = [s for s in stats if np.isfinite(s[1])]
                if not stats:
                    continue
                dodge = 1 + (k - (len(kinds) - 1) / 2) * 0.025
                x = np.asarray([s[0] for s in stats]) * dodge
                line, = ax.plot(x, [s[1] for s in stats], color=color, lw=1.6, ls=(0, (4, 3)) if ls == "--" else ls,
                                marker="o", ms=5, mec=SURFACE, mew=1)
                ax.vlines(x, [s[2] for s in stats], [s[3] for s in stats], color=color, lw=2, alpha=0.5)
                (own if own_legend else handles).setdefault(kind, line)
            ax.set_xscale("log")
            ax.set_xticks(ps, [f"{p:g}" for p in ps])
            ax.minorticks_off()
            ax.set_ylim(-0.04, 1.04)
            style(ax, "training informed fraction p (tested at the same p)" if i == len(PSWEEP_METRICS) - 1 else "",
                  mlabel if j == 0 else "", f"{title}: {mlabel}")
        if own:
            axes[0, j].legend(list(own.values()), list(own), frameon=False, fontsize=7.5, labelcolor=TEXT,
                              loc="lower center", ncol=2)
    rows_n = fig_legend(fig, list(handles.values()), list(handles), ncol=4)
    fig.suptitle("Success vs the training informed fraction p (median over runs, whisker: spread)", color=TEXT,
                 fontsize=11)
    return save(fig, path, rows_n + 1)
