"""Result figures for Exp1 / Exp2 / Exp3 (used by visualization.results).

Conventions (dataviz skill): one categorical hue per method in the palette's
fixed order, baselines and references in gray, composite encodings instead of
more hues (Exp2: hue = schedule, dashed = L-BFGS-B; Exp3: hue = start point,
dashed = zero-shot), one y-axis per panel, recessive grid, legends always
present, text in text inks. Curves over several runs (seeds, start points,
maps) show the median with the interquartile band (min-max for two runs).
"""

from __future__ import annotations

import textwrap
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from swarm.config import BEHAVIORS  # noqa: E402
from visualization.animate import contact_timeline  # noqa: E402
from visualization.collect import PHASE3_STYLE, REFERENCE, cell_style  # noqa: E402
from visualization.plots import draw_trajectory  # noqa: E402

TEXT, TEXT_2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
LIGHT_GRAY = "#c8c8c8"
METRICS = (("success_and_collision_free", "success & collision-free"), ("success_rate", "success"),
           ("collision_free_rate", "collision-free"), ("task_loss", "task loss"))


def style(ax, xlabel: str = "", ylabel: str = "", title: str = "") -> None:
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=8)
    if xlabel:
        ax.set_xlabel(xlabel, color=TEXT_2, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=TEXT_2, fontsize=9)
    if title:
        ax.set_title(title, color=TEXT, fontsize=10)


def save(fig, path: Path, legend_rows: int = 0, tight: bool = True) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if tight:
        fig.tight_layout(rect=(0, 0.04 * legend_rows, 1, 1))
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)
    return path


def fig_legend(fig, handles, labels, ncol: int | None = None) -> int:
    """Shared legend under the panels; returns its number of rows (for the layout)."""
    if not handles:
        return 0
    ncol = ncol or min(len(labels), 4)
    fig.legend(handles, labels, loc="lower center", ncol=ncol, frameon=False, fontsize=8, labelcolor=TEXT)
    return -(-len(labels) // ncol)


def best_so_far(values) -> np.ndarray:
    return np.minimum.accumulate(np.asarray(values, dtype=np.float64))


def on_grid(x, y, grid, until: float | None = None) -> np.ndarray:
    """A step function (y holds from x[k] on) read at the grid; NaN before x[0] and after `until`.

    A finished run keeps its final value until `until` (the end of the group's last run), so
    the median over runs of different lengths does not jump when the first one ends.
    """
    x, y, grid = np.asarray(x, float), np.asarray(y, float), np.asarray(grid, float)
    k = np.searchsorted(x, grid, side="right") - 1
    out = np.where(k >= 0, y[np.clip(k, 0, len(y) - 1)], np.nan)
    end = x[-1] if until is None else until
    return np.where(grid > end * (1 + 1e-9), np.nan, out)


def band(ax, x, Y, color: str, ls: str = "-", label: str | None = None, lw: float = 2.0,
         spread: bool = True) -> np.ndarray:
    """Median line and spread band of the rows of Y (NaN-aware); one row: the line alone. Returns the median.

    The curve starts once every row has its first value, so the median is never taken over the
    few runs that happen to start first. spread=False draws the median alone.
    """
    Y = np.atleast_2d(np.asarray(Y, dtype=np.float64))
    finite = np.isfinite(Y)
    Y = Y[finite.any(axis=1)]
    if Y.size == 0:
        return np.full(np.shape(x), np.nan)
    start = int(np.max(np.argmax(np.isfinite(Y), axis=1)))
    Y[:, :start] = np.nan
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # all-NaN columns (before a run's first value)
        med = np.nanmedian(Y, axis=0)
        n = np.sum(np.isfinite(Y), axis=0)
        if Y.shape[0] >= 3:
            lo, hi = np.nanpercentile(Y, 25, axis=0), np.nanpercentile(Y, 75, axis=0)
        else:
            lo, hi = np.nanmin(Y, axis=0), np.nanmax(Y, axis=0)
    ax.plot(x, med, color=color, ls=ls, lw=lw, label=label)
    if spread and Y.shape[0] > 1:
        ok = n > 1
        ax.fill_between(np.asarray(x)[ok], lo[ok], hi[ok], color=color, alpha=0.12, lw=0)
    return med


def zoom(ax, finals, reference=None) -> None:
    """y-limits around the converged values (early, much larger values run off the top)."""
    vals = [v for v in list(finals) + ([reference] if reference is not None else []) if np.isfinite(v)]
    if not vals:
        return
    lo, hi = min(vals), max(vals)
    pad = max(hi - lo, 0.05 * abs(hi) + 1e-9)
    ax.set_ylim(lo - 0.3 * pad, hi + 1.5 * pad)


def cost_bars(ax, names, colors, parts: list[tuple[str, list[float], str]], unit: str = "s") -> None:
    """Horizontal stacked bars: one row per name, segments (label, values, colour) with a 2px surface gap.

    A segment with colour None takes each row's own colour (the method's); its legend entry is gray.
    The legend (several segments only) sits in a row reserved above the bars, so it never covers one.
    """
    y = np.arange(len(names))[::-1]
    left = np.zeros(len(names))
    for k, (label, values, color) in enumerate(parts):
        vals = np.asarray(values, dtype=np.float64)
        cols = colors if color is None else [color] * len(names)
        ax.barh(y, vals, left=left, color=cols, height=0.55, edgecolor=SURFACE, linewidth=2)
        ax.barh([np.nan], [np.nan], color=TEXT_2 if color is None else color, label=label)   # legend proxy
        left = left + np.nan_to_num(vals)
    for yi, total in zip(y, left):
        ax.text(total, yi, f"  {total:.0f} {unit}" if total >= 10 else f"  {total:.1f} {unit}",
                va="center", fontsize=7.5, color=TEXT_2)
    ax.set_yticks(y, names, fontsize=8, color=TEXT)
    ax.set_xlim(0, max(left.max(), 1e-9) * 1.25)
    rows = max(len(names), 3)                         # a single bar stays a bar, not a block
    ax.set_ylim(-0.6, rows - 0.4 + (0.7 if len(parts) > 1 else 0.0))
    if len(parts) > 1:
        ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="upper left", ncol=len(parts),
                  handlelength=1.2, columnspacing=1.2)


# --------------------------------------------------------------------------- #
# Dot plots of test metrics (Exp1, Exp2)
# --------------------------------------------------------------------------- #
def metric_dots(groups: list[tuple[str, str, list[dict]]], refs: list[tuple[str, str, dict]], splits: list[str],
                path: Path, title: str, metrics=METRICS) -> Path:
    """Rows: splits; columns: metrics. Each group: one dot per run, a larger marker at the median.

    groups: (name, colour, [per-run {split: overall metrics}]); refs: (name, colour, {split: overall}) drawn
    as vertical lines.
    """
    names = [g[0] for g in groups]
    height = 0.42 * len(names) * len(splits) + 1.4 * len(splits)
    fig, axes = plt.subplots(len(splits), len(metrics), figsize=(3.2 * len(metrics) + 1.6, height), squeeze=False)
    y = np.arange(len(names))[::-1]
    handles = {}
    for i, split in enumerate(splits):
        for j, (key, label) in enumerate(metrics):
            ax = axes[i, j]
            for yi, (name, color, runs) in zip(y, groups):
                vals = [r[split][key] for r in runs if split in r]
                if not vals:
                    continue
                ax.scatter(vals, [yi] * len(vals), s=14, color=color, alpha=0.55, linewidths=0, zorder=3)
                ax.scatter([np.median(vals)], [yi], s=60, color=color, edgecolors=SURFACE, linewidths=2, zorder=4)
            for name, color, overall in refs:
                if split in overall:
                    h = ax.axvline(overall[split][key], color=color, lw=1.2, ls=(0, (4, 3)), zorder=2)
                    handles[name] = h
            ax.set_yticks(y, names if j == 0 else [""] * len(names), fontsize=8, color=TEXT)
            if key != "task_loss":
                ax.set_xlim(-0.04, 1.04)
            style(ax, xlabel=label if i == len(splits) - 1 else "", title=f"{split}: {label}")
    rows = fig_legend(fig, list(handles.values()) + [plt.Line2D([], [], ls="", marker="o", color=TEXT_2, ms=4),
                                                     plt.Line2D([], [], ls="", marker="o", color=TEXT_2, ms=8)],
                      list(handles) + ["one run", "median over runs"])
    fig.suptitle(title, color=TEXT, fontsize=11)
    return save(fig, path, rows + 1)


# --------------------------------------------------------------------------- #
# Phase 1
# --------------------------------------------------------------------------- #
def _merged_legend(fig, axes, ncol: int = 3) -> int:
    handles = {}
    for ax in axes:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(lab, h)
    return fig_legend(fig, list(handles.values()), list(handles), ncol=ncol)


def _p1_panels(phase1, reference, controls, controls_reference, titles):
    """(groups, reference, title) per curve panel: the runs, and optionally the controls (other objective)."""
    panels = [(phase1.groups, reference, titles[0])]
    if controls is not None and controls.groups:
        panels.append((controls.groups, controls_reference, titles[1]))
    return panels


def p1_convergence(phase1, style_of, reference: float | None, path: Path, controls=None,
                   controls_reference: float | None = None, titles: tuple[str, str] | None = None) -> Path:
    """Best-so-far training loss vs evaluations, median over seeds per method.

    controls: runs trained on another objective (Exp1-PI: the FI controls at p = 1), drawn in a
    second panel with its own y-axis and hand-tuned reference.
    """
    titles = titles or ("Exp1 convergence: best-so-far training loss (median over seeds, band = spread)", "")
    panels = _p1_panels(phase1, reference, controls, controls_reference, titles)
    fig, axes = plt.subplots(1, len(panels), figsize=(7.5 * len(panels), 4.4), squeeze=False)
    for ax, (groups, ref, title) in zip(axes[0], panels):
        finals = []
        for key, runs in groups.items():
            name, color, ls = style_of(key)
            n = max(len(r["history"]["best_f"]) for r in runs)
            Y = np.full((len(runs), n), np.nan)
            for k, r in enumerate(runs):
                b = best_so_far(r["history"]["f"])
                Y[k, :len(b)] = b
                Y[k, len(b):] = b[-1]
            finals.append(float(np.median(Y[:, -1])))
            band(ax, np.arange(1, n + 1), Y, color, ls, f"{name} ({len(runs)} seeds)")
        if ref is not None:
            ax.axhline(ref, color=REFERENCE, lw=1.2, ls=(0, (4, 3)), label="hand-tuned")
        zoom(ax, finals, ref)
        style(ax, "evaluations", "best training loss so far", title)
    rows = _merged_legend(fig, axes[0])
    return save(fig, path, rows)


def p1_wallclock(phase1, style_of, reference: float | None, path: Path, controls=None,
                 controls_reference: float | None = None, titles: tuple[str, str] | None = None) -> Path:
    """Best-so-far training loss vs wall-clock seconds, and the time each method took (controls: as above)."""
    titles = titles or ("Best-so-far training loss vs wall-clock (median over seeds)", "")
    panels = _p1_panels(phase1, reference, controls, controls_reference, titles)
    fig, axes = plt.subplots(1, len(panels) + 1, figsize=(7.2 * len(panels) + 4.8, 4.4),
                             gridspec_kw={"width_ratios": [1.6] * len(panels) + [1]}, squeeze=False)
    axes = axes[0]
    names, colors, opt, comp = [], [], [], []
    for ax, (groups, ref, title) in zip(axes, panels):
        finals = []
        t_max = max(float(r["history"]["time"][-1]) for runs in groups.values() for r in runs)
        grid = np.linspace(0, t_max, 300)
        for key, runs in groups.items():
            name, color, ls = style_of(key)
            end = max(float(r["history"]["time"][-1]) for r in runs)
            Y = np.vstack([on_grid(r["history"]["time"], best_so_far(r["history"]["f"]), grid, end) for r in runs])
            finals.append(float(np.median([best_so_far(r["history"]["f"])[-1] for r in runs])))
            band(ax, grid, Y, color, ls, name)
            names.append(name)
            colors.append(color)
            opt.append(np.median([r["result"]["elapsed_s"] for r in runs]))
            comp.append(np.median([r["result"]["compile_s"] for r in runs]))
        if ref is not None:
            ax.axhline(ref, color=REFERENCE, lw=1.2, ls=(0, (4, 3)), label="hand-tuned")
        zoom(ax, finals, ref)
        style(ax, "wall-clock seconds (compile excluded)", "best training loss so far", title)
    bx = axes[-1]
    cost_bars(bx, names, colors, [("optimization", opt, None), ("JIT compile", comp, LIGHT_GRAY)])
    style(bx, "seconds per run (median over seeds)", title="Wall-clock per run")
    rows = _merged_legend(fig, axes[:-1])
    return save(fig, path, rows)


def p1_weights(phase1, style_of, hand_weights, path: Path,
               title: str = "Exp1: behavior weights found by each method (w_max = 4)") -> Path:
    """The behavior weights each method found: one dot per seed, the best seed ringed."""
    groups = list(phase1.groups.items())
    fig, axes = plt.subplots(1, len(BEHAVIORS), figsize=(2.6 * len(BEHAVIORS) + 1.8, 0.5 * len(groups) + 1.8))
    y = np.arange(len(groups))[::-1]
    best = phase1.best
    for j, (ax, behavior) in enumerate(zip(axes, BEHAVIORS)):
        for yi, (key, runs) in zip(y, groups):
            name, color, _ = style_of(key)
            w = [r["result"]["info"]["weights"][j] for r in runs]
            ax.scatter(w, [yi] * len(w), s=18, color=color, alpha=0.6, linewidths=0, zorder=3)
            bw = best[key]["result"]["info"]["weights"][j]
            ax.scatter([bw], [yi], s=70, facecolors="none", edgecolors=color, linewidths=1.5, zorder=4)
        ax.axvline(hand_weights[j], color=REFERENCE, lw=1.2, ls=(0, (4, 3)))
        ax.set_xlim(-0.2, 4.2)
        ax.set_yticks(y, [style_of(k)[0] for k, _ in groups] if j == 0 else [""] * len(groups), fontsize=8,
                      color=TEXT)
        style(ax, "weight", title=behavior)
    rows = fig_legend(fig, [plt.Line2D([], [], ls="", marker="o", color=TEXT_2, ms=5),
                            plt.Line2D([], [], ls="", marker="o", mfc="none", mec=TEXT_2, ms=9),
                            plt.Line2D([], [], color=REFERENCE, ls=(0, (4, 3)))],
                      ["one seed", "the best seed (validation)", "hand-tuned"], ncol=3)
    fig.suptitle(title, color=TEXT, fontsize=11)
    return save(fig, path, rows + 1)


# --------------------------------------------------------------------------- #
# Phase 2
# --------------------------------------------------------------------------- #
def p2_convergence(phase2, path: Path, title: str = "Exp2 convergence: each run's own training objective "
                   "(not comparable across schedules; dotted lines: stage switches)") -> Path:
    """Each group's own training objective (best so far per stage) vs evaluations, one line per start.

    The line breaks at each stage switch (the objective changes there), and the y-range always
    includes every stage's best value; only the first, much worse evaluations of a stage run off the top.
    """
    groups = list(phase2.groups.items())
    ncols = min(3, len(groups))
    nrows = -(-len(groups) // ncols)
    width = max(4.4 * ncols, 8.0)                     # one cell (Exp2-PI): a wider panel, room for the title
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, 3.3 * nrows + 0.3), squeeze=False)
    for ax, (key, runs) in zip(axes.flat, groups):
        name, color, ls = cell_style(key)
        finals = []
        for k, r in enumerate(sorted(runs, key=lambda r: r["start"] or 0)):
            h = r["history"]
            best = np.asarray(h["best_f"], dtype=np.float64)
            x = np.arange(1, len(best) + 1)
            stage = np.asarray(h.get("stage", np.zeros(len(x))))
            cuts = np.flatnonzero(np.diff(stage)) + 1
            for i, seg in enumerate(np.split(np.arange(len(x)), cuts)):
                ax.plot(x[seg], best[seg], color=color, ls=ls, lw=1.6, alpha=1.0 - 0.25 * k,
                        label=f"start {r['start']}" if i == 0 else None)
                finals.append(float(best[seg][-1]))          # each stage's best: never clipped
            for b in cuts:
                ax.axvline(x[b] - 0.5, color=TEXT_2, lw=0.6, ls=(0, (2, 3)))
        zoom(ax, finals)
        style(ax, "evaluations", "stage objective, best so far", name)
        ax.legend(frameon=False, fontsize=7, labelcolor=TEXT)
    for ax in list(axes.flat)[len(groups):]:
        ax.axis("off")
    fig.suptitle("\n".join(textwrap.wrap(title, int(width * 13))), color=TEXT, fontsize=10)
    return save(fig, path)


def p2_wallclock(phase2, path: Path, suptitle: str | None = None) -> Path:
    """Hard validation loss at the checkpoints vs wall-clock (comparable), and the time per run."""
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.5, 4.6), gridspec_kw={"width_ratios": [1.6, 1]})
    cps_all = [c for runs in phase2.groups.values() for r in runs for c in r["result"]["info"].get("checkpoints", [])]
    t_max = max([c["elapsed"] for c in cps_all] + [1.0])
    grid = np.linspace(0, t_max, 300)
    names, colors, train, comp, chk, finals = [], [], [], [], [], []
    for key, runs in phase2.groups.items():
        name, color, ls = cell_style(key)
        rows = []
        end = max([c["elapsed"] for r in runs for c in r["result"]["info"].get("checkpoints", [])] + [0.0])
        for r in runs:
            cps = r["result"]["info"].get("checkpoints", [])
            if cps:
                rows.append(on_grid([c["elapsed"] for c in cps], best_so_far([c["value"] for c in cps]), grid, end))
                finals.append(min(c["value"] for c in cps))
        if rows:
            band(ax, grid, np.vstack(rows), color, ls, name)
        names.append(name)
        colors.append(color)
        train.append(np.median([r["result"]["elapsed_s"] for r in runs]))
        comp.append(np.median([r["result"]["compile_s"] for r in runs]))
        chk.append(np.median([r["result"]["info"].get("checkpoint_seconds", 0.0) for r in runs]))
    zoom(ax, finals)
    style(ax, "wall-clock seconds (compile and checkpoints excluded)", "best hard validation loss so far",
          "Hard validation loss vs wall-clock (median over starts)")
    cost_bars(bx, names, colors, [("optimization", train, None), ("JIT compile", comp, LIGHT_GRAY),
                                  ("validation checkpoints", chk, "#e3e3e3")])
    style(bx, "seconds per run (median over starts)", title="Wall-clock per run")
    rows = fig_legend(fig, *ax.get_legend_handles_labels(), ncol=3)
    if suptitle:
        fig.suptitle(suptitle, color=TEXT, fontsize=10)
    return save(fig, path, rows)


def p2_weights_heatmap(theta_u, mu_z, w_max, path: Path, n: int = 41,
                       title: str = "theta_U: behavior weights over the local context (gamma = 0: at or past the "
                                    "goal, 1: far; kappa at its mean)") -> Path:
    """theta_U's behavior weights over (density rho, obstacle distance o), for gamma = 0 and 1 (doc Figure 7).

    kappa is held at its frozen mean. One sequential colour scale (0 to w_max) for every panel.
    """
    A = np.asarray(theta_u[:20]).reshape(5, 4)
    b = np.asarray(theta_u[20:])
    rho, o = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
    fig, axes = plt.subplots(2, 5, figsize=(13, 5.6), sharex=True, sharey=True)
    for i, gamma in enumerate((0.0, 1.0)):
        z = np.stack([rho, o, np.full_like(rho, gamma), np.full_like(rho, mu_z[3])], axis=-1)
        s = (z - np.asarray(mu_z)) @ A.T + b
        w = np.asarray(w_max) / (1 + np.exp(-s))
        for j, behavior in enumerate(BEHAVIORS):
            ax = axes[i, j]
            im = ax.imshow(w[..., j], origin="lower", extent=(0, 1, 0, 1), vmin=0, vmax=float(np.max(w_max)),
                           cmap="Blues", aspect="auto")
            style(ax, "density rho" if i == 1 else "", "obstacle distance o" if j == 0 else "",
                  f"{behavior}, gamma = {gamma:g}")
            ax.grid(False)
    cbar = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.01)
    cbar.set_label("weight", color=TEXT_2, fontsize=9)
    cbar.ax.tick_params(colors=TEXT_2, labelsize=8)
    fig.suptitle(title, color=TEXT, fontsize=11)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# Phase 3
# --------------------------------------------------------------------------- #
def _trace_rows(traces: list[dict], normalize: list[float], axis: str, grid) -> np.ndarray:
    rows = []
    end = max(len(t["f"]) * t.get("rollouts_per_eval", 8) if axis == "rollouts" else max(t["t"] or [0.0])
              for t in traces) if traces else None
    for tr, base in zip(traces, normalize):
        f = best_so_far(tr["f"]) / base
        if axis == "rollouts":
            x = np.arange(1, len(f) + 1) * tr.get("rollouts_per_eval", 8)
        else:
            x = np.asarray(tr["t"], dtype=float)
            if not np.all(np.isfinite(x)):
                continue
        rows.append(on_grid(x, f, grid, end))
    return np.vstack(rows) if rows else np.empty((0, len(grid)))


def p3_traces(phase3, axis: str, path: Path, cost: bool = False, label: str = "Exp3") -> Path:
    """Per-map solves and fine-tuning: best-so-far objective vs rollouts (axis="rollouts") or seconds ("time").

    Solves are relative to their start theta_U; fine-tuning is relative to theta_U's objective on the same
    map's adaptation episodes (FT-U's first evaluation), so the curves of different starts compare.
    """
    splits = list(phase3.finetune)
    n_panels = 1 + len(splits) + (1 if cost else 0)
    fig, axes = plt.subplots(1, n_panels, figsize=(4.6 * n_panels, 4.2), squeeze=False)
    axes = axes[0]
    unit = "rollouts" if axis == "rollouts" else "seconds (compile excluded)"
    ax = axes[0]
    traces = [r["trace"] for r in phase3.solves if "trace" in r]
    if traces:
        top = max(len(t["f"]) * t.get("rollouts_per_eval", 8) if axis == "rollouts" else max(t["t"]) for t in traces)
        grid = np.linspace(0, top, 300)
        band(ax, grid, _trace_rows(traces, [t["f"][0] for t in traces], axis, grid), REFERENCE, "-",
             f"{len(traces)} training maps")
        ax.legend(frameon=False, fontsize=8, labelcolor=TEXT)
    else:
        ax.text(0.5, 0.5, "no traces in these solves:\nmade before traces were recorded;\nrerun phase3.sh "
                "with a new --tag", ha="center", va="center", color=TEXT_2, fontsize=9, transform=ax.transAxes)
    style(ax, unit, "objective / objective(theta_U)", "Per-map solves (training maps)")
    handles = {}
    for ax, split in zip(axes[1:], splits):
        recs = phase3.finetune[split]
        meds = []
        for method in ("FT-cold", "FT-U", "FT-A"):
            trs = [(rec["traces"][method], rec["traces"].get("FT-U", {}).get("f", [None])[0])
                   for rec in recs if method in rec.get("traces", {})]
            trs = [(t, base if base else t["f"][0]) for t, base in trs]
            if not trs:
                continue
            top = max(len(t["f"]) * t.get("rollouts_per_eval", 8) if axis == "rollouts" else max(t["t"])
                      for t, _ in trs)
            grid = np.linspace(0, top, 300)
            name, color, ls = PHASE3_STYLE[method]
            rows = _trace_rows([t for t, _ in trs], [b for _, b in trs], axis, grid)
            meds.append(band(ax, grid, rows, color, ls, name))
        if not any("traces" in rec for rec in recs):
            ax.text(0.5, 0.5, "no traces in this fine-tuning folder:\nmade before traces were recorded;\n"
                    "rerun phase3.sh with a new --tag", ha="center", va="center", color=TEXT_2, fontsize=9,
                    transform=ax.transAxes)
        else:
            ax.axhline(1.0, color=PHASE3_STYLE["U-0"][1], lw=1, ls=(0, (4, 3)), label="theta_U's objective (U-0)")
            top = max([1.0] + [float(np.nanmax(m)) for m in meds if np.isfinite(m).any()])
            lo, hi = ax.get_ylim()
            ax.set_ylim(lo, min(hi, top + 0.15 * (top - lo)))   # zoom on the medians; wide bands run off
        style(ax, unit, "adaptation objective / theta_U's", f"Fine-tuning on {split} ({len(recs)} maps)")
        for h, lab in zip(*ax.get_legend_handles_labels()):
            handles[lab] = h
    if cost:
        bx = axes[-1]
        names, vals = [], []
        if phase3.solves:
            names.append(f"per-map solves ({len(phase3.solves)} maps, total)")
            vals.append(sum(r["seconds"] for r in phase3.solves) / 60)
        for split in splits:
            for method in ("FT-cold", "FT-U", "FT-A"):
                secs = [rec["traces"][method]["seconds"] for rec in phase3.finetune[split]
                        if method in rec.get("traces", {}) and "seconds" in rec["traces"][method]]
                if secs:
                    names.append(f"{method}, {split} (per map)")
                    vals.append(float(np.median(secs)) / 60)
            secs = [o["seconds"] for o in phase3.oracle.get(split, {}).values() if "seconds" in o]
            if secs:
                names.append(f"oracle, {split} (per map)")
                vals.append(float(np.median(secs)) / 60)
        colors = [REFERENCE if n.startswith("per-map") or n.startswith("oracle") else
                  PHASE3_STYLE[n.split(",")[0]][1] for n in names]
        if names:
            cost_bars(bx, names, colors, [("minutes", vals, None)], unit="min")
        recorded = any(n.startswith(("FT-", "oracle")) for n in names)
        style(bx, "minutes (median per map; solves: total)",
              title="Wall-clock" if recorded else "Wall-clock (fine-tuning and oracle times\nnot recorded: "
                                                  "folders made before traces)")
    rows = fig_legend(fig, list(handles.values()), list(handles), ncol=3)
    fig.suptitle(f"{label} " + ("convergence vs rollouts" if axis == "rollouts" else "convergence vs wall-clock")
                 + ": best-so-far objective on the adaptation episodes (median over maps, band = IQR)",
                 color=TEXT, fontsize=10)
    return save(fig, path, rows + 1)


def p3_anytime(phase3, path: Path, label: str = "Exp3") -> Path:
    """Evaluation-episode metrics vs fine-tuning budget, per test split (doc Figure 5).

    The budgets are categories: each fine-tuned method is a median dot with an interquartile whisker,
    dodged sideways so the methods do not cover each other; zero-shot rules are dashed levels.
    """
    splits = list(phase3.finetune)
    fig, axes = plt.subplots(len(splits), 2, figsize=(11, 3.7 * len(splits)), squeeze=False)
    tuned = ("FT-cold", "FT-U", "FT-A")
    for i, split in enumerate(splits):
        rows = [r for rec in phase3.finetune[split] for r in rec["rows"]]
        budgets = sorted({r["budget"] for r in rows})
        x = np.arange(len(budgets))
        for j, (key, label) in enumerate((("task_loss", "evaluation task loss"),
                                          ("success_and_collision_free", "success & collision-free"))):
            ax = axes[i, j]
            for method in ("U-0", "A-0"):
                vals = [r[key] for r in rows if r["method"] == method]
                if vals:
                    name, color, ls = PHASE3_STYLE[method]
                    ax.axhline(np.median(vals), color=color, ls=ls, lw=1.4, label=f"{name} (median)")
            for k, method in enumerate(tuned):
                mr = [r for r in rows if r["method"] == method]
                if not mr:
                    continue
                name, color, _ = PHASE3_STYLE[method]
                xs = x + (k - 1) * 0.12
                stats = []
                for b in budgets:
                    v = np.asarray([r[key] for r in mr if r["budget"] == b], dtype=np.float64)
                    stats.append(np.percentile(v, [25, 50, 75]) if v.size else np.full(3, np.nan))
                lo, med, hi = np.asarray(stats).T
                ax.plot(xs, med, color=color, lw=1, alpha=0.6)
                ax.vlines(xs, lo, hi, color=color, lw=2, alpha=0.55)
                ax.plot(xs, med, ls="", marker="o", ms=7, color=color, mec=SURFACE, mew=1.5, label=name)
            orc = list(phase3.oracle.get(split, {}).values())
            if orc and key == "task_loss":
                ax.axhline(np.median([o["task_loss"] for o in orc]), color=REFERENCE, lw=1.2, ls=(0, (1, 2)),
                           label="oracle (median)")
            ax.set_xticks(x, [str(b) for b in budgets])
            ax.set_xlim(-0.5, len(budgets) - 0.5)
            style(ax, "fine-tuning budget (rollouts)" if i == len(splits) - 1 else "", label,
                  f"{split}, {len({r['map_id'] for r in rows})} maps")
    rows = fig_legend(fig, *axes[0, 0].get_legend_handles_labels(), ncol=6)
    fig.suptitle(f"{label} anytime results on the held-out evaluation episodes (dot = median over maps, "
                 "whisker = IQR)", color=TEXT, fontsize=10)
    return save(fig, path, rows)


def p3_gaps(phase3, path: Path, label: str = "") -> Path | None:
    """Delta_U vs Delta_A per test map (doc Figure 6); below the diagonal the amortized start is closer."""
    pts = []
    for split, recs in phase3.finetune.items():
        for rec in recs:
            orc = phase3.oracle.get(split, {}).get(rec["map_id"])
            zero = {r["method"]: r["task_loss"] for r in rec["rows"] if r["budget"] == 0}
            if orc and "U-0" in zero and "A-0" in zero:
                pts.append((split, zero["U-0"] - orc["task_loss"], zero["A-0"] - orc["task_loss"]))
    if not pts:
        return None
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    # splits by marker shape in gray (in Exp3, blue and orange mean the start points A and U)
    markers = [dict(marker="o", color=REFERENCE, edgecolors=SURFACE, linewidths=1),
               dict(marker="^", facecolors="none", edgecolors=REFERENCE, linewidths=1.3),
               dict(marker="s", facecolors="none", edgecolors=TEXT_2, linewidths=1.3)]
    for k, split in enumerate(dict.fromkeys(p[0] for p in pts)):
        ax.scatter([p[1] for p in pts if p[0] == split], [p[2] for p in pts if p[0] == split], s=44,
                   label=split, zorder=3, **markers[k % 3])
    vals = [v for p in pts for v in p[1:]]
    lo, hi = min(vals + [0.0]), max(vals + [0.0])
    pad = 0.05 * (hi - lo or 1.0)
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=TEXT_2, lw=0.8, ls=(0, (3, 3)), label="Delta_A = Delta_U")
    ax.axhline(0, color=GRID, lw=1)
    ax.axvline(0, color=GRID, lw=1)
    style(ax, "Delta_U = loss(theta_U) - loss(oracle)", "Delta_A = loss(g(psi)) - loss(oracle)",
          (f"{label}: p" if label else "P") + "er-map gaps to the oracle (below the diagonal: amortized start "
          "better)")
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="upper left")
    return save(fig, path)


# --------------------------------------------------------------------------- #
# Trajectories
# --------------------------------------------------------------------------- #
def trajectory_grid(panels: list[tuple[str, object, list[tuple[object, object]]]], sim, path: Path, title: str) -> Path:
    """Rows: episodes; columns: rules. panels: (row label, episode, [(rule, trajectory)])."""
    ncols = max(len(p[2]) for p in panels)
    # explicit spacing in inches (tight_layout is thrown off by obstacles drawn past the frame): row labels
    # on the left, two title lines above each panel, the suptitle on top
    width, height = 2.9 * ncols + 0.4, 3.1 * len(panels) + 0.8
    fig, axes = plt.subplots(len(panels), ncols, figsize=(width, height), squeeze=False,
                             gridspec_kw=dict(left=0.4 / width, right=1 - 0.05 / width, bottom=0.1 / height,
                                              top=1 - 0.95 / height, wspace=0.08, hspace=0.22))
    for i, (row_label, ep, items) in enumerate(panels):
        for j in range(ncols):
            ax = axes[i, j]
            if j >= len(items):
                ax.axis("off")
                continue
            rule, traj = items[j]
            counts, _ = contact_timeline(traj, ep, sim)
            x = np.asarray(traj.x)
            arrival = np.mean(np.linalg.norm(x[-1] - np.asarray(ep.goal), axis=-1) <= float(ep.goal_radius))
            draw_trajectory(ax, ep, traj, f"{rule.name}\narrival {arrival:.2f}, contacts {int(counts.sum())}")
            ax.title.set_fontsize(7.5)
            ax.title.set_color(TEXT)
            if j == 0:
                ax.text(-0.04, 0.5, row_label, transform=ax.transAxes, rotation=90, ha="right", va="center",
                        fontsize=8, color=TEXT_2)
    fig.suptitle(title, color=TEXT, fontsize=11, y=1 - 0.12 / height, va="top")
    return save(fig, path, tight=False)
