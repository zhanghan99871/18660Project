"""Figures of experiments.analyze: the generalization gap, Figure 4 (with T-Scale) and Figure 9.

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

from visualization.collect import REFERENCE  # noqa: E402
from visualization.figures import SURFACE, TEXT, TEXT_2, fig_legend, save, style  # noqa: E402

SETTING_NAMES = {"fixed_area": "fixed area", "fixed_density": "fixed density"}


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
