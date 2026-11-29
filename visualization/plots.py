"""Static plots: map previews, episode backgrounds and trajectory panels."""

from __future__ import annotations

import numpy as np
from matplotlib.axes import Axes
from matplotlib.patches import Circle, Rectangle

from swarm.maps import MapSpec

OBSTACLE_COLOR = "#6b6b6b"
START_COLOR = "#2a78d6"
GOAL_COLOR = "#2e9b5f"
AGENT_COLOR = "#1d3557"
INFORMED_COLOR = "#d1495b"
STALLED_COLOR = "#d1495b"


def _finish_axes(ax: Axes, lower, upper, title: str | None, pad: float = 0.3) -> Axes:
    ax.set_xlim(lower[0] - pad, upper[0] + pad)
    ax.set_ylim(lower[1] - pad, upper[1] + pad)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():   # the domain rectangle is the only border
        spine.set_visible(False)
    if title:
        ax.set_title(title, fontsize=9)
    return ax


def draw_map(
    ax: Axes,
    m: MapSpec,
    x0: np.ndarray | None = None,
    informed: np.ndarray | None = None,
    agent_radius: float = 0.05,
    title: str | None = None,
) -> Axes:
    """Draw domain, obstacles, start box, goal and (optionally) the initial swarm.

    Informed agents (if a mask is given) are drawn in a contrasting color.
    """
    lx, ly = m.lower
    ux, uy = m.upper
    ax.add_patch(Rectangle((lx, ly), ux - lx, uy - ly, fill=False, lw=1.2, ec="black"))
    w, h = m.start_hi - m.start_lo
    ax.add_patch(Rectangle(tuple(m.start_lo), w, h, fc=START_COLOR, alpha=0.15, ec=START_COLOR, lw=1))
    ax.add_patch(Circle(tuple(m.goal), m.goal_radius, fc=GOAL_COLOR, alpha=0.15, ec=GOAL_COLOR, lw=1))
    for c, r in zip(m.centers, m.radii):
        ax.add_patch(Circle(tuple(c), r, fc=OBSTACLE_COLOR, ec="none", alpha=0.85))
    if x0 is not None:
        colors = np.full(len(x0), AGENT_COLOR, dtype=object)
        if informed is not None:
            colors[np.asarray(informed, dtype=bool)] = INFORMED_COLOR
        for p, col in zip(x0, colors):
            ax.add_patch(Circle(tuple(p), agent_radius, fc=col, ec="none"))
    return _finish_axes(ax, m.lower, m.upper, title)


def draw_episode(ax: Axes, ep, title: str | None = None) -> Axes:
    """Domain, valid obstacles and goal of a (single) swarm.model.Episode."""
    lo, hi = np.asarray(ep.lower), np.asarray(ep.upper)
    ax.add_patch(Rectangle(tuple(lo), *(hi - lo), fill=False, lw=1.2, ec="black"))
    ax.add_patch(Circle(tuple(np.asarray(ep.goal)), float(ep.goal_radius),
                        fc=GOAL_COLOR, alpha=0.15, ec=GOAL_COLOR, lw=1))
    for c, r, valid in zip(np.asarray(ep.centers), np.asarray(ep.radii), np.asarray(ep.valid)):
        if valid > 0:
            ax.add_patch(Circle(tuple(c), r, fc=OBSTACLE_COLOR, ec="none", alpha=0.85))
    return _finish_axes(ax, lo, hi, title)


def draw_trajectory(ax: Axes, ep, traj, title: str | None = None) -> Axes:
    """Episode background plus every agent's path.

    Paths start at a hollow marker. Final positions are filled: dark for agents
    inside the goal, red for agents that did not arrive. When only some agents
    are informed, informed paths are drawn in the contrasting color.
    """
    draw_episode(ax, ep, title)
    x = np.asarray(traj.x)                                   # (T+1, N, 2)
    informed = np.asarray(ep.informed, dtype=bool)
    partial = not informed.all()
    for i in range(x.shape[1]):
        color = INFORMED_COLOR if (partial and informed[i]) else AGENT_COLOR
        ax.plot(x[:, i, 0], x[:, i, 1], lw=0.6, alpha=0.45, color=color)
    ax.scatter(x[0, :, 0], x[0, :, 1], s=6, facecolors="none", edgecolors=AGENT_COLOR, linewidths=0.5)
    arrived = np.linalg.norm(x[-1] - np.asarray(ep.goal), axis=-1) <= float(ep.goal_radius)
    ax.scatter(x[-1, arrived, 0], x[-1, arrived, 1], s=8, color=AGENT_COLOR, zorder=3)
    ax.scatter(x[-1, ~arrived, 0], x[-1, ~arrived, 1], s=8, color=STALLED_COLOR, zorder=3)
    return ax
