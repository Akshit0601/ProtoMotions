"""Top-down plot of the path the robot walks, saved as one PNG.

Used by metatron_waypoints_masked.py (``parts.trace``). It records the torso
XY and heading of the active env every step and draws:

  - the walked path, coloured by time, with heading arrows at a fixed interval
  - the waypoints (numbered, with their arrival radius; filled once reached)
  - the scene boxes, if any (shaded by height)
  - the start, and red crosses where get-up recovery was active

Coordinates are relative to the spawn point (+x = the robot's facing at
spawn), which is also the frame of ``path.frame="robot"`` waypoints and scene
boxes. The file is rewritten every ``save_every_seconds``, when the last
waypoint is reached and on close, so it is complete however the run ends.
A reset (or the N key) starts a new trace.
"""

from __future__ import annotations

import logging
import math
import os
from typing import List, Optional, Sequence, Tuple

log = logging.getLogger("path_tracer")


class PathTracer:
    def __init__(self, output: str, dt: float, save_every: float, arrow_every: float,
                 boxes: Sequence[Tuple[float, float, float, float, float]] = ()):
        self.output = output
        self.dt = dt
        self.save_every = max(1, round(save_every / dt))
        self.arrow_every = max(1, round(arrow_every / dt))
        self.boxes = list(boxes)
        self.origin = (0.0, 0.0)
        self.waypoints: List[Tuple[float, float]] = []
        self.arrive_radius = 0.0
        self._clear()

    def _clear(self):
        self.xy: List[Tuple[float, float]] = []
        self.heading: List[float] = []
        self.recovering: List[bool] = []
        self.reached = 0
        self.finished = False
        self._saved_finished = False

    def start(self, origin, waypoints, arrive_radius):
        """New trace: ``origin`` world XY of the frame, ``waypoints`` world XY."""
        if self.xy:
            self.save()  # keep the previous episode's plot until overwritten
        self._clear()
        self.origin = (float(origin[0]), float(origin[1]))
        self.waypoints = [(float(x) - self.origin[0], float(y) - self.origin[1]) for x, y in waypoints]
        self.arrive_radius = float(arrive_radius)

    def add(self, xy, heading, recovering, reached, finished):
        """``reached``: how many waypoints have been reached so far."""
        self.xy.append((float(xy[0]) - self.origin[0], float(xy[1]) - self.origin[1]))
        self.heading.append(float(heading))
        self.recovering.append(bool(recovering))
        self.reached = int(reached)
        self.finished = bool(finished)
        if len(self.xy) % self.save_every == 0:
            self.save()
        elif self.finished and not self._saved_finished:
            self._saved_finished = True
            self.save()

    # ------------------------------------------------------------ plotting

    def _summary(self) -> str:
        steps = len(self.xy)
        length = sum(math.dist(a, b) for a, b in zip(self.xy, self.xy[1:]))
        duration = steps * self.dt
        falls = sum(1 for a, b in zip([False] + self.recovering, self.recovering) if b and not a)
        return (
            f"{duration:.1f} s, waypoints reached {self.reached}/{len(self.waypoints)}"
            f"{' (done)' if self.finished else ''}, walked {length:.1f} m, "
            f"mean speed {length / max(duration, 1e-9):.2f} m/s, get-ups {falls}"
        )

    def save(self, path: Optional[str] = None) -> None:
        if not self.xy:
            return
        path = path or self.output
        try:
            self._draw(path)
        except Exception as error:  # a plot must never stop the run
            log.warning("[trace] could not save %s: %s", path, error)

    def _draw(self, path: str) -> None:
        import numpy as np
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.collections import LineCollection
        from matplotlib.figure import Figure
        from matplotlib.patches import Circle, Rectangle

        xy = np.asarray(self.xy)
        time = np.arange(len(xy)) * self.dt
        fig = Figure(figsize=(9, 9), dpi=120)
        FigureCanvasAgg(fig)
        ax = fig.add_subplot(1, 1, 1)

        # Boxes, shaded by height.
        if self.boxes:
            heights = [b[4] for b in self.boxes]
            low, high = min(heights), max(heights)
            for i, (x, y, w, d, h) in enumerate(self.boxes):
                t = 0.0 if high <= low else (h - low) / (high - low)
                ax.add_patch(Rectangle((x - w / 2, y - d / 2), w, d,
                                       facecolor=(0.55 + 0.3 * (1 - t), 0.45 + 0.3 * (1 - t), 0.35),
                                       edgecolor="saddlebrown", linewidth=0.8, zorder=1))
                ax.text(x, y, f"{h:.1f}", ha="center", va="center", fontsize=6, zorder=2)

        # Planned path through the waypoints.
        if self.waypoints:
            plan = np.asarray([(0.0, 0.0)] + self.waypoints)
            ax.plot(plan[:, 0], plan[:, 1], "--", color="0.6", linewidth=1, zorder=2,
                    label="planned path")
            for i, (x, y) in enumerate(self.waypoints, start=1):
                done = i <= self.reached
                ax.add_patch(Circle((x, y), self.arrive_radius, fill=False, linestyle=":",
                                    edgecolor="tab:blue", zorder=3))
                ax.plot(x, y, "o", markersize=9, zorder=4, markeredgecolor="tab:blue",
                        markerfacecolor="tab:blue" if done else "white")
                ax.annotate(str(i), (x, y), textcoords="offset points", xytext=(7, 7),
                            fontsize=9, color="tab:blue", zorder=5)

        # Walked path, coloured by time.
        if len(xy) > 1:
            segments = np.stack([xy[:-1], xy[1:]], axis=1)
            line = LineCollection(segments, cmap="viridis", linewidth=2.6, zorder=6)
            line.set_array(time[:-1])
            ax.add_collection(line)
            fig.colorbar(line, ax=ax, fraction=0.035, pad=0.02, label="time (s)")

        # Heading arrows.
        idx = np.arange(0, len(xy), self.arrow_every)
        heading = np.asarray(self.heading)[idx]
        ax.quiver(xy[idx, 0], xy[idx, 1], np.cos(heading), np.sin(heading),
                  angles="xy", scale_units="xy", scale=3.0, width=0.0025,
                  headwidth=4, color="0.25", alpha=0.6, zorder=5)

        recovering = np.asarray(self.recovering)
        if recovering.any():
            ax.plot(xy[recovering, 0], xy[recovering, 1], "x", color="red", markersize=4,
                    zorder=8, label="get-up recovery")
        ax.plot(0, 0, "s", color="black", markersize=8, zorder=9, label="start")
        ax.plot(*xy[-1], "*", color="crimson", markersize=13, zorder=9, label="now / end")

        ax.set_aspect("equal", adjustable="datalim")
        ax.autoscale_view()
        ax.grid(True, linewidth=0.4, alpha=0.6)
        ax.set_xlabel("x (m, forward at spawn)")
        ax.set_ylabel("y (m, left at spawn)")
        ax.set_title("G1 path trace\n" + self._summary(), fontsize=10)
        ax.legend(loc="best", fontsize=8)
        directory = os.path.dirname(os.path.abspath(path))
        os.makedirs(directory, exist_ok=True)
        fig.savefig(path, bbox_inches="tight")
