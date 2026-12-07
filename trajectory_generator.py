"""
In this file, you should implement your trajectory generation class or function.
Your method must generate a smooth 3-axis trajectory (x(t), y(t), z(t)) that
passes through all the previously computed path points. A positional deviation
up to 0.1 m from each path point is allowed.

You should output the generated trajectory and visualize it. The figure must
contain three subplots showing x, y, and z, respectively, with time t (in seconds)
as the horizontal axis. Additionally, you must plot the original discrete path
points on the same figure for comparison.

You are expected to write the implementation yourself. Do NOT copy or reuse any
existing trajectory generation code from others. Avoid using external packages
beyond general scientific libraries such as numpy, math, or scipy. If you decide
to use additional packages, you must clearly explain the reason in your report.
"""

from math import ceil

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import splev, splprep


class TrajectoryGenerator:
    """Smoothing spline trajectory through the planned waypoints.

    Time allocation
    ---------------
    Every waypoint receives a time stamp proportional to the travelled arc
    length divided by the nominal cruise speed ``v_ref``, with a lower bound on
    the per-segment duration.  A constant-speed profile keeps the motion easy to
    read on the x/y/z plots.

    Curve fitting
    -------------
    The waypoints are first densified (extra knots every ``densify`` metres) and
    then fitted with a cubic B-spline (``scipy.interpolate.splprep``).  The
    smoothing factor ``s`` is chosen automatically: the largest value is used for
    which

      1. the distance from every original path point to the trajectory stays
         below ``max_deviation`` (the assignment allows 0.1 m, 0.05 m is used
         for margin), and
      2. the trajectory does not enter any obstacle.

    A larger ``s`` rounds the polyline corners, which removes the acceleration
    spikes of an interpolating spline without leaving the collision-free
    corridor.  When no smoothing is acceptable the fit degrades gracefully to a
    pure interpolating spline (``s = 0``).
    """

    # tried from the smoothest to the stiffest
    SMOOTHING_CANDIDATES = (3e-2, 1e-2, 5e-3, 1e-3, 1e-4, 0.0)

    def __init__(self, path, v_ref=2.0, dt=0.01, min_seg_time=0.25,
                 densify=0.5, env=None, max_deviation=0.05):
        self.path = np.asarray(path, dtype=float)
        if self.path.ndim != 2 or self.path.shape[1] != 3 or len(self.path) < 2:
            raise ValueError("path must be an N x 3 array with N >= 2")
        self.v_ref = float(v_ref)
        self.dt = float(dt)
        self.min_seg_time = float(min_seg_time)
        self.densify = float(densify)
        self.env = env
        self.max_deviation = float(max_deviation)

        self.knots = self._densify(self.path, self.densify)
        self.t_knots = self._allocate_time(self.knots)

        self.s = None       # accepted smoothing factor
        self.spacing = None  # accepted knot spacing
        self.feasible = True  # False only if no collision-free fit was found
        self.t = None       # (M,) sample times
        self.pos = None     # (M, 3) positions
        self.vel = None     # (M, 3) velocities
        self.acc = None     # (M, 3) accelerations

    # ------------------------------------------------------------------ #
    @staticmethod
    def _densify(path, spacing):
        """Keep every original waypoint and add knots at most ``spacing`` apart."""
        if spacing is None or spacing <= 0:
            return path.copy()
        out = [path[0]]
        for a, b in zip(path[:-1], path[1:]):
            seg = float(np.linalg.norm(b - a))
            if seg <= spacing:
                out.append(b)
                continue
            n = int(ceil(seg / spacing))
            for i in range(1, n):
                out.append(a + (b - a) * (i / n))
            out.append(b)
        return np.array(out)

    def _allocate_time(self, knots):
        """Time stamp of every knot, derived from the *original* waypoints.

        The minimum-duration rule must be applied to the planned waypoints, not
        to the artificial knots added by :meth:`_densify`; otherwise tightening
        the knot spacing would stretch the whole trajectory in time.  The knots
        lie on the waypoint polyline, so their time stamps follow from the arc
        length by linear interpolation.
        """
        seg_path = np.linalg.norm(np.diff(self.path, axis=0), axis=1)
        s_path = np.concatenate(([0.0], np.cumsum(seg_path)))
        t_path = np.concatenate(([0.0], np.cumsum(np.maximum(seg_path / self.v_ref,
                                                             self.min_seg_time))))

        seg_knots = np.linalg.norm(np.diff(knots, axis=0), axis=1)
        s_knots = np.concatenate(([0.0], np.cumsum(seg_knots)))
        s_path = np.maximum.accumulate(s_path)          # guard zero-length steps
        return np.interp(s_knots, s_path, t_path)

    # ------------------------------------------------------------------ #
    def _fit(self, s):
        """Evaluate the B-spline of smoothing factor ``s`` at the sample times."""
        u_knots = self.t_knots / self.t_knots[-1]
        degree = min(3, len(self.knots) - 1)
        tck, _ = splprep([self.knots[:, 0], self.knots[:, 1], self.knots[:, 2]],
                         u=u_knots, s=s, k=degree)
        return np.column_stack(splev(self.t / self.t_knots[-1], tck))

    def _clip(self, pos):
        """Keep the samples inside the flight box (the spline may undershoot)."""
        if self.env is None:
            return pos
        width, length, height = self.env.space_size
        return np.clip(pos, [0.0, 0.0, 0.0], [width, length, height])

    def _deviation(self, pos):
        """Maximum distance from an original path point to the trajectory."""
        worst = 0.0
        for p in self.path:
            d = np.min(np.linalg.norm(pos - p, axis=1))
            worst = max(worst, float(d))
        return worst

    def _collides(self, pos, step=0.05):
        if self.env is None:
            return False
        stride = max(1, int(step / self.dt))
        for p in pos[::stride]:
            if self.env.is_outside(p) or self.env.is_collide(p):
                return True
        return False

    # ------------------------------------------------------------------ #
    def generate(self):
        """Fit the trajectory; returns ``(t, pos)`` and stores vel/acc too.

        Two nested search loops are used.  The outer one refines the knot
        spacing: when the polyline has a very sharp corner, a coarse knot set
        lets the spline cut the corner into an obstacle, and halving the spacing
        makes the curve hug the (already collision-free) polyline.  The inner
        one picks the smoothest factor that stays inside the deviation budget.
        """
        accepted = None
        for factor in (1.0, 0.5, 0.25, 0.12):
            spacing = self.densify * factor
            self.knots = self._densify(self.path, spacing)
            self.t_knots = self._allocate_time(self.knots)

            t_end = float(self.t_knots[-1])
            n = max(2, int(round(t_end / self.dt)) + 1)
            self.t = np.linspace(0.0, t_end, n)

            for s in self.SMOOTHING_CANDIDATES:
                pos = self._clip(self._fit(s))
                if self._deviation(pos) > self.max_deviation:
                    continue
                if self._collides(pos):
                    continue
                accepted = (pos, s, spacing)
                break
            if accepted is not None:
                break

        if accepted is None:
            # Last resort: interpolate the finest knot set and report it as is.
            self.feasible = False
            spacing = self.densify * 0.12
            self.knots = self._densify(self.path, spacing)
            self.t_knots = self._allocate_time(self.knots)
            t_end = float(self.t_knots[-1])
            self.t = np.linspace(0.0, t_end, max(2, int(round(t_end / self.dt)) + 1))
            accepted = (self._clip(self._fit(0.0)), 0.0, spacing)

        self.pos, self.s, self.spacing = accepted
        self.vel = np.gradient(self.pos, self.t, axis=0)
        self.acc = np.gradient(self.vel, self.t, axis=0)
        return self.t, self.pos

    # ------------------------------------------------------------------ #
    def path_indices(self):
        """Sample index closest to every *original* path point (for plotting)."""
        return [int(np.argmin(np.linalg.norm(self.pos - p, axis=1)))
                for p in self.path]

    def stats(self):
        """Summary numbers used in the report."""
        if self.pos is None:
            self.generate()
        speed = np.linalg.norm(self.vel, axis=1)
        acc = np.linalg.norm(self.acc, axis=1)
        return {
            "duration": float(self.t[-1]),
            "max_speed": float(speed.max()),
            "max_acceleration": float(acc.max()),
            "max_deviation": self._deviation(self.pos),
            "smoothing": self.s,
        }

    def check_collision(self, env, step=0.05):
        """Count colliding samples, using the environment's own test."""
        stride = max(1, int(step / self.dt))
        return sum(1 for p in self.pos[::stride]
                   if env.is_outside(p) or env.is_collide(p))

    # ------------------------------------------------------------------ #
    def plot(self, ax=None):
        """Three subplots x(t), y(t), z(t) with the discrete waypoints marked."""
        if self.pos is None:
            self.generate()

        own_figure = ax is None
        if own_figure:
            fig, ax = plt.subplots(3, 1, figsize=(9, 8), sharex=True)

        idx = self.path_indices()
        labels = ("x", "y", "z")
        colors = ("tab:blue", "tab:orange", "tab:green")

        for k in range(3):
            ax[k].plot(self.t, self.pos[:, k], color=colors[k], lw=1.8,
                       label=f"{labels[k]}(t)")
            ax[k].plot(self.t[idx], self.path[:, k], "x", color="crimson",
                       ms=9, mew=2.0, label="path points")
            ax[k].set_ylabel(f"{labels[k]} [m]")
            ax[k].grid(alpha=0.3)
            ax[k].legend(loc="best", fontsize=9)

        ax[-1].set_xlabel("t [s]")
        if own_figure:
            fig.suptitle("Generated trajectory (smoothing spline through path points)")
            fig.tight_layout()
        return ax


def generate_trajectory(path, v_ref=2.0, dt=0.01, env=None):
    """Convenience wrapper: fit the trajectory and return the generator object."""
    gen = TrajectoryGenerator(path, v_ref=v_ref, dt=dt, env=env)
    gen.generate()
    return gen
