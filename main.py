import os
import sys
import time

import matplotlib.pyplot as plt
import numpy as np

from flight_environment import FlightEnvironment
from path_planner import AStarPlanner
from trajectory_generator import TrajectoryGenerator

# Fixed seed: identical obstacle field on every run, so results are reproducible
# (and the figures in the report can be regenerated at any time).
SEED = 9
N_OBSTACLES = 100
np.random.seed(SEED)

env = FlightEnvironment(N_OBSTACLES)
start = (1, 2, 0)
goal = (18, 18, 3)

# The start and the goal are fixed, while the cylinders are drawn at random: on a
# few seeds one of the two end points ends up inside a cylinder (or inside the
# planner's safety margin), in which case the problem has no feasible solution at
# all.  Redraw the field in that case so the program always runs on a well-posed
# instance.
MARGIN = 0.25


def _buried(point, margin=MARGIN):
    for cx, cy, h, r in env.cylinders:
        if 0.0 <= point[2] <= h and np.hypot(point[0] - cx, point[1] - cy) <= r + margin:
            return True
    return False


attempt = 0
while attempt < 200 and (_buried(start) or _buried(goal)):
    attempt += 1
    np.random.seed(SEED + attempt)
    env = FlightEnvironment(N_OBSTACLES)
if attempt:
    print(f"[env]   seed {SEED} buried an end point, switched to seed {SEED + attempt}")

# --------------------------------------------------------------------------------------------------- #
# Call your path planning algorithm here.
# The planner should return a collision-free path and store it in the variable `path`.
# `path` must be an N×3 numpy array, where:
#   - column 1 contains the x-coordinates of all path points
#   - column 2 contains the y-coordinates of all path points
#   - column 3 contains the z-coordinates of all path points
# This `path` array will be provided to the `env` object for visualization.

t_start = time.perf_counter()
planner = AStarPlanner(env, start, goal, xy_res=0.25, z_res=1.0, margin=MARGIN)
path = planner.plan()
plan_time = time.perf_counter() - t_start

seg_len = np.linalg.norm(np.diff(path, axis=0), axis=1)
print(f"[path]  waypoints = {len(path)}  "
      f"(raw grid nodes {planner.raw_waypoints}, expanded {planner.expanded})")
print(f"[path]  length = {seg_len.sum():.2f} m, planning time = {plan_time * 1000:.1f} ms")
print(f"[path]  start = {np.round(path[0], 3)}, goal = {np.round(path[-1], 3)}")

# --------------------------------------------------------------------------------------------------- #

# Optional: run `python main.py --save` to also write every figure as a PNG into
# ./figures (handy for the written report).
#
# The two figures are shown together at the very end instead of one after the
# other: `env.plot_cylinders()` calls `plt.show()` internally, which would block
# until the first window is closed.  The call is therefore deferred.
SAVE_FIGURES = "--save" in sys.argv
FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
_original_show = plt.show


def _defer_show(*args, **kwargs):
    if SAVE_FIGURES:
        os.makedirs(FIG_DIR, exist_ok=True)
        for number in plt.get_fignums():
            plt.figure(number).savefig(
                os.path.join(FIG_DIR, f"figure_{number}.png"), dpi=150)


plt.show = _defer_show

env.plot_cylinders(path)


# --------------------------------------------------------------------------------------------------- #
#   Call your trajectory planning algorithm here. The algorithm should
#   generate a smooth trajectory that passes through all the previously
#   planned path points.
#
#   After generating the trajectory, plot it in a new figure.
#   The figure should contain three subplots showing the time histories of
#   x, y, and z respectively, where the horizontal axis represents time (in seconds).
#
#   Additionally, you must also plot the previously planned discrete path
#   points on the same figure to clearly show how the continuous trajectory
#   follows these path points.

t_start = time.perf_counter()
generator = TrajectoryGenerator(path, v_ref=2.0, dt=0.01, densify=0.5, env=env)
t, traj = generator.generate()
gen_time = time.perf_counter() - t_start

stats = generator.stats()
print(f"[traj]  duration = {stats['duration']:.2f} s, "
      f"samples = {len(t)}, generation time = {gen_time * 1000:.1f} ms, "
      f"smoothing s = {stats['smoothing']:g}")
print(f"[traj]  max speed = {stats['max_speed']:.2f} m/s, "
      f"max accel = {stats['max_acceleration']:.2f} m/s^2, "
      f"max deviation from path points = {stats['max_deviation']:.4f} m")
print(f"[traj]  trajectory samples in collision: {generator.check_collision(env)}")

fig2, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
generator.plot(axes)
fig2.suptitle("Generated trajectory (smoothing spline through the planned path points)")
fig2.tight_layout()

# Both windows appear now (the deferred calls above only saved the PNGs).
plt.show()
_original_show()

# --------------------------------------------------------------------------------------------------- #


# You must manage this entire project using Git.
# When submitting your assignment, upload the project to a code-hosting platform
# such as GitHub or GitLab. The repository must be accessible and directly cloneable.
#
# After cloning, running `python3 main.py` in the project root directory
# should successfully execute your program and display:
#   1) the 3D path visualization, and
#   2) the trajectory plot.
#
# You must also include the link to your GitHub/GitLab repository in your written report.
