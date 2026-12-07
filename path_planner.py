"""
In this file, you should implement your own path planning class or function.
Within your implementation, you may call `env.is_collide()` and `env.is_outside()`
to verify whether candidate path points collide with obstacles or exceed the
environment boundaries.

You are required to write the path planning algorithm by yourself. Copying or calling
any existing path planning algorithms from others is strictly
prohibited. Please avoid using external packages beyond common Python libraries such
as `numpy`, `math`, or `scipy`. If you must use additional packages, you
must clearly explain the reason in your report.
"""

import heapq

import numpy as np


class AStarPlanner:
    """Grid A* planner for the cylinder world of ``FlightEnvironment``.

    Pipeline
    --------
    1. Discretise the space into a uniform lattice (``xy_res`` horizontally,
       ``z_res`` vertically).  A cell is blocked when its centre satisfies the
       same condition as ``env.is_collide()``: inside ``radius + margin`` of a
       cylinder axis and below that cylinder's top face.
    2. Run A* over the 26-connected lattice with the Euclidean distance as an
       admissible, consistent heuristic.
    3. Pull the resulting staircase path straight ("string pulling"): from each
       kept point jump to the farthest still visible point.  Visibility is
       checked by dense sampling; the check is vectorised over all samples so a
       single NumPy call replaces thousands of per-point Python tests.
    4. Validate the final polyline with the environment's own
       ``is_outside()`` / ``is_collide()`` primitives before returning it.

    Only ``numpy`` and the standard-library ``heapq`` are used.
    """

    # 26-connected neighbourhood (face, edge and corner neighbours)
    _OFFSETS = [(dx, dy, dz)
                for dx in (-1, 0, 1)
                for dy in (-1, 0, 1)
                for dz in (-1, 0, 1)
                if (dx, dy, dz) != (0, 0, 0)]

    def __init__(self, env, start, goal,
                 xy_res=0.2, z_res=0.5, margin=0.25,
                 sample_step=0.05, max_expand=1_500_000):
        self.env = env
        self.start = np.asarray(start, dtype=float)
        self.goal = np.asarray(goal, dtype=float)
        self.xy_res = float(xy_res)
        self.z_res = float(z_res)
        self.margin = float(margin)
        self.sample_step = float(sample_step)
        self.max_expand = int(max_expand)

        width, length, height = env.space_size
        self.width, self.length, self.height = float(width), float(length), float(height)
        self.nx = int(round(width / self.xy_res)) + 1
        self.ny = int(round(length / self.xy_res)) + 1
        self.nz = int(round(height / self.z_res)) + 1
        self.xs = np.linspace(0.0, width, self.nx)
        self.ys = np.linspace(0.0, length, self.ny)
        self.zs = np.linspace(0.0, height, self.nz)

        # cylinder table, kept as separate arrays for the vectorised tests
        cyl = np.asarray(env.cylinders, dtype=float)
        self.cx, self.cy, self.ch, self.cr = cyl[:, 0], cyl[:, 1], cyl[:, 2], cyl[:, 3]

        self.occupied = self._build_occupancy()

        # statistics, filled in by plan()
        self.expanded = 0
        self.raw_waypoints = 0

    # ------------------------------------------------------------------ #
    # lattice construction
    # ------------------------------------------------------------------ #
    def _build_occupancy(self):
        """Boolean lattice, True == blocked (vectorised over every cylinder)."""
        occ = np.zeros((self.nx, self.ny, self.nz), dtype=bool)
        gx, gy = np.meshgrid(self.xs, self.ys, indexing="ij")

        for cx, cy, h, r in zip(self.cx, self.cy, self.ch, self.cr):
            blocked_xy = np.hypot(gx - cx, gy - cy) <= (r + self.margin)
            if not blocked_xy.any():
                continue
            blocked_z = self.zs <= h + 1e-9
            occ |= blocked_xy[:, :, None] & blocked_z[None, None, :]

        return occ

    def _to_index(self, point):
        i = int(np.clip(round(point[0] / self.xy_res), 0, self.nx - 1))
        j = int(np.clip(round(point[1] / self.xy_res), 0, self.ny - 1))
        k = int(np.clip(round(point[2] / self.z_res), 0, self.nz - 1))
        return i, j, k

    def _point_blocked(self, point):
        """Single-point version of the vectorised collision test."""
        if not (0.0 <= point[2] <= self.height):
            return True
        if not (0.0 <= point[0] <= self.width and 0.0 <= point[1] <= self.length):
            return True
        inside = (point[2] <= self.ch)
        dist = np.hypot(point[0] - self.cx, point[1] - self.cy)
        return bool(np.any(inside & (dist <= self.cr + self.margin)))

    def _nearest_free(self, point):
        """Closest free lattice index to ``point``."""
        i0, j0, k0 = self._to_index(point)
        if not self.occupied[i0, j0, k0]:
            return i0, j0, k0

        best, best_d = None, np.inf
        # ring search in the horizontal plane (obstacles are vertical columns)
        for radius in range(1, max(self.nx, self.ny)):
            found = False
            for i in range(max(0, i0 - radius), min(self.nx, i0 + radius + 1)):
                for j in range(max(0, j0 - radius), min(self.ny, j0 + radius + 1)):
                    if max(abs(i - i0), abs(j - j0)) != radius:
                        continue
                    for k in range(self.nz):
                        if self.occupied[i, j, k]:
                            continue
                        d = ((self.xs[i] - point[0]) ** 2 +
                             (self.ys[j] - point[1]) ** 2 +
                             (self.zs[k] - point[2]) ** 2) ** 0.5
                        if d < best_d:
                            best, best_d, found = (i, j, k), d, True
            if found:
                return best
        raise RuntimeError("no free lattice cell near the requested point "
                           "(start/goal is buried inside an obstacle)")

    # ------------------------------------------------------------------ #
    # search
    # ------------------------------------------------------------------ #
    def plan(self):
        """Run A* and return an ``N x 3`` collision-free path array."""
        for name, point in (("start", self.start), ("goal", self.goal)):
            if self._point_blocked(point):
                raise RuntimeError(
                    f"{name} point {np.round(point, 3)} lies inside the safety "
                    f"margin of a cylinder: this instance has no feasible "
                    f"collision-free path (redraw the obstacle field)")

        s = self._nearest_free(self.start)
        g = self._nearest_free(self.goal)

        ny, nz = self.ny, self.nz
        nx, nz_ny = self.nx, self.nz * self.ny

        def flat(i, j, k):
            return (i * ny + j) * nz + k

        s_idx = flat(*s)
        g_idx = flat(*g)

        n_nodes = nx * ny * nz
        g_cost = np.full(n_nodes, np.inf, dtype=float)
        came = np.full(n_nodes, -1, dtype=np.int32)
        closed = np.zeros(n_nodes, dtype=bool)

        step_cost = [float(np.sqrt((dx * self.xy_res) ** 2 +
                                   (dy * self.xy_res) ** 2 +
                                   (dz * self.z_res) ** 2))
                     for dx, dy, dz in self._OFFSETS]

        gx, gy, gz = self.goal
        xs, ys, zs = self.xs, self.ys, self.zs
        occupied = self.occupied

        def heuristic(i, j, k):
            return ((xs[i] - gx) ** 2 + (ys[j] - gy) ** 2 + (zs[k] - gz) ** 2) ** 0.5

        g_cost[s_idx] = 0.0
        heap = [(heuristic(*s), 0.0, s_idx)]
        expanded = 0
        reached = False

        while heap:
            _, gc, cur = heapq.heappop(heap)
            if closed[cur]:
                continue
            if cur == g_idx:
                reached = True
                break
            closed[cur] = True
            expanded += 1
            if expanded > self.max_expand:
                break

            k = cur % nz
            rest = cur // nz
            j = rest % ny
            i = rest // ny

            for (dx, dy, dz), cost in zip(self._OFFSETS, step_cost):
                ni = i + dx
                nj = j + dy
                nk = k + dz
                if (ni < 0 or nj < 0 or nk < 0
                        or ni >= nx or nj >= ny or nk >= nz):
                    continue
                if occupied[ni, nj, nk]:
                    continue
                n_idx = (ni * ny + nj) * nz + nk
                if closed[n_idx]:
                    continue
                ng = gc + cost
                if ng < g_cost[n_idx]:
                    g_cost[n_idx] = ng
                    came[n_idx] = cur
                    heapq.heappush(heap, (ng + heuristic(ni, nj, nk), ng, n_idx))

        self.expanded = expanded
        if not reached:
            raise RuntimeError("A* failed to reach the goal within the expansion limit")

        # ---- reconstruct the lattice path ------------------------------ #
        nodes = []
        cur = g_idx
        while cur != -1:
            k = cur % nz
            rest = cur // nz
            nodes.append((rest // ny, rest % ny, k))
            cur = int(came[cur])
        nodes.reverse()
        self.raw_waypoints = len(nodes)

        raw = np.array([(xs[i], ys[j], zs[k]) for i, j, k in nodes], dtype=float)
        raw[0] = self.start          # snap the ends onto the exact points
        raw[-1] = self.goal

        path = self._shortcut(raw)
        path = self._redistribute_height(path)
        self._validate(path)
        return path

    # ------------------------------------------------------------------ #
    # post-processing
    # ------------------------------------------------------------------ #
    def _redistribute_height(self, path):
        """Spread the vertical gain evenly along the route.

        A* is free to spend its climb wherever it likes (all cylinders in this
        world reach the ceiling, so the height is irrelevant for feasibility),
        which produces an unnatural step in z.  Re-assigning z as a linear
        function of the travelled arc length gives a monotone climb from the
        start height to the goal height.  The result is only accepted if every
        segment of the new polyline is still collision free, so shorter
        cylinders are handled correctly.
        """
        if len(path) < 3:
            return path

        seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
        s = np.concatenate(([0.0], np.cumsum(seg)))
        if s[-1] <= 0:
            return path
        frac = s / s[-1]

        candidate = path.copy()
        candidate[:, 2] = self.start[2] + (self.goal[2] - self.start[2]) * frac

        for a, b in zip(candidate[:-1], candidate[1:]):
            if not self._segment_free(a, b):
                return path
        return candidate

    # ------------------------------------------------------------------ #
    # line-of-sight shortcutting
    # ------------------------------------------------------------------ #
    def _segment_free(self, a, b, margin=None):
        """True if the straight segment ``a -> b`` is inside the free space.

        The collision test is the vectorised form of ``env.is_collide()`` with
        the same safety margin, evaluated for every sample at once.  ``margin``
        defaults to the planning margin; the final acceptance test passes the
        margin required by the course (the ``epsilon`` of ``is_collide``).
        """
        if margin is None:
            margin = self.margin
        dist = float(np.sqrt(np.sum((b - a) ** 2)))
        n = max(2, int(np.ceil(dist / self.sample_step)) + 1)
        pts = a + (b - a) * np.linspace(0.0, 1.0, n)[:, None]

        # environment boundary, same rule as env.is_outside()
        if (pts[:, 0].min() < 0 or pts[:, 0].max() > self.width or
                pts[:, 1].min() < 0 or pts[:, 1].max() > self.length or
                pts[:, 2].min() < 0 or pts[:, 2].max() > self.height):
            return False

        px = pts[:, 0][:, None]
        py = pts[:, 1][:, None]
        pz = pts[:, 2][:, None]
        within_height = (pz >= 0.0) & (pz <= self.ch[None, :])
        near_axis = np.hypot(px - self.cx[None, :], py - self.cy[None, :]) <= (self.cr + margin)[None, :]
        return not bool(np.any(within_height & near_axis))

    def _shortcut(self, points):
        """Greedy string pulling: link each point to the farthest visible one."""
        pts = np.asarray(points, dtype=float)
        n = len(pts)
        kept = [pts[0]]
        i = 0
        while i < n - 1:
            j = n - 1
            while j > i + 1:
                if self._segment_free(pts[i], pts[j]):
                    break
                j -= 1
            kept.append(pts[j])
            i = j
        return np.array(kept)

    def _validate(self, path, step=0.2, margin=0.2):
        """Final acceptance test against the margin required by the course."""
        for a, b in zip(path[:-1], path[1:]):
            if not self._segment_free(a, b, margin=margin):
                raise RuntimeError("returned path is not collision free")

            dist = float(np.sqrt(np.sum((b - a) ** 2)))
            n = max(2, int(np.ceil(dist / step)) + 1)
            for t in np.linspace(0.0, 1.0, n):
                p = a + (b - a) * t
                if self.env.is_outside(p) or self.env.is_collide(p):
                    raise RuntimeError(
                        f"returned path collides near {np.round(p, 3)}")
