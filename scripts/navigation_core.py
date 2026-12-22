"""ROS-independent clearance-aware routing and planar covariance estimation."""
import heapq
import math
import numpy as np


def angle(a):
    return math.atan2(math.sin(a), math.cos(a))


def line_cells(a, b):
    """Supercover traversal: include both side cells at diagonal corner crossings."""
    x, y = a
    dx, dy = b[0] - x, b[1] - y
    nx, ny = abs(dx), abs(dy)
    sx, sy = (1 if dx > 0 else -1), (1 if dy > 0 else -1)
    ix = iy = 0
    yield x, y
    while ix < nx or iy < ny:
        lhs, rhs = (1 + 2 * ix) * ny, (1 + 2 * iy) * nx
        if lhs == rhs:
            yield x + sx, y
            yield x, y + sy
            x, y, ix, iy = x + sx, y + sy, ix + 1, iy + 1
        elif lhs < rhs:
            x, ix = x + sx, ix + 1
        else:
            y, iy = y + sy, iy + 1
        yield x, y


def cell_weight(cost):
    # Global planning may consider unexplored space; local execution must observe it.
    return 3.5 if cost < 0 else 1.0 + 3.0 * (cost / 94.0) ** 2


def line_cost(grid, a, b, allow_unknown=True):
    weights = []
    h, w = grid.shape
    for x, y in line_cells(a, b):
        if not (0 <= x < w and 0 <= y < h):
            return math.inf
        c = int(grid[y, x])
        if c >= 95 or (c < 0 and not allow_unknown):
            return math.inf
        weights.append(cell_weight(c))
    return math.hypot(b[0] - a[0], b[1] - a[1]) * sum(weights) / len(weights)


def _fast_line_cost(w_arr, blocked, h, w, a, b):
    """Fast line cost on precomputed weight/blocked tables, aborting on first blocked cell."""
    total_w = 0.0
    count = 0
    for x, y in line_cells(a, b):
        if not (0 <= x < w and 0 <= y < h) or blocked[y][x]:
            return math.inf
        total_w += w_arr[y][x]
        count += 1
    return math.hypot(b[0] - a[0], b[1] - a[1]) * total_w / count


def plan_route(grid, res, start, goal, unknown_weight=40.0, steering_weight=0.35):
    """Weighted-cost A* (distance + terrain + lunar steering penalty) + corner-safe string pulling.

    Combines clearance weighting with the steering-change penalty from
    `lucasnaury/lunar-navigation` (`|dtheta|/pi`), producing straighter, smoother,
    faster trajectories around craters and rocks with fewer zigzags in loose sand.
    Unexplored cells (``-1``) carry a high ``unknown_weight`` so the search only
    enters them when no observed corridor exists.
    """
    grid_arr = np.asarray(grid)
    h, w = grid_arr.shape
    s = (math.floor(start[0] / res), math.floor(start[1] / res))
    g = (math.floor(goal[0] / res), math.floor(goal[1] / res))
    for x, y in (s, g):
        if not (0 <= x < w and 0 <= y < h) or grid_arr[y, x] >= 95:
            return []
    blocked = (grid_arr >= 95).tolist()
    unknown_weight = max(1.0, float(unknown_weight))
    sw = max(0.0, float(steering_weight))
    w_arr = np.where(grid_arr < 0, unknown_weight, 1.0 + 5.0 * (np.clip(grid_arr, 0, 94).astype(np.float64) / 94.0) ** 2).tolist()
    gx, gy = g
    sqrt2 = math.sqrt(2.0)
    inv_pi = 1.0 / math.pi
    cardinals = ((1, 0), (-1, 0), (0, 1), (0, -1))
    diagonals = ((1, 1), (1, -1), (-1, 1), (-1, -1))

    q = [(math.hypot(s[0] - gx, s[1] - gy), 0.0, s)]
    dist, parent = {s: 0.0}, {s: None}
    while q:
        _, d, p = heapq.heappop(q)
        if d > dist[p] + 1e-9:
            continue
        if p == g:
            break
        px, py = p
        wp = w_arr[py][px]
        row_b = blocked[py]
        row_w = w_arr[py]
        pp = parent[p]
        prev_ang = math.atan2(py - pp[1], px - pp[0]) if pp is not None else None
        for dx, dy in cardinals:
            nx, ny = px + dx, py + dy
            if 0 <= nx < w and 0 <= ny < h and not blocked[ny][nx]:
                steer_pen = (sw * abs(angle(math.atan2(dy, dx) - prev_ang)) * inv_pi) if prev_ang is not None else 0.0
                nd = d + 0.5 * (wp + w_arr[ny][nx]) + steer_pen
                n = (nx, ny)
                if nd < dist.get(n, math.inf):
                    dist[n], parent[n] = nd, p
                    heapq.heappush(q, (nd + math.hypot(nx - gx, ny - gy), nd, n))
        for dx, dy in diagonals:
            nx, ny = px + dx, py + dy
            if 0 <= nx < w and 0 <= ny < h:
                row_nb = blocked[ny]
                if not row_nb[nx] and not row_b[nx] and not row_nb[px]:
                    steer_pen = (sw * abs(angle(math.atan2(dy, dx) - prev_ang)) * inv_pi) if prev_ang is not None else 0.0
                    nd = d + 0.25 * sqrt2 * (wp + row_w[nx] + w_arr[ny][px] + w_arr[ny][nx]) + steer_pen
                    n = (nx, ny)
                    if nd < dist.get(n, math.inf):
                        dist[n], parent[n] = nd, p
                        heapq.heappush(q, (nd + math.hypot(nx - gx, ny - gy), nd, n))
    if g not in parent:
        return []
    cells, p = [], g
    while p is not None:
        cells.append(p)
        p = parent[p]
    cells.reverse()
    cumulative = [0.0]
    for a, b in zip(cells, cells[1:]):
        cumulative.append(cumulative[-1] + _fast_line_cost(w_arr, blocked, h, w, a, b))
    smooth, i = [cells[0]], 0
    while i < len(cells) - 1:
        j = len(cells) - 1
        ci = cells[i]
        base_c = cumulative[i]
        while j > i + 1:
            if _fast_line_cost(w_arr, blocked, h, w, ci, cells[j]) <= (cumulative[j] - base_c) * 1.01:
                break
            j -= 1
        smooth.append(cells[j])
        i = j
    return [((x + .5) * res, (y + .5) * res) for x, y in smooth]


def find_best_frontier(grid, res, rover_xy, goal_xy, max_free_cost=70):
    """Vectorized goal-directed frontier selector (from Autonomous-Explorer-and-Mapper).

    Returns world (x, y) of the best observed-free cell adjacent to unknown space (-1),
    biased toward `goal_xy`, or None when no safe frontier exists.
    """
    arr = np.asarray(grid)
    h, w = arr.shape
    if h < 3 or w < 3:
        return None
    free = (arr >= 0) & (arr <= max_free_cost)
    unk = arr < 0
    adj_unk = np.zeros((h, w), dtype=bool)
    adj_unk[1:-1, 1:-1] = (
        unk[:-2, 1:-1] | unk[2:, 1:-1] | unk[1:-1, :-2] | unk[1:-1, 2:]
        | unk[:-2, :-2] | unk[:-2, 2:] | unk[2:, :-2] | unk[2:, 2:]
    )
    fy, fx = np.nonzero(free & adj_unk)
    if fy.size == 0:
        return None
    wx = (fx + 0.5) * res
    wy = (fy + 0.5) * res
    rx, ry = rover_xy
    gx, gy = goal_xy
    d_rover = np.hypot(wx - rx, wy - ry)
    keep = d_rover >= 0.45
    if not np.any(keep):
        return None
    wx, wy, d_rover = wx[keep], wy[keep], d_rover[keep]
    d_goal = np.hypot(wx - gx, wy - gy)
    costs = arr[fy[keep], fx[keep]].astype(np.float64)
    score = d_goal + 0.40 * d_rover + 0.015 * costs
    bi = int(np.argmin(score))
    return (float(wx[bi]), float(wy[bi]))


class PlanarEKF:
    """Pose EKF with wheel/gyro prediction and gated pose observations.

    VO relative poses are correlated with their anchor; callers must include anchor
    uncertainty in R. This is a planar filter, not a full visual-inertial SLAM system.
    """
    def __init__(self, x, y, yaw, yaw_noise_density: float = 0.0):
        self.state = np.array([x, y, yaw], dtype=float)
        self.P = np.diag([.08**2, .08**2, .08**2])
        # Calibrated gyro white-noise density (rad/s/sqrt(Hz)) from the Allan
        # deviation. 0.0 keeps the legacy heuristic for uncalibrated units.
        self.yaw_noise_density = max(0.0, float(yaw_noise_density))

    def predict(self, distance=0.0, yaw_delta=0.0, slip=0.0, dt=0.02):
        theta = self.state[2] + .5 * yaw_delta
        F = np.eye(3)
        F[0, 2], F[1, 2] = -distance * math.sin(theta), distance * math.cos(theta)
        self.state += [distance * math.cos(theta), distance * math.sin(theta), yaw_delta]
        self.state[2] = angle(self.state[2])
        pos_var = .00002 * dt + (abs(distance) * (.05 + .8 * slip))**2
        # Discrete-time gyro white noise contributes N^2 * dt to yaw variance;
        # the heading-proportional term covers scale/slip error on top.
        yaw_var = (
            .0001 * dt
            + self.yaw_noise_density ** 2 * max(dt, 1e-6)
            + (.03 * abs(yaw_delta)) ** 2
        )
        self.P = F @ self.P @ F.T + np.diag([pos_var, pos_var, yaw_var])

    def update(self, measurement, covariance, gate=16.27):
        R = np.asarray(covariance, dtype=float)
        residual = np.asarray(measurement) - self.state
        residual[2] = angle(residual[2])
        S = self.P + R
        if not np.all(np.isfinite(residual)) or residual @ np.linalg.solve(S, residual) > gate:
            return False
        K = np.linalg.solve(S.T, self.P.T).T
        self.state += K @ residual
        self.state[2] = angle(self.state[2])
        I_K = np.eye(3) - K
        self.P = I_K @ self.P @ I_K.T + K @ R @ K.T
        return True
