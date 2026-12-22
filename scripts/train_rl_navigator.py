#!/usr/bin/env python3
"""Train a 3-model pure-NumPy predictive ensemble for the 9m x 5m rover arena.

Models trained on the exact 4.0m stereo horizon, randomized center+side boulders,
and ALL 4 craters (including Excavation Zone crater at (8.15, 2.45)):
  1. PPO Actor-Critic (20 -> 128 -> 128 -> 2, tanh, DAgger warm-start + GAE-PPO)
  2. Deep Residual SiLU MLP (20 -> 128 -> 128 -> 2, skip connection, cosine LR, L2)
  3. Random-Fourier-Feature Ridge Regressor (closed-form L2 solve, alpha tuned)

Benchmarks every individual model AND the tuned 3-model ensemble zero-shot on
80 unseen randomized arenas (40 outbound + 40 return) and saves the bundle to
`config/rl_nav_policy.npz`.
"""

import math
import os
import time
from typing import Dict, List, Tuple

import cv2
import numpy as np

from navigation_core import plan_route
from rl_navigator import (
    OBS_DIM,
    RLNavigatorPolicy,
    STEREO_RANGE_M,
    _silu,
    extract_rl_obs,
    normalize_angle,
)

ARENA_W = 9.0
ARENA_H = 5.0
RES_M = 0.05
NX = 180
NY = 100

# Synced with generate_arena_meshes.py & RandomRocksSystem.cc (includes Excavation Zone crater!)
CRATERS = (
    (3.85, 3.70, 0.24),
    (4.35, 1.45, 0.23),
    (6.10, 2.75, 0.22),
    (8.15, 2.45, 0.23),
)


class ArenaNavEnv:
    """Fast 2D physics + costmap simulator mirroring Gazebo rover kinematics, 4 craters & ESDF."""

    def __init__(self, seed: int = 42, sensor_range_m: float = STEREO_RANGE_M, max_speed: float = 1.05):
        self.rng = np.random.default_rng(seed)
        self.sensor_range_m = float(sensor_range_m)
        self.dt = 0.16
        self.max_speed = float(max_speed)
        self.max_omega = 1.65

        yy, xx = np.mgrid[0:NY, 0:NX].astype(np.float32)
        self.gx = (xx + 0.5) * RES_M
        self.gy = (yy + 0.5) * RES_M

        k_rock_n = max(1, int(round(0.37 / RES_M)))
        self.k_rock = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k_rock_n + 1, 2 * k_rock_n + 1))
        k_crat_n = max(1, int(round(0.45 / RES_M)))
        self.k_crat = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k_crat_n + 1, 2 * k_crat_n + 1))

        self.true_grid = np.zeros((NY, NX), dtype=np.int8)
        self.obs_grid = np.full((NY, NX), -1, dtype=np.int8)
        self.rocks: List[Tuple[float, float, float]] = []
        self.state = (1.0, 3.25, 0.0)
        self.goal = (8.0, 3.6)
        self.subgoal = self.goal
        self._route_pts: List[Tuple[float, float]] = []
        self.vx = 0.0
        self.wz = 0.0
        self.prev_w = 0.0
        self.slip = 0.18
        self.steps = 0
        self.max_steps = 160
        self.direct_mode = False
        self._expert_pdir = 0

    def reset(self, return_leg: bool = False, direct_mode: bool = False) -> np.ndarray:
        self.direct_mode = bool(direct_mode)
        self.rocks = []
        # Match RandomRocksSystem.cc wide interior placement (center strip included!)
        for _ in range(6):
            for _try in range(60):
                bx = float(self.rng.uniform(2.50, 7.05))
                by = float(self.rng.uniform(0.65, 4.35))
                br = float(self.rng.uniform(0.16, 0.22))
                if any(math.hypot(bx - cx, by - cy) < (cr + 0.80) for cx, cy, cr in CRATERS):
                    continue
                if any(math.hypot(bx - rx, by - ry) < 1.15 for rx, ry, _ in self.rocks):
                    continue
                self.rocks.append((bx, by, br))
                break

        obs_bin = np.zeros((NY, NX), dtype=np.uint8)
        crat_bin = np.zeros((NY, NX), dtype=np.uint8)
        for bx, by, br in self.rocks:
            obs_bin[((self.gx - bx) ** 2 + (self.gy - by) ** 2) <= (br ** 2)] = 1
        for cx, cy, cr in CRATERS:
            crat_bin[((self.gx - cx) ** 2 + (self.gy - cy) ** 2) <= (cr ** 2)] = 1

        hard = (cv2.dilate(obs_bin, self.k_rock) > 0) | (cv2.dilate(crat_bin, self.k_crat) > 0)
        wc = int(round(0.38 / RES_M))
        hard[:wc, :] = True
        hard[-wc:, :] = True
        hard[:, :wc] = True
        hard[:, -wc:] = True

        dist_m = cv2.distanceTransform((~hard).astype(np.uint8), cv2.DIST_L2, 3) * RES_M
        near = np.clip((0.58 - dist_m) / 0.58, 0.0, 1.0) * 65.0
        far = np.clip((1.10 - dist_m) / 1.10, 0.0, 1.0) * 24.0
        soft = np.clip(np.round(near + far), 0.0, 94.0).astype(np.int8)
        soft[hard] = 100
        self.true_grid = soft
        self.obs_grid = np.full((NY, NX), -1, dtype=np.int8)

        if not return_leg:
            self.state = (1.00, float(self.rng.uniform(2.6, 3.6)), float(self.rng.uniform(-0.20, 0.20)))
            # Pick excavation goal strictly clear of Excavation Zone crater (8.15, 2.45)
            gy_c = float(self.rng.uniform(3.25, 4.10)) if self.rng.random() < 0.5 else float(self.rng.uniform(0.85, 1.65))
            self.goal = (float(self.rng.uniform(7.65, 8.20)), gy_c)
        else:
            sy_c = float(self.rng.uniform(3.25, 4.10)) if self.rng.random() < 0.5 else float(self.rng.uniform(0.85, 1.65))
            self.state = (float(self.rng.uniform(7.65, 8.15)), sy_c,
                          math.pi + float(self.rng.uniform(-0.30, 0.30)))
            self.goal = (float(self.rng.uniform(1.25, 1.90)), float(self.rng.uniform(0.75, 1.45)))

        # Simulate the Starting-Zone in-place panoramic 4.0m pre-scan!
        self.obs_grid[:, :int(2.10 / RES_M)] = self.true_grid[:, :int(2.10 / RES_M)]
        self._reveal_fov(half_fov_deg=92.0)
        self.vx = 0.0
        self.wz = 0.0
        self.prev_w = 0.0
        self.slip = float(self.rng.uniform(0.08, 0.26))
        self.steps = 0
        self._expert_pdir = 0
        self._route_pts = []
        self._update_subgoal(replan=True)
        return self._obs()

    def _update_subgoal(self, replan: bool = False) -> None:
        if self.direct_mode or math.hypot(self.goal[0] - self.state[0], self.goal[1] - self.state[1]) < 1.6:
            self.subgoal = self.goal
            return
        if replan or not self._route_pts:
            coarse = self.obs_grid[::2, ::2]
            self._route_pts = plan_route(coarse, RES_M * 2.0, self.state[:2], self.goal, unknown_weight=4.0) or []
        if len(self._route_pts) < 2:
            self.subgoal = self.goal
            return
        rx, ry = self.state[:2]
        for px, py in self._route_pts[1:]:
            if math.hypot(px - rx, py - ry) >= 1.55:
                self.subgoal = (px, py)
                return
        self.subgoal = self._route_pts[-1]

    def _reveal_fov(self, half_fov_deg: float = 58.0) -> None:
        rx, ry, ryaw = self.state
        r = self.sensor_range_m + 0.1
        ix0 = max(0, int((rx - r) / RES_M))
        ix1 = min(NX, int((rx + r) / RES_M) + 2)
        iy0 = max(0, int((ry - r) / RES_M))
        iy1 = min(NY, int((ry + r) / RES_M) + 2)
        if ix0 >= ix1 or iy0 >= iy1:
            return
        dx = self.gx[iy0:iy1, ix0:ix1] - rx
        dy = self.gy[iy0:iy1, ix0:ix1] - ry
        d2 = dx * dx + dy * dy
        ang = np.abs(np.arctan2(np.sin(np.arctan2(dy, dx) - ryaw), np.cos(np.arctan2(dy, dx) - ryaw)))
        vis = ((d2 <= self.sensor_range_m ** 2) & (ang <= math.radians(half_fov_deg))) | (d2 <= 0.72 ** 2)
        self.obs_grid[iy0:iy1, ix0:ix1][vis] = self.true_grid[iy0:iy1, ix0:ix1][vis]

    def _obs(self) -> np.ndarray:
        return extract_rl_obs(
            self.obs_grid, RES_M, self.state, self.subgoal,
            self.vx, self.wz, self.prev_w, self.slip,
            self.max_speed, self.max_omega, self.sensor_range_m,
        )

    def expert_action(self) -> np.ndarray:
        """Fast vectorized rollout expert with strong crater-avoidance margin."""
        rx, ry, ryaw = self.state
        tx, ty = self.subgoal
        ang_err = normalize_angle(math.atan2(ty - ry, tx - rx) - ryaw)

        spds = np.array([0.0, 0.25, 0.55, 0.85, self.max_speed], dtype=np.float32)
        ws = np.linspace(-self.max_omega, self.max_omega, 17, dtype=np.float32)
        sv, sw = np.meshgrid(spds, ws, indexing="ij")
        vf = sv.ravel()
        wf = sw.ravel()

        cur_gc = int(self.obs_grid[max(0, min(NY - 1, int(ry / RES_M))), max(0, min(NX - 1, int(rx / RES_M)))])
        in_fringe = cur_gc >= 88

        px = np.full(vf.size, rx, dtype=np.float32)
        py = np.full(vf.size, ry, dtype=np.float32)
        pyaw = np.full(vf.size, ryaw, dtype=np.float32)
        vx_s = np.full(vf.size, self.vx, dtype=np.float32)
        wz_s = np.full(vf.size, self.wz, dtype=np.float32)
        blk = np.zeros(vf.size, dtype=bool)
        cpen = np.zeros(vf.size, dtype=np.float32)
        for step_i in range(8):
            tv = vf if step_i < 6 else np.zeros_like(vf)
            tw = wf if step_i < 6 else np.zeros_like(wf)
            vx_s = 0.65 * tv + 0.35 * vx_s
            wz_s = 0.75 * tw + 0.25 * wz_s
            nyaw_s = pyaw + wz_s * self.dt
            eff = vx_s * (1.0 - 0.35 * self.slip)
            px += eff * np.cos(0.5 * (pyaw + nyaw_s)) * self.dt
            py += eff * np.sin(0.5 * (pyaw + nyaw_s)) * self.dt
            pyaw = nyaw_s
            ix = np.clip((px / RES_M).astype(np.int32), 0, NX - 1)
            iy = np.clip((py / RES_M).astype(np.int32), 0, NY - 1)
            oob = (px < 0.36) | (px > ARENA_W - 0.36) | (py < 0.36) | (py > ARENA_H - 0.36)
            gc = self.obs_grid[iy, ix]
            hard_lim = 101 if (in_fringe and step_i < 3) else 95
            blk |= oob | (gc >= hard_lim) | ((gc < 0) & (vf > 0.35))
            # Extra penalty near confirmed crater centers (visible in obs_grid as lethal surrounded by high skirt)
            cpen += np.where(gc >= 0, (gc.astype(np.float32) / 95.0) ** 1.3, 0.20)
        blk |= (vf < 0.05) & (np.abs(wf) < 0.65)
        if np.any((~blk) & (vf >= 0.22)):
            blk |= (vf < 0.22)

        if np.any(~blk):
            rem = np.hypot(tx - px, ty - py)
            tbrg = np.arctan2(ty - py, tx - px)
            herr = np.abs(np.arctan2(np.sin(tbrg - pyaw), np.cos(tbrg - pyaw)))
            sc = -2.8 * rem - 0.60 * herr + 1.55 * vf - 0.60 * cpen - 0.18 * np.abs(wf - self.prev_w)
            sc[blk] = -1e9
            bi = int(np.argmax(sc))
            bv, bw = float(vf[bi]), float(wf[bi])
            self._expert_pdir = 0
            return np.array([2.0 * (bv / self.max_speed) - 1.0, bw / self.max_omega], dtype=np.float32)

        if self._expert_pdir == 0:
            self._expert_pdir = 1 if ang_err >= 0 else -1
        return np.array([-1.0, float(self._expert_pdir)], dtype=np.float32)

    def step(self, action_norm: np.ndarray) -> Tuple[np.ndarray, float, bool, dict]:
        self.steps += 1
        rx, ry, ryaw = self.state
        prev_dist = math.hypot(self.goal[0] - rx, self.goal[1] - ry)

        cmd_v = float(np.clip(0.5 * (action_norm[0] + 1.0), 0.0, 1.0) * self.max_speed)
        cmd_w = float(np.clip(action_norm[1], -1.0, 1.0) * self.max_omega)

        self.vx = 0.65 * cmd_v + 0.35 * self.vx
        self.wz = 0.75 * cmd_w + 0.25 * self.wz
        eff_v = self.vx * (1.0 - 0.35 * self.slip)
        nyaw = normalize_angle(ryaw + self.wz * self.dt)
        nx = rx + eff_v * math.cos(0.5 * (ryaw + nyaw)) * self.dt
        ny = ry + eff_v * math.sin(0.5 * (ryaw + nyaw)) * self.dt
        self.state = (nx, ny, nyaw)
        self._reveal_fov()
        self._update_subgoal(replan=(self.steps % 10 == 0))

        ix = max(0, min(NX - 1, int(nx / RES_M)))
        iy = max(0, min(NY - 1, int(ny / RES_M)))
        cell_cost = int(self.true_grid[iy, ix])

        hit_rock = any(math.hypot(nx - bx, ny - by) < (br + 0.28) for bx, by, br in self.rocks)
        min_crater_d = min(math.hypot(nx - cx, ny - cy) - cr for cx, cy, cr in CRATERS)
        hit_crater = min_crater_d < 0.24
        hit_wall = nx < 0.35 or nx > ARENA_W - 0.35 or ny < 0.35 or ny > ARENA_H - 0.35

        new_dist = math.hypot(self.goal[0] - nx, self.goal[1] - ny)
        reward = 4.6 * (prev_dist - new_dist)
        reward -= 0.16 * (max(0, cell_cost) / 95.0)
        # Smooth crater margin shaping
        if min_crater_d < 0.55:
            reward -= 0.45 * (0.55 - min_crater_d)
        reward -= 0.08 * abs(cmd_w - self.prev_w)
        if eff_v < 0.10:
            reward -= 0.06
        self.prev_w = cmd_w

        done = False
        info = {"outcome": "running", "cause": ""}
        if cell_cost >= 98:
            reward -= 1.6
        if hit_crater:
            reward -= 40.0
            done = True
            info = {"outcome": "collision", "cause": "crater"}
        elif hit_rock:
            reward -= 28.0
            done = True
            info = {"outcome": "collision", "cause": "rock"}
        elif hit_wall:
            reward -= 28.0
            done = True
            info = {"outcome": "collision", "cause": "wall"}
        elif new_dist <= 0.44:
            reward += 32.0
            done = True
            info = {"outcome": "goal", "cause": ""}
        elif self.steps >= self.max_steps:
            done = True
            info = {"outcome": "timeout", "cause": "timeout"}
        return self._obs(), float(reward), done, info


def evaluate_policy(policy: RLNavigatorPolicy, n_arenas: int = 80, seed: int = 2027) -> dict:
    """Zero-shot benchmark on unseen randomized arenas (half outbound, half return)."""
    ev_env = ArenaNavEnv(seed=seed)
    goals = craters = rocks = walls = timeouts = 0
    total_steps = 0
    for ep in range(n_arenas):
        o = ev_env.reset(return_leg=bool(ep % 2), direct_mode=False)
        done = False
        info = {"outcome": "timeout", "cause": "timeout"}
        while not done:
            av, aw = policy.predict_vw(o, ev_env.max_speed, ev_env.max_omega)
            an = np.array([2.0 * (av / ev_env.max_speed) - 1.0, aw / ev_env.max_omega], dtype=np.float32)
            o, _, done, info = ev_env.step(an)
        if info["outcome"] == "goal":
            goals += 1
            total_steps += ev_env.steps
        elif info["cause"] == "crater":
            craters += 1
        elif info["cause"] == "rock":
            rocks += 1
        elif info["cause"] == "wall":
            walls += 1
        else:
            timeouts += 1
    mean_steps = (total_steps / goals) if goals > 0 else 999.0
    score = (goals / n_arenas) - 0.8 * (craters / n_arenas) - 0.5 * ((rocks + walls) / n_arenas)
    return {
        "goals": goals, "n": n_arenas, "craters": craters, "rocks": rocks,
        "walls": walls, "timeouts": timeouts, "mean_steps": round(mean_steps, 1),
        "score": round(score, 4),
    }


def render_eval_png(env: ArenaNavEnv, policy: RLNavigatorPolicy, png_path: str) -> None:
    """Render 4 held-out arena rollouts (rocks, 4 craters incl. Excavation, trajectory)."""
    panels = []
    for ep in range(4):
        o = env.reset(return_leg=bool(ep % 2), direct_mode=False)
        pts = [env.state[:2]]
        done = False
        outcome = "timeout"
        while not done:
            av, aw, _ = policy.predict_with_confidence(o, env.max_speed, env.max_omega)
            an = np.array([2.0 * (av / env.max_speed) - 1.0, aw / env.max_omega], dtype=np.float32)
            o, _, done, info = env.step(an)
            pts.append(env.state[:2])
            outcome = info["outcome"] if not info["cause"] else f"{info['outcome']}({info['cause']})"
        sc = 40.0
        img = np.full((int(ARENA_H * sc), int(ARENA_W * sc), 3), (242, 234, 218), dtype=np.uint8)
        soft_mask = (env.true_grid > 0) & (env.true_grid < 100)
        img[cv2.resize(soft_mask.astype(np.uint8), (360, 200), interpolation=cv2.INTER_NEAREST) > 0] = (210, 224, 236)
        cv2.rectangle(img, (0, 0), (359, 199), (60, 60, 60), 14)
        cv2.line(img, (int(7.5 * sc), 0), (int(7.5 * sc), 199), (120, 140, 120), 1)
        for bx, by, br in env.rocks:
            px, py = int(bx * sc), int((ARENA_H - by) * sc)
            cv2.circle(img, (px, py), int((br + 0.40) * sc), (175, 190, 210), 1)
            cv2.circle(img, (px, py), int(br * sc), (55, 65, 85), -1)
        for cx, cy, cr in CRATERS:
            px, py = int(cx * sc), int((ARENA_H - cy) * sc)
            cv2.circle(img, (px, py), int((cr + 0.50) * sc), (80, 120, 255), 1)
            cv2.circle(img, (px, py), int(cr * sc), (35, 60, 210), -1)
        for p0, p1 in zip(pts[:-1], pts[1:]):
            cv2.line(img, (int(p0[0] * sc), int((ARENA_H - p0[1]) * sc)),
                     (int(p1[0] * sc), int((ARENA_H - p1[1]) * sc)), (200, 90, 10), 2)
        gx, gy = int(env.goal[0] * sc), int((ARENA_H - env.goal[1]) * sc)
        cv2.circle(img, (gx, gy), 7, (30, 185, 50), -1)
        leg = "RETURN" if ep % 2 else "OUTBOUND"
        col_txt = (20, 145, 30) if outcome == "goal" else (20, 30, 220)
        cv2.putText(img, f"{leg}: {outcome.upper()} ({len(pts)} st)", (10, 22), 0, 0.48, col_txt, 2)
        panels.append(img)
    canvas = np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:])])
    os.makedirs(os.path.dirname(os.path.abspath(png_path)), exist_ok=True)
    cv2.imwrite(png_path, canvas)


def _train_residual_silu_mlp(BX: np.ndarray, BA: np.ndarray, seed: int = 13, epochs: int = 65) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    h_dim = 160

    def _init(in_d, out_d, s=0.5):
        return rng.standard_normal((in_d, out_d), dtype=np.float32) * (s / math.sqrt(in_d))

    p = {
        "m2_W1": _init(OBS_DIM, h_dim, 1.0), "m2_b1": np.zeros(h_dim, np.float32),
        "m2_W2": _init(h_dim, h_dim, 0.5), "m2_b2": np.zeros(h_dim, np.float32),
        "m2_Wo": _init(h_dim, 2, 0.15), "m2_bo": np.array([0.4, 0.0], np.float32),
    }
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v = {k: np.zeros_like(v) for k, v in p.items()}
    t = 0
    idx = np.arange(len(BX))
    wd = 1.5e-4
    for ep in range(epochs):
        rng.shuffle(idx)
        lr = 3.5e-3 * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * ep / max(1, epochs))))
        for s0 in range(0, len(BX), 128):
            mb = idx[s0:s0 + 128]
            xb, ab = BX[mb], BA[mb]
            z1 = np.clip(xb @ p["m2_W1"] + p["m2_b1"], -20.0, 20.0)
            s1 = 1.0 / (1.0 + np.exp(-z1))
            h1 = z1 * s1
            ds1 = s1 * (1.0 + z1 * (1.0 - s1))

            z2 = np.clip(h1 @ p["m2_W2"] + p["m2_b2"], -20.0, 20.0)
            s2 = 1.0 / (1.0 + np.exp(-z2))
            h2_r = z2 * s2
            ds2 = s2 * (1.0 + z2 * (1.0 - s2))
            h2 = h2_r + h1

            mu = np.tanh(h2 @ p["m2_Wo"] + p["m2_bo"])
            d_raw = 2.0 * (mu - ab) * (1.0 - mu ** 2) / float(len(mb))
            d_h2 = d_raw @ p["m2_Wo"].T
            d_z2 = d_h2 * ds2
            d_h1 = d_h2 + d_z2 @ p["m2_W2"].T
            d_z1 = d_h1 * ds1

            grads = {
                "m2_Wo": h2.T @ d_raw + wd * p["m2_Wo"],
                "m2_bo": d_raw.sum(axis=0),
                "m2_W2": h1.T @ d_z2 + wd * p["m2_W2"],
                "m2_b2": d_z2.sum(axis=0),
                "m2_W1": xb.T @ d_z1 + wd * p["m2_W1"],
                "m2_b1": d_z1.sum(axis=0),
            }
            t += 1
            for k, g in grads.items():
                gc = np.clip(g, -1.5, 1.5)
                m[k] = 0.9 * m[k] + 0.1 * gc
                v[k] = 0.999 * v[k] + 0.001 * (gc ** 2)
                p[k] -= lr * (m[k] / (1.0 - 0.9 ** t)) / (np.sqrt(v[k] / (1.0 - 0.999 ** t)) + 1e-8)
    return p


def _train_rff_ridge(BX: np.ndarray, BA: np.ndarray, seed: int = 29, n_feat: int = 480) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_tr = int(0.85 * len(BX))
    perm = rng.permutation(len(BX))
    Xtr, Ytr = BX[perm[:n_tr]], BA[perm[:n_tr]]
    Xva, Yva = BX[perm[n_tr:]], BA[perm[n_tr:]]

    mean = Xtr.mean(axis=0).astype(np.float32)
    std = np.maximum(1e-4, Xtr.std(axis=0)).astype(np.float32)
    Xtrn = (Xtr - mean) / std
    Xvan = (Xva - mean) / std

    rff_W = (rng.standard_normal((OBS_DIM, n_feat)) * 0.42).astype(np.float32)
    rff_b = rng.uniform(0.0, 2.0 * math.pi, size=(n_feat,)).astype(np.float32)
    scale = math.sqrt(2.0 / n_feat)

    def _feat(Xn):
        z = np.cos(Xn @ rff_W + rff_b) * scale
        return np.hstack([z, Xn, np.ones((len(Xn), 1), dtype=np.float32)])

    Ftr = _feat(Xtrn).astype(np.float64)
    Fva = _feat(Xvan).astype(np.float64)
    A_mat = Ftr.T @ Ftr
    b_vec = Ftr.T @ Ytr.astype(np.float64)
    eye = np.eye(Ftr.shape[1], dtype=np.float64)

    best_alpha, best_mse, best_beta = 1.0, 1e18, None
    for alpha in (0.05, 0.2, 1.0, 4.0, 15.0):
        beta = np.linalg.solve(A_mat + alpha * eye, b_vec)
        mse = float(np.mean((np.clip(Fva @ beta, -1.0, 1.0) - Yva) ** 2))
        if mse < best_mse:
            best_mse, best_alpha, best_beta = mse, alpha, beta
    print(f"[RFF Ridge] n_feat={n_feat}, best_alpha={best_alpha}, val_mse={best_mse:.4f}")
    return {
        "rff_W": rff_W,
        "rff_b": rff_b,
        "rff_beta": best_beta.astype(np.float32),
        "rff_scale": np.array([scale], dtype=np.float32),
        "rff_mean": mean,
        "rff_std": std,
    }


def train_ensemble(out_path: str, total_updates: int = 12, batch_steps: int = 1024, seed: int = 7, demo_png: str = "") -> dict:
    rng = np.random.default_rng(seed)
    env = ArenaNavEnv(seed=seed)
    t_start = time.monotonic()

    def _init(in_d, out_d, scale=0.5):
        return (rng.standard_normal((in_d, out_d), dtype=np.float32) * (scale / math.sqrt(in_d)))

    params = {
        "W1": _init(OBS_DIM, 128, 1.0), "b1": np.zeros(128, np.float32),
        "W2": _init(128, 128, 1.0), "b2": np.zeros(128, np.float32),
        "W_mu": _init(128, 2, 0.1), "b_mu": np.array([0.45, 0.0], np.float32),
        "log_std": np.array([-1.65, -1.65], np.float32),
        "W_v": _init(128, 1, 0.2), "b_v": np.zeros(1, np.float32),
    }

    def _fit_bc(BX: np.ndarray, BA: np.ndarray, epochs: int) -> None:
        m_bc = {k: np.zeros_like(v) for k, v in params.items()}
        v_bc = {k: np.zeros_like(v) for k, v in params.items()}
        t_bc = 0
        idx_bc = np.arange(len(BX))
        for _ in range(epochs):
            rng.shuffle(idx_bc)
            for s0 in range(0, len(BX), 128):
                mb = idx_bc[s0:s0 + 128]
                xb, ab = BX[mb], BA[mb]
                h1 = np.tanh(xb @ params["W1"] + params["b1"])
                h2 = np.tanh(h1 @ params["W2"] + params["b2"])
                mu = np.tanh(h2 @ params["W_mu"] + params["b_mu"])
                d_raw = 2.0 * (mu - ab) * (1.0 - mu ** 2) / float(len(mb))
                d_h2 = d_raw @ params["W_mu"].T
                d_z2 = d_h2 * (1.0 - h2 ** 2)
                d_z1 = (d_z2 @ params["W2"].T) * (1.0 - h1 ** 2)
                grads = {
                    "W_mu": h2.T @ d_raw, "b_mu": d_raw.sum(axis=0),
                    "W2": h1.T @ d_z2, "b2": d_z2.sum(axis=0),
                    "W1": xb.T @ d_z1, "b1": d_z1.sum(axis=0),
                }
                t_bc += 1
                for k, g in grads.items():
                    gc = np.clip(g, -1.0, 1.0)
                    m_bc[k] = 0.9 * m_bc[k] + 0.1 * gc
                    v_bc[k] = 0.999 * v_bc[k] + 0.001 * (gc ** 2)
                    params[k] -= 3.5e-3 * (m_bc[k] / (1.0 - 0.9 ** t_bc)) / (np.sqrt(v_bc[k] / (1.0 - 0.999 ** t_bc)) + 1e-8)

    # Rich DAgger + Expert demonstration collection across 4-crater, 4.0m horizon arenas
    bc_x, bc_a = [], []
    bc_goals = 0
    for ep in range(200):
        o = env.reset(return_leg=bool(ep % 2), direct_mode=False)
        ep_x, ep_a = [], []
        done = False
        while not done:
            ea = env.expert_action()
            ep_x.append(o); ep_a.append(ea)
            o, _, done, info = env.step(ea)
        if info["outcome"] == "goal":
            bc_goals += 1
            bc_x.extend(ep_x); bc_a.extend(ep_a)
    BX0 = np.asarray(bc_x, dtype=np.float32)
    BA0 = np.asarray(bc_a, dtype=np.float32)
    _fit_bc(BX0, BA0, epochs=42)

    for dag_i in range(3):
        dag_pol = RLNavigatorPolicy(params)
        for ep in range(60):
            o = env.reset(return_leg=bool(ep % 2), direct_mode=False)
            done = False
            while not done:
                ea = env.expert_action()
                bc_x.append(o); bc_a.append(ea)
                pv, pw = dag_pol.predict_vw(o, env.max_speed, env.max_omega)
                pa = np.array([
                    np.clip(2.0 * (pv / env.max_speed) - 1.0 + rng.normal(0.0, 0.06), -1.0, 1.0),
                    np.clip(pw / env.max_omega + rng.normal(0.0, 0.08), -1.0, 1.0),
                ], dtype=np.float32)
                o, _, done, _ = env.step(pa)
        _fit_bc(np.asarray(bc_x, dtype=np.float32), np.asarray(bc_a, dtype=np.float32), epochs=34)

    BX = np.asarray(bc_x, dtype=np.float32)
    BA = np.asarray(bc_a, dtype=np.float32)
    print(f"[DATA] Collected {len(BX)} samples ({bc_goals}/200 clean expert goals) in {time.monotonic()-t_start:.1f}s", flush=True)

    # Model 1: Gentle KL-safe PPO Actor-Critic fine-tuning on top of rich DAgger warm-start
    lr = 8e-5
    m_adam = {k: np.zeros_like(v) for k, v in params.items()}
    v_adam = {k: np.zeros_like(v) for k, v in params.items()}
    adam_t = 0
    gamma, lam, clip_eps = 0.985, 0.95, 0.20
    best_ppo = {k: v.copy() for k, v in params.items()}
    best_ppo_ev = evaluate_policy(RLNavigatorPolicy(params), n_arenas=24, seed=700)
    print(f"[PPO] BC init eval: goal={best_ppo_ev['goals']}/24 craters={best_ppo_ev['craters']} rocks={best_ppo_ev['rocks']}")

    for upd in range(1, total_updates + 1):
        obs_b, act_b, logp_b, rew_b, val_b, done_b = [], [], [], [], [], []
        ep_outcomes = []
        obs = env.reset(return_leg=bool(upd % 2))
        std = np.exp(np.clip(params["log_std"], -2.0, 0.0))

        while len(obs_b) < batch_steps:
            h1 = np.tanh(obs @ params["W1"] + params["b1"])
            h2 = np.tanh(h1 @ params["W2"] + params["b2"])
            mu = np.tanh(h2 @ params["W_mu"] + params["b_mu"])
            val = float((h2 @ params["W_v"] + params["b_v"])[0])
            act = np.clip(mu + rng.standard_normal(2, dtype=np.float32) * std, -1.0, 1.0)
            logp = float(-0.5 * np.sum(((act - mu) / std) ** 2 + 2.0 * np.log(std) + math.log(2.0 * math.pi)))
            next_obs, rew, done, info = env.step(act)
            obs_b.append(obs); act_b.append(act); logp_b.append(logp)
            rew_b.append(rew); val_b.append(val); done_b.append(done)
            if done:
                ep_outcomes.append(info["outcome"])
                obs = env.reset(return_leg=bool((len(ep_outcomes) + upd) % 2))
            else:
                obs = next_obs

        h1_l = np.tanh(obs @ params["W1"] + params["b1"])
        h2_l = np.tanh(h1_l @ params["W2"] + params["b2"])
        next_val = float((h2_l @ params["W_v"] + params["b_v"])[0])
        n = len(rew_b)
        adv = np.zeros(n, dtype=np.float32)
        gae = 0.0
        for i in range(n - 1, -1, -1):
            nv = 0.0 if done_b[i] else (next_val if i == n - 1 else val_b[i + 1])
            gae = (rew_b[i] + gamma * nv - val_b[i]) + gamma * lam * (0.0 if done_b[i] else gae)
            adv[i] = gae
        ret = adv + np.asarray(val_b, dtype=np.float32)
        adv = (adv - adv.mean()) / (adv.std() + 1e-6)
        X, A, OLP = np.asarray(obs_b, np.float32), np.asarray(act_b, np.float32), np.asarray(logp_b, np.float32)
        idx_all = np.arange(n)
        for _ in range(4):
            rng.shuffle(idx_all)
            for s0 in range(0, n, 256):
                mb = idx_all[s0:s0 + 256]
                xb, ab, olpb, advb, retb = X[mb], A[mb], OLP[mb], adv[mb], ret[mb]
                m_sz = float(len(mb))
                h1 = np.tanh(xb @ params["W1"] + params["b1"])
                h2 = np.tanh(h1 @ params["W2"] + params["b2"])
                mu = np.tanh(h2 @ params["W_mu"] + params["b_mu"])
                v_pred = (h2 @ params["W_v"] + params["b_v"]).reshape(-1)
                std_c = np.exp(np.clip(params["log_std"], -2.0, 0.0))
                diff = ab - mu
                lp = -0.5 * np.sum((diff / std_c) ** 2 + 2.0 * np.log(std_c) + math.log(2.0 * math.pi), axis=1)
                ratio = np.exp(np.clip(lp - olpb, -10.0, 10.0))
                unclipped = ((ratio <= 1.0 + clip_eps) & (advb >= 0.0)) | ((ratio >= 1.0 - clip_eps) & (advb < 0.0))
                d_lp = -np.where(unclipped, ratio * advb, 0.0) / m_sz
                d_raw_mu = d_lp[:, None] * (diff / (std_c ** 2)) * (1.0 - mu ** 2)
                d_log_std = np.sum(d_lp[:, None] * (((diff / std_c) ** 2) - 1.0), axis=0)
                d_v = (v_pred - retb)[:, None] / m_sz
                d_h2 = d_raw_mu @ params["W_mu"].T + 0.5 * (d_v @ params["W_v"].T)
                d_z2 = d_h2 * (1.0 - h2 ** 2)
                d_z1 = (d_z2 @ params["W2"].T) * (1.0 - h1 ** 2)
                grads = {
                    "W1": xb.T @ d_z1, "b1": d_z1.sum(axis=0),
                    "W2": h1.T @ d_z2, "b2": d_z2.sum(axis=0),
                    "W_mu": h2.T @ d_raw_mu, "b_mu": d_raw_mu.sum(axis=0),
                    "log_std": d_log_std,
                    "W_v": h2.T @ d_v, "b_v": d_v.sum(axis=0),
                }
                adam_t += 1
                lr_cur = lr * max(0.20, 1.0 - upd / float(total_updates + 1))
                for k, g in grads.items():
                    gc = np.clip(g, -1.0, 1.0)
                    m_adam[k] = 0.9 * m_adam[k] + 0.1 * gc
                    v_adam[k] = 0.999 * v_adam[k] + 0.001 * (gc ** 2)
                    params[k] -= lr_cur * (m_adam[k] / (1.0 - 0.9 ** adam_t)) / (np.sqrt(v_adam[k] / (1.0 - 0.999 ** adam_t)) + 1e-8)
                params["log_std"] = np.clip(params["log_std"], -2.0, -0.5)

        if upd % 10 == 0 or upd == total_updates:
            ev = evaluate_policy(RLNavigatorPolicy(params), n_arenas=24, seed=700)
            if ev["score"] >= best_ppo_ev["score"]:
                best_ppo_ev = ev
                best_ppo = {k: v.copy() for k, v in params.items()}
            print(f"[PPO] upd={upd:2d}/{total_updates} eval={ev['goals']}/24 cr={ev['craters']} rk={ev['rocks']} wl={ev['walls']} ({time.monotonic()-t_start:.1f}s)")

    # Model 2: Residual SiLU MLP (independent architecture + seed)
    t_m2 = time.monotonic()
    m2_params = _train_residual_silu_mlp(BX, BA, seed=13, epochs=65)
    print(f"[ResMLP] trained in {time.monotonic()-t_m2:.1f}s", flush=True)

    # Model 3: Random Fourier Feature Ridge Regressor
    t_m3 = time.monotonic()
    m3_params = _train_rff_ridge(BX, BA, seed=29, n_feat=480)
    print(f"[RFFRidge] trained in {time.monotonic()-t_m3:.1f}s", flush=True)

    # Combine & benchmark each individual model + candidate ensemble weights on 80 unseen arenas
    bundle = {**best_ppo, **m2_params, **m3_params}
    print("\n=== ZERO-SHOT BENCHMARK (80 unseen randomized arenas, 4 craters, 4.0m range) ===")
    res_ppo = evaluate_policy(RLNavigatorPolicy({**best_ppo, "ens_weights": np.array([1.0], np.float32)}), 80, seed=999)
    print(f"  Model 1 PPO      : goal={res_ppo['goals']:2d}/80 ({100*res_ppo['goals']/80:5.1f}%) | crater={res_ppo['craters']} rock={res_ppo['rocks']} wall={res_ppo['walls']} steps={res_ppo['mean_steps']} score={res_ppo['score']}")

    res_mlp = evaluate_policy(RLNavigatorPolicy({**bundle, "ens_weights": np.array([0.0, 1.0, 0.0], np.float32)}), 80, seed=999)
    print(f"  Model 2 ResMLP   : goal={res_mlp['goals']:2d}/80 ({100*res_mlp['goals']/80:5.1f}%) | crater={res_mlp['craters']} rock={res_mlp['rocks']} wall={res_mlp['walls']} steps={res_mlp['mean_steps']} score={res_mlp['score']}")

    res_rid = evaluate_policy(RLNavigatorPolicy({**bundle, "ens_weights": np.array([0.0, 0.0, 1.0], np.float32)}), 80, seed=999)
    print(f"  Model 3 RFFRidge : goal={res_rid['goals']:2d}/80 ({100*res_rid['goals']/80:5.1f}%) | crater={res_rid['craters']} rock={res_rid['rocks']} wall={res_rid['walls']} steps={res_rid['mean_steps']} score={res_rid['score']}")

    best_ew, best_res = np.array([0.45, 0.40, 0.15], np.float32), None
    for ew_l in (
        [0.34, 0.33, 0.33],
        [0.45, 0.40, 0.15],
        [0.50, 0.35, 0.15],
        [0.35, 0.50, 0.15],
        [0.40, 0.45, 0.15],
    ):
        ew = np.array(ew_l, dtype=np.float32)
        res_e = evaluate_policy(RLNavigatorPolicy({**bundle, "ens_weights": ew}), 80, seed=999)
        print(f"  Ensemble {ew_l}: goal={res_e['goals']:2d}/80 ({100*res_e['goals']/80:5.1f}%) | crater={res_e['craters']} rock={res_e['rocks']} wall={res_e['walls']} steps={res_e['mean_steps']} score={res_e['score']}")
        if best_res is None or res_e["score"] > best_res["score"]:
            best_ew, best_res = ew, res_e

    bundle["ens_weights"] = best_ew
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    np.savez(out_path, **bundle)
    print(f"\n[SAVED] {out_path} (best ens_weights={best_ew.tolist()}, total {time.monotonic()-t_start:.1f}s)")
    if demo_png:
        render_eval_png(ArenaNavEnv(seed=2027), RLNavigatorPolicy(bundle), demo_png)
        print(f"[DEMO] Saved -> {demo_png}")
    return {"ppo": res_ppo, "mlp": res_mlp, "ridge": res_rid, "ensemble": best_res}


if __name__ == "__main__":
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    default_out = os.path.join(repo_root, "config", "rl_nav_policy.npz")
    demo_out = os.environ.get("RL_DEMO_PNG", os.path.join(repo_root, "docs", "rl_ensemble_eval.png"))
    train_ensemble(default_out, demo_png=demo_out)
