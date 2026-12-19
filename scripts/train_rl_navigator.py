#!/usr/bin/env python3
"""Train a pure-NumPy PPO Actor-Critic RL policy for the 9m x 5m rover arena.

Learns to navigate around randomized boulders and craters without colliding,
with comfortable clearance and no back-and-forth oscillation, using the 2.6 m
stereo sensor horizon on both Outbound (to Excavation Zone) and Return (to Berm).
"""

import math
import os
import time
from typing import List, Tuple

import cv2
import numpy as np

from navigation_core import plan_route
from rl_navigator import OBS_DIM, RAY_ANGLES_RAD, RLNavigatorPolicy, STEREO_RANGE_M, extract_rl_obs, normalize_angle


ARENA_W = 9.0
ARENA_H = 5.0
RES_M = 0.05
NX = 180
NY = 100

CRATERS = (
    (3.85, 3.70, 0.24),
    (4.35, 1.45, 0.23),
    (6.10, 2.75, 0.22),
)


class ArenaNavEnv:
    """Fast 2D physics + costmap simulator mirroring Gazebo rover kinematics & ESDF."""

    def __init__(self, seed: int = 42, sensor_range_m: float = STEREO_RANGE_M):
        self.rng = np.random.default_rng(seed)
        self.sensor_range_m = float(sensor_range_m)
        self.dt = 0.20
        self.max_speed = 0.62
        self.max_omega = 1.55

        yy, xx = np.mgrid[0:NY, 0:NX].astype(np.float32)
        self.gx = (xx + 0.5) * RES_M
        self.gy = (yy + 0.5) * RES_M

        k_rock_n = max(1, int(round(0.38 / RES_M)))
        self.k_rock = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k_rock_n + 1, 2 * k_rock_n + 1))
        k_crat_n = max(1, int(round(0.42 / RES_M)))
        self.k_crat = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k_crat_n + 1, 2 * k_crat_n + 1))

        self.true_grid = np.zeros((NY, NX), dtype=np.int8)
        self.obs_grid = np.full((NY, NX), -1, dtype=np.int8)
        self.rocks: List[Tuple[float, float, float]] = []
        self.state = (1.0, 3.25, 0.0)
        self.goal = (8.0, 2.5)
        self.subgoal = self.goal
        self._route_pts = []
        self.vx = 0.0
        self.wz = 0.0
        self.prev_w = 0.0
        self.slip = 0.20
        self.steps = 0
        self.max_steps = 200
        self.direct_mode = False

    def reset(self, return_leg: bool = False, direct_mode: bool = False) -> np.ndarray:
        self.direct_mode = bool(direct_mode)
        self.rocks = []
        for _ in range(6):
            for _try in range(40):
                bx = float(self.rng.uniform(2.35, 7.05))
                by = float(self.rng.uniform(0.75, 4.25))
                br = float(self.rng.uniform(0.24, 0.30))
                if any(math.hypot(bx - cx, by - cy) < 0.95 for cx, cy, _ in CRATERS):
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
        near = np.clip((0.60 - dist_m) / 0.60, 0.0, 1.0) * 65.0
        far = np.clip((1.15 - dist_m) / 1.15, 0.0, 1.0) * 24.0
        soft = np.clip(np.round(near + far), 0.0, 94.0).astype(np.int8)
        soft[hard] = 100
        self.true_grid = soft
        self.obs_grid = np.full((NY, NX), -1, dtype=np.int8)

        if not return_leg:
            self.state = (1.00, float(self.rng.uniform(2.6, 3.6)), float(self.rng.uniform(-0.25, 0.25)))
            self.goal = (float(self.rng.uniform(7.6, 8.2)), float(self.rng.uniform(1.1, 4.0)))
        else:
            self.state = (float(self.rng.uniform(7.6, 8.1)), float(self.rng.uniform(1.1, 4.0)),
                          math.pi + float(self.rng.uniform(-0.3, 0.3)))
            self.goal = (float(self.rng.uniform(1.25, 1.90)), float(self.rng.uniform(0.75, 1.50)))

        # Reveal starting zone around spawn
        self.obs_grid[:, :int(2.10 / RES_M)] = self.true_grid[:, :int(2.10 / RES_M)]
        self._reveal_fov()
        self.vx = 0.0
        self.wz = 0.0
        self.prev_w = 0.0
        self.slip = float(self.rng.uniform(0.10, 0.28))
        self.steps = 0
        self._expert_pdir = 0
        self._route_pts = []
        self._update_subgoal(replan=True)
        return self._obs()

    def _update_subgoal(self, replan: bool = False) -> None:
        if self.direct_mode or math.hypot(self.goal[0] - self.state[0], self.goal[1] - self.state[1]) < 1.8:
            self.subgoal = self.goal
            return
        if replan or not self._route_pts:
            # 2x coarsened grid (0.10 m/cell) with moderate unknown_weight so planner advances forward
            coarse = self.obs_grid[::2, ::2]
            self._route_pts = plan_route(coarse, RES_M * 2.0, self.state[:2], self.goal, unknown_weight=4.0) or []
        if len(self._route_pts) < 2:
            self.subgoal = self.goal
            return
        rx, ry = self.state[:2]
        for px, py in self._route_pts[1:]:
            if math.hypot(px - rx, py - ry) >= 1.45:
                self.subgoal = (px, py)
                return
        self.subgoal = self._route_pts[-1]

    def _reveal_fov(self) -> None:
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
        vis = ((d2 <= self.sensor_range_m ** 2) & (ang <= math.radians(58.0))) | (d2 <= 0.72 ** 2)
        self.obs_grid[iy0:iy1, ix0:ix1][vis] = self.true_grid[iy0:iy1, ix0:ix1][vis]

    def _obs(self) -> np.ndarray:
        return extract_rl_obs(
            self.obs_grid, RES_M, self.state, self.subgoal,
            self.vx, self.wz, self.prev_w, self.slip,
            self.max_speed, self.max_omega, self.sensor_range_m,
        )

    def expert_action(self) -> np.ndarray:
        """Fast vectorized rollout expert toward subgoal for warm-start demonstrations."""
        rx, ry, ryaw = self.state
        tx, ty = self.subgoal
        ang_err = normalize_angle(math.atan2(ty - ry, tx - rx) - ryaw)

        spds = np.array([0.0, 0.16, 0.35, 0.58], dtype=np.float32)
        ws = np.linspace(-self.max_omega, self.max_omega, 15, dtype=np.float32)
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
        for step_i in range(7):
            tv = vf if step_i < 5 else np.zeros_like(vf)
            tw = wf if step_i < 5 else np.zeros_like(wf)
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
            blk |= oob | (gc >= hard_lim) | ((gc < 0) & (vf > 0.26))
            cpen += np.where(gc >= 0, gc.astype(np.float32) / 95.0, 0.20)
        blk |= (vf < 0.05) & (np.abs(wf) < 0.65)
        # Never park/spin at v=0 if any moving arc (>= 0.15 m/s) is collision-free
        if np.any((~blk) & (vf >= 0.15)):
            blk |= (vf < 0.15)

        if np.any(~blk):
            rem = np.hypot(tx - px, ty - py)
            tbrg = np.arctan2(ty - py, tx - px)
            herr = np.abs(np.arctan2(np.sin(tbrg - pyaw), np.cos(tbrg - pyaw)))
            sc = -2.8 * rem - 0.65 * herr + 1.85 * vf - 0.45 * cpen - 0.18 * np.abs(wf - self.prev_w)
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
        self._update_subgoal(replan=(self.steps % 8 == 0))

        ix = max(0, min(NX - 1, int(nx / RES_M)))
        iy = max(0, min(NY - 1, int(ny / RES_M)))
        cell_cost = int(self.true_grid[iy, ix])

        hit_rock = any(math.hypot(nx - bx, ny - by) < (br + 0.32) for bx, by, br in self.rocks)
        hit_crater = any(math.hypot(nx - cx, ny - cy) < (cr + 0.34) for cx, cy, cr in CRATERS)
        hit_wall = nx < 0.36 or nx > ARENA_W - 0.36 or ny < 0.36 or ny > ARENA_H - 0.36

        new_dist = math.hypot(self.goal[0] - nx, self.goal[1] - ny)
        reward = 4.5 * (prev_dist - new_dist)
        reward -= 0.14 * (max(0, cell_cost) / 95.0)
        reward -= 0.08 * abs(cmd_w - self.prev_w)
        if eff_v < 0.08:
            reward -= 0.05
        self.prev_w = cmd_w

        done = False
        info = {"outcome": "running"}
        if cell_cost >= 98:
            reward -= 1.2
        if hit_crater or hit_rock or hit_wall:
            reward -= 25.0
            done = True
            info["outcome"] = "collision"
        elif new_dist <= 0.42:
            reward += 30.0
            done = True
            info["outcome"] = "goal"
        elif self.steps >= self.max_steps:
            done = True
            info["outcome"] = "timeout"
        return self._obs(), float(reward), done, info


def render_eval_png(env: ArenaNavEnv, policy: RLNavigatorPolicy, png_path: str) -> None:
    """Render 4 held-out arena rollouts (rocks, craters, RL trajectory) to a visual grid image."""
    panels = []
    for ep in range(4):
        o = env.reset(return_leg=bool(ep % 2), direct_mode=False)
        pts = [env.state[:2]]
        done = False
        outcome = "timeout"
        while not done:
            av, aw = policy.predict_vw(o, env.max_speed, env.max_omega)
            an = np.array([2.0 * (av / env.max_speed) - 1.0, aw / env.max_omega], dtype=np.float32)
            o, _, done, info = env.step(an)
            pts.append(env.state[:2])
            outcome = info["outcome"]
        # Draw 360x200 arena panel (scale = 40 px/m)
        sc = 40.0
        img = np.full((int(ARENA_H * sc), int(ARENA_W * sc), 3), (242, 234, 218), dtype=np.uint8)
        soft_mask = (env.true_grid > 0) & (env.true_grid < 100)
        img[cv2.resize(soft_mask.astype(np.uint8), (360, 200), interpolation=cv2.INTER_NEAREST) > 0] = (210, 224, 236)
        cv2.rectangle(img, (0, 0), (359, 199), (60, 60, 60), 14)
        for bx, by, br in env.rocks:
            px, py = int(bx * sc), int((ARENA_H - by) * sc)
            cv2.circle(img, (px, py), int((br + 0.45) * sc), (175, 190, 210), 1)
            cv2.circle(img, (px, py), int(br * sc), (55, 65, 85), -1)
        for cx, cy, cr in CRATERS:
            px, py = int(cx * sc), int((ARENA_H - cy) * sc)
            cv2.circle(img, (px, py), int((cr + 0.55) * sc), (80, 120, 255), 1)
            cv2.circle(img, (px, py), int(cr * sc), (35, 60, 210), -1)
        for p0, p1 in zip(pts[:-1], pts[1:]):
            cv2.line(
                img,
                (int(p0[0] * sc), int((ARENA_H - p0[1]) * sc)),
                (int(p1[0] * sc), int((ARENA_H - p1[1]) * sc)),
                (200, 90, 10), 2,
            )
        gx, gy = int(env.goal[0] * sc), int((ARENA_H - env.goal[1]) * sc)
        cv2.circle(img, (gx, gy), 7, (30, 185, 50), -1)
        leg = "RETURN" if ep % 2 else "OUTBOUND"
        col_txt = (20, 145, 30) if outcome == "goal" else (20, 30, 220)
        cv2.putText(img, f"{leg}: {outcome.upper()} ({len(pts)} steps)", (12, 22), 0, 0.52, col_txt, 2)
        panels.append(img)
    canvas = np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:])])
    os.makedirs(os.path.dirname(os.path.abspath(png_path)), exist_ok=True)
    cv2.imwrite(png_path, canvas)


def train_ppo(out_path: str, total_updates: int = 30, batch_steps: int = 1024, seed: int = 7, demo_png: str = "") -> dict:
    rng = np.random.default_rng(seed)
    env = ArenaNavEnv(seed=seed)
    t_start = time.monotonic()

    def _init(in_d, out_d, scale=0.5):
        return (rng.standard_normal((in_d, out_d), dtype=np.float32) * (scale / math.sqrt(in_d)))

    params = {
        "W1": _init(OBS_DIM, 96, 1.0), "b1": np.zeros(96, np.float32),
        "W2": _init(96, 96, 1.0), "b2": np.zeros(96, np.float32),
        "W_mu": _init(96, 2, 0.1), "b_mu": np.array([0.4, 0.0], np.float32),
        "log_std": np.array([-1.65, -1.65], np.float32),
        "W_v": _init(96, 1, 0.2), "b_v": np.zeros(1, np.float32),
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
                    params[k] -= 4e-3 * (m_bc[k] / (1.0 - 0.9 ** t_bc)) / (np.sqrt(v_bc[k] / (1.0 - 0.999 ** t_bc)) + 1e-8)

    # Round 1: Pure expert demonstrations + Round 2: DAgger on-policy recovery demonstrations
    bc_x, bc_a = [], []
    bc_goals = 0
    for ep in range(44):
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
    _fit_bc(np.asarray(bc_x, dtype=np.float32), np.asarray(bc_a, dtype=np.float32), epochs=34)

    for _dag in range(2):
        dag_pol = RLNavigatorPolicy(params)
        for ep in range(28):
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
        _fit_bc(np.asarray(bc_x, dtype=np.float32), np.asarray(bc_a, dtype=np.float32), epochs=28)

    print(f"[RL] Warm-start DAgger ({bc_goals}/44 base, {len(bc_x)} samples) done in {time.monotonic()-t_start:.1f}s; starting PPO...")
    lr = 6e-4
    m_adam = {k: np.zeros_like(v) for k, v in params.items()}
    v_adam = {k: np.zeros_like(v) for k, v in params.items()}
    adam_t = 0
    gamma, lam, clip_eps = 0.985, 0.95, 0.20

    def _quick_eval(cur_p: dict, ev_seed: int = 700) -> Tuple[int, int, float]:
        det_pol = RLNavigatorPolicy(cur_p)
        ev_env = ArenaNavEnv(seed=ev_seed)
        eg = ec = 0
        for k in range(16):
            eo = ev_env.reset(return_leg=bool(k % 2), direct_mode=False)
            edone = False
            while not edone:
                av, aw = det_pol.predict_vw(eo, ev_env.max_speed, ev_env.max_omega)
                an = np.array([2.0 * (av / ev_env.max_speed) - 1.0, aw / ev_env.max_omega], dtype=np.float32)
                eo, _, edone, einfo = ev_env.step(an)
            if einfo["outcome"] == "goal":
                eg += 1
            elif einfo["outcome"] == "collision":
                ec += 1
        return eg, ec, (eg / 16.0 - 0.5 * (ec / 16.0))

    bc_g, bc_c, best_rate = _quick_eval(params, ev_seed=700)
    print(f"[RL] BC baseline eval={bc_g}/16 coll={bc_c}/16")
    best_params = {k: v.copy() for k, v in params.items()}

    for upd in range(1, total_updates + 1):
        obs_b, act_b, logp_b, rew_b, val_b, done_b = [], [], [], [], [], []
        ep_outcomes = []
        obs = env.reset(return_leg=bool(upd % 2))
        ep_steps = 0
        std = np.exp(np.clip(params["log_std"], -2.0, 0.0))

        while len(obs_b) < batch_steps:
            h1 = np.tanh(obs @ params["W1"] + params["b1"])
            h2 = np.tanh(h1 @ params["W2"] + params["b2"])
            mu = np.tanh(h2 @ params["W_mu"] + params["b_mu"])
            val = float((h2 @ params["W_v"] + params["b_v"])[0])
            noise = rng.standard_normal(2, dtype=np.float32) * std
            act = np.clip(mu + noise, -1.0, 1.0)
            logp = float(-0.5 * np.sum(((act - mu) / std) ** 2 + 2.0 * np.log(std) + math.log(2.0 * math.pi)))

            next_obs, rew, done, info = env.step(act)
            obs_b.append(obs); act_b.append(act); logp_b.append(logp)
            rew_b.append(rew); val_b.append(val); done_b.append(done)
            ep_steps += 1
            if done:
                ep_outcomes.append(info["outcome"])
                obs = env.reset(return_leg=bool((len(ep_outcomes) + upd) % 2))
                ep_steps = 0
            else:
                obs = next_obs

        # Bootstrap last value & compute GAE
        h1_l = np.tanh(obs @ params["W1"] + params["b1"])
        h2_l = np.tanh(h1_l @ params["W2"] + params["b2"])
        next_val = float((h2_l @ params["W_v"] + params["b_v"])[0])

        n = len(rew_b)
        adv = np.zeros(n, dtype=np.float32)
        gae = 0.0
        for i in range(n - 1, -1, -1):
            nv = 0.0 if done_b[i] else (next_val if i == n - 1 else val_b[i + 1])
            delta = rew_b[i] + gamma * nv - val_b[i]
            gae = delta + gamma * lam * (0.0 if done_b[i] else gae)
            adv[i] = gae
        ret = adv + np.asarray(val_b, dtype=np.float32)
        adv = (adv - adv.mean()) / (adv.std() + 1e-6)

        X = np.asarray(obs_b, dtype=np.float32)
        A = np.asarray(act_b, dtype=np.float32)
        OLP = np.asarray(logp_b, dtype=np.float32)

        # PPO mini-batch updates
        idx_all = np.arange(n)
        for _epoch in range(4):
            rng.shuffle(idx_all)
            for s0 in range(0, n, 256):
                mb = idx_all[s0:s0 + 256]
                xb, ab, olpb, advb, retb = X[mb], A[mb], OLP[mb], adv[mb], ret[mb]
                m_sz = float(len(mb))

                h1 = np.tanh(xb @ params["W1"] + params["b1"])
                h2 = np.tanh(h1 @ params["W2"] + params["b2"])
                raw_mu = h2 @ params["W_mu"] + params["b_mu"]
                mu = np.tanh(raw_mu)
                v_pred = (h2 @ params["W_v"] + params["b_v"]).reshape(-1)

                std_c = np.exp(np.clip(params["log_std"], -2.0, 0.0))
                diff = ab - mu
                lp = -0.5 * np.sum((diff / std_c) ** 2 + 2.0 * np.log(std_c) + math.log(2.0 * math.pi), axis=1)
                ratio = np.exp(np.clip(lp - olpb, -10.0, 10.0))
                s1 = ratio * advb
                s2 = np.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advb
                unclipped = (ratio <= 1.0 + clip_eps) & (advb >= 0.0) | (ratio >= 1.0 - clip_eps) & (advb < 0.0)
                d_lp = -np.where(unclipped, ratio * advb, 0.0) / m_sz  # minimize -surrogate

                d_mu = d_lp[:, None] * (diff / (std_c ** 2))
                d_raw_mu = d_mu * (1.0 - mu ** 2)
                d_log_std = np.sum(d_lp[:, None] * (((diff / std_c) ** 2) - 1.0), axis=0)

                d_v = (v_pred - retb)[:, None] / m_sz
                g_W_mu = h2.T @ d_raw_mu
                g_b_mu = d_raw_mu.sum(axis=0)
                g_W_v = h2.T @ d_v
                g_b_v = d_v.sum(axis=0)

                d_h2 = d_raw_mu @ params["W_mu"].T + 0.5 * (d_v @ params["W_v"].T)
                d_z2 = d_h2 * (1.0 - h2 ** 2)
                g_W2 = h1.T @ d_z2
                g_b2 = d_z2.sum(axis=0)

                d_h1 = d_z2 @ params["W2"].T
                d_z1 = d_h1 * (1.0 - h1 ** 2)
                g_W1 = xb.T @ d_z1
                g_b1 = d_z1.sum(axis=0)

                grads = {
                    "W1": g_W1, "b1": g_b1, "W2": g_W2, "b2": g_b2,
                    "W_mu": g_W_mu, "b_mu": g_b_mu, "log_std": d_log_std,
                    "W_v": g_W_v, "b_v": g_b_v,
                }
                adam_t += 1
                lr_cur = lr * max(0.25, 1.0 - upd / float(total_updates + 1))
                for k, g in grads.items():
                    g_clip = np.clip(g, -1.0, 1.0)
                    m_adam[k] = 0.9 * m_adam[k] + 0.1 * g_clip
                    v_adam[k] = 0.999 * v_adam[k] + 0.001 * (g_clip ** 2)
                    mh = m_adam[k] / (1.0 - 0.9 ** adam_t)
                    vh = v_adam[k] / (1.0 - 0.999 ** adam_t)
                    params[k] -= lr_cur * mh / (np.sqrt(vh) + 1e-8)
                params["log_std"] = np.clip(params["log_std"], -2.0, -0.5)

        goals = sum(1 for o in ep_outcomes if o == "goal")
        colls = sum(1 for o in ep_outcomes if o == "collision")
        rate = goals / max(1, len(ep_outcomes))
        if upd % 8 == 0 or upd == total_updates:
            eg, ec, det_rate = _quick_eval(params, ev_seed=700)
            if det_rate >= best_rate:
                best_rate = det_rate
                best_params = {k: v.copy() for k, v in params.items()}
            print(f"[RL] update={upd:2d}/{total_updates} eps={len(ep_outcomes):2d} train_goal={100*rate:5.1f}% coll={colls:2d} eval={eg}/16 coll={ec} ({time.monotonic()-t_start:.1f}s)")

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    np.savez(out_path, **best_params)

    # Zero-shot evaluation on 60 unseen randomized arenas (30 outbound + 30 return)
    eval_env = ArenaNavEnv(seed=999)
    policy = RLNavigatorPolicy(best_params)
    eval_goals = eval_colls = 0
    for ep in range(60):
        o = eval_env.reset(return_leg=bool(ep % 2), direct_mode=False)
        done = False
        while not done:
            act_v, act_w = policy.predict_vw(o, eval_env.max_speed, eval_env.max_omega)
            a_norm = np.array([2.0 * (act_v / eval_env.max_speed) - 1.0, act_w / eval_env.max_omega], dtype=np.float32)
            o, _, done, info = eval_env.step(a_norm)
        if info["outcome"] == "goal":
            eval_goals += 1
        elif info["outcome"] == "collision":
            eval_colls += 1
    print(f"[RL EVAL] 60 held-out arenas: goal={eval_goals}/60 ({100*eval_goals/60:.1f}%), collisions={eval_colls}/60")
    if demo_png:
        render_eval_png(ArenaNavEnv(seed=2027), policy, demo_png)
        print(f"[RL DEMO] Saved trajectory plot -> {demo_png}")
    return {"eval_goals": eval_goals, "eval_colls": eval_colls}


if __name__ == "__main__":
    default_out = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "rl_nav_policy.npz"
    )
    demo_out = os.environ.get("RL_DEMO_PNG", "")
    train_ppo(default_out, demo_png=demo_out)
