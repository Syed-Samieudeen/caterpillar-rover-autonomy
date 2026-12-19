#!/usr/bin/env python3
"""Reinforcement-learning navigation policy & egocentric observation builder for the 9x5 arena."""

import math
import os
from typing import Optional, Tuple

import numpy as np


OBS_DIM = 20
RAY_ANGLES_RAD = np.linspace(-math.radians(105.0), math.radians(105.0), 11, dtype=np.float32)
STEREO_RANGE_M = 2.60


def normalize_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def extract_rl_obs(
    grid_np: np.ndarray,
    res_m: float,
    rover_world: Tuple[float, float, float],
    target_xy: Tuple[float, float],
    actual_vx: float,
    actual_wz: float,
    prev_w: float,
    slip_ratio: float,
    max_speed: float = 0.62,
    max_omega: float = 1.55,
    sensor_range_m: float = STEREO_RANGE_M,
) -> np.ndarray:
    """Build the 20-D egocentric RL state vector from the live costmap and rover state."""
    rx, ry, ryaw = rover_world
    tx, ty = target_xy
    dx = tx - rx
    dy = ty - ry
    dist = math.hypot(dx, dy)
    ang_err = normalize_angle(math.atan2(dy, dx) - ryaw)

    h, w = grid_np.shape
    steps = np.arange(0.20, sensor_range_m + 0.05, 0.12, dtype=np.float32)  # 21 steps along each ray
    # Cast 3 sub-rays (-7, 0, +7 deg) per sector and take min clearance so boulders never hide in ray gaps
    sub_offsets = np.array([-math.radians(7.0), 0.0, math.radians(7.0)], dtype=np.float32)
    beam_angles = ryaw + (RAY_ANGLES_RAD[:, None] + sub_offsets[None, :]).ravel()  # (33,)
    xs = rx + np.cos(beam_angles)[:, None] * steps[None, :]
    ys = ry + np.sin(beam_angles)[:, None] * steps[None, :]
    ix = np.floor(xs / res_m).astype(np.int32)
    iy = np.floor(ys / res_m).astype(np.int32)
    in_bounds = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
    ix_c = np.clip(ix, 0, w - 1)
    iy_c = np.clip(iy, 0, h - 1)
    sampled_33 = np.where(in_bounds, grid_np[iy_c, ix_c], 100).reshape(11, 3, len(steps))
    sampled = np.max(sampled_33, axis=1)  # conservative worst-case cost across each 14-deg beam

    # Blocked when lethal (>=95); unknown (-1) counts as cautious mid-cost (55) unless out of bounds
    lethal = sampled >= 95
    first_hit = np.where(np.any(lethal, axis=1), np.argmax(lethal, axis=1), len(steps))
    ray_clear = np.clip(steps[np.minimum(first_hit, len(steps) - 1)] / sensor_range_m, 0.0, 1.0)
    ray_clear = np.where(first_hit == len(steps), 1.0, ray_clear)
    soft_vals = np.where(sampled < 0, 35.0, np.where(sampled >= 95, 95.0, sampled.astype(np.float32)))
    ray_soft = np.mean(soft_vals[:, :6], axis=1) / 95.0
    # Preserve true physical distance to lethal obstacle; apply gentle soft-cost tiebreak only when clear
    ray_feat = np.where(
        ray_clear > 0.35,
        np.clip(ray_clear - 0.10 * ray_soft, 0.30, 1.0),
        ray_clear,
    ).astype(np.float32)

    cur_ix = max(0, min(w - 1, int(rx / res_m)))
    cur_iy = max(0, min(h - 1, int(ry / res_m)))
    cur_val = float(grid_np[cur_iy, cur_ix])
    cur_cost = 0.5 if cur_val < 0 else min(1.0, cur_val / 100.0)
    wall_clear = min(rx, 9.0 - rx, ry, 5.0 - ry) / 1.5

    obs = np.empty(OBS_DIM, dtype=np.float32)
    obs[0] = min(1.0, dist / 4.0)
    obs[1] = math.cos(ang_err)
    obs[2] = math.sin(ang_err)
    obs[3:14] = ray_feat
    obs[14] = cur_cost
    obs[15] = max(-1.0, min(1.0, actual_vx / max(0.1, max_speed)))
    obs[16] = max(-1.0, min(1.0, actual_wz / max(0.1, max_omega)))
    obs[17] = max(-1.0, min(1.0, prev_w / max(0.1, max_omega)))
    obs[18] = max(0.0, min(1.0, slip_ratio))
    obs[19] = max(0.0, min(1.0, wall_clear))
    return obs


class RLNavigatorPolicy:
    """Fast pure-NumPy PPO Actor-Critic policy for rock/crater-free rover navigation."""

    def __init__(self, weights: dict):
        self.W1 = weights["W1"].astype(np.float32)
        self.b1 = weights["b1"].astype(np.float32)
        self.W2 = weights["W2"].astype(np.float32)
        self.b2 = weights["b2"].astype(np.float32)
        self.W_mu = weights["W_mu"].astype(np.float32)
        self.b_mu = weights["b_mu"].astype(np.float32)
        self.W_v = weights["W_v"].astype(np.float32)
        self.b_v = weights["b_v"].astype(np.float32)

    @classmethod
    def load(cls, path: str) -> Optional["RLNavigatorPolicy"]:
        if not path or not os.path.isfile(path):
            return None
        data = np.load(path)
        return cls({k: data[k] for k in data.files})

    def forward(self, obs: np.ndarray) -> Tuple[np.ndarray, float]:
        x = np.asarray(obs, dtype=np.float32)
        h1 = np.tanh(x @ self.W1 + self.b1)
        h2 = np.tanh(h1 @ self.W2 + self.b2)
        mu = np.tanh(h2 @ self.W_mu + self.b_mu)
        val = float((h2 @ self.W_v + self.b_v).reshape(-1)[0])
        return mu, val

    def predict_vw(self, obs: np.ndarray, max_speed: float = 0.62, max_omega: float = 1.55) -> Tuple[float, float]:
        mu, _ = self.forward(obs)
        # Forward speed scaled [0.0 .. max_speed], angular velocity [-max_omega .. +max_omega]
        v = float(np.clip(0.5 * (mu[0] + 1.0), 0.0, 1.0) * max_speed)
        w = float(np.clip(mu[1], -1.0, 1.0) * max_omega)
        return v, w
