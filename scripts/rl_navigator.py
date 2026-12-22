#!/usr/bin/env python3
"""Predictive navigation ensemble (PPO + Residual SiLU MLP + RFF Ridge) & 4m egocentric obs builder."""

import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np


OBS_DIM = 20
RAY_ANGLES_RAD = np.linspace(-math.radians(105.0), math.radians(105.0), 11, dtype=np.float32)
STEREO_RANGE_M = 4.00


def normalize_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def _silu(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -20.0, 20.0)
    return xc / (1.0 + np.exp(-xc))


def extract_rl_obs(
    grid_np: np.ndarray,
    res_m: float,
    rover_world: Tuple[float, float, float],
    target_xy: Tuple[float, float],
    actual_vx: float,
    actual_wz: float,
    prev_w: float,
    slip_ratio: float,
    max_speed: float = 1.05,
    max_omega: float = 1.65,
    sensor_range_m: float = STEREO_RANGE_M,
) -> np.ndarray:
    """Build the 20-D egocentric predictive state vector from the live costmap & rover state."""
    rx, ry, ryaw = rover_world
    tx, ty = target_xy
    dx = tx - rx
    dy = ty - ry
    dist = math.hypot(dx, dy)
    ang_err = normalize_angle(math.atan2(dy, dx) - ryaw)

    h, w = grid_np.shape
    step_m = max(0.12, sensor_range_m / 24.0)
    steps = np.arange(0.20, sensor_range_m + 0.05, step_m, dtype=np.float32)
    # Cast 3 sub-rays (-7, 0, +7 deg) per sector and take worst-case cost so boulders/craters never hide in gaps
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
    sampled = np.max(sampled_33, axis=1)

    lethal = sampled >= 95
    first_hit = np.where(np.any(lethal, axis=1), np.argmax(lethal, axis=1), len(steps))
    ray_clear = np.clip(steps[np.minimum(first_hit, len(steps) - 1)] / sensor_range_m, 0.0, 1.0)
    ray_clear = np.where(first_hit == len(steps), 1.0, ray_clear)
    soft_vals = np.where(sampled < 0, 35.0, np.where(sampled >= 95, 95.0, sampled.astype(np.float32)))
    ray_soft = np.mean(soft_vals[:, :8], axis=1) / 95.0
    ray_feat = np.where(
        ray_clear > 0.30,
        np.clip(ray_clear - 0.12 * ray_soft, 0.25, 1.0),
        ray_clear,
    ).astype(np.float32)

    cur_ix = max(0, min(w - 1, int(rx / res_m)))
    cur_iy = max(0, min(h - 1, int(ry / res_m)))
    cur_val = float(grid_np[cur_iy, cur_ix])
    cur_cost = 0.5 if cur_val < 0 else min(1.0, cur_val / 100.0)
    wall_clear = min(rx, 9.0 - rx, ry, 5.0 - ry) / 1.5

    obs = np.empty(OBS_DIM, dtype=np.float32)
    obs[0] = min(1.0, dist / 5.0)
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
    """Fast pure-NumPy 3-model ensemble predictive navigator (PPO + Residual MLP + RFF Ridge).

    Backward-compatible with legacy single-model PPO `.npz` files containing `W1..b_v`.
    """

    def __init__(self, weights: Dict[str, np.ndarray]):
        # Model 1: PPO Actor-Critic (tanh MLP)
        self.W1 = weights["W1"].astype(np.float32)
        self.b1 = weights["b1"].astype(np.float32)
        self.W2 = weights["W2"].astype(np.float32)
        self.b2 = weights["b2"].astype(np.float32)
        self.W_mu = weights["W_mu"].astype(np.float32)
        self.b_mu = weights["b_mu"].astype(np.float32)
        self.W_v = weights["W_v"].astype(np.float32)
        self.b_v = weights["b_v"].astype(np.float32)

        # Model 2 (optional): Residual SiLU MLP (DAgger)
        self.has_mlp = "m2_W1" in weights
        if self.has_mlp:
            self.m2_W1 = weights["m2_W1"].astype(np.float32)
            self.m2_b1 = weights["m2_b1"].astype(np.float32)
            self.m2_W2 = weights["m2_W2"].astype(np.float32)
            self.m2_b2 = weights["m2_b2"].astype(np.float32)
            self.m2_Wo = weights["m2_Wo"].astype(np.float32)
            self.m2_bo = weights["m2_bo"].astype(np.float32)

        # Model 3 (optional): Random Fourier Feature Ridge Regressor
        self.has_ridge = "rff_W" in weights
        if self.has_ridge:
            self.rff_W = weights["rff_W"].astype(np.float32)
            self.rff_b = weights["rff_b"].astype(np.float32)
            self.rff_beta = weights["rff_beta"].astype(np.float32)
            self.rff_scale = float(np.asarray(weights["rff_scale"]).reshape(-1)[0])
            self.rff_mean = weights["rff_mean"].astype(np.float32)
            self.rff_std = np.maximum(1e-4, weights["rff_std"].astype(np.float32))

        if "ens_weights" in weights:
            ew = np.asarray(weights["ens_weights"], dtype=np.float32).reshape(-1)
            self.ens_weights = ew / max(1e-6, float(np.sum(ew)))
        else:
            self.ens_weights = np.array([1.0], dtype=np.float32)

        self.model_names: List[str] = ["PPO"]
        if self.has_mlp:
            self.model_names.append("ResMLP")
        if self.has_ridge:
            self.model_names.append("RFFRidge")

    @classmethod
    def load(cls, path: str) -> Optional["RLNavigatorPolicy"]:
        if not path or not os.path.isfile(path):
            return None
        data = np.load(path)
        return cls({k: data[k] for k in data.files})

    def forward(self, obs: np.ndarray) -> Tuple[np.ndarray, float]:
        """Forward pass of Model 1 (PPO actor-critic)."""
        x = np.asarray(obs, dtype=np.float32)
        h1 = np.tanh(x @ self.W1 + self.b1)
        h2 = np.tanh(h1 @ self.W2 + self.b2)
        mu = np.tanh(h2 @ self.W_mu + self.b_mu)
        val = float((h2 @ self.W_v + self.b_v).reshape(-1)[0])
        return mu, val

    def _forward_mlp(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float32)
        h1 = _silu(x @ self.m2_W1 + self.m2_b1)
        h2 = _silu(h1 @ self.m2_W2 + self.m2_b2) + h1
        return np.tanh(h2 @ self.m2_Wo + self.m2_bo)

    def _forward_ridge(self, obs: np.ndarray) -> np.ndarray:
        xn = (np.asarray(obs, dtype=np.float32) - self.rff_mean) / self.rff_std
        z = np.cos(xn @ self.rff_W + self.rff_b) * self.rff_scale
        feat = np.concatenate([z, xn, np.ones(1, dtype=np.float32)], axis=0)
        return np.clip(feat @ self.rff_beta, -1.0, 1.0)

    def predict_ensemble(self, obs: np.ndarray) -> Tuple[np.ndarray, float]:
        """Return weighted-mean normalized action [-1, 1]^2 and inter-model agreement % (0..100)."""
        mu_ppo, _ = self.forward(obs)
        preds = [mu_ppo]
        if self.has_mlp:
            preds.append(self._forward_mlp(obs))
        if self.has_ridge:
            preds.append(self._forward_ridge(obs))
        if len(preds) == 1:
            return mu_ppo, 92.0
        arr = np.stack(preds, axis=0)  # (M, 2)
        ew = self.ens_weights[:len(preds)]
        ew = ew / max(1e-6, float(np.sum(ew)))
        mean_act = (ew[:, None] * arr).sum(axis=0)
        # Disagreement std -> agreement confidence % (std=0 => 99%, std=0.5 => ~65%)
        spread = float(np.sqrt(np.mean(np.sum((arr - mean_act[None, :]) ** 2, axis=1))))
        conf_pct = float(np.clip(100.0 * math.exp(-1.15 * spread), 40.0, 99.5))
        return np.clip(mean_act, -1.0, 1.0), conf_pct

    def predict_with_confidence(
        self, obs: np.ndarray, max_speed: float = 1.05, max_omega: float = 1.65
    ) -> Tuple[float, float, float]:
        act, conf_pct = self.predict_ensemble(obs)
        v = float(np.clip(0.5 * (act[0] + 1.0), 0.0, 1.0) * max_speed)
        w = float(np.clip(act[1], -1.0, 1.0) * max_omega)
        return v, w, conf_pct

    def predict_vw(self, obs: np.ndarray, max_speed: float = 1.05, max_omega: float = 1.65) -> Tuple[float, float]:
        v, w, _ = self.predict_with_confidence(obs, max_speed, max_omega)
        return v, w
