# OV9281 Stereo Calibration & Depth-Bias Root-Cause Report

- **Date:** 2026-12-19
- **OS / Runtime:** Ubuntu 22.04.5 LTS (`x86_64`), Python 3.10.12, OpenCV 4.5.4, NumPy 1.21.5, PyYAML 5.4.1
- **Run Directory:** `calib_runs/20261219_091530/`
- **Installed YAML:** `config/ov9281_stereo_calib.yaml` (template preserved at `config/ov9281_stereo_calib.template.yaml`)
- **Hardware Sync:** `hardware_sync_verified: false` (USB 2.0 `openaicam` UVC capture is not FSYNC hardware-synced)

## 1. Camera Mapping & Capture Settings

- **LEFT:** `/dev/video4` (`usb-0:5`) — confirmed by stereo parallax (`x_video4 - x_video2 = +243.7 px > 0` on upright images)
- **RIGHT:** `/dev/video2` (`usb-0:2`)
- **Excluded:** `/dev/video0` (built-in laptop webcam)
- **Resolution & Format:** `1280×720` MJPG (maximum mode exposed by camera firmware; `1280×800` and uncompressed `GREY`/`YUYV` are not exposed)
- **Manual Controls:** `auto_exposure=1`, `exposure_time_absolute=140`, `gain=4`, `white_balance_automatic=0`, 30-frame warmup discard, burst-of-5 sharpest frame selection
- **Rig Stability During Capture:** Background template match `pair 001 → pair 057`: LEFT `dx=+0, dy=+0 px` (`corr=0.915`), RIGHT `dx=+1, dy=+0 px` (`corr=0.996`)

## 2. Board & Baseline Measurements

- **Target:** Plain `10×7` chessboard (`9×6` inner corners) taped flat to clear rigid acrylic sheet
- **Measured Square Size:** `5 squares = 120.99 mm` → **`square_m = 0.024198 m`** (`+0.825%` larger than nominal `24.000 mm` spec — flagged `> 0.5%`)
- **Caliper Baseline:** **`244.00 mm`** (`0.244 m`)
- **Calibrated Baseline:** **`243.97 mm`** (**`−0.03 mm` error**, well below the `2.0 mm` flag)

## 3. Model Selection & Solver Results (80/20 Train/Held-Out Split)

`57` sharp pairs captured (`46` train / `11` held-out validation).

| Model | Stereo RMS | Baseline | `P1_fx` / `(cx, cy)` | Train Epi | Val Epi | Decision |
|---|---:|---:|---:|---:|---:|---|
| 8-param (`CALIB_RATIONAL_MODEL`) | `0.294 px` | `243.69 mm` | `576.8 / (596.6, 347.4)` | `0.304 px` | `0.196 px` | **Rejected** (`D2` exploded to `+73 / −106`) |
| 5-param (`k1,k2,p1,p2,k3`) | `0.295 px` | `243.67 mm` | `2010.7 / (2179.0, 1001.6)` | `1.056 px` | `0.668 px` | **Rejected** (`k3` folded over unvisited corner) |
| **4-param (`CALIB_FIX_K3`, kept 44/46)** | **`0.384 px`** | **`243.97 mm`** | **`587.9 / (618.7, 347.6)`** | **`0.290 px`** | **`0.272 px`** | **Selected** (clean, centered, zero overfitting) |

- **Dropped outlier views (2):** `left_004.png` (`1.059 px`), `left_049.png` (`1.364 px`)
- **Mono RMS:** Left `0.337 px` | Right `0.264 px`
- **Distortion coefficients:**
  - `D1 = [-0.02998, -0.00241, -0.00057, +0.00263, 0.0]`
  - `D2 = [-0.06838, +0.04286, -0.00034, +0.00150, 0.0]`
- **Corner undistortion check:** `D1` `[[-1.25,-0.69],[1.36,-0.69],[1.37,0.78],[-1.26,0.78]]`, `D2` `[[-1.14,-0.66],[1.19,-0.65],[1.19,0.66],[-1.14,0.67]]` (no foldover)
- **Held-out `Z_stereo − Z_pnp` (11 views, `0.32–0.87 m`):** **`mean = 0.00 cm, std = 0.14 cm`** (max `±0.24 cm` / `±0.39%`)
- **Repo `--validate`:** **`[CALIB] PASS`**
- **Visual check:** `rectified_check.png` (horizontal lines align across full frame)

## 4. Live `640×360` Depth Accuracy & Root-Cause Diagnosis

Exact pixel-center scaling applied (`sx = sy = 0.5`):
`fx = 293.9706`, `cx = (618.7126 + 0.5)*0.5 - 0.5 = 309.1063`, `cy = (347.5620 + 0.5)*0.5 - 0.5 = 173.5310`, `Tx = -71.719791` (`-fx*B` exact to `0.000000`).

30 frames per distance, `StereoSGBM-3WAY + WLS` (`numDisparities = 176`, `minDisparity = 0`, `/16.0` exact), pure board-only ROI:

| Distance | Z_true (m) | Z_meas (m) | Std (cm) | Exp d (px) | Meas d (px) | Δd (px) | Err before | Err after `d + 2.231` | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0.50 m | 0.500 | 0.4393 | 0.28 | 143.44 | 163.27 | +19.83 | −6.07 cm (−12.14%) | — | Hand-held tape-origin offset |
| 0.75 m | 0.750 | 0.8089 | 0.11 | 95.63 | 88.66 | −6.97 | +5.89 cm (+7.86%) | — | User confirmed actual was `80.89 cm` |
| **1.00 m** | 1.000 | 1.0324 | 0.82 | 71.72 | 69.47 | **−2.25** | +3.24 cm (+3.24%) | **+0.03 cm (+0.03%)** | Rigid floor, board-only ROI |
| **1.25 m** | 1.250 | 1.2970 | 0.84 | 57.38 | 55.30 | **−2.08** | +4.70 cm (+3.76%) | **−0.33 cm (−0.26%)** | Rigid floor, board-only ROI |
| **1.50 m** | 1.500 | 1.5755 | 0.62 | 47.81 | 45.52 | **−2.29** | +7.55 cm (+5.03%) | **+0.19 cm (+0.12%)** | Rigid floor, board-only ROI |
| **2.00 m** | 2.000 | 2.1383 | 4.25 | 35.86 | 33.55 | **−2.31** | +13.83 cm (+6.91%) | **+0.42 cm (+0.21%)** | Rigid floor, board-only ROI |
| 2.50 m | 2.500 | 2.8730 | 3.18 | 28.69 | 24.97 | −3.72 | +37.30 cm (+14.92%) | +13.70 cm (+5.48%) | Rig moved slightly between 2.0–2.5 m |

### Linear Fit (`1/Z_meas = slope * (1/Z_true) + intercept`)

Plot saved at `calib_runs/20261219_091530/inv_depth_diagnostic.png`.

- **Rigid floor subset (`1.00–2.00 m`, `n=4`):**
  - `slope = 1.00298` (`1/slope = 0.99703` — **scale error is only `0.30%`**)
  - `intercept = −0.03339 m⁻¹` (`RMS = 0.00117 m⁻¹`)
  - Implied disparity offset: **`−2.395 px @ 640w`** (`−4.789 px @ 1280w`), equivalent to **`−0.467°` relative yaw flex**
  - Direct mean `Δdisp`: **`−2.231 ± 0.104 px @ 640w`**

### Diagnosis Summary Table

| Error Source | Measured Value | Status |
|---|---|---|
| Square-size print scale | `+0.825%` (`24.198` vs `24.000 mm`) | **Fixed** (used `0.024198 m`) |
| Baseline error | `−0.03 mm` (`243.97` vs `244.00 mm`) | **Eliminated** |
| Resolution scaling (`cx, cy`) | Exact pixel-center (`diff = 0.000000`) | **Eliminated** |
| `StereoSGBM` scaling / `/16` | Exact (`minDisp=0`, `numDisp=176`) | **Eliminated** |
| Scale error (`1/slope`) | `−0.30%` on rigid floor | **Eliminated** |
| **Residual disparity offset** | **`−2.23 px @ 640w` (`−0.47°` yaw flex)** | **Physical mount flex when rig was moved** |

**Important:** No permanent `disparity_offset_px` fudge factor was baked into `config/ov9281_stereo_calib.yaml` or the depth node, because the `−2.23 px` offset jumped to `−3.72 px` when the rig moved again at `2.50 m`. Once the cameras are bolted onto a rigid rover bracket, recalibrate **without touching the rig**.

## 5. Validity Warning & Remaining Pre-Drive Items

> **IMPORTANT:** This calibration is valid **only** while both OV9281 cameras stay rigidly mounted in this exact arrangement. When mounted on the rover (different bracket or baseline), you **must recalibrate** and lock the lenses/mount.

Still NOT done before the rover can drive autonomously on real hardware:
1. **Runtime hardware sync (B3):** wire OV9281 `FSYNC` trigger (currently `hardware_sync_verified: false`).
2. **IMU calibration & integration (B1).**
3. **Wheel encoder constants** (ticks/meter, track width).
4. **ToF / IR sensor bring-up & calibration.**
5. **Arduino bridge / firmware bench verification.**
