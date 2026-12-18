# OV9281 Stereo Camera Calibration Report

**Date:** 2026-12-18  
**Run Directory:** `calib_runs/20261218_180130/`  
**Target Output:** `config/ov9281_stereo_calib.yaml` (original template backed up at `config/ov9281_stereo_calib.template.yaml`)

> **IMPORTANT MOUNTING NOTE:** This calibration is valid **only while the two OV9281 cameras stay rigidly mounted in this exact physical arrangement**. When you mount them on the physical rover (different bracket, tilt, or baseline), you **must recalibrate** before relying on stereo depth or visual odometry.

---

## 1. Environment & Hardware Configuration
- **Host OS:** Ubuntu 22.04.5 LTS (`6.8.0-149-generic x86_64`)
- **Libraries:** Python `3.10.12`, OpenCV `4.5.4` (`cv2.aruco` + `ximgproc` present), NumPy `1.21.5`, PyYAML `5.4.1`
- **Device Mapping (verified by lens-cover test & 3D stereo parallax):**
  - **LEFT (`ov9281_left`):** `/dev/video2` (`openaicam`)
  - **RIGHT (`ov9281_right`):** `/dev/video4` (`openaicam`)
  - **Excluded Built-in Webcam:** `/dev/video0` (`ACER FHD User Facing`)
- **Resolution & Pixel Format:** `1280 x 720`, `MJPG` *(the only pixel format and maximum resolution exposed by the `openaicam` OV9281 USB firmware; no uncompressed `GREY`/`Y8`/`YUYV` mode is advertised)*. Matches `ov9281_stereo_driver.py` and `stereo_depth_calibrator.py`.
- **USB Bandwidth Check (`1280x720` MJPG):**
  - `/dev/video2` solo: `30.01 FPS` (30/30 frames)
  - `/dev/video4` solo: `28.60 FPS` (30/30 frames)
  - Dual capture together: `29.40 FPS` (30/30 frames, 0 drops)
- **Manual Sensor Controls (verified via OpenCV + `v4l2-ctl` readback):**
  - `auto_exposure = 1` (Manual Mode)
  - `exposure_time_absolute = 140`
  - `gain = 4`
  - `white_balance_automatic = 0`
  - 30 warmup frames discarded before capture; sharpest of 5-frame burst selected per stationary pose.

## 2. Sync Status
- `stereo_calibration_tool.py --verify-sync`: `PASS (grab_skew median = 0.01 ms, p95 = 0.01 ms at 15 fps; 9.20 ms at 30 fps)`
- **Honest limitation:** USB capture is **not hardware-synchronized** (`hardware_sync_verified` remains `false`). `--verify-sync` only measures host `.grab()` timing skew, not simultaneous sensor exposure. Because the calibration board was held stationary for every pair, exposure skew did not affect calibration. Dynamic rover motion at runtime still requires wiring FSYNC between the two OV9281 modules.

## 3. Calibration Target & Capture Dataset
- **Board:** Printed A3 plain chessboard (`10 x 7` squares, `9 x 6` inner corners)
- **Square Size:** `0.0240 m` (`24.0 mm`), verified across 8 squares = `19.2 cm`
- **Total Captured Pairs:** `58` stationary stereo pairs (`calib_runs/20261218_180130/pairs/`)
- **80/20 Split:** `46` training candidates (`42` kept after dropping `4` motion-skewed outlier pairs `#29, #34, #39, #55`), `12` held-out validation pairs (`val_pairs/`, never used in solve)

## 4. Calibration Results & Model Selection
Solved with `scripts/stereo_calibration_tool.py --board chessboard --cols 9 --rows 6 --square-m 0.024 --no-rational --joint`:

| Metric | 5-Param Fixed (`CALIB_FIX_INTRINSIC`) | 5-Param Joint (`--no-rational --joint`, **Selected**) | 8-Param Rational (`--rational`) | Repo Gate | Target |
|---|---|---|---|---|---|
| **Mono RMS (L / R)** | `0.206 / 0.191 px` | **`0.204 / 0.191 px`** | `0.200 / 0.189 px` | — | — |
| **Train Stereo RMS** | `0.300 px` | **`0.209 px`** | `30.623 px` *(diverged)* | `<= 1.00 px` | `<= 0.50 px` |
| **Train Epipolar RMS** | `0.365 px` | **`0.178 px`** | `432,740 px` *(diverged)* | `<= 0.75 px` | `<= 0.30 px` |
| **Held-Out Val Mono RMS (L / R)** | `0.205 / 0.199 px` | **`0.206 / 0.200 px`** | `4.92 / 10.49 px` | — | — |
| **Held-Out Val Epipolar RMS (12 poses)** | `0.306 px` | **`0.176 px`** | `938,737 px` | `<= 0.75 px` | `<= 0.30 px` |
| **Baseline (`m`)** | `0.24487 m` (`244.9 mm`) | **`0.24849 m` (`248.5 mm`)** | `0.6976 m` | `0.02–0.80 m` | `250 ± 3 mm` |

- **Physical Baseline Check:** Tape-measured lens-center to lens-center = `250 mm` (`25.0 cm`); calibrated baseline = **`248.49 mm`** (**`1.51 mm` difference**, within the `2–3 mm` target).
- **Held-Out 3D Triangulation vs `solvePnP` (12 unseen poses, `0.61–0.97 m`):** Discrepancy `0.00 cm` to `0.21 cm` across all 12 pairs.
- **Intrinsics & Extrinsics (`is_calibrated: true`):**
  - Left `K1`: `fx = 553.02, fy = 552.03, cx = 610.32, cy = 338.31`, `D1 = [-0.07577, 0.11193, 0.00067, 0.00031, -0.05693]`
  - Right `K2`: `fx = 557.88, fy = 556.10, cx = 608.58, cy = 359.78`, `D2 = [-0.06825, 0.08973, 0.00070, -0.00097, -0.03870]`
  - Rectified `P1`: `fx_rect = 610.60, cx = 610.14, cy = 349.31` (`HFOV ≈ 98.3 deg` on raw `fx ≈ 555.4`)
  - `T = [-0.24836, -0.00731, 0.00305] m`
- **`stereo_calibration_tool.py --validate config/ov9281_stereo_calib.yaml`:** `PASS`
- **Visual Rectification Check:** `calib_runs/20261218_180130/rectified_check.png` — horizontal green epipolar lines align across identical pixel rows in both views.

## 5. Live Depth Accuracy Test (`StereoSGBM-3WAY + WLS`)

| True Distance (`m`) | Measured `640×360` (`m`) | Error `640×360` (`cm` / `%`) | Measured `320×180` (`m`) | Error `320×180` (`cm` / `%`) | Theo. Step `1/16 px` (`320` / `640`) | Theo. Step `1 px` (`320` / `640`) |
|---|---|---|---|---|---|---|
| `0.50 m` *(CAT wheel)* | `0.523 m` | `+2.3 cm` (`+4.6%`) | `0.522 m` | `+2.2 cm` (`+4.4%`) | `0.04 / 0.02 cm` | `0.68 / 0.34 cm` |
| `1.00 m` *(box face)* | `1.039 m` | `+3.9 cm` (`+3.9%`) | `1.053 m` | `+5.3 cm` (`+5.3%`) | `0.17 / 0.09 cm` | `2.74 / 1.37 cm` |
| `1.50 m` *(box face)* | `1.606 m` | `+10.6 cm` (`+7.0%`) | `1.606 m` | `+10.6 cm` (`+7.0%`) | `0.37 / 0.19 cm` | `5.93 / 2.97 cm` |
| `2.00 m` *(box face)* | `2.171 m` | `+17.1 cm` (`+8.6%`) | `2.191 m` | `+19.1 cm` (`+9.6%`) | `0.66 / 0.33 cm` | `10.55 / 5.27 cm` |

**Note on live depth offset:** During the held-out calibration check (taken while the cameras were untouched), `Z_stereo` agreed with `solvePnP` to `0.00–0.21 cm`. The live depth tests above were performed after turning the temporary laptop/desk rig across the room, which introduced a constant `1/Z` shift of `+0.038..+0.044 m^-1` (`~0.6 deg` / `~6.6 px` yaw flex between the two cameras) plus ~1.5 cm front-lens-to-optical-center offset.

## 6. Remaining Items Before Rover Can Drive
- **B3 — Runtime hardware sync:** Wire OV9281 FSYNC lines together and verify co-exposure before setting `hardware_sync_verified:=true` in `launch/real_rover.launch.py`.
- **B1 — IMU:** Fit MPU-6050 (or compatible IMU), bench-calibrate gyro bias, and verify `/imu >= 20 Hz` before clearing `allow_imu_less:=true`.
- **Phase 1 — Encoder constants:** Measure `ENCODER_CPR_FL/FR/RL/RR`, `MOTOR_DIR_*`, `ENC_DIR_*`, `max_speed`, and `track_width` (`encoder_hardware_tests.py` + `config/encoder_nav_params.yaml`).
- **Phase 4 — ToF / IR:** Calibrate all 6 ToF faces (`sensor_calibration_tool.py tof`).
- **Phase 5 — Arduino bridge & actuators:** Verify serial `CMD`/`TEL2`/`TOF` bridge and configure excavation/dump actuator pins (B4) if dumping is used.
- **Rover-mount recalibration:** Re-run `stereo_calibration_tool.py` once the cameras are bolted onto the rover's permanent bracket.
