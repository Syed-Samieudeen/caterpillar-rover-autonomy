#!/usr/bin/env python3
"""Integrated OV9281 stereo ArUco scanner + obstacle avoidance + Arduino Mega autonomy.

Combines:
  1. Threaded dual-OV9281 capture + exact pixel-center scaled rectification
  2. Stereo-triangulated ArUco distance (Z_stereo = fx * B / (uL - uR)) + PnP cross-check
  3. 3-zone (LEFT / CENTER / RIGHT) StereoSGBM obstacle detection & avoidance
  4. Autonomous mission: SEARCH -> APPROACH -> TURN_RIGHT_90 -> DRIVE_8M (with avoidance) -> DONE
  5. Direct USB Serial control (D,L,R,servo,conv\n @ 115200) for mega_aruco_autonomy.ino

Safe test first (no Arduino needed, no motors move):
    python3 scripts/stereo_aruco_autonomy.py --dry-run --marker-id 0 --marker-size-m 0.180

Real run (wheels off the ground first!):
    python3 scripts/stereo_aruco_autonomy.py --port /dev/ttyACM0 --marker-id 0 \
        --marker-size-m 0.180 --counts-per-rev 2200 --wheel-diam-m 0.20 --track-width-m 0.43
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from datetime import datetime
from typing import Optional, Tuple

import cv2
import numpy as np
import yaml

# Reuse threaded camera & rectification helpers from stereo_live_ui.py
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from stereo_live_ui import (
    CameraThread,
    build_rectify_maps,
    colorize_depth,
    detect_ov9281_devices,
    make_sgbm,
    parse_device,
)

try:
    import serial
except ImportError:
    serial = None


def parse_enc_line(line: str) -> Optional[Tuple[float, float]]:
    if not line.startswith("ENC,"):
        return None
    parts = line.strip().split(",")
    if len(parts) < 10:
        return None
    try:
        return 0.5 * (float(parts[2]) + float(parts[4])), 0.5 * (float(parts[6]) + float(parts[8]))
    except ValueError:
        return None


def make_aruco(dict_name: str):
    dict_id = getattr(cv2.aruco, dict_name)
    d = cv2.aruco.Dictionary_get(dict_id)
    p = cv2.aruco.DetectorParameters_create()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return d, p


def detect_marker_stereo(
    rect_l: np.ndarray,
    rect_r: np.ndarray,
    aruco_dict,
    aruco_params,
    P1_s: np.ndarray,
    baseline_m: float,
    target_id: int,
    marker_size_m: float,
):
    """Detect target ArUco marker in both rectified views and return dict or None."""
    cl, il, _ = cv2.aruco.detectMarkers(rect_l, aruco_dict, parameters=aruco_params)
    cr, ir, _ = cv2.aruco.detectMarkers(rect_r, aruco_dict, parameters=aruco_params)

    left_map = {}
    if il is not None:
        for idx, mid in enumerate(il.flatten()):
            left_map[int(mid)] = cl[idx][0]
    right_map = {}
    if ir is not None:
        for idx, mid in enumerate(ir.flatten()):
            right_map[int(mid)] = cr[idx][0]

    if not left_map:
        return None

    chosen_id = None
    if target_id == -1:
        # Prefer marker seen in BOTH cameras, else first left marker
        both = sorted(set(left_map) & set(right_map))
        chosen_id = both[0] if both else sorted(left_map)[0]
    elif target_id in left_map:
        chosen_id = target_id
    else:
        return None

    pts_l = left_map[chosen_id]
    ul, vl = float(pts_l[:, 0].mean()), float(pts_l[:, 1].mean())
    fx = float(P1_s[0, 0])
    cx = float(P1_s[0, 2])
    K_rect = P1_s[:3, :3]
    D_zero = np.zeros((5, 1), dtype=np.float64)

    # Mono PnP distance (cross-check + fallback when right view misses marker)
    z_pnp = None
    try:
        _, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
            [pts_l.reshape(1, 4, 2)], marker_size_m, K_rect, D_zero
        )
        z_pnp = float(tvecs[0][0][2])
    except Exception:
        pass

    # Stereo triangulated distance (immune to printed marker scale error!)
    z_stereo = None
    disp_px = None
    if chosen_id in right_map:
        pts_r = right_map[chosen_id]
        ur = float(pts_r[:, 0].mean())
        disp_px = ul - ur
        if disp_px > 1.5:
            z_stereo = (fx * baseline_m) / disp_px

    z_best = z_stereo if z_stereo is not None else z_pnp
    if z_best is None or not math.isfinite(z_best):
        return None

    x_m = ((ul - cx) * z_best) / fx
    bearing_deg = math.degrees(math.atan2(x_m, z_best))

    return {
        "id": chosen_id,
        "corners_l": pts_l,
        "center_l": (ul, vl),
        "z_stereo": z_stereo,
        "z_pnp": z_pnp,
        "z_best": z_best,
        "x_m": x_m,
        "disp_px": disp_px,
        "bearing_deg": bearing_deg,
        "source": "STEREO" if z_stereo is not None else "PNP_ONLY",
    }


def zone_obstacle_distances(depth_m: np.ndarray, valid_left_x: int) -> Tuple[float, float, float]:
    """Compute robust near-obstacle distance (15th percentile) in L / C / R corridor bands."""
    h, w = depth_m.shape
    y0, y1 = int(0.32 * h), int(0.76 * h)
    # Ignore stereo blind band on the far left of the depth map
    x_start = min(w - 60, max(0, valid_left_x))
    usable = w - x_start
    z_vals = []
    for i in range(3):
        xa = x_start + int(i * usable / 3.0)
        xb = x_start + int((i + 1) * usable / 3.0)
        patch = depth_m[y0:y1, xa:xb]
        fin = patch[np.isfinite(patch) & (patch > 0.30) & (patch < 5.0)]
        if fin.size >= 40:
            z_vals.append(float(np.percentile(fin, 15)))
        else:
            z_vals.append(9.99)
    return z_vals[0], z_vals[1], z_vals[2]


def main() -> int:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    default_calib = os.path.join(repo_root, "config", "ov9281_stereo_calib.yaml")

    ap = argparse.ArgumentParser(description="Stereo ArUco scanner + obstacle avoidance + Mega autonomy")
    ap.add_argument("--calib", default=default_calib)
    ap.add_argument("--left-dev", default="auto")
    ap.add_argument("--right-dev", default="auto")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--proc-width", type=int, default=640)
    ap.add_argument("--proc-height", type=int, default=360)
    ap.add_argument("--exposure", type=float, default=140.0)
    ap.add_argument("--gain", type=float, default=4.0)
    ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--dict", default="DICT_4X4_50")
    ap.add_argument("--marker-id", type=int, default=0, help="Target ID (-1 = any)")
    ap.add_argument("--marker-size-m", type=float, default=0.180, help="Printed black square side (m)")
    ap.add_argument("--trigger-dist-m", type=float, default=1.20, help="Start 90 deg right turn at this distance")
    ap.add_argument("--obstacle-dist-m", type=float, default=0.95, help="Steer around obstacles closer than this")
    ap.add_argument("--stop-obstacle-m", type=float, default=0.55, help="Emergency stop if all paths blocked")
    ap.add_argument("--confirm-frames", type=int, default=5)
    ap.add_argument("--turn-deg", type=float, default=90.0)
    ap.add_argument("--drive-m", type=float, default=8.0)
    ap.add_argument("--turn-pwm", type=int, default=130)
    ap.add_argument("--drive-pwm", type=int, default=150)
    ap.add_argument("--counts-per-rev", type=float, default=2200.0)
    ap.add_argument("--wheel-diam-m", type=float, default=0.20)
    ap.add_argument("--track-width-m", type=float, default=0.43)
    ap.add_argument("--slip-factor", type=float, default=1.25)
    ap.add_argument("--max-turn-s", type=float, default=8.0)
    ap.add_argument("--max-drive-s", type=float, default=40.0)
    ap.add_argument("--dry-run", action="store_true", help="Do not open serial or move motors")
    ap.add_argument("--smoke-test", type=int, default=0, help="Run headless N frames, save preview PNG, exit")
    ap.add_argument("--out-preview", default="stereo_aruco_preview.png")
    args = ap.parse_args()

    # Auto-detect OV9281 cameras cleanly (excluding built-in laptop webcam)
    if args.left_dev == "auto" or args.right_dev == "auto":
        detected = detect_ov9281_devices()
        if len(detected) < 2:
            raise RuntimeError(f"Expected 2 OV9281 cameras, found {detected}")
        if "/dev/video4" in detected and "/dev/video2" in detected:
            left_dev, right_dev = "/dev/video4", "/dev/video2"
        else:
            left_dev, right_dev = detected[1], detected[0]
    else:
        left_dev = parse_device(args.left_dev)
        right_dev = parse_device(args.right_dev)

    with open(args.calib, "r") as f:
        calib = yaml.safe_load(f)
    pw, ph = args.proc_width, args.proc_height
    m1l, m2l, m1r, m2r, fx, baseline, P1_s, P2_s = build_rectify_maps(calib, pw, ph)
    sgbm, num_disp = make_sgbm(fx, baseline, block_size=7, uniqueness=8, speckle=100)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    aruco_dict, aruco_params = make_aruco(args.dict)

    meters_per_count = (math.pi * args.wheel_diam_m) / args.counts_per_rev
    target_turn_arc_m = (math.radians(args.turn_deg) * args.track_width_m * 0.5) * args.slip_factor

    ser = None
    if not args.dry_run and args.smoke_test == 0:
        if serial is None:
            raise RuntimeError("pyserial not installed. Run: pip install pyserial")
        ser = serial.Serial(args.port, args.baud, timeout=0.02)
        time.sleep(2.0)
        print(f"[SERIAL] Connected to {args.port} @ {args.baud}")

    def send_cmd(left: int, right: int) -> None:
        left = max(-255, min(255, int(left)))
        right = max(-255, min(255, int(right)))
        if ser is not None:
            ser.write(f"D,{left},{right},0,0\n".encode("ascii"))

    print(f"[STEREO ARUCO] L={left_dev} R={right_dev} | B={baseline*1000:.2f} mm | fx={fx:.1f} px | target ID={args.marker_id}")
    cam_l = CameraThread(left_dev, args.width, args.height, 30, args.exposure, args.gain)
    cam_r = CameraThread(right_dev, args.width, args.height, 30, args.exposure, args.gain)

    headless = args.smoke_test > 0 or not os.environ.get("DISPLAY")
    win_name = "Stereo ArUco Autonomy"
    probe = {"x": pw // 2, "y": ph // 2, "r": max(10, int(0.04 * pw)), "ema": None}
    if not headless:
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_name, min(1600, pw * 2), min(900, ph + 90))

        def on_mouse(event, mx, my, _flags, _param):
            if event == cv2.EVENT_LBUTTONDOWN:
                rr = probe["r"]
                probe["x"] = max(rr, min(pw - rr - 1, mx % pw))
                probe["y"] = max(rr, min(ph - rr - 1, my))
                probe["ema"] = None

        cv2.setMouseCallback(win_name, on_mouse)

    state = "SEARCH"
    instruction = "HOLD STILL (scanning)"
    swapped = False
    trigger_streak = 0
    phase_start_t = 0.0
    last_tx_t = 0.0
    last_seq_l, last_seq_r = -1, -1
    enc_l, enc_r = 0.0, 0.0
    start_l, start_r = 0.0, 0.0
    has_enc = False
    fps_ema = 0.0
    t_prev = time.monotonic()
    frames_done = 0
    # Marker-based relative displacement tracking (press 'z' to re-zero)
    ref_marker: Optional[dict] = None
    z_smooth: Optional[float] = None
    x_smooth: Optional[float] = None
    ref_enc_m: Optional[float] = None
    moved_z_m = 0.0
    moved_x_m = 0.0
    moved_2d_m = 0.0

    try:
        while True:
            if ser is not None:
                while ser.in_waiting:
                    parsed = parse_enc_line(ser.readline().decode("ascii", errors="ignore"))
                    if parsed is not None:
                        enc_l, enc_r = parsed
                        has_enc = True

            fl, ts_l, seq_l = cam_l.latest()
            fr, ts_r, seq_r = cam_r.latest()
            if fl is None or fr is None or (seq_l == last_seq_l and seq_r == last_seq_r):
                time.sleep(0.002)
                continue
            last_seq_l, last_seq_r = seq_l, seq_r
            if swapped:
                fl, fr = fr, fl
                ts_l, ts_r = ts_r, ts_l

            rect_l = cv2.remap(fl, m1l, m2l, cv2.INTER_LINEAR)
            rect_r = cv2.remap(fr, m1r, m2r, cv2.INTER_LINEAR)

            # 1. Stereo depth map + median cleanup + 3-zone obstacle distances
            dl = sgbm.compute(clahe.apply(rect_l), clahe.apply(rect_r))
            disp_f = cv2.medianBlur(dl.astype(np.float32) / 16.0, 5)
            with np.errstate(divide="ignore", invalid="ignore"):
                depth_m = np.where(disp_f > 1.0, (fx * baseline) / disp_f, np.nan)
            obs_l, obs_c, obs_r = zone_obstacle_distances(depth_m, valid_left_x=num_disp)

            # 2. Stereo ArUco detection & triangulation
            det = detect_marker_stereo(
                rect_l, rect_r, aruco_dict, aruco_params,
                P1_s, baseline, args.marker_id, args.marker_size_m,
            )
            cur_enc_m = 0.5 * (enc_l + enc_r) * meters_per_count
            if det is not None:
                z_smooth = det["z_best"] if z_smooth is None else (0.25 * det["z_best"] + 0.75 * z_smooth)
                x_smooth = det["x_m"] if x_smooth is None else (0.25 * det["x_m"] + 0.75 * x_smooth)
                if ref_marker is None or ref_marker["id"] != det["id"]:
                    ref_marker = {"id": det["id"], "z": z_smooth, "x": x_smooth}
                    ref_enc_m = cur_enc_m
                    print(f"[MARKER ZERO] ID {det['id']} anchored at z={z_smooth:.3f}m, x={x_smooth:+.3f}m")
                moved_z_m = ref_marker["z"] - z_smooth   # + = moved closer / forward
                moved_x_m = x_smooth - ref_marker["x"]   # + = shifted right
                moved_2d_m = math.hypot(moved_z_m, moved_x_m)
                enc_delta_m = (cur_enc_m - ref_enc_m) if (has_enc and ref_enc_m is not None) else None
            else:
                enc_delta_m = None

            now = time.monotonic()
            cmd_l, cmd_r = 0, 0

            # 3. Autonomous decision engine
            if state == "SEARCH":
                if det is not None:
                    state = "APPROACH"
                else:
                    instruction = "STOP - scanning for ArUco"
                    cmd_l, cmd_r = 0, 0

            elif state == "APPROACH":
                if det is None:
                    trigger_streak = 0
                    state = "SEARCH"
                    instruction = "STOP - marker lost"
                elif det["z_best"] <= args.trigger_dist_m:
                    trigger_streak += 1
                    instruction = f"MARKER CLOSE ({det['z_best']:.2f}m) confirm {trigger_streak}/{args.confirm_frames}"
                    if trigger_streak >= args.confirm_frames:
                        state = "TURN_RIGHT_90"
                        phase_start_t = now
                        start_l, start_r = enc_l, enc_r
                        print(f"[TRIGGER] ID {det['id']} at {det['z_best']:.2f} m ({det['source']}) -> TURN_RIGHT_90")
                else:
                    trigger_streak = 0
                    # Check obstacle in center corridor first
                    if obs_c < args.stop_obstacle_m and min(obs_l, obs_r) < args.stop_obstacle_m:
                        cmd_l, cmd_r = 0, 0
                        instruction = f"EMERGENCY STOP (L:{obs_l:.2f} C:{obs_c:.2f} R:{obs_r:.2f})"
                    elif obs_c < args.obstacle_dist_m:
                        if obs_l >= obs_r:
                            cmd_l, cmd_r = -args.turn_pwm // 2, args.turn_pwm
                            instruction = f"AVOID LEFT (C={obs_c:.2f}m)"
                        else:
                            cmd_l, cmd_r = args.turn_pwm, -args.turn_pwm // 2
                            instruction = f"AVOID RIGHT (C={obs_c:.2f}m)"
                    else:
                        # Steer smoothly toward the marker bearing
                        trim = int(max(-55, min(55, 2.2 * det["bearing_deg"])))
                        cmd_l = max(0, min(255, args.drive_pwm + trim))
                        cmd_r = max(0, min(255, args.drive_pwm - trim))
                        instruction = f"APPROACH ID {det['id']} z={det['z_best']:.2f}m brg={det['bearing_deg']:+.1f}deg"

            elif state == "TURN_RIGHT_90":
                arc_m = 0.5 * (abs(enc_l - start_l) + abs(enc_r - start_r)) * meters_per_count
                if (has_enc and arc_m >= target_turn_arc_m) or (now - phase_start_t) >= args.max_turn_s:
                    state = "DRIVE_8M"
                    phase_start_t = now
                    start_l, start_r = enc_l, enc_r
                    print(f"[TURN DONE] arc={arc_m:.3f} m -> DRIVE_8M")
                else:
                    cmd_l, cmd_r = args.turn_pwm, -args.turn_pwm
                    instruction = f"TURN RIGHT 90 ({arc_m:.2f}/{target_turn_arc_m:.2f} m)"

            elif state == "DRIVE_8M":
                dl_m = (enc_l - start_l) * meters_per_count
                dr_m = (enc_r - start_r) * meters_per_count
                dist_m = 0.5 * (dl_m + dr_m)
                if (has_enc and dist_m >= args.drive_m) or (now - phase_start_t) >= args.max_drive_s:
                    state = "DONE"
                    print(f"[DRIVE DONE] dist={dist_m:.2f} m -> DONE")
                elif obs_c < args.stop_obstacle_m and min(obs_l, obs_r) < args.stop_obstacle_m:
                    cmd_l, cmd_r = 0, 0
                    instruction = f"BLOCKED STOP (dist={dist_m:.2f}/{args.drive_m:.1f}m)"
                elif obs_c < args.obstacle_dist_m:
                    if obs_l >= obs_r:
                        cmd_l, cmd_r = -args.turn_pwm // 2, args.turn_pwm
                        instruction = f"AVOID LEFT (C={obs_c:.2f}m, d={dist_m:.2f}m)"
                    else:
                        cmd_l, cmd_r = args.turn_pwm, -args.turn_pwm // 2
                        instruction = f"AVOID RIGHT (C={obs_c:.2f}m, d={dist_m:.2f}m)"
                else:
                    trim = int(round(40.0 * (dl_m - dr_m)))
                    cmd_l = max(0, min(255, args.drive_pwm - trim))
                    cmd_r = max(0, min(255, args.drive_pwm + trim))
                    instruction = f"FORWARD ({dist_m:.2f}/{args.drive_m:.1f} m)"

            elif state == "DONE":
                cmd_l, cmd_r = 0, 0
                instruction = "MISSION COMPLETE - STOPPED"

            # 4. Send command at 20 Hz (inside Mega 300 ms failsafe)
            if (now - last_tx_t) >= 0.05:
                send_cmd(cmd_l, cmd_r)
                last_tx_t = now

            # 5. Render live UI
            dt = max(1e-4, now - t_prev)
            t_prev = now
            fps_ema = (1.0 / dt) if fps_ema == 0.0 else (0.85 * fps_ema + 0.15 * (1.0 / dt))
            skew_ms = abs(ts_l - ts_r) * 1000.0

            left_bgr = cv2.cvtColor(rect_l, cv2.COLOR_GRAY2BGR)
            depth_bgr = colorize_depth(depth_m, max_m=3.5)

            # Tap-to-measure object distance probe
            px, py, pr = probe["x"], probe["y"], probe["r"]
            p_roi = depth_m[max(0, py - pr):min(ph, py + pr), max(0, px - pr):min(pw, px + pr)]
            p_fin = p_roi[np.isfinite(p_roi) & (p_roi > 0.25) & (p_roi < 8.0)]
            if p_fin.size >= 15:
                p_now = float(np.median(p_fin))
                probe["ema"] = p_now if probe["ema"] is None else (0.25 * p_now + 0.75 * probe["ema"])
                p_txt = f"{probe['ema']:.3f}m ({probe['ema']*100:.1f}cm)"
            else:
                p_txt = "---"
            for view in (left_bgr, depth_bgr):
                cv2.rectangle(view, (px - pr, py - pr), (px + pr, py + pr), (255, 255, 0), 2)
                cv2.drawMarker(view, (px, py), (255, 255, 0), cv2.MARKER_CROSS, 12, 1)
            cv2.putText(left_bgr, p_txt, (max(6, px - pr), max(84, py - pr - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 0), 2, cv2.LINE_AA)

            if det is not None:
                pts = det["corners_l"].astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(left_bgr, [pts], True, (0, 255, 0), 2)
                ux, uy = int(det["center_l"][0]), int(det["center_l"][1])
                cv2.circle(left_bgr, (ux, uy), 4, (0, 255, 255), -1)
                zs = f"{det['z_stereo']:.3f}m" if det["z_stereo"] is not None else "n/a"
                zp = f"{det['z_pnp']:.3f}m" if det["z_pnp"] is not None else "n/a"
                cv2.putText(left_bgr, f"ID {det['id']} ST:{zs} PNP:{zp}",
                            (max(6, ux - 95), max(85, uy - 28)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.54, (0, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(left_bgr, f"MOVED dZ:{moved_z_m:+.3f}m dX:{moved_x_m:+.3f}m (2D:{moved_2d_m:.3f}m)",
                            (max(6, ux - 135), max(106, uy - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 160), 2, cv2.LINE_AA)

            # Draw 3-zone obstacle corridor overlays on depth map
            y0, y1 = int(0.32 * ph), int(0.76 * ph)
            usable = pw - num_disp
            for i, (lbl, zd) in enumerate([("L", obs_l), ("C", obs_c), ("R", obs_r)]):
                xa = num_disp + int(i * usable / 3.0)
                xb = num_disp + int((i + 1) * usable / 3.0)
                col = (0, 0, 255) if zd < args.stop_obstacle_m else ((0, 180, 255) if zd < args.obstacle_dist_m else (0, 255, 0))
                cv2.rectangle(depth_bgr, (xa, y0), (xb, y1), col, 2)
                cv2.putText(depth_bgr, f"{lbl}:{zd:.2f}m", (xa + 6, y0 + 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)

            canvas = np.hstack([left_bgr, depth_bgr])
            overlay = canvas.copy()
            cv2.rectangle(overlay, (0, 0), (canvas.shape[1], 68), (12, 12, 12), -1)
            cv2.addWeighted(overlay, 0.60, canvas, 0.40, 0, canvas)
            cv2.putText(canvas, f"STATE: {state}  |  CMD: D,{cmd_l},{cmd_r},0,0  |  {instruction}",
                        (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 200), 2, cv2.LINE_AA)
            slip_txt = f" | Slip:{(enc_delta_m - moved_z_m):+.2f}m" if enc_delta_m is not None else ""
            cv2.putText(canvas, f"FPS:{fps_ema:4.1f}  Skew:{skew_ms:4.1f}ms  Moved:{moved_z_m:+.2f}m (2D:{moved_2d_m:.2f}m){slip_txt}  |  Tap=Measure [r]Center [z]Zero [x]Swap [q]Quit",
                        (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (235, 245, 255), 1, cv2.LINE_AA)

            frames_done += 1
            if args.smoke_test > 0:
                if frames_done >= args.smoke_test:
                    cv2.imwrite(args.out_preview, canvas)
                    print(f"[SMOKE TEST OK] frames={frames_done} fps={fps_ema:.1f} state={state} det={det['source'] if det else 'NONE'} obs=({obs_l:.2f},{obs_c:.2f},{obs_r:.2f}) cmd=({cmd_l},{cmd_r}) saved={args.out_preview}")
                    break
                continue

            if headless:
                if frames_done == 1:
                    cv2.imwrite(args.out_preview, canvas)
                    print(f"[HEADLESS] No DISPLAY set — saved {args.out_preview}")
                    break
                continue

            cv2.imshow(win_name, canvas)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("x"):
                swapped = not swapped
                ref_marker = None
                z_smooth = None
                x_smooth = None
            elif key == ord("z"):
                if z_smooth is not None and x_smooth is not None and det is not None:
                    ref_marker = {"id": det["id"], "z": z_smooth, "x": x_smooth}
                    ref_enc_m = cur_enc_m
                    moved_z_m = moved_x_m = moved_2d_m = 0.0
                    print(f"[RE-ZERO] ID {det['id']} zeroed at z={z_smooth:.3f}m, x={x_smooth:+.3f}m")
                else:
                    ref_marker = None
            elif key == ord("r"):
                probe["x"], probe["y"], probe["ema"] = pw // 2, ph // 2, None
            elif key == ord("s"):
                out = f"stereo_aruco_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
                cv2.imwrite(out, canvas)
                print(f"[SAVED] {out}")
    finally:
        send_cmd(0, 0)
        cam_l.stop()
        cam_r.stop()
        if ser is not None:
            ser.close()
        if not headless:
            cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
