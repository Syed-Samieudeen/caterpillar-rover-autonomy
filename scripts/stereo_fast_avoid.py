#!/usr/bin/env python3
"""Production stereo rock detector + Disparity-Extender / swept-corridor navigator.

Fixes rock-kissing bugs:
  1. Connected-component ROCK DETECTION draws exact bounding boxes + cm distance on every rock.
  2. Checks the FULL rover swept corridor (43 cm wide + safety margin) — no corner clipping.
  3. Proportional speed scaling slows down smoothly as obstacles approach (no overshoot).
  4. Sensor-driven turn (keeps turning until the entire corridor is CLEAR, not a blind timer).
  5. Automatic short REVERSE BACK-OFF if a rock enters the kissing zone (< 0.42 m camera).

Real rover (Arduino Mega @ 115200):
    python3 scripts/stereo_fast_avoid.py --port /dev/ttyACM0
Safe dry-run:
    python3 scripts/stereo_fast_avoid.py --dry-run
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import List, Tuple

import cv2
import numpy as np
import yaml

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


def detect_rocks(
    depth_m: np.ndarray,
    fx: float,
    cx: float,
    valid_left_x: int,
    max_detect_m: float = 1.85,
    y_top_frac: float = 0.28,
    y_bot_frac: float = 0.78,
) -> List[dict]:
    """Segment real 3D obstacles/rocks from the stereo depth map as bounding boxes."""
    h, w = depth_m.shape
    y0, y1 = int(y_top_frac * h), int(y_bot_frac * h)
    band = depth_m[y0:y1, :]
    mask = np.isfinite(band) & (band > 0.28) & (band <= max_detect_m)
    mask[:, :max(0, valid_left_x)] = False
    u8 = mask.astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    u8 = cv2.morphologyEx(u8, cv2.MORPH_OPEN, k)
    u8 = cv2.morphologyEx(u8, cv2.MORPH_CLOSE, k)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(u8, connectivity=8)
    rocks: List[dict] = []
    for i in range(1, num_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 380:
            continue
        bx = int(stats[i, cv2.CC_STAT_LEFT])
        by = int(stats[i, cv2.CC_STAT_TOP]) + y0
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        z_vals = band[labels == i]
        z_vals = z_vals[np.isfinite(z_vals)]
        if z_vals.size < 100:
            continue
        z_near = float(np.percentile(z_vals, 15))
        x_left = ((bx - cx) * z_near) / fx
        x_right = ((bx + bw - cx) * z_near) / fx
        rocks.append({
            "box": (bx, by, bw, bh),
            "z_m": z_near,
            "x_left_m": x_left,
            "x_right_m": x_right,
            "x_center_m": 0.5 * (x_left + x_right),
            "width_m": abs(x_right - x_left),
            "area": area,
        })
    rocks.sort(key=lambda r: r["z_m"])
    return rocks


def corridor_clearance(
    rocks: List[dict],
    rover_width_m: float = 0.43,
    side_margin_m: float = 0.14,
) -> Tuple[float, float, float]:
    """Return closest rock Z in (LEFT, CENTER swept corridor, RIGHT)."""
    half_corridor = 0.5 * rover_width_m + side_margin_m
    zl, zc, zr = 9.99, 9.99, 9.99
    for r in rocks:
        # Check horizontal overlap with rover's full swept corridor
        if r["x_right_m"] >= -half_corridor and r["x_left_m"] <= half_corridor:
            zc = min(zc, r["z_m"])
        if r["x_center_m"] < 0.0:
            zl = min(zl, r["z_m"])
        else:
            zr = min(zr, r["z_m"])
    return zl, zc, zr


def draw_rocks(left_bgr: np.ndarray, depth_bgr: np.ndarray, rocks: List[dict], avoid_dist_m: float, reverse_dist_m: float) -> None:
    for r in rocks:
        bx, by, bw, bh = r["box"]
        z = r["z_m"]
        col = (0, 0, 255) if z <= reverse_dist_m else ((0, 165, 255) if z <= avoid_dist_m else (0, 255, 0))
        for view in (left_bgr, depth_bgr):
            cv2.rectangle(view, (bx, by), (bx + bw, by + bh), col, 2)
        cv2.putText(left_bgr, f"ROCK {z*100:.0f}cm", (bx, max(78, by - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 2, cv2.LINE_AA)


def main() -> int:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    default_calib = os.path.join(repo_root, "config", "ov9281_stereo_calib.yaml")

    ap = argparse.ArgumentParser(description="Stereo rock detector + swept-corridor navigator")
    ap.add_argument("--calib", default=default_calib)
    ap.add_argument("--left-dev", default="auto")
    ap.add_argument("--right-dev", default="auto")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--proc-width", type=int, default=640)
    ap.add_argument("--proc-height", type=int, default=360)
    ap.add_argument("--exposure", type=float, default=180.0)
    ap.add_argument("--gain", type=float, default=8.0)
    ap.add_argument("--rover-width-m", type=float, default=0.43)
    ap.add_argument("--side-margin-m", type=float, default=0.14)
    ap.add_argument("--avoid-dist-m", type=float, default=0.72, help="Turn away before touching (camera Z)")
    ap.add_argument("--clear-dist-m", type=float, default=0.95, help="Resume forward once corridor clears")
    ap.add_argument("--reverse-dist-m", type=float, default=0.44, help="Immediate back-off kissing zone")
    ap.add_argument("--fast-pwm", type=int, default=195)
    ap.add_argument("--slow-pwm", type=int, default=105)
    ap.add_argument("--turn-pwm", type=int, default=160)
    ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--smoke-test", type=int, default=0)
    ap.add_argument("--out-preview", default="stereo_rock_nav_preview.png")
    args = ap.parse_args()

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
    m1l, m2l, m1r, m2r, fx, baseline, P1_s, _ = build_rectify_maps(calib, pw, ph)
    cx = float(P1_s[0, 2])
    sgbm, num_disp = make_sgbm(fx, baseline, block_size=7, uniqueness=8, speckle=100)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    ser = None
    if not args.dry_run and args.smoke_test == 0:
        if serial is None:
            raise RuntimeError("pyserial not installed. Run: pip install pyserial")
        ser = serial.Serial(args.port, args.baud, timeout=0.02)
        time.sleep(2.0)

    def send_cmd(left: int, right: int) -> None:
        left = max(-255, min(255, int(left)))
        right = max(-255, min(255, int(right)))
        if ser is not None:
            ser.write(f"D,{left},{right},0,0\n".encode("ascii"))

    cam_l = CameraThread(left_dev, args.width, args.height, 30, args.exposure, args.gain)
    cam_r = CameraThread(right_dev, args.width, args.height, 30, args.exposure, args.gain)

    headless = args.smoke_test > 0 or not os.environ.get("DISPLAY")
    win_name = "Stereo Rock Detector + Safe Navigation"
    if not headless:
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_name, min(1600, pw * 2), min(900, ph + 80))

    state = "CRUISE"
    turn_dir = 1  # +1 = right, -1 = left
    phase_t = 0.0
    last_tx = 0.0
    last_sl, last_sr = -1, -1
    fps_ema = 0.0
    t_prev = time.monotonic()
    frames_done = 0
    swapped = False

    try:
        while True:
            fl, _, sl = cam_l.latest()
            fr, _, sr = cam_r.latest()
            if fl is None or fr is None or (sl == last_sl and sr == last_sr):
                time.sleep(0.002)
                continue
            last_sl, last_sr = sl, sr
            if swapped:
                fl, fr = fr, fl

            rect_l = cv2.remap(fl, m1l, m2l, cv2.INTER_LINEAR)
            rect_r = cv2.remap(fr, m1r, m2r, cv2.INTER_LINEAR)

            dl = sgbm.compute(clahe.apply(rect_l), clahe.apply(rect_r))
            disp_f = cv2.medianBlur(dl.astype(np.float32) / 16.0, 5)
            with np.errstate(divide="ignore", invalid="ignore"):
                depth_m = np.where(disp_f > 1.0, (fx * baseline) / disp_f, np.nan)

            rocks = detect_rocks(depth_m, fx, cx, num_disp, max_detect_m=1.95)
            zl, zc, zr = corridor_clearance(rocks, args.rover_width_m, args.side_margin_m)
            now = time.monotonic()
            cmd_l, cmd_r = 0, 0

            if state == "REVERSE":
                cmd_l, cmd_r = -args.slow_pwm, -args.slow_pwm
                action = f"BACK OFF! Rock too close ({zc*100:.0f}cm)"
                if (now - phase_t) >= 0.45 and zc > args.reverse_dist_m:
                    state = "TURN_CLEAR"
                    turn_dir = -1 if zl >= zr else 1
                    phase_t = now
                elif (now - phase_t) >= 0.90:
                    state = "TURN_CLEAR"
                    turn_dir = -1 if zl >= zr else 1
                    phase_t = now
            elif state == "TURN_CLEAR":
                cmd_l = args.turn_pwm * turn_dir
                cmd_r = -args.turn_pwm * turn_dir
                side = "LEFT" if turn_dir == -1 else "RIGHT"
                action = f"TURN {side} UNTIL CLEAR (C={zc*100:.0f}cm)"
                if zc >= args.clear_dist_m and (now - phase_t) >= 0.35:
                    state = "CRUISE"
            else:  # CRUISE with proportional braking
                if zc <= args.reverse_dist_m:
                    state = "REVERSE"
                    phase_t = now
                    cmd_l, cmd_r = -args.slow_pwm, -args.slow_pwm
                    action = f"TOO CLOSE ({zc*100:.0f}cm) -> REVERSE"
                elif zc <= args.avoid_dist_m:
                    state = "TURN_CLEAR"
                    turn_dir = -1 if zl >= zr else 1
                    phase_t = now
                    side = "LEFT" if turn_dir == -1 else "RIGHT"
                    cmd_l = args.turn_pwm * turn_dir
                    cmd_r = -args.turn_pwm * turn_dir
                    action = f"AVOID {side} (rock @ {zc*100:.0f}cm)"
                else:
                    # Smooth proportional speed scaling from avoid_dist_m -> 1.6 m
                    frac = max(0.0, min(1.0, (zc - args.avoid_dist_m) / max(0.1, 1.60 - args.avoid_dist_m)))
                    pwm = int(round(args.slow_pwm + frac * (args.fast_pwm - args.slow_pwm)))
                    cmd_l, cmd_r = pwm, pwm
                    action = f"CRUISE (corridor {zc:.2f}m | {len(rocks)} rock(s))"

            if (now - last_tx) >= 0.05:
                send_cmd(cmd_l, cmd_r)
                last_tx = now

            left_bgr = cv2.cvtColor(rect_l, cv2.COLOR_GRAY2BGR)
            depth_bgr = colorize_depth(depth_m, max_m=3.5)
            draw_rocks(left_bgr, depth_bgr, rocks, args.avoid_dist_m, args.reverse_dist_m)

            dt = max(1e-4, now - t_prev)
            t_prev = now
            fps_ema = (1.0 / dt) if fps_ema == 0.0 else (0.85 * fps_ema + 0.15 / dt)
            canvas = np.hstack([left_bgr, depth_bgr])
            cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 56), (12, 12, 12), -1)
            cv2.putText(canvas, f"{action}  |  CMD: D,{cmd_l},{cmd_r},0,0  |  FPS:{fps_ema:.1f}",
                        (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 255, 200), 2, cv2.LINE_AA)

            frames_done += 1
            if args.smoke_test > 0:
                if frames_done >= args.smoke_test:
                    cv2.imwrite(args.out_preview, canvas)
                    print(f"[SMOKE TEST OK] fps={fps_ema:.1f} rocks={len(rocks)} corridor_z={zc:.2f}m state={state} cmd=({cmd_l},{cmd_r}) saved={args.out_preview}")
                    break
                continue
            if headless:
                if frames_done == 1:
                    cv2.imwrite(args.out_preview, canvas)
                    break
                continue

            cv2.imshow(win_name, canvas)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("x"):
                swapped = not swapped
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
