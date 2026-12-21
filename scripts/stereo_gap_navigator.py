#!/usr/bin/env python3
"""F1TENTH Follow-the-Gap (FTG) + 3D stone-to-stone gap-width navigator for OV9281 stereo.

Algorithm reference:
  UPenn/F1TENTH Follow-the-Gap (https://github.com/f1tenth/f1tenth_lab4_template)
  Extended from 2D LiDAR to calibrated stereo depth with exact 3D Euclidean gap width:
      X(u) = (u - cx) * Z(u) / fx
      W_gap = sqrt((X_R - X_L)^2 + (Z_R - Z_L)^2)

For a 43 cm track-width rover:
  - Gaps >= 45.0 cm (--min-gap-m 0.45) are marked PASSABLE (GREEN) and driven straight through
    at their exact geometric center with automatic speed slowdown inside tight gaps.
  - Gaps < 45.0 cm are marked TOO NARROW (RED) and skipped.

Safe test first (no Arduino needed, no motors move):
    python3 scripts/stereo_gap_navigator.py --dry-run

Real run (wheels off the ground first!):
    python3 scripts/stereo_gap_navigator.py --port /dev/ttyACM0 --min-gap-m 0.45 --rover-width-m 0.43
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from datetime import datetime
from typing import List, Optional, Tuple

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


def extract_depth_scan(depth_m: np.ndarray, valid_left_x: int, y_top_frac: float = 0.36, y_bot_frac: float = 0.72) -> np.ndarray:
    """Collapse a horizontal obstacle band of the stereo depth map into a 1D range profile Z(u)."""
    h, w = depth_m.shape
    y0, y1 = int(y_top_frac * h), int(y_bot_frac * h)
    band = depth_m[y0:y1, :]
    z_col = np.full(w, np.nan, dtype=np.float32)
    for u in range(max(0, valid_left_x), w):
        col = band[:, u]
        fin = col[np.isfinite(col) & (col > 0.35) & (col < 4.5)]
        if fin.size >= max(8, int(0.10 * (y1 - y0))):
            # Use 20th percentile so the closest real stone surface wins over background
            z_col[u] = float(np.percentile(fin, 20))
    return z_col


def find_stone_gaps(
    z_col: np.ndarray,
    fx: float,
    cx: float,
    valid_left_x: int,
    obstacle_max_m: float,
    min_gap_m: float,
) -> Tuple[List[dict], np.ndarray]:
    """Identify stone clusters & compute exact 3D Euclidean gap widths between adjacent stones.

    Returns (list of gap dicts sorted by score, boolean stone_mask).
    """
    w = z_col.shape[0]
    stone_mask = np.isfinite(z_col) & (z_col <= obstacle_max_m)
    # Remove tiny 1-3 px speckle spikes from stone mask
    kernel = np.ones(5, dtype=np.uint8)
    mask_u8 = stone_mask.astype(np.uint8).reshape(1, -1)
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, kernel)
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel)
    stone_mask = mask_u8.ravel() > 0

    # Find contiguous stone segments (left edge, right edge)
    stones: List[Tuple[int, int]] = []
    in_s = False
    s0 = 0
    for u in range(max(0, valid_left_x), w):
        if stone_mask[u] and not in_s:
            in_s = True
            s0 = u
        elif not stone_mask[u] and in_s:
            in_s = False
            if (u - s0) >= 6:
                stones.append((s0, u - 1))
    if in_s and (w - s0) >= 6:
        stones.append((s0, w - 1))

    gaps: List[dict] = []

    def stone_point(u_idx: int) -> Tuple[float, float]:
        # Exact edge-pixel depth first; fall back to narrow 3-px median only if NaN
        zv = z_col[u_idx]
        if not np.isfinite(zv):
            lo = max(valid_left_x, u_idx - 2)
            hi = min(w, u_idx + 3)
            vals = z_col[lo:hi]
            fin = vals[np.isfinite(vals)]
            zv = float(np.median(fin)) if fin.size else float(obstacle_max_m)
        z = float(zv)
        x = ((u_idx - cx) * z) / fx
        return x, z

    # Pairwise gaps between adjacent stones
    for i in range(len(stones) - 1):
        ul = stones[i][1]       # right edge of left stone
        ur = stones[i + 1][0]   # left edge of right stone
        if (ur - ul) < 4:
            continue
        xl, zl = stone_point(ul)
        xr, zr = stone_point(ur)
        width_m = math.hypot(xr - xl, zr - zl)
        xm, zm = 0.5 * (xl + xr), 0.5 * (zl + zr)
        um = int(0.5 * (ul + ur))
        bearing_deg = math.degrees(math.atan2(xm, max(0.1, zm)))
        passable = width_m >= min_gap_m
        # F1TENTH-style score: prefer passable, wider, closer-to-center gaps
        score = (10.0 if passable else 0.0) + min(width_m, 1.5) - 0.015 * abs(bearing_deg)
        gaps.append({
            "ul": ul, "ur": ur, "um": um,
            "xl": xl, "zl": zl, "xr": xr, "zr": zr,
            "xm": xm, "zm": zm,
            "width_m": width_m,
            "bearing_deg": bearing_deg,
            "passable": passable,
            "score": score,
            "kind": "STONE_PAIR",
        })

    # If fewer than 2 stones, find widest free corridor via Follow-the-Gap
    if not gaps:
        free_mask = (~stone_mask)
        free_mask[:max(0, valid_left_x)] = False
        best_len = 0
        best_seg = None
        cur = None
        for u in range(max(0, valid_left_x), w):
            if free_mask[u]:
                if cur is None:
                    cur = u
            elif cur is not None:
                if (u - cur) > best_len:
                    best_len = u - cur
                    best_seg = (cur, u - 1)
                cur = None
        if cur is not None and (w - cur) > best_len:
            best_seg = (cur, w - 1)
        if best_seg is not None and (best_seg[1] - best_seg[0]) >= 20:
            ul, ur = best_seg
            xl, zl = stone_point(ul) if ul > valid_left_x else (((ul - cx) * obstacle_max_m) / fx, obstacle_max_m)
            xr, zr = stone_point(ur) if ur < w - 1 else (((ur - cx) * obstacle_max_m) / fx, obstacle_max_m)
            width_m = math.hypot(xr - xl, zr - zl)
            xm, zm = 0.5 * (xl + xr), 0.5 * (zl + zr)
            bearing_deg = math.degrees(math.atan2(xm, max(0.1, zm)))
            gaps.append({
                "ul": ul, "ur": ur, "um": int(0.5 * (ul + ur)),
                "xl": xl, "zl": zl, "xr": xr, "zr": zr,
                "xm": xm, "zm": zm,
                "width_m": width_m,
                "bearing_deg": bearing_deg,
                "passable": width_m >= min_gap_m,
                "score": min(width_m, 1.5) - 0.015 * abs(bearing_deg),
                "kind": "OPEN_GAP",
            })

    gaps.sort(key=lambda g: g["score"], reverse=True)
    return gaps, stone_mask


def main() -> int:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    default_calib = os.path.join(repo_root, "config", "ov9281_stereo_calib.yaml")

    ap = argparse.ArgumentParser(description="F1TENTH Follow-the-Gap stone-pair navigator")
    ap.add_argument("--calib", default=default_calib)
    ap.add_argument("--left-dev", default="auto")
    ap.add_argument("--right-dev", default="auto")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--proc-width", type=int, default=640)
    ap.add_argument("--proc-height", type=int, default=360)
    ap.add_argument("--exposure", type=float, default=180.0)
    ap.add_argument("--gain", type=float, default=8.0)
    ap.add_argument("--rover-width-m", type=float, default=0.43, help="Track width (m)")
    ap.add_argument("--min-gap-m", type=float, default=0.45, help="Minimum passable gap between stones (m)")
    ap.add_argument("--obstacle-max-m", type=float, default=1.90, help="Count objects closer than this as stones (m)")
    ap.add_argument("--drive-pwm", type=int, default=135, help="Normal forward PWM")
    ap.add_argument("--tight-pwm", type=int, default=100, help="Slow careful PWM inside 45-60 cm gaps")
    ap.add_argument("--turn-pwm", type=int, default=125)
    ap.add_argument("--steer-kp", type=float, default=2.6, help="Steering PWM per deg of gap bearing")
    ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--dry-run", action="store_true", help="Do not open serial or move motors")
    ap.add_argument("--smoke-test", type=int, default=0, help="Headless N-frame check, save preview PNG, exit")
    ap.add_argument("--out-preview", default="stereo_gap_preview.png")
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

    print(f"[GAP NAV] L={left_dev} R={right_dev} | B={baseline*1000:.2f} mm | min_gap={args.min_gap_m*100:.1f} cm | rover={args.rover_width_m*100:.1f} cm")
    cam_l = CameraThread(left_dev, args.width, args.height, 30, args.exposure, args.gain)
    cam_r = CameraThread(right_dev, args.width, args.height, 30, args.exposure, args.gain)

    headless = args.smoke_test > 0 or not os.environ.get("DISPLAY")
    win_name = "Stereo Follow-the-Gap Navigator (45 cm)"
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

    swapped = False
    last_seq_l, last_seq_r = -1, -1
    last_tx_t = 0.0
    fps_ema = 0.0
    t_prev = time.monotonic()
    frames_done = 0

    try:
        while True:
            fl, ts_l, seq_l = cam_l.latest()
            fr, ts_r, seq_r = cam_r.latest()
            if fl is None or fr is None or (seq_l == last_seq_l and seq_r == last_seq_r):
                time.sleep(0.002)
                continue
            last_seq_l, last_seq_r = seq_l, seq_r
            if swapped:
                fl, fr = fr, fl

            rect_l = cv2.remap(fl, m1l, m2l, cv2.INTER_LINEAR)
            rect_r = cv2.remap(fr, m1r, m2r, cv2.INTER_LINEAR)

            dl = sgbm.compute(clahe.apply(rect_l), clahe.apply(rect_r))
            disp_f = cv2.medianBlur(dl.astype(np.float32) / 16.0, 5)
            with np.errstate(divide="ignore", invalid="ignore"):
                depth_m = np.where(disp_f > 1.0, (fx * baseline) / disp_f, np.nan)

            z_col = extract_depth_scan(depth_m, valid_left_x=num_disp)
            gaps, stone_mask = find_stone_gaps(z_col, fx, cx, num_disp, args.obstacle_max_m, args.min_gap_m)

            best = gaps[0] if gaps else None
            cmd_l, cmd_r = 0, 0
            if best is None:
                action = "NO GAP FOUND - STOP"
            elif not best["passable"]:
                action = f"GAP TOO NARROW ({best['width_m']*100:.1f} cm < {args.min_gap_m*100:.0f} cm) - STOP"
            else:
                brg = best["bearing_deg"]
                tight = best["width_m"] < (args.min_gap_m + 0.15)
                base_pwm = args.tight_pwm if tight else args.drive_pwm
                if abs(brg) > 16.0:
                    # Pivot gently toward gap center first before threading a narrow slot
                    cmd_l = args.turn_pwm if brg > 0 else -args.turn_pwm
                    cmd_r = -cmd_l
                    action = f"ALIGN {'RIGHT' if brg > 0 else 'LEFT'} ({brg:+.1f} deg) -> {best['width_m']*100:.1f}cm gap"
                else:
                    trim = int(max(-55, min(55, args.steer_kp * brg)))
                    cmd_l = max(0, min(255, base_pwm + trim))
                    cmd_r = max(0, min(255, base_pwm - trim))
                    tag = "TIGHT" if tight else "WIDE"
                    action = f"GO {tag} GAP {best['width_m']*100:.1f}cm @ {best['zm']:.2f}m (brg {brg:+.1f}deg)"

            now = time.monotonic()
            if (now - last_tx_t) >= 0.05:
                send_cmd(cmd_l, cmd_r)
                last_tx_t = now

            # Render crisp HUD
            left_bgr = cv2.cvtColor(rect_l, cv2.COLOR_GRAY2BGR)
            depth_bgr = colorize_depth(depth_m, max_m=3.5)

            # Draw obstacle band limits
            y0, y1 = int(0.36 * ph), int(0.72 * ph)
            ym = (y0 + y1) // 2
            cv2.line(depth_bgr, (num_disp, y0), (pw, y0), (130, 130, 130), 1)
            cv2.line(depth_bgr, (num_disp, y1), (pw, y1), (130, 130, 130), 1)

            # Draw detected stone gaps & exact cm widths on BOTH views
            for g in gaps[:3]:
                col = (0, 255, 0) if g["passable"] else (0, 0, 255)
                for view in (left_bgr, depth_bgr):
                    cv2.line(view, (g["ul"], ym), (g["ur"], ym), col, 3)
                    cv2.circle(view, (g["ul"], ym), 5, col, -1)
                    cv2.circle(view, (g["ur"], ym), 5, col, -1)
                    if g is best and g["passable"]:
                        cv2.arrowedLine(view, (pw // 2, ph - 16), (g["um"], ym), (0, 255, 255), 3, tipLength=0.12)
                lbl = f"{g['width_m']*100:.1f}cm {'PASS' if g['passable'] else 'NO'}"
                cv2.putText(left_bgr, lbl, (max(6, g["um"] - 48), max(84, ym - 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.56, col, 2, cv2.LINE_AA)

            # Tap-to-measure object probe
            px, py, pr = probe["x"], probe["y"], probe["r"]
            p_roi = depth_m[max(0, py - pr):min(ph, py + pr), max(0, px - pr):min(pw, px + pr)]
            p_fin = p_roi[np.isfinite(p_roi) & (p_roi > 0.25) & (p_roi < 8.0)]
            if p_fin.size >= 15:
                p_now = float(np.median(p_fin))
                probe["ema"] = p_now if probe["ema"] is None else (0.25 * p_now + 0.75 * probe["ema"])
                p_txt = f"{probe['ema']*100:.1f}cm"
            else:
                p_txt = "---"
            cv2.rectangle(left_bgr, (px - pr, py - pr), (px + pr, py + pr), (255, 255, 0), 1)
            cv2.putText(left_bgr, p_txt, (max(6, px - pr), max(84, py - pr - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 0), 1, cv2.LINE_AA)

            dt = max(1e-4, now - t_prev)
            t_prev = now
            fps_ema = (1.0 / dt) if fps_ema == 0.0 else (0.85 * fps_ema + 0.15 * (1.0 / dt))

            canvas = np.hstack([left_bgr, depth_bgr])
            overlay = canvas.copy()
            cv2.rectangle(overlay, (0, 0), (canvas.shape[1], 66), (12, 12, 12), -1)
            cv2.addWeighted(overlay, 0.62, canvas, 0.38, 0, canvas)
            cv2.putText(canvas, f"{action}  |  CMD: D,{cmd_l},{cmd_r},0,0",
                        (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 255, 200), 2, cv2.LINE_AA)
            cv2.putText(canvas, f"FPS:{fps_ema:4.1f}  MinGap:{args.min_gap_m*100:.0f}cm  Rover:{args.rover_width_m*100:.0f}cm  Gaps:{len(gaps)}  |  Tap=Measure [x]Swap [s]Save [q]Quit",
                        (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 245, 255), 1, cv2.LINE_AA)

            frames_done += 1
            if args.smoke_test > 0:
                if frames_done >= args.smoke_test:
                    cv2.imwrite(args.out_preview, canvas)
                    print(f"[SMOKE TEST OK] fps={fps_ema:.1f} gaps={len(gaps)} action='{action}' cmd=({cmd_l},{cmd_r}) saved={args.out_preview}")
                    break
                continue

            if headless:
                if frames_done == 1:
                    cv2.imwrite(args.out_preview, canvas)
                    print(f"[HEADLESS] saved {args.out_preview}")
                    break
                continue

            cv2.imshow(win_name, canvas)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("x"):
                swapped = not swapped
            elif key == ord("s"):
                out = f"stereo_gap_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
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
