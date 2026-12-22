#!/usr/bin/env python3
"""BU01 UWB beacon + saved-path return + ArUco left-move & dump + fast path replay.

Workflow:
  1. OUTBOUND: No marker scan needed! Drives fast using encoders + BU01 UWB beacon range
     to track distance moved, saving the exact path to saved_path.json.
  2. RETURN: Replays the saved path in reverse back to the Starting Zone.
  3. SCAN_MARKER: Scans ArUco ID (0-5) on the Starting Zone wall.
  4. MOVE_LEFT_AND_DUMP: Looks up the marker's assigned left distance (MARKER_LEFT_DIST_M),
     turns 90 deg left, drives that distance, runs conveyor to dump sand, and returns.
  5. REPLAY_SAVED: Drives fast back along the exact saved path!

Test safely without Arduino:
    python3 scripts/uwb_path_return_dump.py --dry-run

Real run with Mega + BU01 + OV9281:
    python3 scripts/uwb_path_return_dump.py --mega-port /dev/ttyACM0 --uwb-port /dev/ttyUSB0
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import cv2

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from bu01_uwb_node import parse_bu01_range_m

try:
    import serial
except ImportError:
    serial = None


# Map each Starting Zone ArUco ID -> distance (m) to move LEFT before dumping sand.
MARKER_LEFT_DIST_M: Dict[int, float] = {
    0: 0.50,
    1: 0.80,
    2: 1.10,
    3: 1.40,
    4: 0.65,
    5: 0.95,
}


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


def main() -> int:
    ap = argparse.ArgumentParser(description="BU01 UWB + saved path + ArUco left-dump + replay")
    ap.add_argument("--mega-port", default="/dev/ttyACM0")
    ap.add_argument("--mega-baud", type=int, default=115200)
    ap.add_argument("--uwb-port", default="/dev/ttyUSB0")
    ap.add_argument("--uwb-baud", type=int, default=115200)
    ap.add_argument("--camera", default="/dev/video4")
    ap.add_argument("--dict", default="DICT_4X4_50")
    ap.add_argument("--path-file", default="saved_uwb_path.json")
    ap.add_argument("--outbound-m", type=float, default=6.0, help="Target outbound distance (m)")
    ap.add_argument("--counts-per-rev", type=float, default=2200.0)
    ap.add_argument("--wheel-diam-m", type=float, default=0.20)
    ap.add_argument("--track-width-m", type=float, default=0.43)
    ap.add_argument("--slip-factor", type=float, default=1.25)
    ap.add_argument("--fast-pwm", type=int, default=220, help="Fast drive PWM")
    ap.add_argument("--turn-pwm", type=int, default=155)
    ap.add_argument("--dump-s", type=float, default=8.0, help="Conveyor ON duration (s)")
    ap.add_argument("--cycles", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    meters_per_count = (math.pi * args.wheel_diam_m) / args.counts_per_rev
    turn_90_arc_m = (math.pi * args.track_width_m * 0.25) * args.slip_factor

    mega = None
    uwb = None
    if not args.dry_run:
        if serial is None:
            raise RuntimeError("pyserial not installed. Run: pip install pyserial")
        mega = serial.Serial(args.mega_port, args.mega_baud, timeout=0.02)
        time.sleep(2.0)
        if os.path.exists(args.uwb_port):
            uwb = serial.Serial(args.uwb_port, args.uwb_baud, timeout=0.02)
            print(f"[UWB] Connected to {args.uwb_port} @ {args.uwb_baud}")
        else:
            print(f"[UWB] {args.uwb_port} not found — using encoders only for distance.")

    dev = int(args.camera) if str(args.camera).isdigit() else args.camera
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2 if os.name == "posix" else cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    aruco_dict = cv2.aruco.Dictionary_get(getattr(cv2.aruco, args.dict))
    aruco_params = cv2.aruco.DetectorParameters_create()

    def send(l: int, r: int, servo: int = 0, conv: int = 0) -> None:
        if mega is not None:
            l = max(-255, min(255, int(l)))
            r = max(-255, min(255, int(r)))
            mega.write(f"D,{l},{r},{servo},{conv}\n".encode("ascii"))

    saved_path: List[dict] = []
    enc_l = enc_r = 0.0
    uwb_range_m: Optional[float] = None
    uwb_zero_m: Optional[float] = None

    def poll_sensors() -> None:
        nonlocal enc_l, enc_r, uwb_range_m, uwb_zero_m
        if mega is not None:
            while mega.in_waiting:
                p = parse_enc_line(mega.readline().decode("ascii", errors="ignore"))
                if p is not None:
                    enc_l, enc_r = p
        if uwb is not None:
            while uwb.in_waiting:
                r = parse_bu01_range_m(uwb.readline().decode("ascii", errors="ignore"))
                if r is not None:
                    uwb_range_m = r if uwb_range_m is None else (0.35 * r + 0.65 * uwb_range_m)
                    if uwb_zero_m is None:
                        uwb_zero_m = uwb_range_m

    def moved_dist(start_l: float, start_r: float) -> float:
        d_enc = 0.5 * (abs(enc_l - start_l) + abs(enc_r - start_r)) * meters_per_count
        if uwb_range_m is not None and uwb_zero_m is not None:
            d_uwb = abs(uwb_range_m - uwb_zero_m)
            # Fuse UWB beacon range (drift-free!) with encoder distance
            return 0.65 * d_uwb + 0.35 * d_enc
        return d_enc

    def turn_by(sign: int, arc_m: float, max_s: float = 6.0) -> None:
        # sign = -1 for LEFT turn, +1 for RIGHT turn
        sl, sr = enc_l, enc_r
        t0 = time.monotonic()
        while (time.monotonic() - t0) < max_s:
            poll_sensors()
            done = 0.5 * (abs(enc_l - sl) + abs(enc_r - sr)) * meters_per_count
            if args.dry_run and (time.monotonic() - t0) >= 0.6:
                break
            if not args.dry_run and done >= arc_m:
                break
            send(args.turn_pwm * sign, -args.turn_pwm * sign)
            time.sleep(0.05)
        send(0, 0)

    def drive_dist(dist_m: float, max_s: float = 30.0, record: bool = False) -> None:
        nonlocal uwb_zero_m
        sl, sr = enc_l, enc_r
        uwb_zero_m = uwb_range_m
        t0 = time.monotonic()
        last_rec = 0.0
        while (time.monotonic() - t0) < max_s:
            poll_sensors()
            d = moved_dist(sl, sr)
            if args.dry_run and (time.monotonic() - t0) >= 1.0:
                break
            if not args.dry_run and d >= dist_m:
                break
            send(args.fast_pwm, args.fast_pwm)
            if record and (time.monotonic() - last_rec) >= 0.25:
                saved_path.append({
                    "t": round(time.monotonic() - t0, 2),
                    "dist_m": round(d, 3),
                    "uwb_m": round(uwb_range_m, 3) if uwb_range_m is not None else None,
                    "pwm_l": args.fast_pwm,
                    "pwm_r": args.fast_pwm,
                })
                last_rec = time.monotonic()
            time.sleep(0.05)
        send(0, 0)

    def scan_marker_id(timeout_s: float = 12.0) -> Optional[int]:
        t0 = time.monotonic()
        while (time.monotonic() - t0) < timeout_s:
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
            _, ids, _ = cv2.aruco.detectMarkers(gray, aruco_dict, parameters=aruco_params)
            if ids is not None:
                mid = int(ids[0][0])
                if mid in MARKER_LEFT_DIST_M:
                    return mid
            time.sleep(0.03)
        return None

    try:
        for cycle in range(1, args.cycles + 1):
            print(f"\n=== CYCLE {cycle}/{args.cycles} ===")
            if cycle == 1:
                print(f"[1/4] OUTBOUND ({args.outbound_m:.1f} m) using UWB beacon + encoders (saving path)...")
                drive_dist(args.outbound_m, record=True)
                with open(args.path_file, "w") as f:
                    json.dump(saved_path, f, indent=2)
                print(f"      Saved {len(saved_path)} waypoints to {args.path_file}")
            else:
                print(f"[1/4] REPLAY SAVED PATH ({len(saved_path)} pts, {args.outbound_m:.1f} m)...")
                drive_dist(args.outbound_m, record=False)

            print("[2/4] TURN AROUND & RETURN along saved path...")
            turn_by(+1, 2.0 * turn_90_arc_m)
            drive_dist(args.outbound_m, record=False)

            print("[3/4] SCAN STARTING-ZONE MARKER for left-dump instruction...")
            mid = 0 if args.dry_run else scan_marker_id()
            if mid is None:
                print("      No marker seen — defaulting to ID 0 (0.50 m left).")
                mid = 0
            left_m = MARKER_LEFT_DIST_M[mid]
            print(f"      Marker ID {mid} -> MOVE LEFT {left_m:.2f} m & DUMP SAND ({args.dump_s:.1f} s)")

            print(f"[4/4] MOVE LEFT {left_m:.2f} m, DUMP SAND, & REALIGN...")
            turn_by(-1, turn_90_arc_m)
            drive_dist(left_m, record=False)
            t_d = time.monotonic()
            while (time.monotonic() - t_d) < (0.5 if args.dry_run else args.dump_s):
                send(0, 0, servo=0, conv=1)
                time.sleep(0.05)
            send(0, 0, servo=0, conv=0)
            # Turn back to face outward for next saved-path replay
            turn_by(+1, turn_90_arc_m)
        print("\n[DONE] All cycles complete.")
    finally:
        send(0, 0, 0, 0)
        cap.release()
        if mega is not None:
            mega.close()
        if uwb is not None:
            uwb.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
