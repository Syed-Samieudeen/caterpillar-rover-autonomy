#!/usr/bin/env python3
"""Detect an ArUco marker with the OV9281 camera, turn 90 deg right, and drive 8 m forward.

Works standalone with plain Python (OpenCV + PyYAML + pyserial) against the user's
Arduino Mega sketch once USB Serial (115200) also accepts D,left,right,servo,conveyor\n.

Example safe dry-run first:
    python3 scripts/aruco_turn_and_drive.py --dry-run --marker-id 0

Real run (wheels off the ground first to verify turn/drive directions!):
    python3 scripts/aruco_turn_and_drive.py --port /dev/ttyACM0 --marker-id 0 \
        --counts-per-rev 1000 --wheel-diam-m 0.16 --track-width-m 0.35 --slip-factor 1.25
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from typing import Optional, Tuple

import cv2
import numpy as np
import yaml

try:
    import serial
except ImportError:
    serial = None


def load_mat(entry: dict) -> np.ndarray:
    return np.array(entry["data"], dtype=np.float64).reshape(int(entry["rows"]), int(entry["cols"]))


def make_aruco_detector(dict_name: str):
    dict_id = getattr(cv2.aruco, dict_name)
    aruco_dict = cv2.aruco.Dictionary_get(dict_id)
    params = cv2.aruco.DetectorParameters_create()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return aruco_dict, params


def parse_enc_line(line: str) -> Optional[Tuple[float, float]]:
    """Parse Mega telemetry:
        ENC,ms,c0,rpm0,c1,rpm1,c2,rpm2,c3,rpm3,left,right
    Returns (left_avg_counts, right_avg_counts) or None.
    """
    if not line.startswith("ENC,"):
        return None
    parts = line.strip().split(",")
    if len(parts) < 10:
        return None
    try:
        c0 = float(parts[2])  # Front Left
        c1 = float(parts[4])  # Rear Left
        c2 = float(parts[6])  # Front Right
        c3 = float(parts[8])  # Rear Right
        return 0.5 * (c0 + c1), 0.5 * (c2 + c3)
    except ValueError:
        return None


def main() -> int:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    default_calib = os.path.join(repo_root, "config", "ov9281_stereo_calib.yaml")

    ap = argparse.ArgumentParser(description="ArUco trigger -> turn 90 deg right -> drive 8 m forward")
    ap.add_argument("--camera", default="/dev/video4", help="Left OV9281 device (or index)")
    ap.add_argument("--calib", default=default_calib, help="Calibration YAML (for marker distance)")
    ap.add_argument("--port", default="/dev/ttyACM0", help="Arduino Mega USB serial port")
    ap.add_argument("--baud", type=int, default=115200, help="Arduino Mega USB serial baud")
    ap.add_argument("--dict", default="DICT_4X4_1000", help="ArUco dictionary (1000 is a superset of 50/100/250)")
    ap.add_argument("--marker-id", type=int, default=0, help="Target ArUco marker ID (-1 = any)")
    ap.add_argument("--marker-size-m", type=float, default=0.15, help="Printed marker side length (m)")
    ap.add_argument("--trigger-dist-m", type=float, default=0.0,
                    help="Only trigger when closer than this distance (0 = trigger at any distance)")
    ap.add_argument("--confirm-frames", type=int, default=5,
                    help="Consecutive frames marker must be seen before triggering")
    ap.add_argument("--turn-deg", type=float, default=90.0, help="Right turn angle (deg)")
    ap.add_argument("--drive-m", type=float, default=8.0, help="Forward distance after turn (m)")
    ap.add_argument("--turn-pwm", type=int, default=120, help="Skid-steer turn PWM (0..255)")
    ap.add_argument("--drive-pwm", type=int, default=140, help="Forward drive PWM (0..255)")
    ap.add_argument("--straight-kp", type=float, default=40.0, help="Heading hold gain (PWM per m of L-R drift)")
    # === MEASURE & SET THESE 3 NUMBERS FOR YOUR REAL ROVER ===
    ap.add_argument("--counts-per-rev", type=float, default=2200.0,
                    help="Encoder counts per wheel rev (A-CHANGE = 2 x PPR x gear_ratio; verify by spinning 1 rev!)")
    ap.add_argument("--wheel-diam-m", type=float, default=0.20, help="Effective wheel diameter (m)")
    ap.add_argument("--track-width-m", type=float, default=0.43, help="Left-to-right track center spacing (m)")
    ap.add_argument("--slip-factor", type=float, default=1.25,
                    help="Skid-steer turn slip multiplier (>1.0, tune on actual floor)")
    ap.add_argument("--max-turn-s", type=float, default=8.0, help="Safety timeout for turn phase (s)")
    ap.add_argument("--max-drive-s", type=float, default=40.0, help="Safety timeout for 8 m drive phase (s)")
    ap.add_argument("--dry-run", action="store_true", help="Do not send non-zero motor commands")
    ap.add_argument("--show", action="store_true", help="Show OpenCV debug preview window")
    args = ap.parse_args()

    meters_per_count = (math.pi * args.wheel_diam_m) / args.counts_per_rev
    target_turn_arc_m = (math.radians(args.turn_deg) * args.track_width_m * 0.5) * args.slip_factor

    K, D = None, None
    if os.path.exists(args.calib):
        with open(args.calib, "r") as f:
            calib = yaml.safe_load(f)
        if calib.get("is_calibrated", False):
            K = load_mat(calib["camera_matrix_left"])
            D = load_mat(calib["distortion_coefficients_left"])

    # Open serial connection to Arduino Mega
    ser = None
    if not args.dry_run:
        if serial is None:
            print("ERROR: pyserial not installed. Run: pip install pyserial", file=sys.stderr)
            return 1
        ser = serial.Serial(args.port, args.baud, timeout=0.02)
        time.sleep(2.0)  # Mega resets on serial open
        print(f"[SERIAL] Connected to {args.port} @ {args.baud}")
    else:
        print("[DRY RUN] Commands will be printed, no serial connection opened.")

    def send_cmd(left: int, right: int, servo: int = 0, conv: int = 0) -> None:
        left = max(-255, min(255, int(left)))
        right = max(-255, min(255, int(right)))
        if args.dry_run:
            return
        msg = f"D,{left},{right},{servo},{conv}\n".encode("ascii")
        ser.write(msg)

    # Open camera
    dev = int(args.camera) if str(args.camera).isdigit() else args.camera
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2 if os.name == "posix" else cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(dev)
    if not cap.isOpened():
        print(f"ERROR: Could not open camera {args.camera}", file=sys.stderr)
        return 1
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    aruco_dict, aruco_params = make_aruco_detector(args.dict)

    state = "SEARCH"
    seen_streak = 0
    phase_start_t = 0.0
    last_tx_t = 0.0
    enc_l, enc_r = 0.0, 0.0
    start_l, start_r = 0.0, 0.0
    has_enc = False

    print(f"[MISSION] Searching for ArUco {args.dict} id={args.marker_id} -> "
          f"turn RIGHT {args.turn_deg:.0f} deg (arc={target_turn_arc_m:.3f} m) -> "
          f"drive {args.drive_m:.2f} m")

    try:
        while True:
            # 1. Read any incoming encoder telemetry from Arduino Mega
            if ser is not None:
                while ser.in_waiting:
                    raw = ser.readline().decode("ascii", errors="ignore")
                    parsed = parse_enc_line(raw)
                    if parsed is not None:
                        enc_l, enc_r = parsed
                        has_enc = True

            # 2. Grab latest camera frame
            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.005)
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame

            now = time.monotonic()
            cmd_l, cmd_r = 0, 0

            # 3. State machine
            if state == "SEARCH":
                corners, ids, _ = cv2.aruco.detectMarkers(gray, aruco_dict, parameters=aruco_params)
                hit = False
                dist_m = None
                if ids is not None:
                    for i, mid in enumerate(ids.flatten()):
                        if args.marker_id == -1 or int(mid) == args.marker_id:
                            if K is not None and D is not None:
                                rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
                                    [corners[i]], args.marker_size_m, K, D
                                )
                                dist_m = float(np.linalg.norm(tvecs[0][0]))
                            if args.trigger_dist_m <= 0.0 or (dist_m is not None and dist_m <= args.trigger_dist_m):
                                hit = True
                                break
                seen_streak = seen_streak + 1 if hit else 0
                if seen_streak >= args.confirm_frames:
                    dist_str = f"{dist_m:.2f} m" if dist_m is not None else "n/a"
                    print(f"[TRIGGER] Marker detected (dist={dist_str}) -> starting TURN_RIGHT_90")
                    state = "TURN_RIGHT_90"
                    phase_start_t = now
                    start_l, start_r = enc_l, enc_r

                if args.show:
                    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                    if ids is not None:
                        cv2.aruco.drawDetectedMarkers(vis, corners, ids)
                    cv2.putText(vis, f"SEARCH streak={seen_streak}/{args.confirm_frames}",
                                (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
                    cv2.imshow("ArUco Mission", vis)
                    if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                        break

            elif state == "TURN_RIGHT_90":
                dl_m = abs(enc_l - start_l) * meters_per_count
                dr_m = abs(enc_r - start_r) * meters_per_count
                avg_arc_m = 0.5 * (dl_m + dr_m)
                if args.dry_run:
                    # Simulate turn finish after 1.5 s in dry-run mode
                    if (now - phase_start_t) >= 1.5:
                        print("[DRY RUN] TURN_RIGHT_90 complete -> DRIVE_8M")
                        state = "DRIVE_8M"
                        phase_start_t = now
                elif (has_enc and avg_arc_m >= target_turn_arc_m) or (now - phase_start_t) >= args.max_turn_s:
                    print(f"[TURN DONE] arc={avg_arc_m:.3f} m (target={target_turn_arc_m:.3f} m) -> DRIVE_8M")
                    state = "DRIVE_8M"
                    phase_start_t = now
                    start_l, start_r = enc_l, enc_r
                else:
                    # Right turn on skid-steer: left forward (+), right reverse (-)
                    cmd_l = args.turn_pwm
                    cmd_r = -args.turn_pwm

            elif state == "DRIVE_8M":
                dl_m = (enc_l - start_l) * meters_per_count
                dr_m = (enc_r - start_r) * meters_per_count
                dist_m = 0.5 * (dl_m + dr_m)
                if args.dry_run:
                    if (now - phase_start_t) >= 2.0:
                        print(f"[DRY RUN] DRIVE_8M complete -> DONE")
                        state = "DONE"
                elif (has_enc and dist_m >= args.drive_m) or (now - phase_start_t) >= args.max_drive_s:
                    print(f"[DRIVE DONE] distance={dist_m:.3f} m (target={args.drive_m:.2f} m) -> DONE")
                    state = "DONE"
                else:
                    # Simple P heading-hold so left and right tracks stay matched
                    trim = int(round(args.straight_kp * (dl_m - dr_m)))
                    cmd_l = max(0, min(255, args.drive_pwm - trim))
                    cmd_r = max(0, min(255, args.drive_pwm + trim))

            elif state == "DONE":
                for _ in range(5):
                    send_cmd(0, 0)
                    time.sleep(0.03)
                print("[MISSION COMPLETE] Rover stopped.")
                break

            # 4. Keep Mega alive inside its 300 ms failsafe (send at 20 Hz)
            if (now - last_tx_t) >= 0.05:
                send_cmd(cmd_l, cmd_r)
                last_tx_t = now

    finally:
        send_cmd(0, 0)
        cap.release()
        if ser is not None:
            ser.close()
        if args.show:
            cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
