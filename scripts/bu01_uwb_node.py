#!/usr/bin/env python3
"""Ai-Thinker BU01 (DW1000) UWB 1-Anchor + 1-Tag range reader (standalone or ROS 2).

With 2 BU01 modules (1 fixed Anchor at Starting Zone + 1 Tag on the rover), UWB gives
exact 1D radial distance (typical +-10 cm accuracy, line-of-sight). For full 2D (x, y)
UWB trilateration without cameras/encoders, add 2 more fixed Anchors (3-4 total).

Wiring note: BU01 is 3.3 V logic! Use a 3.3 V USB-UART adapter on the PC, OR a voltage
divider on Mega TX2 (pin 16) -> BU01 RX. Default baud: 115200.

Standalone test (no ROS needed):
    python3 scripts/bu01_uwb_node.py --port /dev/ttyUSB0 --baud 115200

ROS 2 publisher (publishes /uwb/range_m as std_msgs/Float32):
    python3 scripts/bu01_uwb_node.py --port /dev/ttyUSB0 --ros
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from typing import Optional

try:
    import serial
except ImportError:
    serial = None


_RANGE_PATTERNS = (
    # Ai-Thinker AT+RANGE output examples: "range: 1.42 m" / "an0:1.42" / "dist=142cm" / "1.42"
    (re.compile(r"range\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)\s*cm", re.I), 0.01),
    (re.compile(r"range\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", re.I), 1.0),
    (re.compile(r"dist\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)\s*cm", re.I), 0.01),
    (re.compile(r"an0\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", re.I), 1.0),
    (re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*m\b", re.I), 1.0),
)


def parse_bu01_range_m(line: str) -> Optional[float]:
    line = line.strip()
    if not line:
        return None
    for pat, scale in _RANGE_PATTERNS:
        m = pat.search(line)
        if m:
            val = float(m.group(1)) * scale
            if 0.02 <= val <= 50.0:
                return val
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="Ai-Thinker BU01 UWB range reader")
    ap.add_argument("--port", default="/dev/ttyUSB0", help="BU01 USB-UART serial port")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--alpha", type=float, default=0.35, help="EMA smoothing factor (0..1)")
    ap.add_argument("--ros", action="store_true", help="Publish /uwb/range_m (std_msgs/Float32)")
    ap.add_argument("--topic", default="/uwb/range_m")
    args = ap.parse_args()

    if serial is None:
        print("ERROR: pyserial not installed. Run: pip install pyserial", file=sys.stderr)
        return 1

    ser = serial.Serial(args.port, args.baud, timeout=0.1)
    print(f"[BU01 UWB] Connected to {args.port} @ {args.baud}")

    node = None
    pub = None
    Float32 = None
    if args.ros:
        import rclpy
        from std_msgs.msg import Float32 as _F32
        Float32 = _F32
        rclpy.init()
        node = rclpy.create_node("bu01_uwb_node")
        pub = node.create_publisher(Float32, args.topic, 10)
        print(f"[BU01 UWB] Publishing smoothed range on {args.topic}")

    smooth_m: Optional[float] = None
    try:
        while True:
            raw = ser.readline().decode("ascii", errors="ignore")
            r = parse_bu01_range_m(raw)
            if r is None:
                continue
            smooth_m = r if smooth_m is None else (args.alpha * r + (1.0 - args.alpha) * smooth_m)
            if pub is not None and Float32 is not None:
                msg = Float32()
                msg.data = float(smooth_m)
                pub.publish(msg)
            else:
                print(f"[UWB] raw={r:.3f} m  smooth={smooth_m:.3f} m ({smooth_m*100:.1f} cm)  line='{raw.strip()}'")
            time.sleep(0.005)
    except KeyboardInterrupt:
        pass
    finally:
        ser.close()
        if node is not None:
            import rclpy
            node.destroy_node()
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
