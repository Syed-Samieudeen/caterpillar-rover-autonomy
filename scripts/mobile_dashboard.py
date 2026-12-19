#!/usr/bin/env python3
"""
Mobile dashboard gateway for the Caterpillar Rover.

Serves a small, dependency-light HTTP API and an MJPEG stream for the native
Android app (and any browser on the same hotspot):

  GET /healthz        liveness probe
  GET /state.json     battery, mission, pose, health and ToF snapshot
  GET /map.json       occupancy map as base64 PNG + world metadata
  GET /map.png        occupancy map PNG
  GET /camera.mjpg    multipart MJPEG stream (camera topic, if present)
  GET /camera.jpg     latest JPEG frame
  GET /               tiny built-in browser dashboard

A UDP beacon is broadcast every 1.5 s on port 4210 so the phone app can find
the rover automatically on the phone's hotspot.

No rosbridge, foxglove or web_video_server is required: this uses rclpy,
OpenCV and the Python standard library only.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import socket
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Deque, Dict, Tuple

import cv2
import numpy as np
import rclpy
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, LaserScan
from std_msgs.msg import Bool, String


BEACON_MAGIC = "rover-dashboard"
SERVICE_VERSION = 1

# Voltage-rest SoC curve for a single Li-ion cell. Under load the pack sags, so
# the UI shows both the measured voltage and this clearly-labelled estimate.
_CELL_CURVE = (
    (3.00, 0.0),
    (3.30, 5.0),
    (3.50, 12.0),
    (3.65, 28.0),
    (3.75, 48.0),
    (3.85, 68.0),
    (3.95, 82.0),
    (4.05, 92.0),
    (4.15, 98.0),
    (4.20, 100.0),
)


def cell_soc_pct(cell_v: float) -> float:
    """Piecewise-linear state of charge from a per-cell rest voltage."""
    if cell_v <= _CELL_CURVE[0][0]:
        return 0.0
    if cell_v >= _CELL_CURVE[-1][0]:
        return 100.0
    for (v0, s0), (v1, s1) in zip(_CELL_CURVE, _CELL_CURVE[1:]):
        if v0 <= cell_v <= v1:
            t = (cell_v - v0) / max(1e-9, v1 - v0)
            return s0 + t * (s1 - s0)
    return 0.0


def voltage_slope(samples, min_span_s: float = 3.0) -> float:
    """Least-squares dV/dt over (monotonic_t, volts) samples.

    A slope estimate is far less twitchy than a two-point difference when the
    pack voltage carries a few millivolts of ADC noise. Returns 0.0 until the
    window spans ``min_span_s`` seconds.
    """
    pts = list(samples)
    if len(pts) < 3:
        return 0.0
    t0 = pts[0][0]
    xs = [float(t) - t0 for t, _ in pts]
    ys = [float(v) for _, v in pts]
    span = xs[-1] - xs[0]
    if span < min_span_s:
        return 0.0
    n = float(len(xs))
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    den = sum((x - mean_x) ** 2 for x in xs)
    if den <= 1e-12:
        return 0.0
    return sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / den


def _stamp_sec(stamp) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


def _local_ip() -> str:
    """Best-effort address of the interface that would reach the phone.

    Returns "" when no usable address is found so the app falls back to the
    packet source address instead of trusting ``0.0.0.0``.
    """
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        for target in (("8.8.8.8", 80), ("255.255.255.255", 9)):
            try:
                sock.connect(target)
                ip = sock.getsockname()[0]
                if ip and not ip.startswith("127.") and ip != "0.0.0.0":
                    return ip
            except OSError:
                continue
        try:
            ip = socket.gethostbyname(socket.gethostname())
            if ip and not ip.startswith("127.") and ip != "0.0.0.0":
                return ip
        except OSError:
            pass
        return ""
    finally:
        sock.close()


class DashboardNode(Node):
    """Collects ROS 2 data into a lock-protected snapshot for the HTTP layer."""

    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__("mobile_dashboard")
        self.args = args
        self.lock = threading.Lock()
        self.started_s = time.monotonic()

        self.state: Dict[str, Any] = {
            "rover": {"x": 0.0, "y": 0.0, "yaw": 0.0, "v": 0.0, "w": 0.0},
            "battery": {
                "voltage_v": None,
                "current_a": None,
                "power_w": None,
                "cells": int(args.cells),
                "soc_pct": None,
                "charging": False,
                "status": "UNKNOWN",
                "dvdt_v_s": 0.0,
                "full_in_s": None,
            },
            "mission": {},
            "health": {
                "serial_ok": None,
                "estop": None,
                "localization": "",
                "localization_detail": {},
                "fault": "",
                "map_age_s": None,
                "camera_age_s": None,
            },
            "tof": {k: None for k in ("front_left", "front_right", "left", "right", "rear_left", "rear_right")},
            "camera": {"available": False, "fps": 0.0, "width": 0, "height": 0},
            "map": {"available": False, "stamp": 0.0, "width": 0, "height": 0, "resolution": 0.0},
        }
        self._v_hist: Deque[Tuple[float, float]] = deque()
        self._cam_wall_s: Deque[float] = deque(maxlen=30)
        self._last_jpeg: bytes = b""
        self._last_jpeg_s = 0.0
        self._map_png: bytes = b""
        self._map_meta: Dict[str, Any] = {}
        self._map_rx_s = 0.0
        self._map_lock = threading.Lock()

        self.create_subscription(String, "power/telemetry", self._on_power, 5)
        self.create_subscription(Odometry, "odometry/filtered", self._on_odom, 10)
        self.create_subscription(Odometry, "odom", self._on_raw_odom, 10)
        self.create_subscription(String, "mission/telemetry", self._on_mission_telemetry, 5)
        self.create_subscription(String, "mission/state", self._on_mission_state, 5)
        self.create_subscription(Bool, "safety/estop", self._on_estop, 10)
        self.create_subscription(Bool, "hardware/serial_ok", self._on_serial_ok, 10)
        self.create_subscription(String, "hardware/fault", self._on_fault, 10)
        self.create_subscription(String, "localization/health", self._on_loc_health, 5)
        self.create_subscription(OccupancyGrid, args.map_topic, self._on_map, 3)
        for key, topic in (
            ("front_left", "tof/front_left"),
            ("front_right", "tof/front_right"),
            ("left", "tof/left"),
            ("right", "tof/right"),
            ("rear_left", "tof/rear_left"),
            ("rear_right", "tof/rear_right"),
        ):
            self.create_subscription(LaserScan, topic, lambda m, k=key: self._on_tof(m, k), 5)
        if not args.no_camera:
            self.create_subscription(Image, args.camera_topic, self._on_image, qos_profile_sensor_data)

        self.get_logger().info(
            f"Mobile dashboard gateway ready: http://{args.host}:{args.port} "
            f"(camera={'on' if not args.no_camera else 'off'}, cells={args.cells})"
        )

    # ---------------------------------------------------------------- callbacks
    def _on_power(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
        except (TypeError, ValueError):
            return
        volts = data.get("voltage_v")
        amps = data.get("current_a")
        watts = data.get("power_w")
        now = time.monotonic()
        with self.lock:
            battery = self.state["battery"]
            if isinstance(volts, (int, float)) and math.isfinite(float(volts)) and float(volts) > 1.0:
                v = float(volts)
                battery["voltage_v"] = round(v, 2)
                battery["soc_pct"] = round(cell_soc_pct(v / max(1, int(self.args.cells))), 1)
                self._v_hist.append((now, v))
                while self._v_hist and now - self._v_hist[0][0] > 20.0:
                    self._v_hist.popleft()
                dvdt = voltage_slope(self._v_hist)
                battery["dvdt_v_s"] = round(dvdt, 4)
                charging = (
                    bool(dvdt > 0.002)
                    if not (isinstance(amps, (int, float)) and math.isfinite(float(amps)))
                    else float(amps) > 0.05
                )
                battery["charging"] = charging
                if isinstance(amps, (int, float)) and math.isfinite(float(amps)):
                    battery["current_a"] = round(float(amps), 2)
                    battery["power_w"] = (
                        round(float(watts), 1)
                        if isinstance(watts, (int, float)) and math.isfinite(float(watts))
                        else round(v * float(amps), 1)
                    )
                    if float(amps) < -0.05:
                        battery["status"] = "DISCHARGING"
                    elif float(amps) > 0.05:
                        battery["status"] = "CHARGING"
                    else:
                        battery["status"] = "IDLE"
                elif charging:
                    battery["status"] = "CHARGING"
                elif dvdt < -0.002:
                    battery["status"] = "DISCHARGING"
                else:
                    battery["status"] = "IDLE"
                if charging:
                    remaining = max(0.0, 100.0 - float(battery["soc_pct"])) / 100.0
                    battery["full_in_s"] = round(remaining * 6.0 * 3600.0, 0) if remaining > 0 else 0
                else:
                    battery["full_in_s"] = None
            if isinstance(amps, (int, float)) and math.isfinite(float(amps)):
                battery["current_a"] = round(float(amps), 2)
                if isinstance(watts, (int, float)) and math.isfinite(float(watts)):
                    battery["power_w"] = round(float(watts), 1)
                elif isinstance(volts, (int, float)) and math.isfinite(float(volts)):
                    battery["power_w"] = round(float(volts) * float(amps), 1)

    def _on_odom(self, msg: Odometry) -> None:
        q = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        p = msg.pose.pose.position
        with self.lock:
            self.state["rover"].update({
                "x": round(p.x, 3), "y": round(p.y, 3), "yaw": round(yaw, 4),
                "v": round(msg.twist.twist.linear.x, 3),
                "w": round(msg.twist.twist.angular.z, 3),
            })

    def _on_raw_odom(self, msg: Odometry) -> None:
        # Only used until the filtered EKF output arrives.
        with self.lock:
            if not self.state["rover"].get("v"):
                q = msg.pose.pose.orientation
                yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
                p = msg.pose.pose.position
                self.state["rover"].update({
                    "x": round(p.x, 3), "y": round(p.y, 3), "yaw": round(yaw, 4),
                    "v": round(msg.twist.twist.linear.x, 3),
                    "w": round(msg.twist.twist.angular.z, 3),
                })

    def _on_mission_telemetry(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
        except (TypeError, ValueError):
            return
        if isinstance(data, dict):
            with self.lock:
                self.state["mission"] = data

    def _on_mission_state(self, msg: String) -> None:
        with self.lock:
            self.state["mission"]["state"] = msg.data.split(":", 1)[0]

    def _on_estop(self, msg: Bool) -> None:
        with self.lock:
            self.state["health"]["estop"] = bool(msg.data)

    def _on_serial_ok(self, msg: Bool) -> None:
        with self.lock:
            self.state["health"]["serial_ok"] = bool(msg.data)

    def _on_fault(self, msg: String) -> None:
        with self.lock:
            self.state["health"]["fault"] = msg.data

    def _on_loc_health(self, msg: String) -> None:
        raw = msg.data or ""
        try:
            data = json.loads(raw)
        except (TypeError, ValueError):
            data = None
        if not isinstance(data, dict):
            with self.lock:
                self.state["health"]["localization"] = raw
            return
        mode = str(data.get("perception_mode") or "").upper()
        summary = mode.replace("_", " ") if mode else "ODOM OK"
        detail = {
            "mode": mode,
            "camera_ok": data.get("camera_ok"),
            "tof_ok": data.get("tof_ok"),
            "position_std_m": data.get("position_std_m"),
            "aruco_locked": data.get("aruco_locked"),
            "slip_ratio": data.get("slip_ratio"),
        }
        with self.lock:
            self.state["health"]["localization"] = summary
            self.state["health"]["localization_detail"] = detail

    def _on_tof(self, msg: LaserScan, key: str) -> None:
        finite = [float(r) for r in msg.ranges if math.isfinite(r) and r > 0.0]
        with self.lock:
            self.state["tof"][key] = round(min(finite), 3) if finite else None

    # ---------------------------------------------------------------- camera
    def _on_image(self, msg: Image) -> None:
        try:
            if msg.encoding in ("mono8", "8UC1"):
                arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width)
                frame = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
            elif msg.encoding in ("rgb8", "8UC3"):
                arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
                frame = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            elif msg.encoding in ("bgr8", "8SC3"):
                frame = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
            else:
                return
            max_w = int(getattr(self.args, "camera_max_width", 0) or 0)
            if max_w > 0 and frame.shape[1] > max_w:
                scale = max_w / float(frame.shape[1])
                frame = cv2.resize(
                    frame,
                    (max_w, max(1, int(round(frame.shape[0] * scale)))),
                    interpolation=cv2.INTER_AREA,
                )
            ok, enc = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(self.args.jpeg_quality)])
            if not ok:
                return
            now = time.monotonic()
            with self.lock:
                self._last_jpeg = enc.tobytes()
                self._last_jpeg_s = now
                self._cam_wall_s.append(now)
                fps = 0.0
                if len(self._cam_wall_s) >= 2:
                    span = self._cam_wall_s[-1] - self._cam_wall_s[0]
                    if span > 0:
                        fps = (len(self._cam_wall_s) - 1) / span
                self.state["camera"] = {
                    "available": True, "fps": round(fps, 1),
                    "width": int(frame.shape[1]), "height": int(frame.shape[0]),
                }
                self.state["health"]["camera_age_s"] = 0.0
        except Exception as exc:  # image encodings can vary; never kill the node
            self.get_logger().warning(f"camera frame skipped: {exc}", throttle_duration_sec=5.0)

    # ---------------------------------------------------------------- map
    def _on_map(self, msg: OccupancyGrid) -> None:
        w, h = int(msg.info.width), int(msg.info.height)
        if w <= 0 or h <= 0:
            return
        raw = np.asarray(msg.data, dtype=np.int16)
        if raw.size != w * h:
            return
        grid = raw.reshape(h, w)
        # Costmap encoding: -1 unknown, 0 free, 1..93 soft, 94 cap, 100 lethal.
        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[grid < 0] = (32, 26, 23)          # #171A20 unknown graphite
        free = grid == 0
        img[free] = (222, 230, 233)           # #E9E6DE paper
        soft = (grid > 0) & (grid < 95)
        if np.any(soft):
            t = np.clip(grid[soft].astype(np.float32) / 94.0, 0.0, 1.0)[:, None]
            # brass #C9A24A -> brick #B05A3C as soft cost rises (array order is B, G, R)
            lo = np.array([74, 162, 201], dtype=np.float32)
            hi = np.array([60, 90, 176], dtype=np.float32)
            img[soft] = (lo + (hi - lo) * t).astype(np.uint8)
        lethal = grid >= 95
        img[lethal] = (36, 46, 122)           # #7A2E24 deep brick
        img = cv2.flip(img, 0)  # grid row 0 is the lowest world y; PNG row 0 is top
        ok, enc = cv2.imencode(".png", img, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
        if not ok:
            return
        with self._map_lock:
            self._map_png = enc.tobytes()
            self._map_rx_s = time.monotonic()
            self._map_meta = {
                "stamp": _stamp_sec(msg.header.stamp),
                "frame_id": msg.header.frame_id or "map",
                "width": w,
                "height": h,
                "resolution": float(msg.info.resolution),
                "origin": [float(msg.info.origin.position.x), float(msg.info.origin.position.y)],
            }
        with self.lock:
            self.state["map"] = {"available": True, **self._map_meta}
            self.state["health"]["map_age_s"] = 0.0

    # ---------------------------------------------------------------- snapshots
    def snapshot(self) -> Dict[str, Any]:
        now = time.monotonic()
        with self.lock:
            payload = json.loads(json.dumps(self.state))  # deep copy of plain data
            if self._last_jpeg_s > 0:
                payload["health"]["camera_age_s"] = round(now - self._last_jpeg_s, 1)
            payload["camera"]["available"] = self._last_jpeg_s > 0 and (now - self._last_jpeg_s) < 3.0
            if self._map_meta:
                with self._map_lock:
                    rx = self._map_rx_s
                payload["health"]["map_age_s"] = round(now - rx, 1) if rx > 0 else None
                payload["map"]["available"] = True
            payload["ok"] = True
            payload["ts"] = time.time()
            payload["uptime_s"] = round(now - self.started_s, 1)
            return payload

    def map_payload(self) -> Dict[str, Any]:
        with self._map_lock:
            if not self._map_png:
                return {"ok": False, "message": "map not received yet"}
            return {
                "ok": True,
                **self._map_meta,
                "png_b64": base64.b64encode(self._map_png).decode("ascii"),
            }

    def map_png(self) -> bytes:
        with self._map_lock:
            return self._map_png

    def jpeg(self) -> bytes:
        with self.lock:
            return self._last_jpeg


class _Handler(BaseHTTPRequestHandler):
    node: DashboardNode

    def log_message(self, fmt: str, *args: Any) -> None:  # quieter logs
        if self.node.args.verbose:
            super().log_message(fmt, *args)

    def _common_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self._common_headers()
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, payload: Dict[str, Any], code: int = 200) -> None:
        self._send(code, json.dumps(payload, separators=(",", ":")).encode("utf-8"), "application/json")

    def do_HEAD(self) -> None:  # noqa: N802
        self.do_GET()

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path in ("/healthz", "/health"):
            self._json({"ok": True, "service": "rover-dashboard", "version": SERVICE_VERSION})
        elif path == "/state.json":
            self._json(self.node.snapshot())
        elif path == "/map.json":
            self._json(self.node.map_payload())
        elif path == "/map.png":
            png = self.node.map_png()
            if png:
                self._send(200, png, "image/png")
            else:
                self._send(404, b"map not ready", "text/plain")
        elif path == "/camera.jpg":
            jpg = self.node.jpeg()
            if jpg:
                self._send(200, jpg, "image/jpeg")
            else:
                self._send(404, b"camera not ready", "text/plain")
        elif path == "/camera.mjpg":
            self._stream_mjpeg()
        elif path == "/":
            self._send(200, _INDEX_HTML.encode("utf-8"), "text/html; charset=utf-8")
        else:
            self._send(404, b"not found", "text/plain")

    def _stream_mjpeg(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self._common_headers()
        self.end_headers()
        try:
            last = b""
            while True:
                jpg = self.node.jpeg()
                if jpg and jpg is not last:
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode() + b"\r\n\r\n")
                    self.wfile.write(jpg)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
                    last = jpg
                time.sleep(0.08)
        except (BrokenPipeError, ConnectionResetError, OSError):
            return


class _Beacon(threading.Thread):
    def __init__(self, port: int, http_port: int, name: str) -> None:
        super().__init__(daemon=True)
        self.port = port
        self.http_port = http_port
        self.name_ = name
        self.stop_evt = threading.Event()

    def run(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        payload = {
            "service": BEACON_MAGIC,
            "name": self.name_,
            "port": self.http_port,
            "version": SERVICE_VERSION,
        }
        while not self.stop_evt.is_set():
            ip = _local_ip()
            if ip:
                payload["ip"] = ip
            else:
                payload.pop("ip", None)
            payload["ts"] = round(time.time(), 3)
            try:
                sock.sendto(json.dumps(payload).encode("utf-8"), ("255.255.255.255", self.port))
            except OSError:
                pass
            self.stop_evt.wait(1.5)
        sock.close()

    def stop(self) -> None:
        self.stop_evt.set()


_INDEX_HTML = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Caterpillar Rover</title>
<style>
:root{color-scheme:light;--bg:#ffffff;--card:#ffffff;--tile:#f6f5f2;--line:#e7e4dc;--hair:#f1eee6;
--ink:#1a1c1f;--ink2:#565b62;--ink3:#6f757e;--gold:#8a6a2f;--goldL:#d3b978;--tint:#faf6ec;--brick:#8e3b2e}
*{box-sizing:border-box}
body{margin:0;font:14px system-ui,-apple-system,"Segoe UI",sans-serif;background:var(--bg);color:var(--ink);
-webkit-font-smoothing:antialiased}
main{max-width:1100px;margin:auto;padding:22px 18px 40px}
header{display:flex;align-items:center;gap:12px;padding:6px 2px 20px;border-bottom:1px solid var(--line);margin-bottom:18px}
.brand{font-size:12px;font-weight:800;letter-spacing:2.6px;text-transform:uppercase}
.sub{font-size:10.5px;letter-spacing:1.6px;color:var(--ink3);margin-top:4px;text-transform:uppercase}
.pill{margin-left:auto;display:inline-flex;align-items:center;gap:7px;padding:6px 12px;border-radius:999px;
font-size:9px;font-weight:800;letter-spacing:1.5px;color:var(--gold);background:var(--tint);border:1px solid #ede2c6}
.pill i{width:5px;height:5px;border-radius:50%;background:var(--gold);animation:pulse 2s ease-in-out infinite}
@keyframes pulse{0%,100%{opacity:.35}50%{opacity:1}}
.grid{display:grid;grid-template-columns:1.15fr .85fr;gap:14px}
@media(max-width:820px){.grid{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--line);border-radius:20px;padding:18px 20px;
box-shadow:0 1px 2px rgba(26,28,31,.04),0 12px 30px rgba(26,28,31,.08)}
.lab{font-size:9.5px;letter-spacing:2px;text-transform:uppercase;color:var(--ink3);font-weight:700}
.big{font-size:46px;font-weight:200;letter-spacing:-2px;line-height:1;margin-top:10px}
.unit{font-size:15px;font-weight:300;color:var(--ink3);letter-spacing:0;margin-left:3px}
.muted{color:var(--ink3)}
.row{display:flex;justify-content:space-between;align-items:baseline;padding:9px 0;border-bottom:1px solid var(--hair);font-size:13px}
.row:last-child{border-bottom:0}
.row span{color:var(--ink3);font-size:11.5px;letter-spacing:.4px}
.row b{font-weight:500;color:var(--ink)}
.row b.gold{color:var(--gold)}
.mt{margin-top:16px}
canvas,img{width:100%;border-radius:14px;background:#f7f5f0;display:block}
iframe{border:0;width:100%;height:300px;border-radius:14px;background:#f7f5f0}
.hint{font-size:11px;color:var(--ink3);margin-top:10px;letter-spacing:.3px}
</style></head><body><main>
<header><div><div class="brand">Caterpillar</div><div class="sub">Rover dashboard</div></div>
<div class="pill"><i></i>LIVE</div></header>
<div class="grid">
<div class="card"><div class="lab">Battery</div>
<div class="big" id="v">--</div><div class="muted" id="s" style="margin-top:6px;font-size:12px">waiting</div>
<div class="mt">
<div class="row"><span>State of charge</span><b id="soc" class="gold">--</b></div>
<div class="row"><span>Mission</span><b id="ms">--</b></div>
<div class="row"><span>Cycle / elapsed</span><b id="cy">--</b></div>
<div class="row"><span>Pose</span><b id="pose">--</b></div>
<div class="row"><span>Speed</span><b id="spd">--</b></div>
<div class="row"><span>Hopper</span><b id="hop">--</b></div>
<div class="row"><span>E-stop / serial</span><b id="safe">--</b></div>
</div></div>
<div class="card"><div class="lab">ToF ring</div><canvas id="ring" width="360" height="300"></canvas>
<div class="hint">6 × VL53L1X · forward pair pitched 12° down</div></div>
<div class="card"><div class="lab">Scanned map</div><img id="map" alt="scanned map"></div>
<div class="card"><div class="lab">Camera</div><img id="cam" alt="camera"></div>
</div></main>
<script>
const $=id=>document.getElementById(id);
async function tick(){try{
 const s=await (await fetch('/state.json')).json();
 const b=s.battery||{}, m=s.mission||{}, r=s.rover||{};
 $('v').innerHTML=b.voltage_v?b.voltage_v.toFixed(2)+'<span class="unit">V</span>':'--';
 $('s').textContent=(b.status||'UNKNOWN')+' · '+(b.charging?'charging':'not charging');
 $('soc').textContent=b.soc_pct!=null?b.soc_pct.toFixed(0)+' %':'--';
 $('ms').textContent=(m.state||'--');
 $('cy').textContent=(m.cycle??'--')+' / '+(m.elapsed_s??'--')+' s';
 $('pose').textContent=r.x!=null?`${r.x.toFixed(2)}, ${r.y.toFixed(2)} m`:'--';
 $('spd').textContent=r.v!=null?`${(r.v*3.6).toFixed(2)} km/h  ·  ${r.v.toFixed(2)} m/s`:'--';
 $('hop').textContent=m.estimated_hopper_fill_pct!=null?m.estimated_hopper_fill_pct.toFixed(0)+' %':'--';
 $('safe').textContent=`${s.health.estop?'STOP':'clear'} / ${s.health.serial_ok===false?'FAULT':'ok'}`;
 drawRing(s.tof||{});
}catch(e){}}
function drawRing(t){const c=$('ring'),x=c.getContext('2d'),cx=180,cy=150;x.clearRect(0,0,360,300);
 const sp={front_left:[-.35,-1],front_right:[.35,-1],left:[-1,0],right:[1,0],rear_left:[-.35,1],rear_right:[.35,1]};
 x.strokeStyle='#e9e6df';x.lineWidth=1;
 for(const [dx,dy] of Object.values(sp)){x.beginPath();x.moveTo(cx,cy);x.lineTo(cx+dx*110,cy+dy*95);x.stroke();}
 x.fillStyle='#ffffff';x.strokeStyle='#d8c9a6';x.lineWidth=1.5;
 x.beginPath();x.roundRect(cx-24,cy-16,48,32,9);x.fill();x.stroke();
 x.fillStyle='#8a6a2f';x.beginPath();x.arc(cx,cy-24,3,0,Math.PI*2);x.fill();
 for(const [k,[dx,dy]] of Object.entries(sp)){const d=t[k];const px=cx+dx*110,py=cy+dy*95;
  const col=d==null?'#b9b4a8':(d<.35?'#8e3b2e':(d<.8?'#8a6a2f':'#6e747c'));
  x.fillStyle=col+'22';x.beginPath();x.arc(px,py,15,0,Math.PI*2);x.fill();
  x.fillStyle=col;x.beginPath();x.arc(px,py,4.5,0,Math.PI*2);x.fill();
  x.fillStyle='#6f757e';x.font='700 9px system-ui';x.textAlign='center';x.fillText(k.toUpperCase().replace('_',' '),px,py-22);
  x.fillStyle=col;x.font='600 11px system-ui';x.fillText(d==null?'--':d.toFixed(2),px,py+26);}
 x.fillStyle='#6f757e';x.font='700 8.5px system-ui';x.fillText('ROVER',cx,cy+3);}
setInterval(tick,1000);tick();
setInterval(()=>{$('map').src='/map.png?t='+Date.now()},2000);
$('cam').src='/camera.mjpg';
</script></body></html>"""


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Caterpillar rover mobile dashboard gateway")
    p.add_argument("--host", default="0.0.0.0", help="HTTP bind address (default 0.0.0.0)")
    p.add_argument("--port", type=int, default=8080, help="HTTP port (default 8080)")
    p.add_argument("--beacon-port", type=int, default=4210, help="UDP discovery beacon port (default 4210)")
    p.add_argument("--name", default="caterpillar-rover", help="Name advertised in the beacon")
    p.add_argument("--cells", type=int, default=6, help="Li-ion cells in series for SoC estimate (default 6)")
    p.add_argument("--camera-topic", default="ov9281_left/image_raw", help="ROS Image topic for MJPEG")
    p.add_argument("--camera-max-width", type=int, default=960, help="Downscale frames wider than this (0 = keep native)")
    p.add_argument("--map-topic", default="stereo/costmap", help="OccupancyGrid topic for the map")
    p.add_argument("--jpeg-quality", type=int, default=72, help="MJPEG JPEG quality 1..95")
    p.add_argument("--no-camera", action="store_true", help="Do not subscribe to a camera topic")
    p.add_argument("--no-beacon", action="store_true", help="Disable the UDP discovery beacon")
    p.add_argument("--use-sim-time", action="store_true", help="Use Gazebo /clock")
    p.add_argument("--verbose", action="store_true", help="Log every HTTP request")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    rclpy.init(args=None)
    node = DashboardNode(args)
    if args.use_sim_time:
        try:
            from rclpy.parameter import Parameter
            node.set_parameters([Parameter("use_sim_time", Parameter.Type.BOOL, True)])
        except Exception:
            pass

    server_cls = type("BoundHandler", (_Handler,), {"node": node})
    httpd = ThreadingHTTPServer((args.host, args.port), server_cls)
    httpd.daemon_threads = True
    http_thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.25}, daemon=True)
    http_thread.start()
    beacon = None if args.no_beacon else _Beacon(args.beacon_port, args.port, args.name)
    if beacon is not None:
        beacon.start()

    print(f"[dashboard] serving http://{args.host}:{args.port}  (beacon udp/{args.beacon_port})", flush=True)
    try:
        # rclpy's default SIGINT handler shuts the context down, which makes spin return.
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if beacon is not None:
            beacon.stop()
        httpd.shutdown()
        httpd.server_close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
