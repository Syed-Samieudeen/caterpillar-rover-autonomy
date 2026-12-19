"""Dashboard gateway HTTP contract tests (no ROS node, no hardware)."""
import json
import pathlib
import sys
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
import mobile_dashboard as dashboard


class _FakeNode:
    args = SimpleNamespace(verbose=False)

    def snapshot(self):
        return {"ok": True, "battery": {"voltage_v": 25.2, "cells": 6}}

    def map_payload(self):
        return {"ok": False, "message": "map not received yet"}

    def map_png(self):
        return b""

    def jpeg(self):
        return b"\xff\xd8\xff\xd9"


class DashboardGatewayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        handler = type("BoundHandler", (dashboard._Handler,), {"node": _FakeNode()})
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        cls.httpd.daemon_threads = True
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.thread.join(timeout=2.0)

    def _get(self, path):
        return urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}", timeout=3)

    def test_health(self):
        payload = json.load(self._get("/healthz"))
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["service"], "rover-dashboard")

    def test_state(self):
        payload = json.load(self._get("/state.json"))
        self.assertTrue(payload["ok"])
        self.assertAlmostEqual(payload["battery"]["voltage_v"], 25.2)

    def test_map_absent_is_explicit(self):
        payload = json.load(self._get("/map.json"))
        self.assertFalse(payload["ok"])
        self.assertIn("map", payload["message"])

    def test_camera_jpeg(self):
        body = self._get("/camera.jpg").read()
        self.assertTrue(body.startswith(b"\xff\xd8"))

    def test_unknown_path(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self._get("/nope")
        self.assertEqual(ctx.exception.code, 404)

    def test_soc_curve(self):
        self.assertEqual(dashboard.cell_soc_pct(2.9), 0.0)
        self.assertEqual(dashboard.cell_soc_pct(4.3), 100.0)
        samples = [dashboard.cell_soc_pct(v / 100.0) for v in range(300, 421, 10)]
        self.assertEqual(samples, sorted(samples))
        self.assertGreater(dashboard.cell_soc_pct(3.75), 10.0)
        self.assertLess(dashboard.cell_soc_pct(3.75), 90.0)

    def test_voltage_slope(self):
        # Flat pack: no false charging flag.
        flat = [(float(t), 24.0) for t in range(0, 20)]
        self.assertAlmostEqual(dashboard.voltage_slope(flat), 0.0, places=6)
        # 5 mV/s ramp over 20 s.
        ramp = [(float(t), 24.0 + 0.005 * t) for t in range(0, 20)]
        self.assertAlmostEqual(dashboard.voltage_slope(ramp), 0.005, places=6)
        # Too short a window reports no slope.
        self.assertEqual(dashboard.voltage_slope(ramp[:2]), 0.0)


if __name__ == "__main__":
    unittest.main()
