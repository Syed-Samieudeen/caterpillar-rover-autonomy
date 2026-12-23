"""Offline verification of verified arena zones and bounded mission/recovery logic."""

import json
import pathlib
import sys
import types
import unittest

import numpy as np
import rclpy
from std_msgs.msg import String

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))

from arena_zones import (
    ARENA_LENGTH_X_M,
    ARENA_WIDTH_Y_M,
    CONSTRUCTION_DESTINATION_XY,
    CONSTRUCTION_ZONE,
    EXCAVATION_DESTINATION_XY,
    EXCAVATION_ZONE,
    INITIAL_ROVER_POSE,
    MISSION_ORDER,
    STARTING_ZONE,
    in_construction_zone,
    in_excavation_zone,
    in_starting_zone,
    next_mission_zone,
    which_zone,
)
from mission_state_machine import MissionStateMachineNode
from theta_star_adaptive_dwa_planner import ThetaStarAdaptiveDwaNode


class _Recorder:
    def __init__(self):
        self.messages = []

    def publish(self, msg):
        self.messages.append(msg)

    def get_subscription_count(self):
        return 1


class ArenaZoneTests(unittest.TestCase):
    def test_verified_arena_zone_boundaries(self):
        self.assertEqual(ARENA_LENGTH_X_M, 9.0)
        self.assertEqual(ARENA_WIDTH_Y_M, 5.0)
        self.assertEqual(STARTING_ZONE.center, (1.0, 3.25))
        self.assertEqual(STARTING_ZONE.size, (2.0, 3.5))
        self.assertEqual(CONSTRUCTION_ZONE.center, (1.0, 0.75))
        self.assertEqual(CONSTRUCTION_ZONE.size, (2.0, 1.5))
        self.assertEqual(EXCAVATION_ZONE.center, (8.25, 2.50))
        self.assertEqual(EXCAVATION_ZONE.size, (1.5, 5.0))
        self.assertEqual(INITIAL_ROVER_POSE, (1.0, 3.25, 0.0))
        self.assertTrue(EXCAVATION_ZONE.contains(*EXCAVATION_DESTINATION_XY))
        self.assertTrue(CONSTRUCTION_ZONE.contains(*CONSTRUCTION_DESTINATION_XY))
        self.assertTrue(in_starting_zone(*INITIAL_ROVER_POSE[:2]))
        self.assertFalse(in_excavation_zone(*INITIAL_ROVER_POSE[:2]))
        self.assertFalse(in_construction_zone(*INITIAL_ROVER_POSE[:2]))
        self.assertEqual(which_zone(1.0, 0.75), "construction")
        self.assertEqual(which_zone(1.0, 3.25), "starting")
        self.assertEqual(which_zone(4.5, 2.5), "obstacle")
        self.assertEqual(which_zone(8.25, 0.1), "excavation")
        self.assertIsNone(which_zone(9.5, 2.5))
        self.assertEqual(MISSION_ORDER, ("starting", "excavation", "construction"))
        self.assertEqual(next_mission_zone("starting"), "excavation")
        self.assertEqual(next_mission_zone("excavation"), "construction")
        self.assertIsNone(next_mission_zone("construction"))


class RecoveryBudgetTests(unittest.TestCase):
    def test_bounded_stuck_recovery_and_no_safe_route_latch(self):
        current_ns = [10_000_000_000]
        obj = types.SimpleNamespace(
            grid_np=np.zeros((100, 180), np.int8),
            max_recovery_attempts=3,
            _recovery_attempts=0,
            _recovery_dir_hist=[],
            _no_safe_route=False,
            _no_safe_route_reason="",
            _last_no_safe_route_status_s=-10.0,
            get_clock=lambda: types.SimpleNamespace(
                now=lambda: types.SimpleNamespace(nanoseconds=current_ns[0])
            ),
        )
        obj._publish_route_status = lambda *a, **kw: None
        obj._ramp_cmd = lambda v, w: (0.0, w)
        obj._pivot_clear = lambda *a, **kw: True
        obj._rear_clear = lambda *a, **kw: True
        obj.get_logger = lambda: types.SimpleNamespace(warn=lambda *a: None, info=lambda *a: None)
        for name in ("_enter_no_safe_route", "_reset_recovery_budget", "_stuck_escape_cmd"):
            setattr(obj, name, types.MethodType(getattr(ThetaStarAdaptiveDwaNode, name), obj))

        obj._stuck_ref_xy = (3.96, 2.06)
        obj._stuck_ref_s = 10.0

        def call(step_s):
            current_ns[0] = int(step_s * 1e9)
            obj.rover_world = (3.96, 2.06, 0.0)
            obj.actual_vx = 0.0
            obj._last_cmd = (0.30, 0.0)
            obj._stuck_until_ns = 0
            return obj._stuck_escape_cmd(current_ns[0], 3.96, 2.06, 0.0, 2.14, 0.90)

        self.assertIsNone(call(10.0))  # 0 s without progress: no recovery yet
        directions = []
        for step_s in (17.0, 24.0, 31.0):
            cmd = call(step_s)
            self.assertIsNotNone(cmd)
            directions.append(1.0 if cmd.angular.z > 0 else -1.0)
            self.assertLessEqual(obj._recovery_attempts, 3)
        # Three distinct attempts fit the budget; the fourth latches the safe stop.
        self.assertEqual(len(directions), 3)
        self.assertEqual(directions[1], -directions[0])
        self.assertEqual(directions[2], -directions[1])
        self.assertFalse(obj._no_safe_route)
        final = call(38.0)
        self.assertTrue(obj._no_safe_route)
        self.assertIn("budget_exhausted", obj._no_safe_route_reason)
        self.assertEqual(final.linear.x, 0.0)
        self.assertEqual(final.angular.z, 0.0)
        final = call(80.0)
        self.assertEqual(final.linear.x, 0.0)
        self.assertEqual(final.angular.z, 0.0)

        obj._reset_recovery_budget()
        self.assertFalse(obj._no_safe_route)
        self.assertEqual(obj._recovery_attempts, 0)
        self.assertEqual(obj._recovery_dir_hist, [])


class MissionNavigationTests(unittest.TestCase):
    def test_navigation_only_reaches_both_zones_and_safe_stops(self):
        rclpy.init()
        try:
            mission = MissionStateMachineNode()
            for name in (
                "goal_pub", "speed_pub", "torque_prof_pub", "route_seg_pub",
                "route_state_pub", "state_pub", "telemetry_pub", "conveyor_pub",
                "conveyor_angle_pub", "conveyor_pos_pub", "dump_pub", "zone_pub",
            ):
                setattr(mission, name, _Recorder())
            mission.navigation_only = True
            mission.enable_route_memory = False
            mission.max_cycles = 1
            now_ns = mission.get_clock().now().nanoseconds
            now_s = now_ns * 1e-9
            mission.mission_t0_ns = now_ns - 2_000_000_000
            mission.state_t0_ns = now_ns - 2_000_000_000
            mission.last_odom_s = now_s
            mission.last_costmap_s = now_s
            mission.costmap_frames = 5
            mission.cloud_frames = 5
            mission._prescan_stage = 5
            mission._prescan_dwell_t0_s = now_s - 1.0

            # Outbound arrival in Excavation Zone -> RETURN_TO_CONSTRUCTION (no dig)
            mission.state = "OUTBOUND_HIGH_SPEED"
            mission.rover_xy = (7.62, 3.10)
            mission._tick()
            self.assertEqual(mission.state, "RETURN_TO_CONSTRUCTION")
            self.assertEqual(mission._nav_arrival_status, "EXCAVATION_REACHED")
            self.assertEqual(mission.conveyor_pub.messages[-1].data, 0.0)
            self.assertFalse(mission.dump_pub.messages[-1].data)
            mission._tick()
            self.assertAlmostEqual(mission.goal_pub.messages[-1].pose.position.x, 1.00)
            self.assertAlmostEqual(mission.goal_pub.messages[-1].pose.position.y, 0.75)

            # Construction arrival -> MISSION_COMPLETE
            mission.state_t0_ns = mission.get_clock().now().nanoseconds
            mission.rover_xy = CONSTRUCTION_DESTINATION_XY
            mission._tick()
            mission._tick()
            self.assertEqual(mission.state, "MISSION_COMPLETE")
            self.assertEqual(mission._nav_arrival_status, "CONSTRUCTION_REACHED")
            self.assertEqual(mission.speed_pub.messages[-1].data, 0.0)

            # Planner NO_SAFE_ROUTE -> bounded safe stop
            mission.state = "OUTBOUND_HIGH_SPEED"
            mission.state_t0_ns = mission.get_clock().now().nanoseconds
            mission.rover_xy = (3.5, 2.5)
            mission._on_route_status(String(data=json.dumps({"mode": "NO_SAFE_ROUTE"})))
            mission._tick()
            self.assertEqual(mission.state, "SAFE_STOP_NO_ROUTE")
            self.assertEqual(mission.speed_pub.messages[-1].data, 0.0)
            mission.destroy_node()
        finally:
            rclpy.shutdown()


if __name__ == "__main__":
    unittest.main()
