# Caterpillar rover simulation and autonomy (`rover_sim`)

ROS 2 Humble and Gazebo Fortress navigation prototype for a stereo-equipped 4WD
rover. The terrain is rigid: successful navigation does **not** validate granular
sand mechanics, digging yield, or physical hardware deployment.

## Run in one terminal

```bash
source /opt/ros/humble/setup.bash
cd ~/autonomous_rover_ws/src/rover_sim
python3 scripts/start_autonomous_sim.py 2>&1 | tee /tmp/rover-simulation.log
```

Gazebo, RViz, perception, localization, mapping, planning and the mission executive
start together. Ctrl+C stops the run. Use `--no-rviz` or `--headless` as needed.
The launch uses current source files; a `colcon build` is not required for this path.
Only start one simulation at a time. Defaults are tuned for a laptop and a 600 s,
4-cycle mission (`--max-cycles 4 --deadline-sec 600`): full 640x360 stereo, route
memory/replay enabled, and RTAB-Map RGB-D SLAM launched when installed with its
`/grid_prob_map` fused into the obstacle mapper. Use `--compute-profile i3` for the
rover mini-PC, `--disable-route-memory` to replan every cycle, or `--disable-rtabmap`
for SLAM-off fallback.

## Phone dashboard

Add `--dashboard` to serve the live telemetry gateway while the simulation (or the
hardware bridge) runs:

```bash
python3 scripts/start_autonomous_sim.py --dashboard
```

Then open `http://<rover-ip>:8080/` in a browser, or install the native Android
app from `android/`. The gateway uses only `rclpy`, OpenCV and the Python standard
library — no rosbridge, Foxglove or web_video_server:

| Endpoint | Purpose |
|---|---|
| `/state.json` | battery, charging estimate, pose, mission, health and six ToF faces |
| `/map.json` | occupancy grid as base64 PNG plus world metadata |
| `/camera.mjpg` | multipart MJPEG stream from the camera topic |
| `/healthz` | liveness probe |

A UDP beacon on port 4210 advertises the rover so the phone app can discover it
automatically on the phone hotspot. `--dashboard-port`, `--dashboard-no-camera`
and `--dashboard-no-beacon` tune the launch. The gateway has no authentication:
run it only on the rover's private hotspot, never on a shared network.

### Android app

The native Kotlin + Compose app lives in `android/`. Build the debug APK with the
Android SDK 34 and JDK 17 toolchain:

```bash
cd android
JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64 \
ANDROID_SDK_ROOT="$HOME/android-sdk" ./gradlew :app:assembleDebug
# APK: app/build/outputs/apk/debug/app-debug.apk
```

The app scans the hotspot for the beacon, falls back to a manual IP, and shows a
battery/charging gauge, mission progress, an interactive pan/zoom scanned map,
the MJPEG camera feed and a system-health strip.

To compare a loaded rover on lower-friction rigid terrain:

```bash
python3 scripts/start_autonomous_sim.py --payload-kg 16 --friction-scale 0.65
```

This applies a **fixed load for the entire run**, including updated mass, center
of mass and inertia. It is not simulated collection/dumping of material. Friction
is a sensitivity parameter, not a calibrated soil model. Temporary worlds use
absolute asset paths and do not modify the source arena.

## Calibration (real rover)

Identity calibration is used in simulation. On hardware, calibrate first and the
same nodes consume the results:

```bash
python3 scripts/stereo_calibration_tool.py --board charuco
python3 scripts/stereo_calibration_tool.py --validate config/ov9281_stereo_calib.yaml
python3 scripts/sensor_calibration_tool.py tof
python3 scripts/sensor_calibration_tool.py odom --distance 2.0
python3 scripts/sensor_calibration_tool.py imu
```

See [docs/REAL_ROVER_READINESS.md](docs/REAL_ROVER_READINESS.md) for the board,
quality gates and the full bring-up sequence.

## Route behavior

- The return goes toward the berm directly, without a mandatory southern portal.
  Global A* searches both sides of obstacles and penalizes tight/slow corridors.
  Cost-preserving string pulling removes redundant bends without restoring unsafe
  shortcuts. The old planner filename remains for launch compatibility.
- Default rock inflation is 0.45 m from occupied cells; crater inflation is 0.60 m.
  These include the rover half-width and a larger comfort margin. Three offset
  samples check the front/rear overhang against the inflated map. Latched craters
  also carry a 1.05 m hazard halo (0.47 m overhang + braking margin): approach is
  priced, and any still-unobserved cell inside the halo is published lethal so a
  crater cannot be entered from its unseen far side. The excavation zone
  (`x in [7.45, 8.80]`) is kept clear of rock and crater evidence so the sand to
  dig is always reachable; only the arena wall stays lethal there.
- Stereo depth noise grows with range, so camera evidence is deliberately
  conservative: a cell must stand 0.10 m proud of the fitted sand plane to be a
  rock, and a depression must be 0.055 m deep to count as crater evidence. A
  crater is latched only after several independent frames vote for a **compact,
  round bowl**: a local minimum with support in a 5x5 window, bounded cell count,
  extent, aspect ratio and fill. Long range-dependent "trenches" are rejected. A
  latch is held for 120 s without fresh evidence (a 15 s hold forgot a real
  crater during the return leg), and a crater with strong lifetime support keeps
  its latch for the rest of the mission. False positives still expire, so they
  cannot accumulate into a map-wide lethal blob. Low rocks are still caught by
  the ToF ring. Low rocks are still caught by the ToF ring. Parameters:
  `camera_obstacle_min_height_m`,
  `camera_crater_min_depth_m`, `crater_*`.
- Camera and ToF evidence are fused in log-odds: stereo authority is scaled by the
  live valid-depth ratio, ToF face evidence by its calibrated weight, and a
  simultaneous camera+ToF hit earns a confirmation bonus. `config/sensor_calibration.yaml`
  (written by `sensor_calibration_tool.py`) supplies per-face ToF `scale`/`bias_m`
  and the fusion weights; identity values are safe in simulation.
- The rover's own chassis footprint is never allowed to become lethal. When
  stereo refines a boulder's position mid-drive its inflated halo can expand over
  the cell the rover already occupies; clearing only the body footprint (0.44 x
  0.27 m half-extents, never a forward margin) lets the rover drive back out along
  ground it has already reached while the real rock keeps its safety bubble.
- Loaded return cruise requests at most 0.56 m/s, with local clearance, turning,
  stopping-distance and sensor-health checks. Precision alignment slows only near
  the berm. No actual speed improvement has been measured in Gazebo yet.
- Unknown space is `-1` in the costmap. Global A* treats it as high-cost (weight 40)
  rather than cheap, so routes prefer observed ground and only cross unknown when no
  observed corridor exists. The local controller may only crawl into unknown space
  (<= 0.20 m/s) with a clear front arc and no depression currently measured; otherwise
  it stops rather than moving blind.
- Recovery motions are rechecked every tick. If there is no safe braking trajectory,
  the rover holds instead of forcing a reverse/turn.

## Review fixes and remaining validation

| Area | Current status |
|---|---|
| 1. Physical firmware | Removed fabricated sensor readings; unsupported excavation commands explicitly stop and report an error. Configurable hinge servo support added. ToF, IMU, power, conveyor and hopper drivers/wiring still require the actual hardware specifications. |
| 2. Unknown terrain | Preserved in the costmap; execution and saved-route validation reject it. Only measured terrain and the ground occupied by the rover become observed. |
| 3. Sensor freshness | Filtered odometry and costmaps retain source timestamps. Controller checks wheel/IMU/depth health and health-message age. |
| 4. Localization | Planar pose EKF with covariance propagation, slip-dependent process noise, gated pose updates, lateral/yaw VO fusion and published covariance. Relative VO includes anchor covariance; this is not full visual-inertial SLAM. |
| 5. Stereo geometry/timing | VO uses rectified images, depth and intrinsics. Raw images remain for ArUco. Pairing tolerance is 8 ms; physical capture requires calibration and explicitly verified hardware sync. OpenCV completion timestamps are not exposure timestamps. |
| 6. Collision recovery | Current footprint and braking-tail checks cover normal, pivot and recovery commands. |
| 7. Terrain/vehicle physics | Matched standalone/embedded drive limits; added fixed-payload and friction stress scenarios. Ground remains rigid and wheels remain cylindrical collision proxies; deformation, cage-wheel soil contact and excavation forces are **not implemented**. |
| 8. Excavation yield | Telemetry names now explicitly say `estimated_*` and report `yield_source`. Removed the minimum fictitious mass credited to empty dumps. Actual delivered mass needs a load measurement/material simulation. |
| 9. Sensor realism | Explicit camera, gyro, accelerometer and ToF-range noise in both SDF models. These are test assumptions, not measured hardware noise; ToF is still a ray-sensor approximation. |
| 10. Slope/gap handling | Fitted-plane inclination is retained in traversability. Gap scoring subtracts a depth-error allowance, requires repeated observations, and no longer steers the planner away from its route. Scores are heuristics, not success probabilities. |

The hinge is servo controlled. Configure `HINGE_SERVO_PIN`, `HINGE_RAISED_US` and
`HINGE_LOWERED_US` in the firmware only after measuring wiring/travel. Defaults disable
output. The existing firmware's encoder calibration and reduced motor limits remain.
No physical pin assignments, IMU type or servo endpoints have been guessed.

## Verified arena coordinate map and autonomous navigation

`scripts/arena_zones.py` is the single source of truth for the verified `world`-frame
coordinates (origin at the south-west corner of the 9 m x 5 m sand bed, +X toward
Excavation, +Y toward the north Starting Zone wall, nominal sand z = 0.30 m):

| Zone | X (m) | Y (m) | Size (m) |
|---|---|---|---|
| Starting Zone | `[0.00, 2.00]` | `[1.50, 5.00]` | 2.0 x 3.5 |
| Construction Zone | `[0.00, 2.00]` | `[0.00, 1.50]` | 2.0 x 1.5 |
| Obstacle Zone | `[2.00, 7.50]` | `[0.00, 5.00]` | 5.5 x 5.0 |
| Excavation Zone | `[7.50, 9.00]` | `[0.00, 5.00]` | 1.5 x 5.0 (entire 5 m end section) |

Initial rover pose: `(1.00, 3.25, yaw 0 rad)` in the Starting Zone.
Predefined destinations: Excavation `(7.62, 3.10)`, Construction berm `(1.00, 0.75)`.

Mission order: **STARTING ZONE -> EXCAVATION ZONE -> CONSTRUCTION ZONE**. The
existing 6-node pipeline is reused: EKF+VO+IMU+ArUco localization
(`state_estimator.py`), 6x ToF + stereo depth log-odds fusion and crater latches
(`obstacle_gap_mapper.py`), gap scoring (`gap_confidence_evaluator.py`),
clearance-weighted A* + 3-circle DWA (`theta_star_adaptive_dwa_planner.py`), and
`mission_state_machine.py`. Arrival at Excavation requires the rover centre to
cross `x >= 7.50` (not merely approach the goal radius). Bounded recovery budgets
in both the planner and mission FSM latch `NO_SAFE_ROUTE` / `SAFE_STOP_NO_ROUTE`
after repeated failed recovery attempts, preventing infinite retry/oscillation
loops.

Pure navigation (no excavation/dump dwell), preserving all sensor-driven planning:

```bash
source /opt/ros/humble/setup.bash
cd ~/autonomous_rover_ws/src/rover_sim
python3 scripts/start_autonomous_sim.py --navigation-only --disable-route-memory
```

RViz (`config/rover_stereo.rviz`, `world` fixed frame) is launched by default and
shows `/stereo/costmap`, `/planned_path`, `/arena/zone_markers`,
`/stereo/obstacle_markers`, `/stereo/depth_points`, all six `/tof/*` scans, and
the OV9281 camera views. Use `--no-rviz` or `--headless` to disable it.

### Sensor-injection validation (no Gazebo required)

`scripts/nav_validation_harness.py` runs the **real** ROS localization, mapping,
planner and mission nodes with analytically generated ToF `LaserScan`, stereo
`PointCloud2`, wheel odometry and IMU messages from a hidden test scene. Only the
generated sensor messages reach the navigation nodes; ground truth is used
exclusively to score collisions, clearance and zone arrival. It validates the ROS
perception/planning/control chain, **not** Gazebo rendering or sand physics:

```bash
source /opt/ros/jazzy/setup.bash   # or humble
PYTHONDONTWRITEBYTECODE=1 ROS_LOCALHOST_ONLY=1 \
  python3 scripts/nav_validation_harness.py --all --timeout 90
```

The eight scenarios are `no_obstacles`, `rocks`, `craters`, `blocked_route`,
`alternative_route`, `narrow_passage`, `no_safe_route`, `deadlock_recovery`;
results are written to `/tmp/opencode/nav_validation_report.json`.

To view the headed stereo distance UI (`scripts/stereo_fast_avoid_sim.py --dry-run`)
live alongside the real navigation nodes (pair of synthetic OV9281 `mono8`
images, so SGBM disparity computes rock distances in cm without Gazebo):

```bash
python3 scripts/nav_validation_harness.py --scenario rocks --timeout 60 --stereo-ui
```

On real hardware, the click-to-measure stereo depth viewer is
`python3 scripts/stereo_live_ui.py` (requires two physical OV9281 cameras).

## Validation

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s test -v
ign sdf -k worlds/arena.sdf
```

Tests cover route alternatives, corner cutting, unknown terrain, obstacle clearance,
source timestamps, slope preservation, recovery/braking, covariance and kinematic
controller return journeys, plus the existing encoder tests. A kinematic test does
not reproduce Gazebo dynamics, sensor delays, sand slip or real excavation.

For desktop validation, run several randomized arenas empty and with fixed payload,
record return duration, collisions, minimum obstacle clearance and localization error.
Test stopped cameras/IMU and verify zero motion. Ground truth can be used for error
measurement; keep `--use-ground-truth` off for autonomy testing.

The real-hardware launch remains incomplete until sensor/actuator drivers and camera
synchronization are configured. Its `hardware_sync_verified` argument defaults false.
