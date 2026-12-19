# Proposed rover wiring and remaining hardware work

This is a proposed pin allocation, not a tested wiring harness or a completed
hardware driver implementation. It preserves the existing Mega motor/encoder pins.
Select exact motor, battery, actuator and camera board part numbers before buying
power electronics. Driver continuous/peak ratings, wire gauge, fuse and contactor
ratings must follow measured stall current, battery voltage and cable length.

## Sensor selection

For this prototype, use an **Adafruit LSM6DSOX breakout over SPI** for raw gyro and
acceleration. This avoids magnetic heading dependence near motors and leaves I2C
for range sensors. Use this breakout with its regulator/level shifting, not the
bare 3.3 V sensor. Configure ROS units as m/s² and rad/s, x forward, y left, z up.
Send `IMU,ax,ay,az,gx,gy,gz` at 50 Hz; this driver is still to be implemented and
bench-verified. Do not subtract gyro bias twice (the estimator already calibrates
at rest). Fix the IMU rigidly to the chassis and measure its mounting rotation.

Use six **Pololu VL53L1X carrier #3415** units arranged as front-left,
front-right, left, right, rear-left and rear-right. The forward pair is pitched
about 12° down so a flat floor returns roughly 0.67 m and a crater edge or drop
reads longer/absent. These are the only range sensors on this build; there are no
Sharp IR sensors. The VL53L1X nominal maximum range is not guaranteed on dark sand or in
sunlight, so treat missing or over-range returns as "unknown", never as free space.
Keep I2C wires short; use a local sensor controller/differential link for long
harnesses.

No IMU is fitted on this build. The estimator falls back to encoder odometry and
the firmware emits no `IMU,` packet; keep the LSM6DSOX breakout as a planned
upgrade, not an assumed input. Until it is fitted, launch the real rover with
`allow_imu_less:=true` (the `real_rover.launch.py` default), which caps motion at
0.20 m/s on ToF + encoders. Battery voltage is measured through a divider on
**A4 only**; there is no current shunt, so current, power and conveyor jam
detection stay unavailable until one is wired and calibrated.

For stereo, select a **paired global-shutter OV9281 system with a documented shared
trigger and USB3 host support**. Two independent USB webcams are not synchronized
just because they use OV9281 chips. Exact trigger voltage/pinout depends on the
camera/bridge SKU; do not connect a Mega 5 V output to an unspecified camera input.
The current OpenCV driver still needs verified exposure timing on the selected
capture hardware. Keep `hardware_sync_verified=false` until measured.

## Mega signal connections

| Function | Mega pin | Connection |
|---|---:|---|
| M1 Front-left motor driver | 10, 11, 22 | RPWM, LPWM, EN (`R_EN+L_EN` jumpered; `M1_INVERT=false`) |
| M2 Rear-left motor driver | 6, 7, 23 | RPWM, LPWM, EN (`R_EN+L_EN` jumpered; `M2_INVERT=false`) |
| M3 Front-right motor driver | 8, 9, 24 | RPWM, LPWM, EN (`R_EN+L_EN` jumpered; `M3_INVERT=true`) |
| M4 Rear-right motor driver | 45, 44, 46 | RPWM, LPWM, EN (`R_EN+L_EN` jumpered; `M4_INVERT=true`) |
| Conveyor motor driver | 12, 13, 31 | RPWM, LPWM (LOW/fwd only), EN (`R_EN+L_EN` jumpered) |
| Excavator servo (RKI-1248) | 5 | Signal via Timer3 `OC3A` (external 6–8.4 V + common GND; avoids Timer5 conflict on pins 44/45) |
| Front-left encoder | 2, 25 | A (INT4), B |
| Front-right encoder | 3, 27 | A (INT5), B |
| Rear-left encoder | 18, 29 | A (INT3), B |
| Rear-right encoder | 19, 37 | A (INT2), B |
| E-stop monitoring | 30 | Normally closed auxiliary contact to GND; INPUT_PULLUP |
| IMU SPI (not fitted) | 52, 51, 50, 53 | Reserved for optional LSM6DSOX breakout |
| ToF bus | 20, 21 | SDA, SCL on all six carriers |
| ToF power | regulated 5 V, GND | VIN, GND on carriers |
| ToF XSHUT | 32, 33, 34, 35, 36, 38 | Front-left, front-right, left, right, rear-left, rear-right |
| Battery sense | A4 | Voltage divider output (no current shunt) |
| Host communication | USB (19200 baud) | Mega to PC/Mini PC (`COM9` on Windows / `/dev/ttyACM0` on Linux) |

For Pololu XSHUT, drive LOW or release as INPUT with no pull-up; **never drive
HIGH at 5 V**. At startup hold all six low, release one at a time, and assign
7-bit addresses 0x30 through 0x35. Pin 37 is `ENC_RR_B`, so the sixth XSHUT uses
pin 38. SDA/SCL are level shifted on the specified carrier; XSHUT is not. Verify
aggregate bus pull-up resistance before connecting six boards. Firmware emits
measured `TOF,fl,fr,l,r,rl,rr` in metres and retains per-sensor invalid status.
Encoder power and signal levels depend on the exact encoder; do not assume they
match the motor supply voltage. Pins 18/19 are already encoders, not spare UART.

## Power and actuators

Battery → main fuse close to battery → disconnect → DC-rated motor contactor →
separately fused motor/actuator branches. Use a suitably rated hardware E-stop
circuit to drop actuator power independently of the PC and Mega; pin 30 only
monitors its auxiliary contact. Keep logic powered for diagnostics where practical.

Use separate regulated branches for logic, Mini PC/cameras, and servo power.
Do not power motors or a loaded servo from the Mega regulator/USB. Connect signal
reference grounds at the distribution point; route motor return current away
from sensor grounds, twist motor leads, and separate them from encoder/SPI/I2C
wiring. Provide suppression for inductive loads and local decoupling per each
manufacturer's datasheet. Avoid backfeeding USB when external logic power is used.

Retain existing BTS7960 modules only after validating their real thermal and current
capacity against each motor's stall current. The module marketing current rating
is not a validated continuous rating. Conveyor, hopper and hinge driver selection
remains pending their motor/servo type, voltage, load and limit-switch requirements.
Do not assign power wiring or enable excavation until those parts are specified.

## Software validation and acceptance

Crater handling preserves pitched-front ToF crater latches, avoids clearing ground
from negative depth rays, aligns depth thresholds, and rejects fitted planes
displaced more than 5 cm from nominal ground under the rover. This last threshold
depends on accurate camera height/extrinsics and needs trials on slopes and
suspension travel. Physical launch disables competition crater exclusion zones,
starts at 0.15 m/s, and disables saved-route replay. Arena dimensions and
localization remain competition-specific; this is not general-purpose SLAM.

Firmware ERR messages latch a bridge stop and mission hold until restart. Repair
the cause before restart; no automatic fault clearing is provided. The hardware
sensor/actuator drivers, measured encoder CPR, stereo calibration, camera sync,
and physical stopping tests remain required. No fake measurements were added.

Acceptance: verify E-stop and serial-loss stop on raised wheels; then measure
stationary IMU/depth noise, terrain height, dark-surface/no-return handling, and
crater detection before the wheel reaches the edge. Run repeated trials across
crater sizes, approach angles, slopes, lighting and payload; record missed craters,
false detections, detection distance and stopping distance. Unit tests alone do
not establish those outcomes.

## Manufacturer references

- [Adafruit IMU pinouts](https://learn.adafruit.com/lsm6dsox-and-ism330dhc-6-dof-imu/pinouts)
- [Mega SPI pin mapping](https://store.arduino.cc/products/arduino-mega-2560-rev3)
- [Pololu VL53L1X carrier](https://www.pololu.com/product/3415)
- [Arducam USB hardware trigger](https://docs.arducam.com/USB-Industrial-Camera/Connect-and-Sync-Multi-Stereo-Cameras/Hardware-Trigger-with-External-Signal/)
