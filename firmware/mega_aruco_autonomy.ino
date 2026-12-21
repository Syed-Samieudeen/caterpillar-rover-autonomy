#include <stdlib.h>
#include <string.h>
#include <stdio.h>

// ======================================
// DRIVE MOTORS
// ======================================

struct Motor {
  byte rpwm;
  byte lpwm;
  byte en;
};

Motor motors[4] = {
  {10, 11, 22},  // M1 Front Left
  {6,  7,  23},  // M2 Rear Left
  {8,  9,  24},  // M3 Front Right
  {45, 44, 46}   // M4 Rear Right
};

const bool invert[4] = {
  false, false, true, true
};

// ======================================
// CONVEYOR BTS7960
// ======================================

const byte CONV_RPWM = 12;
const byte CONV_LPWM = 13;
const byte CONV_EN = 31;

const int CONVEYOR_SPEED = 80;

// ======================================
// SERVO - SOFTWARE PULSE
// ======================================

const byte SERVO_PIN = 5;

int servoAngle = 0;

unsigned int servoPulseWidth = 500;
unsigned int activePulseWidth = 500;

bool servoPulseHigh = false;

unsigned long servoFrameStart = 0;
unsigned long servoPulseStart = 0;

// ======================================
// SERIAL DATA (ESP32 Serial3 + PC USB Serial)
// ======================================

char inputBuffer[60];
byte inputIndex = 0;

char usbBuffer[60];
byte usbIndex = 0;

unsigned long lastPacketTime = 0;

const unsigned long FAILSAFE_TIME = 300;  // ms

int currentLeft = 0;
int currentRight = 0;

bool controllerConnected = false;

// ======================================
// ENCODERS (quadrature, A on interrupt pins)
// ======================================

const byte ENC_A[4] = {18, 19, 20, 21};
const byte ENC_B[4] = {26, 27, 28, 29};

// >>> UPDATE #1: Measured counts per 1 wheel rev (spin 5 turns, divide by 5).
// A-CHANGE decoding = 2 x PPR x 100 (e.g. 11 PPR -> 2200, 16 PPR -> 3200).
const float COUNTS_PER_REV = 2200.0;

// >>> UPDATE #2: Flip to -1 for any wheel that counts negative when spun forward.
const int ENC_DIR[4] = {1, 1, -1, -1};

volatile long encCount[4] = {0, 0, 0, 0};
long prevCount[4] = {0, 0, 0, 0};

unsigned long lastLogTime = 0;
const unsigned long LOG_INTERVAL = 100;   // ms

// ======================================
// STOP DRIVE MOTORS
// ======================================

void stopRover() {
  for (int i = 0; i < 4; i++) {
    analogWrite(motors[i].rpwm, 0);
    analogWrite(motors[i].lpwm, 0);
    digitalWrite(motors[i].en, LOW);
  }
}

// ======================================
// INDIVIDUAL MOTOR CONTROL
// ======================================

void setMotor(int i, int speed) {
  if (invert[i]) {
    speed = -speed;
  }

  speed = constrain(speed, -255, 255);

  if (speed == 0) {
    analogWrite(motors[i].rpwm, 0);
    analogWrite(motors[i].lpwm, 0);
    digitalWrite(motors[i].en, LOW);
    return;
  }

  digitalWrite(motors[i].en, HIGH);
  analogWrite(motors[i].rpwm, speed > 0 ? speed : 0);
  analogWrite(motors[i].lpwm, speed < 0 ? -speed : 0);
}

// ======================================
// SKID STEERING
// ======================================

void drive(int left, int right) {
  setMotor(0, left);
  setMotor(1, left);
  setMotor(2, right);
  setMotor(3, right);
}

// ======================================
// CONVEYOR CONTROL
// ======================================

void setConveyor(bool on) {
  if (on) {
    digitalWrite(CONV_EN, HIGH);
    analogWrite(CONV_RPWM, CONVEYOR_SPEED);
    analogWrite(CONV_LPWM, 0);
  } else {
    analogWrite(CONV_RPWM, 0);
    analogWrite(CONV_LPWM, 0);
    digitalWrite(CONV_EN, LOW);
  }
}

// ======================================
// SERVO CONTROL
// ======================================

void setServoAngle(int angle) {
  servoAngle = constrain(angle, 0, 180);
  servoPulseWidth = map(servoAngle, 0, 180, 500, 2500);
}

void updateServo() {
  unsigned long now = micros();

  if (!servoPulseHigh) {
    if (now - servoFrameStart >= 20000UL) {
      servoFrameStart = now;
      activePulseWidth = servoPulseWidth;
      digitalWrite(SERVO_PIN, HIGH);
      servoPulseStart = now;
      servoPulseHigh = true;
    }
  } else {
    if (now - servoPulseStart >= activePulseWidth) {
      digitalWrite(SERVO_PIN, LOW);
      servoPulseHigh = false;
    }
  }
}

// ======================================
// ENCODER ISRs + LOGGER
// ======================================

inline void encISR(byte i) {
  bool a = digitalRead(ENC_A[i]);
  bool b = digitalRead(ENC_B[i]);
  if (a != b) encCount[i]++;
  else        encCount[i]--;
}

void isr0() { encISR(0); }
void isr1() { encISR(1); }
void isr2() { encISR(2); }
void isr3() { encISR(3); }

void logEncoders() {
  unsigned long now = millis();
  unsigned long dt = now - lastLogTime;

  if (dt < LOG_INTERVAL) return;
  lastLogTime = now;

  long c[4];
  noInterrupts();
  for (byte i = 0; i < 4; i++) c[i] = encCount[i];
  interrupts();

  Serial.print("ENC,");
  Serial.print(now);

  for (byte i = 0; i < 4; i++) {
    long cnt = c[i] * ENC_DIR[i];
    long prev = prevCount[i];
    float rpm = ((cnt - prev) / COUNTS_PER_REV) * (60000.0 / dt);
    prevCount[i] = cnt;

    Serial.print(',');
    Serial.print(cnt);
    Serial.print(',');
    Serial.print(rpm, 1);
  }

  Serial.print(',');
  Serial.print(currentLeft);
  Serial.print(',');
  Serial.println(currentRight);
}

// ======================================
// PROCESS PACKETS (ESP32 OR ONBOARD PC)
// ======================================

void processPacket(char *packet) {
  if (strcmp(packet, "CONNECTED") == 0) {
    controllerConnected = true;
    Serial.println("==============================");
    Serial.println("GAME CONTROLLER CONNECTED!");
    Serial.println("ROVER READY");
    Serial.println("==============================");
    return;
  }

  if (strcmp(packet, "DISCONNECTED") == 0) {
    controllerConnected = false;
    currentLeft = 0;
    currentRight = 0;
    stopRover();
    setConveyor(false);
    Serial.println("GAME CONTROLLER DISCONNECTED!");
    return;
  }

  if (strncmp(packet, "BUTTON:", 7) == 0) {
    Serial.print("BUTTON DATA: ");
    Serial.println(packet + 7);
    return;
  }

  // Expected packet: D,left,right,servoAngle,conveyor
  int left, right, angle, conveyor;

  if (sscanf(packet, "D,%d,%d,%d,%d",
             &left, &right, &angle, &conveyor) == 4) {
    currentLeft = constrain(left, -255, 255);
    currentRight = constrain(right, -255, 255);
    angle = constrain(angle, 0, 180);

    lastPacketTime = millis();

    drive(currentLeft, currentRight);
    setServoAngle(angle);
    setConveyor(conveyor == 1);
  }
}

void readSerialStream(HardwareSerial &port, char *buf, byte &idx, byte maxLen) {
  while (port.available()) {
    char c = port.read();
    if (c == '\n') {
      buf[idx] = '\0';
      if (idx > 0) {
        processPacket(buf);
      }
      idx = 0;
    } else if (c != '\r') {
      if (idx < maxLen - 1) {
        buf[idx++] = c;
      } else {
        idx = 0;
      }
    }
  }
}

// ======================================
// SETUP
// ======================================

void setup() {
  Serial.begin(115200);
  Serial3.begin(9600);  // ESP32 TX -> Mega RX3 pin 15

  for (int i = 0; i < 4; i++) {
    pinMode(motors[i].rpwm, OUTPUT);
    pinMode(motors[i].lpwm, OUTPUT);
    pinMode(motors[i].en, OUTPUT);
  }

  pinMode(CONV_RPWM, OUTPUT);
  pinMode(CONV_LPWM, OUTPUT);
  pinMode(CONV_EN, OUTPUT);

  pinMode(SERVO_PIN, OUTPUT);
  digitalWrite(SERVO_PIN, LOW);

  for (byte i = 0; i < 4; i++) {
    pinMode(ENC_A[i], INPUT_PULLUP);
    pinMode(ENC_B[i], INPUT_PULLUP);
  }

  attachInterrupt(digitalPinToInterrupt(ENC_A[0]), isr0, CHANGE);
  attachInterrupt(digitalPinToInterrupt(ENC_A[1]), isr1, CHANGE);
  attachInterrupt(digitalPinToInterrupt(ENC_A[2]), isr2, CHANGE);
  attachInterrupt(digitalPinToInterrupt(ENC_A[3]), isr3, CHANGE);

  servoFrameStart = micros();
  setServoAngle(0);

  stopRover();
  setConveyor(false);

  Serial.println("MEGA ROVER READY (USB Serial + Serial3)");
}

// ======================================
// MAIN LOOP
// ======================================

void loop() {
  readSerialStream(Serial3, inputBuffer, inputIndex, sizeof(inputBuffer));
  readSerialStream(Serial, usbBuffer, usbIndex, sizeof(usbBuffer));

  updateServo();
  logEncoders();

  if (millis() - lastPacketTime > FAILSAFE_TIME) {
    currentLeft = 0;
    currentRight = 0;
    stopRover();
    setConveyor(false);
  }
}
