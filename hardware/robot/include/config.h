// Stage robot configuration. Every value here must be checked on the real
// board and mechanics before the first powered move (see README.md).
#pragma once

// ---------------------------------------------------------------- pins
// Drivers are STEP/DIR (TMC2209, A4988, DRV8825). One shared active-LOW
// ENABLE line for all three drivers.
#if defined(BOARD_ESP32S3)
// ESP32-S3-DevKitC-1. Avoids strapping pins (0, 3, 45, 46), native USB
// (19, 20) and octal-PSRAM pins (35-37).
#define PIN_X_STEP 4
#define PIN_X_DIR 5
#define PIN_Y_STEP 6
#define PIN_Y_DIR 7
#define PIN_Z_STEP 15
#define PIN_Z_DIR 16
#define PIN_EN 17
#define PIN_X_MIN 8      // endstop, closes to GND when the stage reaches X=0
#define PIN_Y_MIN 9
#define PIN_Z_TOP 10     // endstop at the SAFE end of Z (objective away from the slide)
#define PIN_ESTOP 11     // normally-closed mushroom button to GND; open = emergency
#define PIN_LED 12       // MOSFET gate for the illumination LED (PWM)
#else
// Classic ESP32 DevKit (WROOM-32). Avoids flash pins 6-11 and input-only
// pins for outputs.
#define PIN_X_STEP 25
#define PIN_X_DIR 26
#define PIN_Y_STEP 27
#define PIN_Y_DIR 14
#define PIN_Z_STEP 12    // strapping pin: keep the driver's STEP input low at boot
#define PIN_Z_DIR 13
#define PIN_EN 4
#define PIN_X_MIN 32
#define PIN_Y_MIN 33
#define PIN_Z_TOP 34     // input-only pin: needs an external 10k pull-up
#define PIN_ESTOP 35     // input-only pin: needs an external 10k pull-up
#define PIN_LED 2
#endif

// ---------------------------------------------------------------- motion
// Steps are the only unit inside the firmware; the CyberDeck converts
// micrometres to steps with its calibration.
#define SPEED_HZ 1200          // normal travel speed, steps/s
#define ACCEL 2400             // steps/s^2
#define HOMING_SPEED_HZ 400    // slow approach to the endstop
#define HOMING_BACKOFF 200     // steps to move off the switch after it closes
#define HOMING_MAX_TRAVEL 60000  // give up homing an axis after this many steps

// Software limits, steps from the homed origin (the endstop is at 0 and
// homing leaves each axis at HOMING_BACKOFF). The minimum stays above 0 so a
// normal move never presses the endstop. Z grows TOWARDS the slide, so Z_MAX
// is the closest the objective may ever get: set it during the first manual
// calibration with a slide in place and leave a margin.
#define X_MIN_STEPS 100
#define X_MAX_STEPS 40000
#define Y_MIN_STEPS 100
#define Y_MAX_STEPS 30000
#define Z_MIN_STEPS 100
#define Z_MAX_STEPS 8000

// ---------------------------------------------------------------- safety
#define COMM_TIMEOUT_MS 2000   // no command/PING while moving -> stop + fault
#define SERIAL_BAUD 115200
#define LINE_MAX 96
