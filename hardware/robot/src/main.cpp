// HemoScan stage robot: moves the microscope's X/Y stage knobs and the fine
// focus (Z) with stepper motors on command from the CyberDeck.
//
// Safety model
//   * The hardware E-stop opens the motor supply by itself; this firmware also
//     watches it, stops every axis and refuses to move until the host homes again.
//   * After any fault (E-stop, STOP, unexpected endstop, lost host, homing
//     failure) the only accepted motion command is HOME.
//   * Moves are only accepted after homing and only inside the software limits.
//   * While moving, the host must send a command (PING is enough) at least every
//     COMM_TIMEOUT_MS, otherwise the robot stops.
//
// Protocol: include/protocol.h.

#include <Arduino.h>
#include <FastAccelStepper.h>

#include "config.h"
#include "protocol.h"

enum class State : uint8_t { IDLE, HOMING, MOVING, FAULT };

struct Axis {
  const char* name;
  uint8_t step_pin, dir_pin, switch_pin;
  long min_steps, max_steps;
  FastAccelStepper* motor;
};

static FastAccelStepperEngine engine;
static Axis axes[3] = {
    {"x", PIN_X_STEP, PIN_X_DIR, PIN_X_MIN, X_MIN_STEPS, X_MAX_STEPS, nullptr},
    {"y", PIN_Y_STEP, PIN_Y_DIR, PIN_Y_MIN, Y_MIN_STEPS, Y_MAX_STEPS, nullptr},
    {"z", PIN_Z_STEP, PIN_Z_DIR, PIN_Z_TOP, Z_MIN_STEPS, Z_MAX_STEPS, nullptr},
};
// Z first: lift the objective away from the slide before moving the stage.
static const uint8_t HOMING_ORDER[3] = {2, 0, 1};

static State state = State::FAULT;  // must HOME after power-up
static const char* fault_reason = "not_homed";
static bool homed = false;
static long active_id = -1;          // command whose completion we will report
static uint32_t last_host_ms = 0;
static uint8_t led_level = 0;
static volatile bool estop_edge = false;

// homing sub-state
static uint8_t homing_step = 0;      // index into HOMING_ORDER
static bool homing_backing_off = false;

static char line_buf[LINE_MAX];
static size_t line_len = 0;

// ---------------------------------------------------------------- helpers
static bool switch_closed(uint8_t pin) { return digitalRead(pin) == LOW; }
static bool estop_active() { return digitalRead(PIN_ESTOP) == HIGH; }  // NC opened

static void IRAM_ATTR on_estop() { estop_edge = true; }

static void drivers_enable(bool on) { digitalWrite(PIN_EN, on ? LOW : HIGH); }

static void stop_all() {
  for (auto& a : axes) a.motor->forceStop();
}

static bool any_running() {
  for (auto& a : axes)
    if (a.motor->isRunning()) return true;
  return false;
}

static void reply_ok(long id) { Serial.printf("{\"id\":%ld,\"ok\":true}\n", id); }
static void reply_err(long id, const char* err) {
  Serial.printf("{\"id\":%ld,\"ok\":false,\"error\":\"%s\"}\n", id, err);
}

static void enter_fault(const char* reason) {
  stop_all();
  if (strcmp(reason, "estop") == 0) drivers_enable(false);
  state = State::FAULT;
  fault_reason = reason;
  homed = false;
  active_id = -1;
  Serial.printf("{\"event\":\"fault\",\"reason\":\"%s\"}\n", reason);
}

static const char* state_name() {
  switch (state) {
    case State::IDLE: return "idle";
    case State::HOMING: return "homing";
    case State::MOVING: return "moving";
    default: return "fault";
  }
}

static void report_state(long id) {
  Serial.printf(
      "{\"id\":%ld,\"ok\":true,\"state\":\"%s\",\"homed\":%s,\"pos\":[%ld,%ld,%ld],"
      "\"estop\":%s,\"switches\":[%d,%d,%d],\"led\":%u,\"fault\":\"%s\"}\n",
      id, state_name(), homed ? "true" : "false", axes[0].motor->getCurrentPosition(),
      axes[1].motor->getCurrentPosition(), axes[2].motor->getCurrentPosition(),
      estop_active() ? "true" : "false", switch_closed(axes[0].switch_pin),
      switch_closed(axes[1].switch_pin), switch_closed(axes[2].switch_pin), led_level,
      state == State::FAULT ? fault_reason : "");
}

static void report_done() {
  Serial.printf("{\"event\":\"done\",\"id\":%ld,\"pos\":[%ld,%ld,%ld]}\n", active_id,
                axes[0].motor->getCurrentPosition(), axes[1].motor->getCurrentPosition(),
                axes[2].motor->getCurrentPosition());
  active_id = -1;
}

static bool in_limits(const long t[3]) {
  for (int i = 0; i < 3; i++)
    if (t[i] < axes[i].min_steps || t[i] > axes[i].max_steps) return false;
  return true;
}

// ---------------------------------------------------------------- homing
static void homing_start_axis() {
  Axis& a = axes[HOMING_ORDER[homing_step]];
  homing_backing_off = false;
  a.motor->setCurrentPosition(0);
  a.motor->setSpeedInHz(HOMING_SPEED_HZ);
  if (!switch_closed(a.switch_pin)) a.motor->runBackward();
}

static void homing_tick() {
  Axis& a = axes[HOMING_ORDER[homing_step]];
  if (!homing_backing_off) {
    if (switch_closed(a.switch_pin)) {
      a.motor->forceStopAndNewPosition(0);
      a.motor->setSpeedInHz(HOMING_SPEED_HZ);
      a.motor->moveTo(HOMING_BACKOFF);
      homing_backing_off = true;
    } else if (-a.motor->getCurrentPosition() > HOMING_MAX_TRAVEL) {
      enter_fault("homing_failed");
    }
    return;
  }
  if (a.motor->isRunning()) return;
  if (switch_closed(a.switch_pin)) {  // backed off but the switch is still pressed
    enter_fault("switch_stuck");
    return;
  }
  a.motor->setSpeedInHz(SPEED_HZ);
  if (++homing_step < 3) {
    homing_start_axis();
  } else {
    homed = true;
    state = State::IDLE;
    report_done();
  }
}

// ---------------------------------------------------------------- commands
static void handle(proto::Command& c) {
  if (c.error) {
    reply_err(c.id, c.error);
    return;
  }
  last_host_ms = millis();
  switch (c.cmd) {
    case proto::Cmd::PING:
      reply_ok(c.id);
      return;

    case proto::Cmd::GET_STATE:
      report_state(c.id);
      return;

    case proto::Cmd::STOP:
      enter_fault("stopped");
      reply_ok(c.id);
      return;

    case proto::Cmd::SET_LED:
      led_level = (uint8_t)c.args[0];
      analogWrite(PIN_LED, led_level);
      reply_ok(c.id);
      return;

    case proto::Cmd::HOME:
      if (estop_active()) return reply_err(c.id, "estop_active");
      if (state == State::HOMING || state == State::MOVING) return reply_err(c.id, "busy");
      drivers_enable(true);
      state = State::HOMING;
      fault_reason = "";
      homed = false;
      homing_step = 0;
      active_id = c.id;
      homing_start_axis();
      reply_ok(c.id);
      return;

    case proto::Cmd::MOVE_ABS:
    case proto::Cmd::MOVE_REL: {
      if (state == State::FAULT) return reply_err(c.id, homed ? "fault" : "not_homed");
      if (state != State::IDLE) return reply_err(c.id, "busy");
      long target[3];
      for (int i = 0; i < 3; i++) {
        long base = c.cmd == proto::Cmd::MOVE_REL ? axes[i].motor->getCurrentPosition() : 0;
        target[i] = base + c.args[i];
      }
      if (!in_limits(target)) return reply_err(c.id, "out_of_range");
      for (int i = 0; i < 3; i++) axes[i].motor->moveTo(target[i]);
      state = State::MOVING;
      active_id = c.id;
      reply_ok(c.id);
      return;
    }

    default:
      reply_err(c.id, "unknown_command");
  }
}

static void read_serial() {
  while (Serial.available()) {
    char ch = (char)Serial.read();
    if (ch == '\n') {
      line_buf[line_len] = '\0';
      if (line_len > 0) {
        proto::Command c = proto::parse(line_buf);
        handle(c);
      }
      line_len = 0;
    } else if (line_len < LINE_MAX - 1) {
      line_buf[line_len++] = ch;
    } else {  // overlong line: drop it and say so
      line_len = 0;
      reply_err(-1, "line_too_long");
    }
  }
}

// ---------------------------------------------------------------- setup / loop
void setup() {
  Serial.begin(SERIAL_BAUD);
  pinMode(PIN_EN, OUTPUT);
  drivers_enable(false);
  for (auto& a : axes) pinMode(a.switch_pin, INPUT_PULLUP);
  pinMode(PIN_ESTOP, INPUT_PULLUP);
  attachInterrupt(digitalPinToInterrupt(PIN_ESTOP), on_estop, CHANGE);
  pinMode(PIN_LED, OUTPUT);
  analogWrite(PIN_LED, 0);

  engine.init();
  for (auto& a : axes) {
    a.motor = engine.stepperConnectToPin(a.step_pin);
    a.motor->setDirectionPin(a.dir_pin);
    a.motor->setSpeedInHz(SPEED_HZ);
    a.motor->setAcceleration(ACCEL);
  }
  Serial.println("{\"event\":\"boot\",\"fw\":\"hemoscan-robot/0.1.0\"}");
}

void loop() {
  read_serial();

  if (estop_edge || estop_active()) {
    estop_edge = false;
    if (estop_active() && !(state == State::FAULT && strcmp(fault_reason, "estop") == 0)) {
      enter_fault("estop");
    }
  }

  bool busy = state == State::HOMING || state == State::MOVING;
  if (busy && millis() - last_host_ms > COMM_TIMEOUT_MS) {
    enter_fault("comm_timeout");
    return;
  }

  if (state == State::HOMING) {
    homing_tick();
  } else if (state == State::MOVING) {
    for (auto& a : axes) {
      if (switch_closed(a.switch_pin)) {
        enter_fault("limit_hit");
        return;
      }
    }
    if (!any_running()) {
      state = State::IDLE;
      report_done();
    }
  }
}
