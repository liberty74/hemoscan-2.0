// Line protocol between the CyberDeck (host) and the stage robot.
//
// Host → robot, one command per line:   <id> <NAME> [arg ...]
//   1 PING
//   2 HOME
//   3 MOVE_ABS 1200 -300 4000      absolute target in steps (x y z)
//   4 MOVE_REL 0 0 -50             relative move in steps
//   5 SET_LED 180                  LED PWM 0..255
//   6 STOP                         stop all axes now, enter FAULT("stopped")
//   7 GET_STATE
//
// Robot → host, one JSON object per line:
//   {"id":3,"ok":true}                               accepted
//   {"id":3,"ok":false,"error":"not_homed"}          rejected, nothing moved
//   {"event":"done","id":3,"pos":[1200,-300,4000]}   a move or HOME finished
//   {"event":"fault","reason":"estop"}               the robot stopped by itself
//
// This header has no Arduino dependency so the parser is unit-tested natively
// (`pio test -e native`).
#pragma once

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

namespace proto {

enum class Cmd : uint8_t { PING, HOME, MOVE_ABS, MOVE_REL, SET_LED, STOP, GET_STATE, UNKNOWN };

struct Command {
  long id = -1;
  Cmd cmd = Cmd::UNKNOWN;
  long args[3] = {0, 0, 0};
  int argc = 0;
  const char* error = nullptr;  // set when the line is malformed
};

inline Cmd cmd_from_name(const char* s) {
  if (!strcmp(s, "PING")) return Cmd::PING;
  if (!strcmp(s, "HOME")) return Cmd::HOME;
  if (!strcmp(s, "MOVE_ABS")) return Cmd::MOVE_ABS;
  if (!strcmp(s, "MOVE_REL")) return Cmd::MOVE_REL;
  if (!strcmp(s, "SET_LED")) return Cmd::SET_LED;
  if (!strcmp(s, "STOP")) return Cmd::STOP;
  if (!strcmp(s, "GET_STATE")) return Cmd::GET_STATE;
  return Cmd::UNKNOWN;
}

inline int expected_args(Cmd c) {
  switch (c) {
    case Cmd::MOVE_ABS:
    case Cmd::MOVE_REL: return 3;
    case Cmd::SET_LED: return 1;
    default: return 0;
  }
}

// Parse a whole integer token; false for "12a", "", "+" and overflow.
inline bool parse_long(const char* tok, long* out) {
  if (!tok || !*tok) return false;
  char* end = nullptr;
  long v = strtol(tok, &end, 10);
  if (*end != '\0') return false;
  if ((v == 2147483647L || v == (-2147483647L - 1)) && strlen(tok) > 10) return false;
  *out = v;
  return true;
}

// Parses one line in place (the buffer is tokenised). Never throws, never
// allocates; on failure `error` names the problem and `cmd` may be UNKNOWN.
inline Command parse(char* line) {
  Command c;
  // strip trailing CR/LF and spaces
  size_t n = strlen(line);
  while (n && (line[n - 1] == '\n' || line[n - 1] == '\r' || line[n - 1] == ' ')) line[--n] = '\0';

  char* save = nullptr;
  char* tok = strtok_r(line, " ", &save);
  if (!tok) { c.error = "empty"; return c; }
  if (!parse_long(tok, &c.id) || c.id < 0) { c.error = "bad_id"; return c; }

  tok = strtok_r(nullptr, " ", &save);
  if (!tok) { c.error = "no_command"; return c; }
  c.cmd = cmd_from_name(tok);
  if (c.cmd == Cmd::UNKNOWN) { c.error = "unknown_command"; return c; }

  int want = expected_args(c.cmd);
  while ((tok = strtok_r(nullptr, " ", &save)) != nullptr) {
    if (c.argc >= 3) { c.error = "too_many_args"; return c; }
    if (!parse_long(tok, &c.args[c.argc])) { c.error = "bad_arg"; return c; }
    c.argc++;
  }
  if (c.argc != want) { c.error = "wrong_arg_count"; return c; }
  if (c.cmd == Cmd::SET_LED && (c.args[0] < 0 || c.args[0] > 255)) { c.error = "led_out_of_range"; return c; }
  return c;
}

}  // namespace proto
