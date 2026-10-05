// Native tests for the line protocol parser: pio test -e native
#include <unity.h>

#include "protocol.h"

using proto::Cmd;

static proto::Command P(const char* s) {
  static char buf[128];
  strncpy(buf, s, sizeof(buf) - 1);
  buf[sizeof(buf) - 1] = '\0';
  return proto::parse(buf);
}

void test_ping() {
  auto c = P("1 PING\n");
  TEST_ASSERT_NULL(c.error);
  TEST_ASSERT_EQUAL(1, c.id);
  TEST_ASSERT_TRUE(c.cmd == Cmd::PING);
}

void test_move_abs_with_negative_and_crlf() {
  auto c = P("42 MOVE_ABS 1200 -300 4000\r\n");
  TEST_ASSERT_NULL(c.error);
  TEST_ASSERT_TRUE(c.cmd == Cmd::MOVE_ABS);
  TEST_ASSERT_EQUAL(3, c.argc);
  TEST_ASSERT_EQUAL(1200, c.args[0]);
  TEST_ASSERT_EQUAL(-300, c.args[1]);
  TEST_ASSERT_EQUAL(4000, c.args[2]);
}

void test_rejects_bad_input() {
  TEST_ASSERT_EQUAL_STRING("empty", P("   ").error);
  TEST_ASSERT_EQUAL_STRING("bad_id", P("x PING").error);
  TEST_ASSERT_EQUAL_STRING("bad_id", P("-1 PING").error);
  TEST_ASSERT_EQUAL_STRING("no_command", P("7").error);
  TEST_ASSERT_EQUAL_STRING("unknown_command", P("7 JUMP").error);
  TEST_ASSERT_EQUAL_STRING("wrong_arg_count", P("7 MOVE_REL 1 2").error);
  TEST_ASSERT_EQUAL_STRING("wrong_arg_count", P("7 HOME 1").error);
  TEST_ASSERT_EQUAL_STRING("bad_arg", P("7 MOVE_REL 1 2 3a").error);
  TEST_ASSERT_EQUAL_STRING("too_many_args", P("7 MOVE_REL 1 2 3 4").error);
  TEST_ASSERT_EQUAL_STRING("led_out_of_range", P("7 SET_LED 256").error);
  TEST_ASSERT_EQUAL_STRING("led_out_of_range", P("7 SET_LED -1").error);
}

void test_led_bounds_ok() {
  TEST_ASSERT_NULL(P("3 SET_LED 0").error);
  TEST_ASSERT_NULL(P("3 SET_LED 255").error);
}

int main(int, char**) {
  UNITY_BEGIN();
  RUN_TEST(test_ping);
  RUN_TEST(test_move_abs_with_negative_and_crlf);
  RUN_TEST(test_rejects_bad_input);
  RUN_TEST(test_led_bounds_ok);
  return UNITY_END();
}
