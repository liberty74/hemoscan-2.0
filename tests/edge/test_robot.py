"""Robot protocol and safety rules, against the simulator that mirrors the firmware."""

import json
import threading
import time

import pytest

from hemoscan_edge.robot import RobotClient, RobotError, RobotFault
from hemoscan_edge.sim import HOMING_BACKOFF, SimRobot, parse_command


@pytest.mark.parametrize("line,error", [
    ("   ", "empty"),
    ("x PING", "bad_id"),
    ("-1 PING", "bad_id"),
    ("7", "no_command"),
    ("7 JUMP", "unknown_command"),
    ("7 MOVE_REL 1 2", "wrong_arg_count"),
    ("7 HOME 1", "wrong_arg_count"),
    ("7 MOVE_REL 1 2 3a", "bad_arg"),
    ("7 MOVE_REL 1 2 3 4", "too_many_args"),
    ("7 SET_LED 256", "led_out_of_range"),
])
def test_parser_error_codes_match_firmware(line, error):
    # same table as hardware/robot/test/test_protocol/test_protocol.cpp
    assert parse_command(line)[3] == error


def test_parser_accepts_negative_args_and_crlf():
    cid, name, args, err = parse_command("42 MOVE_ABS 1200 -300 4000\r\n")
    assert (cid, name, args, err) == (42, "MOVE_ABS", [1200, -300, 4000], None)


def test_must_home_before_moving_and_after_stop():
    robot = RobotClient(SimRobot())
    with pytest.raises(RobotError) as e:
        robot.move_abs(1000, 1000, 1000)
    assert e.value.error == "not_homed"
    assert robot.home() == (HOMING_BACKOFF,) * 3
    assert robot.move_abs(1000, 2000, 3000) == (1000, 2000, 3000)
    assert robot.move_rel(10, -10, 5) == (1010, 1990, 3005)
    robot.stop()
    with pytest.raises(RobotError) as e:
        robot.move_abs(1000, 1000, 1000)
    assert e.value.error == "not_homed"
    robot.home()
    robot.move_abs(1000, 1000, 1000)


def test_software_limits_refuse_without_moving():
    sim = SimRobot()
    robot = RobotClient(sim)
    robot.home()
    for target in [(0, 500, 500), (500, 500, 9000), (50000, 500, 500)]:
        with pytest.raises(RobotError) as e:
            robot.move_abs(*target)
        assert e.value.error == "out_of_range"
    assert sim.pos == [HOMING_BACKOFF] * 3


def test_estop_during_move_faults_and_blocks_homing_until_released():
    sim = SimRobot(speed=2000)          # 4000 steps take 2 s
    robot = RobotClient(sim, ping_interval=0.05)
    robot.home()
    threading.Timer(0.15, sim.press_estop).start()
    with pytest.raises(RobotFault) as e:
        robot.move_abs(4200, 4200, 4200)
    assert e.value.error == "estop"
    assert sim.pos != [4200, 4200, 4200]
    with pytest.raises(RobotError) as e:
        robot.home()
    assert e.value.error == "estop_active"
    sim.release_estop()
    robot.home()
    assert robot.state().state == "idle"


def test_robot_stops_when_host_goes_quiet():
    sim = SimRobot(speed=100, comm_timeout=0.05)
    sim.write_line("1 HOME")
    time.sleep(0.12)
    lines = []
    while (line := sim.read_line(0.01)) is not None:
        lines.append(json.loads(line))
    assert {"event": "fault", "reason": "comm_timeout"} in lines
    assert sim.state == "fault" and not sim.homed


def test_client_pings_keep_long_moves_alive():
    sim = SimRobot(speed=4000, comm_timeout=0.3)   # 2000 steps ≈ 0.5 s > watchdog
    robot = RobotClient(sim, ping_interval=0.1)
    robot.home()
    assert robot.move_abs(2200, 2200, 2200) == (2200, 2200, 2200)


def test_state_reports_fault_reason():
    sim = SimRobot()
    robot = RobotClient(sim)
    s = robot.state()
    assert (s.state, s.homed, s.fault) == ("fault", False, "not_homed")
    robot.home()
    robot.set_led(180)
    s = robot.state()
    assert (s.state, s.homed, s.fault, s.led) == ("idle", True, "", 180)
