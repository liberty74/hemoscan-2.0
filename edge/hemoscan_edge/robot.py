"""Client for the stage robot line protocol (see hardware/robot/include/protocol.h).

The robot replies to every command with ``{"id": n, "ok": ...}`` and reports
finished moves and faults as events. While a move runs the client keeps the
robot's watchdog fed with PINGs, so a crashed CyberDeck stops the stage
within the firmware's COMM_TIMEOUT.
"""

from __future__ import annotations

import json
import time
from collections import deque
from dataclasses import dataclass
from typing import Protocol


class Link(Protocol):
    """A bidirectional line channel: USB serial on the deck, in-memory in tests."""

    def write_line(self, line: str) -> None: ...

    def read_line(self, timeout: float) -> str | None: ...


class RobotError(RuntimeError):
    """The robot refused a command (``error`` is the firmware's code)."""

    def __init__(self, error: str, command: str = "") -> None:
        super().__init__(f"{command}: {error}" if command else error)
        self.error = error
        self.command = command


class RobotFault(RobotError):
    """The robot stopped by itself (E-stop, endstop, lost host, homing failure)."""


class RobotTimeout(RobotError):
    """No reply or no completion in time."""


@dataclass(frozen=True)
class RobotState:
    state: str
    homed: bool
    pos: tuple[int, int, int]
    estop: bool
    switches: tuple[int, int, int]
    led: int
    fault: str


class SerialLink:
    """USB serial link to the ESP32 (needs ``pyserial`` on the deck)."""

    def __init__(self, port: str, baud: int = 115200) -> None:
        import serial  # imported lazily: tests and the simulator do not need it

        self._s = serial.Serial(port, baud, timeout=0.05)
        self._buf = b""

    def write_line(self, line: str) -> None:
        self._s.write((line + "\n").encode("ascii"))

    def read_line(self, timeout: float) -> str | None:
        deadline = time.monotonic() + timeout
        while True:
            if b"\n" in self._buf:
                raw, self._buf = self._buf.split(b"\n", 1)
                return raw.decode("utf-8", "replace").strip()
            chunk = self._s.read(256)
            if chunk:
                self._buf += chunk
            elif time.monotonic() >= deadline:
                return None

    def close(self) -> None:
        self._s.close()


class RobotClient:
    def __init__(self, link: Link, reply_timeout: float = 1.0, ping_interval: float = 0.5) -> None:
        self.link = link
        self.reply_timeout = reply_timeout
        self.ping_interval = ping_interval
        self._next_id = 1
        self._events: deque[dict] = deque()
        self.log: list[str] = []          # last lines seen, for diagnostics
        self.boot_info: dict | None = None
        self.last_fault: str = ""

    # ---------------------------------------------------------------- low level
    def _read_json(self, timeout: float) -> dict | None:
        line = self.link.read_line(timeout)
        if line is None:
            return None
        self.log.append(line)
        del self.log[:-200]
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            return {"event": "garbage", "line": line}
        if msg.get("event") == "boot":
            self.boot_info = msg
        return msg

    def _send(self, name: str, *args: int) -> dict:
        cid = self._next_id
        self._next_id += 1
        command = " ".join([str(cid), name, *(str(int(a)) for a in args)])
        self.link.write_line(command)
        deadline = time.monotonic() + self.reply_timeout
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                raise RobotTimeout("no_reply", name)
            msg = self._read_json(left)
            if msg is None:
                continue
            if "event" in msg:
                self._events.append(msg)
                continue
            if msg.get("id") == cid:
                if not msg.get("ok"):
                    raise RobotError(str(msg.get("error", "unknown")), name)
                msg["_id"] = cid
                return msg
            # a reply to an older command (e.g. after a timeout): ignore it

    def _take_event(self, predicate) -> dict | None:
        for i, ev in enumerate(self._events):
            if predicate(ev):
                del self._events[i]
                return ev
        return None

    def _forget_old_faults(self) -> None:
        """Fault events queued before a new motion command describe the past
        (the robot already refuses motion while it is still in fault), so they
        must not be blamed on the new command."""

        old = [e for e in self._events if e.get("event") == "fault"]
        if old:
            self.last_fault = str(old[-1].get("reason", "fault"))
            self._events = deque(e for e in self._events if e.get("event") != "fault")

    def _motion(self, name: str, *args: int, timeout: float) -> tuple[int, int, int]:
        self._forget_old_faults()
        r = self._send(name, *args)
        return self._wait_done(r["_id"], name, timeout)

    def _wait_done(self, cid: int, name: str, timeout: float) -> tuple[int, int, int]:
        deadline = time.monotonic() + timeout
        last_ping = time.monotonic()
        while True:
            fault = self._take_event(lambda e: e.get("event") == "fault")
            if fault:
                raise RobotFault(str(fault.get("reason", "fault")), name)
            done = self._take_event(lambda e: e.get("event") == "done" and e.get("id") == cid)
            if done:
                return tuple(int(v) for v in done["pos"])  # type: ignore[return-value]
            now = time.monotonic()
            if now >= deadline:
                self.stop_quietly()
                raise RobotTimeout("move_timeout", name)
            if now - last_ping >= self.ping_interval:
                self._send("PING")
                last_ping = time.monotonic()
                continue
            msg = self._read_json(min(self.ping_interval, deadline - now))
            if msg is not None and "event" in msg:
                self._events.append(msg)

    # ---------------------------------------------------------------- commands
    def ping(self) -> None:
        self._send("PING")

    def state(self) -> RobotState:
        m = self._send("GET_STATE")
        return RobotState(
            state=m["state"], homed=bool(m["homed"]), pos=tuple(m["pos"]), estop=bool(m["estop"]),
            switches=tuple(m["switches"]), led=int(m["led"]), fault=str(m.get("fault", "")),
        )

    def home(self, timeout: float = 240.0) -> tuple[int, int, int]:
        return self._motion("HOME", timeout=timeout)

    def move_abs(self, x: int, y: int, z: int, timeout: float = 60.0) -> tuple[int, int, int]:
        return self._motion("MOVE_ABS", x, y, z, timeout=timeout)

    def move_rel(self, dx: int, dy: int, dz: int, timeout: float = 60.0) -> tuple[int, int, int]:
        return self._motion("MOVE_REL", dx, dy, dz, timeout=timeout)

    def set_led(self, level: int) -> None:
        self._send("SET_LED", max(0, min(255, int(level))))

    def stop(self) -> None:
        self._send("STOP")

    def stop_quietly(self) -> None:
        try:
            self.stop()
        except RobotError:
            pass
