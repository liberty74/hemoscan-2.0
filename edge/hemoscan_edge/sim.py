"""Simulators: a stage robot that follows the firmware's rules and a camera
looking at a synthetic smear through a slightly tilted focal plane.

The simulated robot mirrors ``hardware/robot/src/main.cpp``: it must be homed
before it moves, it refuses targets outside the software limits, STOP and the
E-stop put it into a fault that only HOME clears, and it stops itself when the
host goes quiet during a move. Keep the two in step when either changes.
"""

from __future__ import annotations

import json
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

# Mirror of hardware/robot/include/config.h
LIMITS = ((100, 40000), (100, 30000), (100, 8000))
HOMING_BACKOFF = 200
COMM_TIMEOUT_S = 2.0

_COMMANDS = {"PING": 0, "HOME": 0, "MOVE_ABS": 3, "MOVE_REL": 3, "SET_LED": 1, "STOP": 0, "GET_STATE": 0}


def parse_command(line: str) -> tuple[int, str, list[int], str | None]:
    """Python twin of proto::parse (same error codes)."""

    parts = line.strip().split()
    if not parts:
        return -1, "", [], "empty"
    try:
        cid = int(parts[0])
    except ValueError:
        return -1, "", [], "bad_id"
    if cid < 0:
        return -1, "", [], "bad_id"
    if len(parts) < 2:
        return cid, "", [], "no_command"
    name = parts[1]
    if name not in _COMMANDS:
        return cid, name, [], "unknown_command"
    raw = parts[2:]
    if len(raw) > 3:
        return cid, name, [], "too_many_args"
    args = []
    for tok in raw:
        try:
            args.append(int(tok))
        except ValueError:
            return cid, name, [], "bad_arg"
    if len(args) != _COMMANDS[name]:
        return cid, name, [], "wrong_arg_count"
    if name == "SET_LED" and not 0 <= args[0] <= 255:
        return cid, name, [], "led_out_of_range"
    return cid, name, args, None


@dataclass
class SimRobot:
    """In-memory robot implementing the ``Link`` interface."""

    speed: float = 1e6            # steps per second; default: moves are near-instant
    comm_timeout: float = COMM_TIMEOUT_S
    clock: callable = time.monotonic
    pos: list[int] = field(default_factory=lambda: [0, 0, 0])
    state: str = "fault"
    fault: str = "not_homed"
    homed: bool = False
    estop: bool = False
    led: int = 0
    moves: int = 0
    _out: deque = field(default_factory=deque)
    _target: list[int] | None = None
    _end: float = 0.0
    _active_id: int = -1
    _last_host: float = 0.0

    def __post_init__(self) -> None:
        self._out.append(json.dumps({"event": "boot", "fw": "hemoscan-robot-sim/0.1.0"}))
        self._last_host = self.clock()

    # ---------------------------------------------------------------- link
    def write_line(self, line: str) -> None:
        self._tick()
        cid, name, args, err = parse_command(line)
        if err:
            return self._reply_err(cid, err)
        self._last_host = self.clock()
        getattr(self, f"_cmd_{name.lower()}")(cid, args)

    def read_line(self, timeout: float) -> str | None:
        deadline = self.clock() + timeout
        while True:
            self._tick()
            if self._out:
                return self._out.popleft()
            if self.clock() >= deadline:
                return None
            time.sleep(0.0005)

    # ---------------------------------------------------------------- test hooks
    def press_estop(self) -> None:
        self.estop = True
        if not (self.state == "fault" and self.fault == "estop"):
            self._enter_fault("estop")

    def release_estop(self) -> None:
        self.estop = False

    # ---------------------------------------------------------------- internals
    def _reply_ok(self, cid: int, **extra) -> None:
        self._out.append(json.dumps({"id": cid, "ok": True, **extra}))

    def _reply_err(self, cid: int, err: str) -> None:
        self._out.append(json.dumps({"id": cid, "ok": False, "error": err}))

    def _enter_fault(self, reason: str) -> None:
        if self.state in ("moving", "homing") and self._target is not None:
            # stopped part-way: land halfway, like a real interrupted move
            self.pos = [int((p + t) / 2) for p, t in zip(self.pos, self._target)]
        self.state, self.fault, self.homed = "fault", reason, False
        self._target, self._active_id = None, -1
        self._out.append(json.dumps({"event": "fault", "reason": reason}))

    def _tick(self) -> None:
        if self.state in ("moving", "homing"):
            now = self.clock()
            if now - self._last_host > self.comm_timeout:
                self._enter_fault("comm_timeout")
                return
            if now >= self._end:
                self.pos = list(self._target or self.pos)
                if self.state == "homing":
                    self.homed = True
                self.state, self._target = "idle", None
                self.moves += 1
                self._out.append(json.dumps({"event": "done", "id": self._active_id, "pos": self.pos}))
                self._active_id = -1

    def _start(self, cid: int, target: list[int], state: str) -> None:
        dist = max(abs(t - p) for t, p in zip(target, self.pos))
        self._target, self._end = target, self.clock() + dist / self.speed
        self.state, self._active_id = state, cid
        self._reply_ok(cid)

    def _cmd_ping(self, cid, args):
        self._reply_ok(cid)

    def _cmd_get_state(self, cid, args):
        self._reply_ok(
            cid, state=self.state, homed=self.homed, pos=self.pos, estop=self.estop,
            switches=[int(self.homed is False and p == 0) for p in self.pos], led=self.led,
            fault=self.fault if self.state == "fault" else "",
        )

    def _cmd_stop(self, cid, args):
        self._enter_fault("stopped")
        self._reply_ok(cid)

    def _cmd_set_led(self, cid, args):
        self.led = args[0]
        self._reply_ok(cid)

    def _cmd_home(self, cid, args):
        if self.estop:
            return self._reply_err(cid, "estop_active")
        if self.state in ("homing", "moving"):
            return self._reply_err(cid, "busy")
        self.fault, self.homed = "", False
        self._start(cid, [HOMING_BACKOFF] * 3, "homing")

    def _move(self, cid, args, relative: bool):
        if self.state == "fault":
            return self._reply_err(cid, "fault" if self.homed else "not_homed")
        if self.state != "idle":
            return self._reply_err(cid, "busy")
        target = [(p if relative else 0) + a for p, a in zip(self.pos, args)]
        if any(not lo <= t <= hi for t, (lo, hi) in zip(target, LIMITS)):
            return self._reply_err(cid, "out_of_range")
        self._start(cid, target, "moving")

    def _cmd_move_abs(self, cid, args):
        self._move(cid, args, relative=False)

    def _cmd_move_rel(self, cid, args):
        self._move(cid, args, relative=True)


# ---------------------------------------------------------------- camera
def synthetic_smear(width: int = 3200, height: int = 2400, seed: int = 7) -> np.ndarray:
    """A stained-smear look-alike: pale background, pink RBCs with central
    pallor, a few purple WBCs and platelets. Deterministic for a given seed."""

    rng = np.random.default_rng(seed)
    img = Image.new("RGB", (width, height), (236, 226, 229))
    d = ImageDraw.Draw(img)
    for _ in range(int(width * height / 900)):
        x, y = rng.uniform(0, width), rng.uniform(0, height)
        r = rng.uniform(9, 13)
        d.ellipse((x - r, y - r, x + r, y + r), fill=(208, 118, 128), outline=(176, 86, 98))
        rc = r * 0.42
        d.ellipse((x - rc, y - rc, x + rc, y + rc), fill=(226, 170, 176))
    for _ in range(int(width * height / 90000)):
        x, y = rng.uniform(0, width), rng.uniform(0, height)
        r = rng.uniform(16, 22)
        d.ellipse((x - r, y - r, x + r, y + r), fill=(214, 190, 222))
        for _ in range(3):
            ox, oy, rn = rng.uniform(-6, 6), rng.uniform(-6, 6), rng.uniform(5, 8)
            d.ellipse((x + ox - rn, y + oy - rn, x + ox + rn, y + oy + rn), fill=(104, 56, 152))
    for _ in range(int(width * height / 20000)):
        x, y = rng.uniform(0, width), rng.uniform(0, height)
        d.ellipse((x - 2.5, y - 2.5, x + 2.5, y + 2.5), fill=(120, 70, 160))
    return np.asarray(img)


@dataclass
class SimCamera:
    """Looks at ``synthetic_smear`` from the simulated robot's position.

    The slide is tilted, so the best focus differs across the smear:
    ``z_focus = z0 + tilt_x * x + tilt_y * y`` (all in steps). Defocus blurs
    the frame with sigma = |z - z_focus| / dof_steps.
    """

    robot: SimRobot
    z0: float = 3000.0
    tilt_x: float = 0.004
    tilt_y: float = -0.003
    dof_steps: float = 35.0
    px_per_step: float = 0.08
    frame: tuple[int, int] = (640, 480)
    noise: float = 2.0
    seed: int = 7
    captures: int = 0
    _smear: np.ndarray | None = None
    _rng: np.random.Generator | None = None

    def z_focus(self, x: float, y: float) -> float:
        return self.z0 + self.tilt_x * x + self.tilt_y * y

    def capture(self) -> np.ndarray:
        if self._smear is None:
            self._smear = synthetic_smear(seed=self.seed)
            self._rng = np.random.default_rng(self.seed + 1)
        x, y, z = self.robot.pos
        fw, fh = self.frame
        H, W = self._smear.shape[:2]
        cx = int(x * self.px_per_step) % max(1, W - fw)
        cy = int(y * self.px_per_step) % max(1, H - fh)
        crop = Image.fromarray(self._smear[cy:cy + fh, cx:cx + fw])
        sigma = min(12.0, abs(z - self.z_focus(x, y)) / self.dof_steps)
        if sigma > 0.05:
            crop = crop.filter(ImageFilter.GaussianBlur(sigma))
        arr = np.asarray(crop).astype(np.float32)
        arr += self._rng.normal(0, self.noise, arr.shape)
        self.captures += 1
        return np.clip(arr, 0, 255).astype(np.uint8)
