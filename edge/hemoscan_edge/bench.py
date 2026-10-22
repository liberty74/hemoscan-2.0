"""The demo bench around the CyberDeck: the face, the sensor node, analysis on the deck.

* The face is an ESP32-2432S028 (2.8" touch screen): eyes that react to what the
  deck is doing, a button that starts an analysis.
* The sensor node is an ESP8266 (NodeMCU): MPU6050 (shake), MAX30102 (pulse),
  buzzer. Any of its sensors may be missing; it then just reports that.
* Analysis is edge/desktop/analyze.py — detector 2.1.0 int8 on the Pi itself —
  on a frame from the microscope camera, or on a stored sample when there is no
  camera.

Devices post to ``POST /api/bench/device`` with ``X-Device-Key`` and get back
what to show or do. That key is not the deck key: a device on the network can
report readings and ask for an analysis, never move the stage. The browser reads
``GET /api/bench`` with the deck key, like the rest of the deck API.

Pulse and SpO2 from the MAX30102 are a sensor demonstration, not a blood test.
"""

from __future__ import annotations

import glob
import importlib.util
import json
import math
import os
import socket
import subprocess
import threading
import time

ONLINE_S = 5.0        # a device silent this long is shown as offline
SURPRISE_S = 2.0      # how long a shake or a poke keeps the face surprised
DONE_S = 10.0         # how long the face is happy after an analysis
DISCOVERY_PORT = 48765
KINDS = ("face", "sensors")
ACTIONS = {"sensors": ("beep",), "face": ("surprise",)}


def _int(v, default: int = 0) -> int:
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def _num(v, default: float = 0.0) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


class SmearAnalyzer:
    """edge/desktop/analyze.py, loaded on the first analysis: onnxruntime and the model cost ~100 MB."""

    def __init__(self, path: str) -> None:
        self.path = path
        self.home = os.path.dirname(os.path.abspath(path))
        self._mod = None
        self._sample = 0

    def _module(self):
        if self._mod is None:
            spec = importlib.util.spec_from_file_location("hemoscan_analyze", self.path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            self._mod = mod
        return self._mod

    def camera_info(self) -> dict:
        try:
            with open(os.path.join(self.home, "camera.json"), encoding="utf-8") as f:
                esp32 = json.load(f).get("esp32_url") or ""
        except (OSError, ValueError):
            esp32 = ""
        if esp32:
            return {"present": True, "kind": "esp32", "where": esp32}
        usb = sorted(glob.glob("/dev/video[0-9]"))
        return {"present": bool(usb), "kind": "usb" if usb else None, "where": usb[0] if usb else ""}

    def run(self, source: str) -> tuple[dict, bytes]:
        az = self._module()
        cv2 = az.cv2
        frame, used, name, scale = None, "", "", float(az.cfg["scale"])
        if source in ("camera", "auto"):
            cap = az.find_camera()
            if cap is not None:
                try:
                    frame = az.grab(cap)
                finally:
                    if hasattr(cap, "release"):
                        cap.release()
            if frame is not None:
                used = "camera"
                os.makedirs(az.CAPTURES, exist_ok=True)
                name = time.strftime("bench_%Y%m%d_%H%M%S.jpg")
                cv2.imwrite(os.path.join(az.CAPTURES, name), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
            elif source == "camera":
                raise RuntimeError("camera_not_found")
        if frame is None:
            samples = sorted(glob.glob(os.path.join(az.SAMPLES, "*.jpg")))
            if not samples:
                raise RuntimeError("no_samples")
            path = samples[self._sample % len(samples)]
            self._sample += 1
            frame, used, name, scale = cv2.imread(path), "sample", os.path.basename(path), az.source_scale(path)
        boxes, cls, sec, tiles, rbc_px = az.detect(frame, scale)
        out = az.annotate(frame, boxes, cls)
        if out.shape[1] > 960:
            out = cv2.resize(out, (960, round(out.shape[0] * 960 / out.shape[1])), interpolation=cv2.INTER_AREA)
        ok, jpeg = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 85])
        result = {
            "source": used, "file": name,
            "rbc": int((cls == 0).sum()), "wbc": int((cls == 1).sum()), "plt": int((cls == 2).sum()),
            "seconds": round(float(sec), 1), "tiles": int(tiles), "rbc_px": round(float(rbc_px)),
        }
        return result, jpeg.tobytes() if ok else b""


class Bench:
    def __init__(self, analyzer=None, clock=time.monotonic) -> None:
        self.analyzer = analyzer
        self.clock = clock
        self._lock = threading.Lock()
        self.devices: dict[str, dict] = {}
        self.sensors = {"has_mpu": False, "has_pulse": False, "g": 0.0, "finger": False, "bpm": 0, "seen": None}
        self._shake = -math.inf
        self._poke = -math.inf
        self._poke_reason = "poke"
        self._commands: dict[str, dict] = {}
        self.analysis: dict = {"state": "idle"}
        self._done_at = -math.inf
        self._image = b""

    # ------------------------------------------------------------ devices
    def device_post(self, body: dict, ip: str) -> dict:
        dev_id, kind = str(body.get("device_id") or "")[:40], body.get("kind")
        if not dev_id or kind not in KINDS:
            raise ValueError("bad_device")
        events = [e for e in (body.get("events") or []) if isinstance(e, str)][:8]
        now = self.clock()
        with self._lock:
            self.devices[dev_id] = {
                "device_id": dev_id, "kind": kind, "ip": ip, "fw": str(body.get("fw") or "")[:24],
                "rssi": _int(body.get("rssi")), "uptime_s": _int(body.get("uptime_s")), "seen": now,
            }
            if kind == "sensors":
                s = body.get("sensors") or {}
                self.sensors = {
                    "has_mpu": bool(s.get("has_mpu")), "has_pulse": bool(s.get("has_pulse")),
                    "g": round(_num(s.get("g")), 2), "finger": bool(s.get("finger")),
                    "bpm": max(0, min(250, _int(s.get("bpm")))), "seen": now,
                }
                if s.get("shake"):
                    self._shake = now
            if "poke" in events:
                self._poke = now
                self._poke_reason = "poke"
                self._queue("sensors", "beep")
            if "beep" in events:
                self._queue("sensors", "beep")
            commands = self._commands.pop(kind, {})
        if "analyze" in events:
            try:
                self.start_analysis("auto")
            except RuntimeError:
                pass  # already running: the face shows that anyway
        reply = {"ok": True, "commands": commands}
        if kind == "face":
            reply["face"] = self.face_state()
        return reply

    def _queue(self, kind: str, action: str) -> None:
        cmds = self._commands.setdefault(kind, {})
        cmds[action] = min(5, cmds.get(action, 0) + 1)

    def command(self, target: str, action: str) -> None:
        if action not in ACTIONS.get(target, ()):
            raise ValueError("bad_command")
        with self._lock:
            if target == "face":
                self._poke = self.clock()
                self._poke_reason = "command"
            else:
                self._queue(target, action)

    def _online(self, kind: str, now: float) -> bool:
        return any(d["kind"] == kind and now - d["seen"] < ONLINE_S for d in self.devices.values())

    # ------------------------------------------------------------ the face
    def face_state(self) -> dict:
        now = self.clock()
        with self._lock:
            a, s = dict(self.analysis), dict(self.sensors)
            sensors_on = self._online("sensors", now)
            surprised = now - max(self._shake, self._poke) < SURPRISE_S
            reason = "shake" if self._shake >= self._poke else self._poke_reason
            done_recent = now - self._done_at < DONE_S
        finger = sensors_on and s["finger"]
        if a["state"] == "running":
            mood = "thinking"
        elif surprised:
            mood = "surprised"
        elif finger:
            mood = "pulse"
        elif a["state"] == "done" and done_recent:
            mood = "happy"
        elif a["state"] == "error" and done_recent:
            mood = "sad"
        else:
            mood = "idle"
        if a["state"] == "running":
            line1 = "ANALYZING..."
        elif a["state"] == "done":
            line1 = f"RBC {a['rbc']}  WBC {a['wbc']}  PLT {a['plt']}"
        elif a["state"] == "error":
            line1 = "ANALYSIS ERROR"
        else:
            line1 = "HemoScan"
        if finger:
            line2 = f"PULSE {s['bpm']}" if s["bpm"] else "PULSE ..."
        else:
            line2 = "SENSORS ONLINE" if sensors_on else "SENSORS OFFLINE"
        face = {"mood": mood, "line1": line1, "line2": line2, "bpm": s["bpm"] if finger else 0,
                "sensors_online": sensors_on, "busy": a["state"] == "running", "analysis": a["state"],
                "has_mpu": sensors_on and s["has_mpu"], "has_pulse": sensors_on and s["has_pulse"],
                "finger": finger, "g": s["g"] if sensors_on else 0.0,
                "reason": reason if mood == "surprised" else ""}
        if a["state"] == "done":
            face.update(rbc=a["rbc"], wbc=a["wbc"], plt=a["plt"], seconds=a.get("seconds", 0),
                        source=a.get("source", ""))
        elif a["state"] == "error":
            face["error"] = a.get("error", "")
        return face

    # ------------------------------------------------------------ analysis
    def start_analysis(self, source: str) -> None:
        if source not in ("camera", "sample", "auto"):
            raise ValueError("bad_source")
        if self.analyzer is None:
            raise LookupError("no_analyzer")
        with self._lock:
            if self.analysis.get("state") == "running":
                raise RuntimeError("busy")
            self.analysis = {"state": "running", "requested": source, "started_at": time.time()}
        threading.Thread(target=self._run, args=(source,), daemon=True).start()

    def _run(self, source: str) -> None:
        try:
            result, jpeg = self.analyzer.run(source)
            state = {"state": "done", **result}
        except Exception as e:  # noqa: BLE001 - shown on the page and the face, never crashes the deck
            state, jpeg = {"state": "error", "error": str(e)[:200]}, b""
        with self._lock:
            started = self.analysis.get("started_at", time.time())
            self.analysis = {**state, "requested": source, "started_at": started, "finished_at": time.time()}
            if jpeg:
                self._image = jpeg
            self._done_at = self.clock()

    def image(self) -> bytes:
        with self._lock:
            return self._image

    def wait_idle(self, timeout: float = 30.0) -> None:
        end = time.monotonic() + timeout
        while self.analysis.get("state") == "running" and time.monotonic() < end:
            time.sleep(0.02)

    # ------------------------------------------------------------ for the page
    def snapshot(self) -> dict:
        now = self.clock()
        face = self.face_state()
        with self._lock:
            devices = [
                {**{k: v for k, v in d.items() if k != "seen"},
                 "online": now - d["seen"] < ONLINE_S, "seen_s_ago": round(now - d["seen"], 1)}
                for d in sorted(self.devices.values(), key=lambda d: d["kind"])
            ]
            s = dict(self.sensors)
            sensors = {**{k: v for k, v in s.items() if k != "seen"},
                       "online": self._online("sensors", now),
                       "shake_s_ago": round(now - self._shake, 1) if math.isfinite(self._shake) else None}
            analysis = {**self.analysis, "has_image": bool(self._image)}
        camera = self.analyzer.camera_info() if self.analyzer else {"present": False, "kind": None, "where": ""}
        return {"devices": devices, "sensors": sensors, "analysis": analysis, "face": face, "camera": camera,
                "analyzer": self.analyzer is not None}


def ipv4_addresses(ip_output: str) -> list[str]:
    """IPv4 addresses from `ip -4 -o addr show`, loopback left out."""
    out = []
    for line in ip_output.splitlines():
        parts = line.split()
        if "inet" in parts:
            addr = parts[parts.index("inet") + 1].split("/")[0]
            if not addr.startswith("127."):
                out.append(addr)
    return out


def _local_ipv4() -> list[str]:
    try:
        return ipv4_addresses(subprocess.run(["ip", "-4", "-o", "addr", "show"], capture_output=True,
                                             text=True, timeout=3).stdout)
    except (OSError, subprocess.SubprocessError):
        return []


def start_beacon(api_port: int, interval: float = 2.0) -> None:
    """Broadcast where the deck is, so the boards find it on any Wi-Fi without a fixed address.

    The deck may hold several addresses (a fixed one for the phone screen plus the
    hotspot's own). One packet goes out from each, with that address inside; a
    board keeps the one that is in its own subnet.
    """
    def loop() -> None:
        while True:
            for addr in _local_ipv4() or ["0.0.0.0"]:
                msg = json.dumps({"hemoscan_hub": 1, "port": api_port, "ip": addr}).encode()
                try:
                    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
                        sock.bind((addr, 0))
                        sock.sendto(msg, ("255.255.255.255", DISCOVERY_PORT))
                except OSError:
                    pass  # no network yet: keep trying
            time.sleep(interval)

    threading.Thread(target=loop, daemon=True, name="hub-beacon").start()
