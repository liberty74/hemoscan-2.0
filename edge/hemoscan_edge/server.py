"""Local HTTP API of the CyberDeck, for the «Сканер» page of the web app.

    python -m hemoscan_edge --port /dev/ttyACM0 --camera pi serve --key <secret>

Every request must carry ``X-Deck-Key``: whoever can reach the deck on the
network could otherwise move the stage. The browser talks to it directly, so
the server answers CORS (including Chrome's Private Network Access preflight)
for the configured app origins only.

Only one thread ever talks to the robot. While a scan runs, status comes from
the scanner's own summary, and «Стоп» means "stop after the current field";
an emergency is what the physical E-stop button is for.

The bench (face, sensor node, analysis on the deck) lives under /api/bench; see
bench.py. Its devices authenticate with their own ``X-Device-Key``.
"""

from __future__ import annotations

import hmac
import ipaddress
import json
import re
import socket
import threading
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from .bench import ACTIONS, Bench
from .camera import Camera
from .robot import RobotClient, RobotError
from .scan import ScanConfig, Scanner, ScanSummary, StageCalibration
from .smart_stop import StopRule
from .spool import Spool
from .uploader import CaseUploader, UploadError

FRAME_NAME = re.compile(r"^field_r\d{3}_c\d{3}\.png$")
SCAN_ID = re.compile(r"^SCAN-[0-9]{8}-[0-9]{6}-[0-9A-F]{6}$")


class DeckService:
    def __init__(self, robot: RobotClient, camera: Camera, spool: Spool, calib: StageCalibration,
                 device_id: str = "DECK-01", simulated: bool = False) -> None:
        self.robot, self.spool, self.calib, self.device_id = robot, spool, calib, device_id
        self.simulated = simulated
        self.scanner = Scanner(robot, camera, spool, calib, device_id)
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self.current: ScanSummary | None = None
        self.phase = "idle"          # idle | starting | scanning | done

    @property
    def busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def status(self) -> dict:
        robot = None
        if not self.busy and self._lock.acquire(timeout=0.5):   # never wait behind a starting scan
            try:
                robot = asdict(self.robot.state())
            except RobotError as e:
                robot = {"error": e.error}
            finally:
                self._lock.release()
        return {
            "device_id": self.device_id,
            "simulated": self.simulated,
            "busy": self.busy,
            "phase": self.phase if self.busy else ("done" if self.current else "idle"),
            "robot": robot,
            "scan": asdict(self.current) if self.current else None,
            "calibration": asdict(self.calib),
        }

    def start_scan(self, params: dict) -> None:
        if self.busy:
            raise RuntimeError("busy")
        cfg = ScanConfig(
            origin=tuple(int(v) for v in params.get("origin", (2000, 2000))),
            area_um=tuple(float(v) for v in params.get("area_um", (800.0, 600.0))),
            max_fields=max(1, min(400, int(params.get("fields", 30)))),
            z_start=int(params.get("z_start", 3000)),
        )
        rule = StopRule.from_params(params.get("smart_stop"))   # ValueError on a bad target
        self.scanner.stop_event.clear()
        self.current, self.phase = None, "starting"

        def on_field(summary: ScanSummary) -> None:
            self.current, self.phase = summary, "scanning"

        def work() -> None:
            with self._lock:
                self.current = self.scanner.run(cfg, sample=params.get("sample") or {}, on_field=on_field, rule=rule)
            self.phase = "done"

        self._thread = threading.Thread(target=work, name="deck-scan", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self.scanner.request_stop()

    def wait(self, timeout: float | None = None) -> None:
        if self._thread:
            self._thread.join(timeout)

    def scans(self) -> list[dict]:
        out = []
        for row in self.spool.recent_scans(50):
            frames = self.spool.frames(row["scan_id"])
            out.append({
                "scan_id": row["scan_id"], "started_at": row["started_at"], "finished_at": row["finished_at"],
                "status": row["status"], "remote_case_id": row["remote_case_id"],
                "frames": len(frames), "accepted": sum(f["accepted"] for f in frames),
            })
        return out

    def scan_detail(self, scan_id: str) -> dict | None:
        row = self.spool.scan(scan_id)
        if row is None:
            return None
        frames = []
        for f in self.spool.frames(scan_id):
            meta = json.loads(f["meta"])
            frames.append({
                "frame_id": f["frame_id"], "row": f["row"], "col": f["col"], "x": f["x"], "y": f["y"], "z": f["z"],
                "accepted": bool(f["accepted"]), "sharpness": round(f["sharpness"], 2),
                "reasons": meta.get("reasons", []), "focus_reason": meta.get("focus_reason", ""),
                "file": f["path"].split("/")[-1],
            })
        return {"scan_id": scan_id, "status": row["status"], "started_at": row["started_at"],
                "finished_at": row["finished_at"], "remote_case_id": row["remote_case_id"],
                "meta": json.loads(row["meta"]), "frames": frames}

    def frame_bytes(self, scan_id: str, name: str) -> bytes | None:
        if not SCAN_ID.fullmatch(scan_id) or not FRAME_NAME.fullmatch(name):
            return None
        for f in self.spool.frames(scan_id):
            if f["path"] == f"{scan_id}/{name}":
                return self.spool.read_frame(f)
        return None

    def upload(self, scan_id: str, body: dict) -> dict:
        uploader = CaseUploader(str(body["api_base"]), str(body["token"]))
        args = (self.spool, scan_id, str(body.get("sample_id", "")), str(body.get("patient_pseudonym", "")),
                str(body.get("microscope_id", "MIC-01")), body.get("stain") or None, body.get("magnification") or None)
        if body.get("all_fields"):
            return {"scan_id": uploader.upload_all_fields(*args)}
        return {"case_id": uploader.upload_scan(*args)}


def reachable_api_base(api_base: str, client_ip: str) -> str:
    """The server address as the deck can reach it.

    The page sends its own origin. "localhost" there is the operator's computer,
    not the deck, so a loopback host is replaced by the address the request came from.
    """
    u = urlparse(api_base)
    host = (u.hostname or "").lower()
    loopback = host == "localhost" or host.endswith(".localhost")
    if not loopback:
        try:
            loopback = ipaddress.ip_address(host).is_loopback
        except ValueError:
            pass
    if not loopback or not client_ip:
        return api_base
    netloc = f"[{client_ip}]" if ":" in client_ip else client_ip
    if u.port:
        netloc += f":{u.port}"
    return u._replace(netloc=netloc).geturl()


class _DualStackServer(ThreadingHTTPServer):
    """IPv6 and IPv4 on one socket: a .local name often resolves to the IPv6 address first."""

    address_family = socket.AF_INET6

    def server_bind(self):
        try:
            self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        except (AttributeError, OSError):
            pass
        super().server_bind()


def make_handler(service: DeckService, key: str, allowed_origins: list[str],
                 bench: Bench | None = None, device_key: str = ""):
    allowed = {o.rstrip("/") for o in allowed_origins}

    class Handler(BaseHTTPRequestHandler):
        server_version = "HemoScanDeck/0.1"

        def log_message(self, *args):  # quiet; the deck logs scans to its spool
            pass

        # ------------------------------------------------------------ plumbing
        def _cors(self) -> None:
            origin = (self.headers.get("Origin") or "").rstrip("/")
            if origin and (origin in allowed or "*" in allowed):
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")
                self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Deck-Key")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Private-Network", "true")
                self.send_header("Access-Control-Max-Age", "600")

        def _send(self, code: int, payload: dict | list | bytes, ctype: str = "application/json") -> None:
            body = payload if isinstance(payload, bytes) else json.dumps(payload, ensure_ascii=False).encode()
            self.send_response(code)
            self._cors()
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _authorized(self) -> bool:
            given = self.headers.get("X-Deck-Key") or ""
            if key and hmac.compare_digest(given.encode(), key.encode()):
                return True
            self._send(401, {"error": "deck_key_required"})
            return False

        def _client_ip(self) -> str:
            ip = self.client_address[0]
            return ip[7:] if ip.startswith("::ffff:") else ip

        def _device_authorized(self) -> bool:
            given = self.headers.get("X-Device-Key") or ""
            if device_key and hmac.compare_digest(given.encode(), device_key.encode()):
                return True
            self._send(401, {"error": "device_key_required"})
            return False

        def _json_body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            if n > 65536:
                raise ValueError("body_too_large")
            data = self.rfile.read(n) if n else b"{}"
            return json.loads(data.decode("utf-8") or "{}")

        # ------------------------------------------------------------ routes
        def do_OPTIONS(self):  # noqa: N802
            self.send_response(204)
            self._cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):  # noqa: N802
            if not self._authorized():
                return
            parts = [p for p in urlparse(self.path).path.split("/") if p]
            if parts == ["api", "deck", "status"]:
                return self._send(200, service.status())
            if parts == ["api", "deck", "scans"]:
                return self._send(200, service.scans())
            if len(parts) == 4 and parts[:3] == ["api", "deck", "scans"]:
                detail = service.scan_detail(parts[3])
                return self._send(200, detail) if detail else self._send(404, {"error": "no_such_scan"})
            if bench is not None and parts == ["api", "bench"]:
                return self._send(200, bench.snapshot())
            if bench is not None and parts == ["api", "bench", "analysis.jpg"]:
                img = bench.image()
                return self._send(200, img, "image/jpeg") if img else self._send(404, {"error": "no_image"})
            if len(parts) == 5 and parts[:3] == ["api", "deck", "frames"]:
                try:
                    data = service.frame_bytes(parts[3], parts[4])
                except ValueError:
                    return self._send(409, {"error": "frame_checksum_mismatch"})
                return self._send(200, data, "image/png") if data else self._send(404, {"error": "no_such_frame"})
            self._send(404, {"error": "not_found"})

        def do_POST(self):  # noqa: N802
            parts = [p for p in urlparse(self.path).path.split("/") if p]
            if bench is not None and parts == ["api", "bench", "device"]:
                return self._device_post()
            if not self._authorized():
                return
            try:
                body = self._json_body()
            except (ValueError, json.JSONDecodeError):
                return self._send(400, {"error": "bad_json"})
            if bench is not None and parts == ["api", "bench", "analyze"]:
                try:
                    bench.start_analysis(str(body.get("source") or "auto"))
                except RuntimeError:
                    return self._send(409, {"error": "busy"})
                except LookupError:
                    return self._send(503, {"error": "no_analyzer"})
                except ValueError:
                    return self._send(400, {"error": "bad_source"})
                return self._send(202, {"started": True})
            if bench is not None and parts == ["api", "bench", "command"]:
                try:
                    bench.command(str(body.get("target") or ""), str(body.get("action") or ""))
                except ValueError:
                    return self._send(400, {"error": "bad_command", "allowed": ACTIONS})
                return self._send(202, {"queued": True})
            if parts == ["api", "deck", "scan"]:
                try:
                    service.start_scan(body)
                except RuntimeError:
                    return self._send(409, {"error": "busy"})
                except (TypeError, ValueError):
                    return self._send(400, {"error": "bad_parameters"})
                return self._send(202, {"started": True})
            if parts == ["api", "deck", "stop"]:
                service.stop()
                return self._send(202, {"stopping": True})
            if len(parts) == 5 and parts[:3] == ["api", "deck", "scans"] and parts[4] == "upload":
                if service.spool.scan(parts[3]) is None:
                    return self._send(404, {"error": "no_such_scan"})
                if "api_base" in body:
                    body["api_base"] = reachable_api_base(str(body["api_base"]), self._client_ip())
                try:
                    return self._send(201, service.upload(parts[3], body))
                except KeyError as e:
                    return self._send(400, {"error": f"missing_{e.args[0]}"})
                except UploadError as e:
                    return self._send(422, {"error": str(e)})
            self._send(404, {"error": "not_found"})

        def _device_post(self) -> None:
            if not self._device_authorized():
                return
            try:
                body = self._json_body()
                reply = bench.device_post(body, self._client_ip())
            except (ValueError, json.JSONDecodeError):
                return self._send(400, {"error": "bad_device"})
            self._send(200, reply)

    return Handler


def serve(service: DeckService, host: str, port: int, key: str, allowed_origins: list[str],
          bench: Bench | None = None, device_key: str = "") -> ThreadingHTTPServer:
    if not key or len(key) < 12:
        raise ValueError("deck key must be at least 12 characters")
    if device_key and len(device_key) < 12:
        raise ValueError("device key must be at least 12 characters")
    if device_key and hmac.compare_digest(device_key.encode(), key.encode()):
        raise ValueError("device key must differ from the deck key")
    handler = make_handler(service, key, allowed_origins, bench, device_key)
    if host in ("", "0.0.0.0", "::"):
        try:
            return _DualStackServer(("::", port), handler)
        except OSError:
            pass  # no IPv6 here: IPv4 only
    return ThreadingHTTPServer((host, port), handler)
