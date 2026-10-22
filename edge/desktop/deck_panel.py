#!/usr/bin/env python3
"""HemoScan Deck Panel: what the CyberDeck is doing, on its own desktop (seen over VNC).

Reads the local deck API (the hemoscan-deck service, http://127.0.0.1:8765) once
a second: the face and the sensor node, the microscope camera, the last analysis
with its frame, the scan, and a log of what changed. ANALYZE (or F5) asks the
deck to analyse a frame from the camera, or a stored sample when there is no
camera. Nothing heavy runs here: the detector lives in the deck service.

    python3 deck_panel.py            (started at login from ~/.config/autostart)
"""

from __future__ import annotations

import collections
import json
import os
import socket
import threading
import time
import urllib.error
import urllib.request

import gi

gi.require_version("Gdk", "3.0")
gi.require_version("Gtk", "3.0")
gi.require_version("GdkPixbuf", "2.0")
from gi.repository import Gdk, GdkPixbuf, GLib, Gtk  # noqa: E402

BASE = "http://127.0.0.1:8765"
ENV = os.path.expanduser("~/hemoscan/deck.env")
IMAGE_W = 720

# HemoScan palette (the site's tokens)
GREEN, YELLOW, RED, BLUE, FOG, SMOKE = "#3fb950", "#ffd33d", "#f85149", "#2b7fff", "#a4a19b", "#5e5d59"

MOOD = {
    "idle": "calm", "thinking": "thinking: analysis running", "happy": "happy: analysis done",
    "surprised": "surprised", "pulse": "showing the pulse", "sad": "worried: analysis failed",
}
SCAN_STATUS = {
    "scanning": "scanning", "complete": "complete", "stopped": "stopped", "aborted": "aborted",
    "failed_focus": "no focus found", "uploaded": "sent for analysis",
}
ERRORS = {"camera_not_found": "microscope camera not found", "no_samples": "no stored samples"}

CSS = b"""
window { background: #111111; }
label { color: #eeeeee; font-family: "DejaVu Sans", sans-serif; font-size: 16px; }
.brand { font-family: "DejaVu Serif", serif; font-size: 30px; font-weight: bold; }
.brand-sub { color: #a4a19b; font-size: 15px; }
.card { background: #1f1f1f; border: 1px solid #262626; border-radius: 14px; padding: 18px; }
.caps { color: #a4a19b; font-size: 12px; font-weight: bold; letter-spacing: 1px; }
.muted { color: #a4a19b; font-size: 14px; }
.big { font-size: 40px; font-weight: bold; }
.mid { font-size: 22px; font-weight: bold; }
.pill { border-radius: 999px; padding: 4px 12px; background: #262626; font-size: 13px; font-weight: bold; }
button { background-image: none; background-color: #262626; color: #eeeeee; border: 1px solid #323232;
         border-radius: 12px; padding: 10px 16px; box-shadow: none; text-shadow: none; }
button label { font-size: 15px; font-weight: bold; }
button:hover { background-color: #323232; }
button.primary { background-color: #2b7fff; border: none; padding: 18px 20px; }
button.primary label { font-size: 24px; color: #ffffff; letter-spacing: 1px; }
button.primary:hover { background-color: #4a92ff; }
button.primary:disabled { background-color: #262626; }
button.primary:disabled label { color: #5e5d59; }
"""


def deck_key() -> str:
    try:
        with open(ENV, encoding="utf-8") as f:
            for line in f:
                k, _, v = line.strip().partition("=")
                if k == "HEMOSCAN_DECK_KEY":
                    return v
    except OSError:
        pass
    return ""


KEY = deck_key()


def call(path: str, body: dict | None = None, raw: bool = False, timeout: float = 5.0):
    req = urllib.request.Request(BASE + path, data=None if body is None else json.dumps(body).encode(),
                                 method="GET" if body is None else "POST")
    req.add_header("X-Deck-Key", KEY)
    req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = r.read()
    return data if raw else json.loads(data)


def my_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))  # no packet is sent; this only picks the outgoing interface
        return s.getsockname()[0]
    except OSError:
        return "no network"
    finally:
        s.close()


def dot(color: str) -> str:
    return f'<span foreground="{color}">●</span>'


def esc(s) -> str:
    return GLib.markup_escape_text(str(s))


class Panel:
    def __init__(self) -> None:
        css = Gtk.CssProvider()
        css.load_from_data(CSS)
        Gtk.StyleContext.add_provider_for_screen(Gdk.Screen.get_default(), css,
                                                 Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION)
        self.win = Gtk.Window(title="HemoScan Deck Panel")
        self.win.set_default_size(1600, 900)
        self.win.connect("destroy", Gtk.main_quit)
        self.win.connect("key-press-event", self.on_key)

        root = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=16, margin=22)
        self.win.add(root)

        top = Gtk.Box(spacing=14)
        root.pack_start(top, False, False, 0)
        self._label(top, "HemoScan", "brand")
        sub = self._label(top, "CyberDeck", "brand-sub")
        sub.set_valign(Gtk.Align.END)
        self.status_pill = Gtk.Label()
        self.status_pill.get_style_context().add_class("pill")
        top.pack_end(self.status_pill, False, False, 0)
        self.header = Gtk.Label(xalign=1)
        self.header.get_style_context().add_class("muted")
        top.pack_end(self.header, False, False, 0)

        cols = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=16, homogeneous=True)
        root.pack_start(cols, True, True, 0)
        left = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=16)
        right = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=16)
        cols.pack_start(left, True, True, 0)
        cols.pack_start(right, True, True, 0)

        # left: devices, sensors, scan, activity
        dev = self._card(left, "DEVICES")
        self.devices = self._label(dev, "", wrap=True)
        sens = self._card(left, "SENSORS")
        row = Gtk.Box(spacing=28)
        sens.pack_start(row, False, False, 0)
        self.s_pulse, self.s_pulse_cap = self._stat(row, "--", "pulse, bpm")
        self.s_motion, self.s_motion_cap = self._stat(row, "--", "motion, g")
        self.s_shake, self.s_shake_cap = self._stat(row, "--", "last shake")
        self.sensor_note = self._label(sens, "", "muted", wrap=True)
        scan = self._card(left, "SCAN")
        self.scan = self._label(scan, "", wrap=True)
        log = self._card(left, "ACTIVITY", expand=True)
        self.log = self._label(log, "", wrap=True)
        self.log.set_valign(Gtk.Align.START)

        # right: analysis
        an = self._card(right, "SMEAR ANALYSIS", expand=True)
        self.analyze_btn = Gtk.Button(label="ANALYZE   ·   F5")
        self.analyze_btn.get_style_context().add_class("primary")
        self.analyze_btn.connect("clicked", lambda *_: self.act("analyze", "auto"))
        an.pack_start(self.analyze_btn, False, False, 4)
        buttons = Gtk.Box(spacing=10, homogeneous=True)
        for text, fn in (("Stored sample", lambda *_: self.act("analyze", "sample")),
                         ("Camera frame", lambda *_: self.act("analyze", "camera")),
                         ("Beep sensors", lambda *_: self.act("beep")),
                         ("Surprise face", lambda *_: self.act("surprise"))):
            b = Gtk.Button(label=text)
            b.connect("clicked", fn)
            buttons.pack_start(b, True, True, 0)
        an.pack_start(buttons, False, False, 4)
        self.state = self._label(an, "", "mid", wrap=True)
        nums = Gtk.Box(spacing=36)
        an.pack_start(nums, False, False, 2)
        self.n_rbc, _ = self._stat(nums, "--", "red cells")
        self.n_wbc, _ = self._stat(nums, "--", "white cells")
        self.n_plt, _ = self._stat(nums, "--", "platelets")
        self.detail = self._label(an, "", "muted", wrap=True)
        self.image = Gtk.Image()
        self.image.set_halign(Gtk.Align.START)
        an.pack_start(self.image, False, False, 6)
        note = self._label(an, "Counts come from detector 2.1.0 on the deck and are not reviewed by a clinician. "
                               "Pulse from the MAX30102 is a sensor demo, not a blood test.", "muted", wrap=True)
        an.reorder_child(note, -1)

        self.events: collections.deque[str] = collections.deque(maxlen=12)
        self.prev: dict = {}
        self.image_stamp = None
        self.busy = False
        self.ip = my_ip()
        self.win.show_all()
        self.win.maximize()
        self.note("Panel opened")
        threading.Thread(target=self.poll, daemon=True).start()

    # ------------------------------------------------------------ widgets
    def _label(self, box, text, cls=None, wrap=False):
        lab = Gtk.Label(label=text, xalign=0)
        lab.set_line_wrap(wrap)
        if cls:
            lab.get_style_context().add_class(cls)
        box.pack_start(lab, False, False, 0)
        return lab

    def _card(self, box, head, expand=False):
        card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        card.get_style_context().add_class("card")
        self._label(card, head, "caps")
        box.pack_start(card, expand, expand, 0)
        return card

    def _stat(self, box, value, caption):
        col = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
        v = self._label(col, value, "big")
        c = self._label(col, caption, "muted")
        box.pack_start(col, False, False, 0)
        return v, c

    @staticmethod
    def set(label: Gtk.Label, markup: str) -> None:
        if label.get_label() != markup:
            label.set_markup(markup)

    def note(self, text: str) -> None:
        self.events.appendleft(f'<span foreground="{FOG}">{time.strftime("%H:%M:%S")}</span>   {esc(text)}')
        self.set(self.log, "\n".join(self.events))

    # ------------------------------------------------------------ actions
    def on_key(self, _win, event) -> bool:
        if event.keyval == Gdk.KEY_F5:
            self.act("analyze", "auto")
            return True
        return False

    def act(self, what: str, source: str = "") -> None:
        if what == "analyze" and self.busy:
            self.note("The deck is already analysing")
            return

        def work():
            try:
                if what == "analyze":
                    call("/api/bench/analyze", {"source": source})
                    msg = {"auto": "Analysis requested (camera, or a sample without one)",
                           "camera": "Analysis requested: camera frame",
                           "sample": "Analysis requested: stored sample"}[source]
                elif what == "beep":
                    call("/api/bench/command", {"target": "sensors", "action": "beep"})
                    msg = "Sensors: beep"
                else:
                    call("/api/bench/command", {"target": "face", "action": "surprise"})
                    msg = "Face: surprise"
            except urllib.error.HTTPError as e:
                msg = "The deck is already analysing" if e.code == 409 else f"The deck answered {e.code}"
            except OSError as e:
                msg = f"No link to the deck: {e}"
            GLib.idle_add(self.note, msg)
        threading.Thread(target=work, daemon=True).start()

    # ------------------------------------------------------------ polling
    def poll(self) -> None:
        while True:
            try:
                status, bench = call("/api/deck/status"), call("/api/bench")
                image = None
                a = bench["analysis"]
                stamp = (a.get("finished_at"), a.get("has_image"))
                if a.get("has_image") and stamp != self.image_stamp:
                    image = call("/api/bench/analysis.jpg", raw=True)
                    self.image_stamp = stamp
                GLib.idle_add(self.show, status, bench, image)
            except (OSError, ValueError) as e:
                GLib.idle_add(self.offline, str(e))
            time.sleep(1.0)

    def offline(self, why: str) -> None:
        self.set(self.status_pill, f'{dot(RED)}  DECK OFFLINE')
        self.set(self.header, f'service hemoscan-deck not answering ({esc(why)})')
        if self.prev.get("deck") is not False:
            self.note("The deck is not answering")
        self.prev["deck"] = False

    def show(self, status: dict, bench: dict, image: bytes | None) -> None:
        if self.prev.get("deck") is False:
            self.note("The deck is back")
        self.prev["deck"] = True
        self.set(self.status_pill, f'{dot(GREEN)}  DECK ONLINE')
        robot = "simulated stage" if status.get("simulated") else "stage robot attached"
        self.set(self.header, f'{esc(status["device_id"])}  ·  {esc(self.ip)}:8765  ·  {robot}   ')

        # devices
        devs = {d["kind"]: d for d in bench["devices"]}
        cam = bench["camera"]
        cam_text = (f'{"ESP32-CAM" if cam["kind"] == "esp32" else "USB camera"} {esc(cam["where"])}' if cam["present"]
                    else "not connected · analysis uses a stored sample")
        lines = [f'{dot(GREEN if cam["present"] else SMOKE)}  Microscope camera   <span foreground="{FOG}">{cam_text}</span>']
        for kind, name in (("face", "Face · ESP32 screen"), ("sensors", "Sensors · ESP8266")):
            d = devs.get(kind)
            if not d:
                lines.append(f'{dot(SMOKE)}  {name}   <span foreground="{FOG}">not seen yet</span>')
                continue
            if d["online"]:
                extra = f'{esc(d["ip"])} · {d["rssi"]} dBm · {esc(d["fw"])}'
                if kind == "face":
                    extra += f' · {MOOD.get(bench["face"]["mood"], "")}'
                lines.append(f'{dot(GREEN)}  {name}   <span foreground="{FOG}">{extra}</span>')
            else:
                lines.append(f'{dot(RED)}  {name}   <span foreground="{FOG}">offline for '
                             f'{round(d["seen_s_ago"])} s</span>')
            was = self.prev.get(kind)
            if was is not None and was != d["online"]:
                self.note(f'{name}: {"connected" if d["online"] else "lost"}')
            self.prev[kind] = d["online"]
        self.set(self.devices, "\n".join(lines))

        # sensors
        s = bench["sensors"]
        on = s["online"]
        self.set(self.s_pulse, (str(s["bpm"]) if s["bpm"] else "…") if on and s["has_pulse"] and s["finger"] else "--")
        self.set(self.s_motion, f'{s["g"]:.2f}' if on and s["has_mpu"] else "--")
        shake = s["shake_s_ago"]
        self.set(self.s_shake, f"{shake:.0f} s" if on and s["has_mpu"] and shake is not None else "--")
        if not on:
            note = "Sensor node offline."
        else:
            parts = [f'MPU6050 {"connected" if s["has_mpu"] else "not connected"}',
                     f'MAX30102 {"connected" if s["has_pulse"] else "not connected"}']
            if s["has_pulse"] and not s["finger"]:
                parts.append("no finger on the pulse sensor")
            note = " · ".join(parts)
        self.set(self.sensor_note, esc(note))
        prev_shake = self.prev.get("shake")
        if on and shake is not None and prev_shake is not None and shake < prev_shake - 0.5:
            self.note("Shaken")
        self.prev["shake"] = shake if on else None
        if on and s["finger"] and not self.prev.get("finger"):
            self.note("Finger on the pulse sensor")
        self.prev["finger"] = on and s["finger"]

        # scan
        sc = status.get("scan")
        if sc:
            self.set(self.scan, f'{esc(sc["scan_id"])} · {SCAN_STATUS.get(sc["status"], esc(sc["status"]))}\n'
                                f'<span foreground="{FOG}">{sc["captured"]} of {sc["planned"]} fields, '
                                f'{sc["accepted"]} accepted, {sc["seconds"]} s</span>')
        else:
            self.set(self.scan, f'<span foreground="{FOG}">No scans yet. Start one from the Scanner page '
                                f'of the HemoScan site.</span>')
        phase = status.get("phase")
        if self.prev.get("phase") not in (None, phase):
            self.note({"starting": "Scan: finding zero and focus", "scanning": "Scan running",
                       "done": "Scan finished", "idle": "Deck free"}.get(phase, phase))
        self.prev["phase"] = phase

        # analysis
        a = bench["analysis"]
        st = a["state"]
        self.busy = st == "running"
        self.analyze_btn.set_sensitive(not self.busy and bench["analyzer"])
        self.analyze_btn.set_label("ANALYZING…" if self.busy else "ANALYZE   ·   F5")
        if st == "running":
            self.set(self.state, f'<span foreground="{BLUE}">Analysing the smear…</span>')
        elif st == "done":
            self.set(self.state, f'<span foreground="{GREEN}">Done</span>')
        elif st == "error":
            self.set(self.state, f'<span foreground="{RED}">Failed: '
                                 f'{esc(ERRORS.get(a.get("error", ""), a.get("error", "")))}</span>')
        else:
            self.set(self.state, "Ready")
        done = st == "done"
        self.set(self.n_rbc, str(a["rbc"]) if done else "--")
        self.set(self.n_wbc, str(a["wbc"]) if done else "--")
        self.set(self.n_plt, str(a["plt"]) if done else "--")
        if done:
            src = "camera frame" if a.get("source") == "camera" else f'stored sample {esc(a.get("file", ""))}'
            self.set(self.detail, f'{src} · {a.get("seconds", "?")} s on the deck')
        else:
            self.set(self.detail, "Press ANALYZE here, ANALYZE on the face, or use the site.")
        if self.prev.get("analysis") not in (None, st):
            if st == "running":
                self.note("Analysis started")
            elif st == "done":
                self.note(f'Analysis done: {a["rbc"]} red, {a["wbc"]} white, {a["plt"]} platelets')
            elif st == "error":
                self.note("Analysis failed")
        self.prev["analysis"] = st

        if image:
            loader = GdkPixbuf.PixbufLoader()
            try:
                loader.write(image)
                loader.close()
                pb = loader.get_pixbuf()
                h = round(pb.get_height() * IMAGE_W / pb.get_width())
                self.image.set_from_pixbuf(pb.scale_simple(IMAGE_W, h, GdkPixbuf.InterpType.BILINEAR))
            except GLib.Error:
                pass
        return False


def single_instance() -> socket.socket | None:
    """One window only: the autostarted one and a click on the icon must not make two."""
    lock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    try:
        lock.bind(chr(0) + "hemoscan-deck-panel")
    except OSError:
        return None
    return lock


if __name__ == "__main__":
    _lock = single_instance()
    if _lock is None:
        raise SystemExit("HemoScan Deck Panel is already open")
    Panel()
    Gtk.main()
