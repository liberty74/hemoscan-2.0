#!/usr/bin/env python3
"""HemoScan · кибердек: what the deck is doing, on its own desktop (seen over VNC).

Reads the local deck API (the hemoscan-deck service, http://127.0.0.1:8765) once
a second: the face and the sensor node, the microscope camera, the last analysis
with its frame, the scan, and a log of what changed. The buttons do what the
«Стенд» block on the site does. Nothing heavy runs here: the detector lives in
the deck service, so this window costs a few tens of MB.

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
IMAGE_W = 760

MOOD = {
    "idle": "спокойно смотрит", "thinking": "думает: идёт анализ", "happy": "радуется: анализ готов",
    "surprised": "удивилось", "pulse": "показывает пульс", "sad": "грустит: анализ не удался",
}
SCAN_STATUS = {
    "scanning": "идёт съёмка", "complete": "готово", "stopped": "остановлено", "aborted": "прервано",
    "failed_focus": "не найден фокус", "uploaded": "отправлено на анализ",
}
ERRORS = {"camera_not_found": "камера микроскопа не найдена", "no_samples": "нет примеров"}
GREEN, GREY, AMBER = "#4caf7d", "#6b6f7a", "#e0a63a"

CSS = b"""
window { background: #121318; }
label { color: #e8e6e3; font-size: 17px; }
.title { font-size: 28px; font-weight: bold; }
.sub { color: #9a9ea8; font-size: 15px; }
.card { background: #1c1e25; border-radius: 12px; padding: 16px; }
.head { color: #9a9ea8; font-size: 14px; font-weight: bold; }
.big { font-size: 24px; font-weight: bold; }
button { font-size: 17px; padding: 10px 16px; }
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
        return "нет сети"
    finally:
        s.close()


def dot(on: bool, color: str = GREEN) -> str:
    return f'<span foreground="{color if on else GREY}">●</span>'


def esc(s) -> str:
    return GLib.markup_escape_text(str(s))


class Panel:
    def __init__(self) -> None:
        css = Gtk.CssProvider()
        css.load_from_data(CSS)
        Gtk.StyleContext.add_provider_for_screen(Gdk.Screen.get_default(), css,
                                                 Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION)
        self.win = Gtk.Window(title="HemoScan · кибердек")
        self.win.set_default_size(1600, 900)
        self.win.connect("destroy", Gtk.main_quit)

        root = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=14, margin=20)
        self.win.add(root)
        self.title = self._label(root, "HemoScan · кибердек", "title")
        self.header = self._label(root, "Связь с кибердеком…", "sub")

        cols = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=16)
        root.pack_start(cols, True, True, 0)
        left = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=14)
        right = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=14)
        cols.pack_start(left, True, True, 0)
        cols.pack_start(right, True, True, 0)

        self.devices = self._card(left, "УСТРОЙСТВА")
        self.sensors = self._card(left, "ДАТЧИКИ")
        self.scan = self._card(left, "СКАН")
        log_card = self._card(left, "ЧТО ПРОИСХОДИТ", label=False)
        self.log = Gtk.Label(xalign=0, yalign=0)
        self.log.set_line_wrap(True)
        log_card.pack_start(self.log, True, True, 0)

        an = self._card(right, "АНАЛИЗ НА КИБЕРДЕКЕ", label=False)
        buttons = Gtk.Box(spacing=10)
        for text, fn in (("Посчитать пример", lambda *_: self.act("analyze", "sample")),
                         ("Снять кадр и посчитать", lambda *_: self.act("analyze", "camera")),
                         ("Пискнуть", lambda *_: self.act("beep")),
                         ("Удивить лицо", lambda *_: self.act("surprise"))):
            b = Gtk.Button(label=text)
            b.connect("clicked", fn)
            buttons.pack_start(b, False, False, 0)
        an.pack_start(buttons, False, False, 0)
        self.analysis = Gtk.Label(xalign=0)
        self.analysis.set_line_wrap(True)
        an.pack_start(self.analysis, False, False, 6)
        self.image = Gtk.Image()
        an.pack_start(self.image, False, False, 0)
        note = Gtk.Label(xalign=0)
        note.set_line_wrap(True)
        note.set_markup('<span size="small" foreground="#9a9ea8">Подсчёт — детектор 2.1.0 на кибердеке, без проверки '
                        'врачом. Пульс с MAX30102 — демонстрация датчика, а не анализ крови.</span>')
        an.pack_end(note, False, False, 0)

        self.events: collections.deque[str] = collections.deque(maxlen=14)
        self.prev: dict = {}
        self.image_stamp = None
        self.ip = my_ip()
        self.win.show_all()
        self.win.maximize()
        self.note("Окно открыто")
        threading.Thread(target=self.poll, daemon=True).start()

    # ------------------------------------------------------------ widgets
    def _label(self, box, text, cls=None):
        lab = Gtk.Label(label=text, xalign=0)
        if cls:
            lab.get_style_context().add_class(cls)
        box.pack_start(lab, False, False, 0)
        return lab

    def _card(self, box, head, label=True):
        card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        card.get_style_context().add_class("card")
        self._label(card, head, "head")
        box.pack_start(card, not label, not label, 0)
        if not label:
            return card
        lab = Gtk.Label(xalign=0)
        lab.set_line_wrap(True)
        card.pack_start(lab, False, False, 0)
        return lab

    @staticmethod
    def set(label: Gtk.Label, markup: str) -> None:
        if label.get_label() != markup:
            label.set_markup(markup)

    def note(self, text: str) -> None:
        self.events.appendleft(f'<span foreground="#9a9ea8">{time.strftime("%H:%M:%S")}</span>  {esc(text)}')
        self.set(self.log, "\n".join(self.events))

    # ------------------------------------------------------------ actions
    def act(self, what: str, source: str = "") -> None:
        def work():
            try:
                if what == "analyze":
                    call("/api/bench/analyze", {"source": source})
                    msg = "Запрошен анализ: " + ("кадр с камеры" if source == "camera" else "пример")
                elif what == "beep":
                    call("/api/bench/command", {"target": "sensors", "action": "beep"})
                    msg = "Команда датчикам: пискнуть"
                else:
                    call("/api/bench/command", {"target": "face", "action": "surprise"})
                    msg = "Команда лицу: удивиться"
            except urllib.error.HTTPError as e:
                msg = "Кибердек уже считает" if e.code == 409 else f"Кибердек ответил {e.code}"
            except OSError as e:
                msg = f"Нет связи с кибердеком: {e}"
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
        self.set(self.header, f'{dot(False)} Кибердек не отвечает ({esc(why)}). '
                              f'Проверьте службу: systemctl --user status hemoscan-deck')
        if self.prev.get("deck") is not False:
            self.note("Кибердек не отвечает")
        self.prev["deck"] = False

    def show(self, status: dict, bench: dict, image: bytes | None) -> None:
        if self.prev.get("deck") is False:
            self.note("Кибердек снова на связи")
        self.prev["deck"] = True
        robot = "симулятор (робот-столик не подключён)" if status.get("simulated") else "подключён"
        self.set(self.header, f'{dot(True)} Кибердек {esc(status["device_id"])} на связи · адрес {esc(self.ip)}:8765 · '
                              f'робот: {robot}')

        devs = {d["kind"]: d for d in bench["devices"]}
        cam = bench["camera"]
        lines = [f'{dot(cam["present"])} Камера микроскопа — '
                 + (f'{"ESP32-CAM" if cam["kind"] == "esp32" else "USB"} {esc(cam["where"])}' if cam["present"]
                    else "не подключена: анализ берёт пример")]
        for kind, name in (("face", "Лицо: ESP32 с экраном"), ("sensors", "Датчики: ESP8266")):
            d = devs.get(kind)
            if not d:
                lines.append(f"{dot(False)} {name} — ещё не выходило на связь")
                continue
            extra = ""
            if d["online"]:
                extra = f' · {esc(d["ip"])}, {d["rssi"]} dBm'
                extra += f' · {MOOD.get(bench["face"]["mood"], "")}' if kind == "face" else ""
            lines.append(f'{dot(d["online"])} {name} — '
                         + ("на связи" if d["online"] else f'нет связи {round(d["seen_s_ago"])} с') + extra)
            was = self.prev.get(kind)
            if was is not None and was != d["online"]:
                self.note(f'{name}: {"подключилось" if d["online"] else "пропало"}')
            self.prev[kind] = d["online"]
        self.set(self.devices, "\n".join(lines))

        s = bench["sensors"]
        if not s["online"]:
            self.set(self.sensors, "Узел датчиков не на связи.")
        else:
            if s["has_mpu"]:
                shake = "не было" if s["shake_s_ago"] is None else f'{s["shake_s_ago"]:.0f} с назад'
                rows = [f"Тряска: {shake}", f'Ускорение: {s["g"]:.2f} g']
            else:
                rows = ["Тряска: датчик MPU6050 не подключён"]
            if not s["has_pulse"]:
                pulse = "датчик MAX30102 не подключён"
            elif not s["finger"]:
                pulse = "нет пальца"
            else:
                pulse = f'<b>{s["bpm"]}</b> уд/мин' if s["bpm"] else "считает…"
            rows.append(f"Пульс: {pulse}")
            self.set(self.sensors, "\n".join(rows))
            prev_shake = self.prev.get("shake")
            if s["shake_s_ago"] is not None and (prev_shake is None or s["shake_s_ago"] < prev_shake - 0.5):
                if prev_shake is not None or s["shake_s_ago"] < 2:
                    self.note("Робота тряхнули")
            self.prev["shake"] = s["shake_s_ago"]
            if s["finger"] and not self.prev.get("finger"):
                self.note("Палец на датчике пульса")
            self.prev["finger"] = s["finger"]

        sc = status.get("scan")
        if sc:
            self.set(self.scan, f'{esc(sc["scan_id"])} · {SCAN_STATUS.get(sc["status"], esc(sc["status"]))}\n'
                                f'снято {sc["captured"]} из {sc["planned"]}, принято {sc["accepted"]}, '
                                f'{sc["seconds"]} с')
        else:
            self.set(self.scan, "Сканов не было. Запуск — со страницы «Сканер» на сайте.")
        phase = status.get("phase")
        if self.prev.get("phase") not in (None, phase):
            self.note({"starting": "Скан: поиск нуля и фокуса", "scanning": "Скан идёт",
                       "done": "Скан закончен", "idle": "Кибердек свободен"}.get(phase, phase))
        self.prev["phase"] = phase

        a = bench["analysis"]
        st = a["state"]
        if st == "running":
            text = '<span size="x-large" weight="bold">Считаю клетки…</span>'
        elif st == "done":
            src = "кадр с камеры" if a.get("source") == "camera" else f'пример {esc(a.get("file", ""))}'
            text = (f'<span size="x-large" weight="bold">Эритроциты {a["rbc"]} · Лейкоциты {a["wbc"]} · '
                    f'Тромбоциты {a["plt"]}</span>\n{src} · {a.get("seconds", "?")} с')
        elif st == "error":
            text = f'Анализ не удался: {esc(ERRORS.get(a.get("error", ""), a.get("error", "")))}'
        else:
            text = "Анализов ещё не было. Кнопка ANALYZE на лице или кнопки выше."
        self.set(self.analysis, text)
        if self.prev.get("analysis") not in (None, st):
            if st == "running":
                self.note("Анализ запущен")
            elif st == "done":
                self.note(f'Анализ готов: эритроциты {a["rbc"]}, лейкоциты {a["wbc"]}, тромбоциты {a["plt"]}')
            elif st == "error":
                self.note("Анализ не удался")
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
        lock.bind("\0hemoscan-deck-panel")
    except OSError:
        return None
    return lock


if __name__ == "__main__":
    _lock = single_instance()
    if _lock is None:
        raise SystemExit("Пульт кибердека уже открыт")
    Panel()
    Gtk.main()
