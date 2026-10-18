#!/usr/bin/env python3
"""HemoScan on the CyberDeck: find every blood cell on a smear frame, offline, on the Raspberry Pi.

Detector: HemoScan's detector #0 (version 2.1.0) exported to ONNX (int8), run by onnxruntime.
For a microscope camera whose frames do not look like the training images:
  * stain normalisation: LAB mean/std matched to the training set (BCCD), the camera's colour cast goes;
  * enlargement: the frame is scaled so a red cell is as big as in training (~100 px), then cut into
    640 px tiles that overlap by more than one cell; a cell cut by an inner tile edge is dropped there,
    because the neighbouring tile sees it whole;
  * nucleus check: a white cell has a dark blue-violet nucleus. Among the darkest 20 % of a box's
    pixels the mean b* (LAB, after normalisation) is <= 93 for 95 % of the labelled white cells of the
    BCCD/Zenodo test sets and >= 105 for 95 % of their red cells; a "white cell" box at b* >= 100 is not a
    white cell: one cell's size -> red cell, bigger -> a clump of red cells, dropped;
  * slivers and specks are not cells.

    analyze.py                         window: camera frame or example images
    analyze.py --save OUT [IMG ...]    no window: annotated images + counts
"""
from __future__ import annotations

import glob
import json
import os
import sys
import threading
import time

import cv2
import numpy as np
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "models", "detector_2.1.0_int8.onnx")
STATS = os.path.join(HERE, "models", "bccd_lab_stats.npy")   # LAB mean/std of 20 BCCD test images
SAMPLES = os.path.join(HERE, "samples")
CAPTURES = os.path.join(HERE, "captures")
CONFIG = os.path.join(HERE, "camera.json")

T, OVERLAP, CONF, NMS_IOU = 640, 208, 0.25, 0.45
NUCLEUS_B = 100.0                                            # see the nucleus check above
NAMES = ("Эритроциты", "Лейкоциты", "Тромбоциты")            # classes: 0 RBC, 1 WBC, 2 Platelets
BGR = ((75, 160, 34), (61, 38, 215), (5, 183, 242))

cfg = {"scale": 1.6, "normalise": True, "width": 1600, "height": 1200, "esp32_url": ""}
if os.path.exists(CONFIG):
    cfg.update(json.load(open(CONFIG, encoding="utf-8")))

_opts = ort.SessionOptions()
_opts.intra_op_num_threads = 2          # leave cores free: the Pi froze with this window open over VNC (cause not confirmed)
SESSION = ort.InferenceSession(MODEL, _opts, providers=["CPUExecutionProvider"])
INPUT = SESSION.get_inputs()[0].name
REF_MEAN, REF_STD = np.load(STATS)


def normalise(bgr: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    m, s = lab.reshape(-1, 3).mean(0), lab.reshape(-1, 3).std(0) + 1e-6
    out = np.clip((lab - m) / s * REF_STD + REF_MEAN, 0, 255).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_LAB2BGR)


def nms(boxes: np.ndarray, scores: np.ndarray, iou: float) -> np.ndarray:
    order, keep = scores.argsort()[::-1], []
    x1, y1, x2, y2 = boxes.T
    area = (x2 - x1) * (y2 - y1)
    while order.size:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        inter = (np.clip(np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]), 0, None) *
                 np.clip(np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]), 0, None))
        order = rest[inter / (area[i] + area[rest] - inter + 1e-9) <= iou]
    return np.array(keep, int)


def run_tile(tile_bgr: np.ndarray):
    """One 640x640 tile -> boxes (xyxy, tile px), scores, classes, as Ultralytics decodes YOLOv8."""
    x = (cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
    out = SESSION.run(None, {INPUT: x})[0][0]
    scores = out[4:].T
    cls, conf = scores.argmax(1), scores.max(1)
    m = conf > CONF
    cxcywh = out[:4].T[m]
    xyxy = np.concatenate([cxcywh[:, :2] - cxcywh[:, 2:] / 2, cxcywh[:, :2] + cxcywh[:, 2:] / 2], 1)
    keep = nms(xyxy + cls[m][:, None] * 4096.0, conf[m], 0.7)     # per-class, as the product
    return xyxy[keep], conf[m][keep], cls[m][keep]


def detect(bgr: np.ndarray, scale: float, progress=None):
    src = normalise(bgr) if cfg["normalise"] else bgr
    big = cv2.resize(src, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC) if scale != 1 else src
    H, W = big.shape[:2]
    if H < T or W < T:                                            # small image: pad to one tile
        big = cv2.copyMakeBorder(big, 0, max(0, T - H), 0, max(0, T - W), cv2.BORDER_CONSTANT, value=(114, 114, 114))
    H2, W2 = big.shape[:2]
    xs = list(range(0, W2 - T + 1, T - OVERLAP)) or [0]
    ys = list(range(0, H2 - T + 1, T - OVERLAP)) or [0]
    if xs[-1] + T < W2: xs.append(W2 - T)
    if ys[-1] + T < H2: ys.append(H2 - T)
    B, S, C, n, e = [], [], [], 0, 4
    t0 = time.perf_counter()
    for y in ys:
        for x in xs:
            b, s, c = run_tile(big[y:y + T, x:x + T])
            cut = (((b[:, 0] < e) & (x > 0)) | ((b[:, 1] < e) & (y > 0)) |
                   ((b[:, 2] > T - e) & (x + T < W2)) | ((b[:, 3] > T - e) & (y + T < H2)))
            B.append(b[~cut] + [x, y, x, y]); S.append(s[~cut]); C.append(c[~cut])
            n += 1
            if progress:
                progress(n, len(xs) * len(ys))
    sec = time.perf_counter() - t0
    b, s, c = np.concatenate(B), np.concatenate(S), np.concatenate(C)
    keep = nms(b, s, NMS_IOU)                                     # one box per cell, whatever the class
    b, c = b[keep] / scale, c[keep]
    b = np.clip(b, 0, [W / scale, H / scale] * 2)
    w, h = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    side, aspect = np.sqrt(w * h), np.maximum(w, h) / np.maximum(np.minimum(w, h), 1)
    rbc = side[c == 0]
    med = float(np.median(rbc)) if rbc.size else float(np.median(side)) if side.size else 0.0
    c = c.copy()
    lab = cv2.cvtColor(src, cv2.COLOR_BGR2LAB).astype(np.float32)
    for i in np.where(c == 1)[0]:
        x1, y1, x2, y2 = (int(round(v)) for v in b[i])
        px = lab[max(0, y1):y2, max(0, x1):x2].reshape(-1, 3)
        dark = px[px[:, 0] <= np.percentile(px[:, 0], 20)] if len(px) >= 20 else px
        if not len(dark) or dark[:, 2].mean() >= NUCLEUS_B:       # no nucleus: not a white cell
            c[i] = 0 if side[i] <= 1.6 * med else -1
    good = (c >= 0) & (aspect <= 1.8) & ((side >= 0.45 * med) | (c == 2))
    return b[good], c[good], sec, n, med


def annotate(bgr: np.ndarray, boxes, cls) -> np.ndarray:
    out = bgr.copy()
    t = max(2, round(max(bgr.shape[:2]) / 600))
    for (x1, y1, x2, y2), k in sorted(zip(boxes.tolist(), cls.tolist()), key=lambda z: z[1] == 1):
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), BGR[k], t * (2 if k == 1 else 1))
    return out


def source_scale(path: str) -> float:
    name = os.path.basename(path)
    return 1.0 if name.startswith(("bccd", "zen", "REF")) else float(cfg["scale"])


class Esp32Cam:
    """ESP32-CAM on the same Wi-Fi: a JPEG from its /capture endpoint (as hemoscan_edge.camera does)."""
    def __init__(self, url: str) -> None:
        self.url = url.rstrip("/") + "/capture"

    def read(self):
        import urllib.request
        try:
            data = urllib.request.urlopen(self.url, timeout=8).read()
            frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            return frame is not None, frame
        except OSError:
            return False, None


def find_camera():
    if cfg.get("esp32_url"):
        cam = Esp32Cam(cfg["esp32_url"])
        ok, _ = cam.read()
        return cam if ok else None
    for idx in range(10):
        cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg["width"]); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg["height"])
            ok, _ = cap.read()
            if ok:
                return cap
        cap.release()
    return None


def grab(cap) -> np.ndarray | None:
    frame = None
    if isinstance(cap, Esp32Cam):
        return cap.read()[1]
    for _ in range(8):                       # let exposure settle, keep the last frame
        ok, f = cap.read()
        if ok:
            frame = f
    return frame


def save_mode(out_dir: str, paths: list[str]) -> None:
    os.makedirs(out_dir, exist_ok=True)
    for p in paths:
        bgr = cv2.imread(p)
        b, c, sec, n, med = detect(bgr, source_scale(p))
        cv2.imwrite(os.path.join(out_dir, os.path.basename(p).rsplit(".", 1)[0] + "_hemoscan.jpg"),
                    annotate(bgr, b, c), [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(f"{os.path.basename(p)}: RBC {(c == 0).sum()}, WBC {(c == 1).sum()}, PLT {(c == 2).sum()}; "
              f"{n} кусков, {sec:.1f} с, эритроцит ≈ {med:.0f} px", flush=True)


def window_mode() -> None:
    import gi
    gi.require_version("Gtk", "3.0")
    from gi.repository import GdkPixbuf, GLib, Gtk

    samples = sorted(glob.glob(os.path.join(SAMPLES, "*.jpg")))
    state = {"i": -1, "busy": False, "cap": None}
    win = Gtk.Window(title="HemoScan · анализ мазка на кибердеке")
    win.set_default_size(1820, 1000)
    root = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=18)
    root.set_border_width(16)
    picture = Gtk.Image()
    root.pack_start(picture, True, True, 0)
    side = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
    side.set_size_request(470, -1)
    head = Gtk.Label()
    head.set_markup('<span size="xx-large" weight="bold">HemoScan</span>\n<span size="large">нейросеть прямо на кибердеке</span>')
    head.set_xalign(0)
    side.pack_start(head, False, False, 0)
    info = Gtk.Label(label="Нажмите «Снять кадр» или «Пример».")
    info.set_xalign(0)
    info.set_line_wrap(True)
    side.pack_start(info, False, False, 8)
    note = Gtk.Label(label="Детектор HemoScan 2.1.0 (5,4 МБ) работает на Raspberry Pi 5 без интернета. "
                           "Перед нейросетью кадр выравнивается по цвету и увеличивается до масштаба обучения. "
                           "Исследовательский прототип: не диагноз, решение всегда за врачом.")
    note.set_xalign(0)
    note.set_line_wrap(True)
    side.pack_start(note, False, False, 8)
    btn_cam, btn_ex, btn_close = Gtk.Button(label="📷  Снять кадр с камеры"), Gtk.Button(label="▶  Пример"), Gtk.Button(label="Закрыть")
    for b in (btn_close, btn_ex, btn_cam):
        side.pack_end(b, False, False, 0)
    root.pack_start(side, False, False, 0)

    def show_image(bgr: np.ndarray) -> None:
        tmp = "/tmp/hemoscan_analysis.jpg"
        cv2.imwrite(tmp, bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
        pb = GdkPixbuf.Pixbuf.new_from_file(tmp)
        k = min(1300 / pb.get_width(), 950 / pb.get_height())
        picture.set_from_pixbuf(pb.scale_simple(int(pb.get_width() * k), int(pb.get_height() * k), GdkPixbuf.InterpType.BILINEAR))

    def analyse(bgr: np.ndarray, scale: float, label: str) -> None:
        state["busy"] = True
        show_image(bgr)
        def work():
            def prog(i, n):
                GLib.idle_add(info.set_markup, f'<span size="large">{label}\n\nНейросеть смотрит кусок {i} из {n}…</span>')
            b, c, sec, n, med = detect(bgr, scale, prog)
            ann = annotate(bgr, b, c)
            cnt = [int((c == k).sum()) for k in range(3)]
            def done():
                show_image(ann)
                info.set_markup(
                    f'<span size="large">{label}</span>\n\n'
                    f'<span size="x-large" foreground="#22A04B" weight="bold">■ Эритроциты: {cnt[0]}</span>\n'
                    f'<span size="x-large" foreground="#D7263D" weight="bold">■ Лейкоциты: {cnt[1]}</span>\n'
                    f'<span size="x-large" foreground="#C99700" weight="bold">■ Тромбоциты: {cnt[2]}</span>\n\n'
                    f'<span size="large">Всего клеток: <b>{sum(cnt)}</b>\n'
                    f'Нейросеть: <b>{sec:.1f} с</b> ({n} кусков по 640 px)\n'
                    f'Эритроцит на кадре ≈ <b>{med:.0f} px</b></span>')
                state["busy"] = False
            GLib.idle_add(done)
        threading.Thread(target=work, daemon=True).start()

    def on_camera(*_):
        if state["busy"]:
            return
        if state["cap"] is None:
            state["cap"] = find_camera()
        if state["cap"] is None:
            info.set_markup('<span size="large">Камера микроскопа не найдена.\nПодключите её в USB-порт Pi и нажмите ещё раз.</span>')
            return
        frame = grab(state["cap"])
        if frame is None:
            info.set_markup('<span size="large">Камера не отдала кадр. Нажмите ещё раз.</span>')
            return
        os.makedirs(CAPTURES, exist_ok=True)
        cv2.imwrite(os.path.join(CAPTURES, time.strftime("frame_%Y%m%d_%H%M%S.jpg")), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        analyse(frame, float(cfg["scale"]), "Кадр с камеры микроскопа, только что")

    def on_example(*_):
        if state["busy"] or not samples:
            return
        state["i"] = (state["i"] + 1) % len(samples)
        p = samples[state["i"]]
        name = os.path.basename(p)
        src = ("наш мазок, камера микроскопа" if name.startswith("venus") else
               "открытый набор BCCD" if name.startswith("bccd") else "открытый набор Zenodo" if name.startswith("zen")
               else "открытый набор KU-Optofil")
        analyse(cv2.imread(p), source_scale(p), f"Пример {state['i'] + 1} из {len(samples)} · {src}")

    btn_cam.connect("clicked", on_camera)
    btn_ex.connect("clicked", on_example)
    btn_close.connect("clicked", lambda *_: win.destroy())
    win.connect("destroy", Gtk.main_quit)
    win.add(root)
    win.show_all()
    on_example()
    Gtk.main()


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--save":
        save_mode(sys.argv[2], sys.argv[3:] or sorted(glob.glob(os.path.join(SAMPLES, "*.jpg"))))
    else:
        window_mode()
