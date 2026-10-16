#!/usr/bin/env python3
"""Show a finished HemoScan CyberDeck scan: a mosaic of the captured fields and the summary.

    python3 show_scan.py <scan_dir> [summary line ...]
"""
import glob
import os
import sys

import gi
from PIL import Image, ImageDraw, ImageFont

gi.require_version("Gtk", "3.0")
from gi.repository import Gtk  # noqa: E402

scan_dir = sys.argv[1]
summary = [s for s in sys.argv[2:] if s.strip()]
files = sorted(glob.glob(os.path.join(scan_dir, "field_*.png")))

cols, tw, th, gap = 10, 176, 132, 4
rows = max(1, (len(files) + cols - 1) // cols)
mosaic = Image.new("RGB", (cols * (tw + gap) + gap, rows * (th + gap) + gap), (27, 29, 58))
draw = ImageDraw.Draw(mosaic)
try:
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 12)
except OSError:
    font = ImageFont.load_default()
for i, path in enumerate(files):
    tile = Image.open(path).convert("RGB")
    tile.thumbnail((tw, th))
    x, y = gap + (i % cols) * (tw + gap), gap + (i // cols) * (th + gap)
    mosaic.paste(tile, (x, y))
    draw.rectangle((x, y, x + 28, y + 16), fill=(215, 38, 61))
    draw.text((x + 4, y + 1), str(i + 1), fill="white", font=font)
out = "/tmp/hemoscan_mosaic.png"
mosaic.save(out)

win = Gtk.Window(title="HemoScan CyberDeck — снятые поля")
win.set_default_size(1820, 1000)
win.connect("destroy", Gtk.main_quit)
box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
box.set_border_width(14)

title = Gtk.Label()
title.set_markup(f'<span size="xx-large" weight="bold">HemoScan CyberDeck · скан мазка: {len(files)} полей</span>')
title.set_xalign(0)
box.pack_start(title, False, False, 0)
for line in summary:
    label = Gtk.Label(label=line)
    label.set_xalign(0)
    box.pack_start(label, False, False, 0)

scroll = Gtk.ScrolledWindow()
scroll.set_vexpand(True)
scroll.add(Gtk.Image.new_from_file(out))
box.pack_start(scroll, True, True, 6)

note = Gtk.Label(label="Робот и камера — в режиме симулятора. В реальной работе принятые поля уходят на сервер HemoScan, "
                       "где их проверяют нейросети и решение принимает врач.")
note.set_xalign(0)
note.set_line_wrap(True)
box.pack_start(note, False, False, 0)

close = Gtk.Button(label="Закрыть")
close.connect("clicked", lambda *_: win.destroy())
box.pack_start(close, False, False, 0)

win.add(box)
win.show_all()
Gtk.main()
