"""Cameras the CyberDeck can use. Each returns an RGB ``uint8`` array.

* ``PiCamera`` — Pi Camera Module 3 / HQ Camera on the CSI port (target).
* ``Esp32Camera`` — the ESP32-CAM already on the eyepiece, via its ``/capture``.
* ``hemoscan_edge.sim.SimCamera`` — synthetic smear for tests and dry runs.

Exposure and white balance are fixed on purpose: automatic exposure changes
brightness between fields and breaks both the focus metric and the models.
"""

from __future__ import annotations

import io
import urllib.request
from typing import Protocol

import numpy as np
from PIL import Image


class Camera(Protocol):
    def capture(self) -> np.ndarray: ...


class Esp32Camera:
    """Stock ESP32-CAM web firmware: ``GET http://<ip>/capture`` returns a JPEG."""

    def __init__(self, base_url: str, timeout: float = 5.0) -> None:
        self.url = base_url.rstrip("/") + "/capture"
        self.timeout = timeout

    def capture(self) -> np.ndarray:
        with urllib.request.urlopen(self.url, timeout=self.timeout) as r:  # noqa: S310 - operator-configured LAN camera
            data = r.read()
        return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))


class PiCamera:
    """CSI camera through picamera2 with manual exposure, gain and colour gains."""

    def __init__(
        self,
        size: tuple[int, int] = (2028, 1520),
        exposure_us: int = 8000,
        gain: float = 1.0,
        colour_gains: tuple[float, float] = (1.6, 1.8),
    ) -> None:
        from picamera2 import Picamera2  # only on the Raspberry Pi

        self.cam = Picamera2()
        config = self.cam.create_still_configuration(main={"size": size, "format": "RGB888"})
        self.cam.configure(config)
        self.cam.set_controls({
            "AeEnable": False, "AwbEnable": False, "ExposureTime": int(exposure_us),
            "AnalogueGain": float(gain), "ColourGains": tuple(colour_gains),
        })
        self.cam.start()

    def capture(self) -> np.ndarray:
        frame = self.cam.capture_array("main")
        # picamera2's "RGB888" is BGR in memory order
        return np.ascontiguousarray(frame[..., ::-1])

    def close(self) -> None:
        self.cam.stop()
