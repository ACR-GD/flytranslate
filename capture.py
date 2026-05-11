from __future__ import annotations

from dataclasses import dataclass
import sys

import mss
from PIL import Image


def resolve_mss_scale(config_value: float) -> float:
    """
    Qt geometry / calibration uses logical points on macOS Retina; mss.grab() expects physical pixels.
    config_value: use as-is if > 0; 0 = on macOS use primary screen devicePixelRatio(), else 1.0.
    """
    if config_value and config_value > 0:
        return float(config_value)
    if sys.platform != "darwin":
        return 1.0
    try:
        from PyQt6.QtGui import QGuiApplication

        qa = QGuiApplication.instance()
        if qa is None:
            return 1.0
        scr = qa.primaryScreen()
        return float(scr.devicePixelRatio()) if scr else 1.0
    except Exception:
        return 1.0


def capture_looks_like_privacy_blackout(image: Image.Image) -> bool:
    """
    When Screen Recording is denied, macOS often returns a flat black (or nearly black) buffer.
    Real game UI usually has more contrast even on dark backgrounds.
    """
    gray = image.convert("L").resize((48, 48), Image.Resampling.BILINEAR)
    px = list(gray.getdata())
    if not px:
        return True
    n = len(px)
    mean = sum(px) / n
    if mean > 22.0:
        return False
    var = sum((x - mean) ** 2 for x in px) / n
    return var < 12.0


@dataclass(frozen=True)
class CaptureRegion:
    x: int
    y: int
    width: int
    height: int


class ScreenCapturer:
    def __init__(self, region: CaptureRegion, mss_scale: float = 1.0):
        self.region = region
        self.mss_scale = float(mss_scale) if mss_scale and mss_scale > 0 else 1.0
        self._sct = mss.mss()

    def grab(self) -> Image.Image:
        s = self.mss_scale
        monitor = {
            "left": int(round(self.region.x * s)),
            "top": int(round(self.region.y * s)),
            "width": max(1, int(round(self.region.width * s))),
            "height": max(1, int(round(self.region.height * s))),
        }
        shot = self._sct.grab(monitor)
        return Image.frombytes("RGB", shot.size, shot.rgb)

