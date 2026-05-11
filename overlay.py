from __future__ import annotations

import sys

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QCloseEvent
from PyQt6.QtWidgets import QApplication, QLabel, QWidget, QVBoxLayout


class OverlayWindow(QWidget):
    text_updated = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("FlyTranslate Overlay")
        self.setWindowFlag(Qt.WindowType.FramelessWindowHint, True)
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        # Closing the overlay quits the app (no stray worker-only process).
        self.setAttribute(Qt.WidgetAttribute.WA_QuitOnClose, True)

        self.label = QLabel("")
        self.label.setWordWrap(True)
        self.label.setStyleSheet(
            "QLabel { color: white; background-color: rgba(0, 0, 0, 160); "
            "padding: 10px; border-radius: 8px; font-size: 18px; }"
        )

        layout = QVBoxLayout()
        layout.addWidget(self.label)
        layout.setContentsMargins(12, 12, 12, 12)
        self.setLayout(layout)
        self.resize(900, 220)
        self.move(100, 420)
        self.text_updated.connect(self._apply_text)

    def set_text(self, text: str) -> None:
        self.text_updated.emit(text)

    def _apply_text(self, text: str) -> None:
        self.label.setText(text)

    def closeEvent(self, event: QCloseEvent) -> None:
        app = QApplication.instance()
        if app is not None:
            app.quit()
        event.accept()

    def place_away_from_capture(self, x: int, y: int, width: int, height: int) -> None:
        """
        Positionne l'overlay hors de la zone OCR pour eviter l'auto-capture.
        Priorite: en dessous de la capture, sinon au-dessus.
        """
        app = QApplication.instance()
        if app is None:
            return
        screen = app.primaryScreen()
        if screen is None:
            return

        area = screen.availableGeometry()
        margin = 16
        overlay_w = min(self.width(), max(360, area.width() - 2 * margin))
        overlay_h = self.height()
        target_x = max(area.left() + margin, min(x, area.right() - overlay_w - margin))

        below_y = y + height + margin
        above_y = y - overlay_h - margin

        if below_y + overlay_h <= area.bottom() - margin:
            target_y = max(area.top() + margin, below_y)
        elif above_y >= area.top() + margin:
            target_y = above_y
        else:
            target_y = max(area.top() + margin, min(y, area.bottom() - overlay_h - margin))

        self.resize(overlay_w, overlay_h)
        self.move(target_x, target_y)


def ensure_qt_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(True)
    return app

