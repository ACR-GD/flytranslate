from __future__ import annotations

import json
import sys

from PyQt6.QtCore import QPoint, Qt, QRect
from PyQt6.QtGui import QColor, QKeyEvent, QMouseEvent, QPainter, QPen
from PyQt6.QtWidgets import QApplication, QLabel, QVBoxLayout, QWidget

from config import AppConfig


class CalibrationWindow(QWidget):
    def __init__(self, x: int, y: int, width: int, height: int, output_path: str):
        super().__init__()
        self.output_path = output_path
        self._drag_offset: QPoint | None = None
        self._resizing = False
        self._resize_margin = 18

        self.setWindowTitle("FlyTranslate Calibration")
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
        self.setWindowFlag(Qt.WindowType.FramelessWindowHint, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setGeometry(x, y, width, height)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self.info = QLabel(self._instructions())
        self.info.setStyleSheet(
            "QLabel { color: white; background-color: rgba(0, 0, 0, 160);"
            "padding: 8px; border-radius: 8px; font-size: 13px; }"
        )
        self.info.setWordWrap(True)

        layout = QVBoxLayout()
        layout.addWidget(self.info)
        layout.addStretch()
        layout.setContentsMargins(10, 10, 10, 10)
        self.setLayout(layout)
        self._refresh_info()

    def _instructions(self) -> str:
        return (
            "Drag to move | Resize: bottom-right handle | "
            "Arrow keys: nudge | Enter: save | Esc: quit without saving"
        )

    def _refresh_info(self) -> None:
        g = self.geometry()
        self.info.setText(
            f"{self._instructions()}\nRegion: x={g.x()} y={g.y()} w={g.width()} h={g.height()}"
        )

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor(30, 144, 255, 35))
        pen = QPen(QColor(30, 144, 255, 220), 3)
        painter.setPen(pen)
        painter.drawRect(self.rect().adjusted(1, 1, -2, -2))
        # Resize handle
        painter.fillRect(
            QRect(
                self.width() - self._resize_margin,
                self.height() - self._resize_margin,
                self._resize_margin - 2,
                self._resize_margin - 2,
            ),
            QColor(255, 255, 255, 180),
        )

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        local = event.position().toPoint()
        if local.x() >= self.width() - self._resize_margin and local.y() >= self.height() - self._resize_margin:
            self._resizing = True
        else:
            self._drag_offset = local

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._resizing:
            local = event.position().toPoint()
            self.resize(max(120, local.x()), max(80, local.y()))
            self._refresh_info()
            return
        if self._drag_offset is None:
            return
        self.move(event.globalPosition().toPoint() - self._drag_offset)
        self._refresh_info()

    def mouseReleaseEvent(self, _event: QMouseEvent) -> None:
        self._drag_offset = None
        self._resizing = False

    def keyPressEvent(self, event: QKeyEvent) -> None:
        g = self.geometry()
        step = 10
        key = event.key()
        if key == Qt.Key.Key_Left:
            self.move(g.x() - step, g.y())
        elif key == Qt.Key.Key_Right:
            self.move(g.x() + step, g.y())
        elif key == Qt.Key.Key_Up:
            self.move(g.x(), g.y() - step)
        elif key == Qt.Key.Key_Down:
            self.move(g.x(), g.y() + step)
        elif key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self._save_and_quit()
            return
        elif key == Qt.Key.Key_Escape:
            QApplication.instance().quit()
            return
        self._refresh_info()

    def _save_and_quit(self) -> None:
        g = self.geometry()
        payload = {"x": g.x(), "y": g.y(), "width": g.width(), "height": g.height()}
        with open(self.output_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=True, indent=2)
        print(f"Capture region saved to {self.output_path}: {payload}")
        QApplication.instance().quit()


def main() -> None:
    cfg = AppConfig()
    x, y, w, h = cfg.get_capture_region()
    output_path = str(cfg.resolve_capture_region_path())

    app = QApplication(sys.argv)
    win = CalibrationWindow(x, y, w, h, output_path)
    win.show()
    win.activateWindow()
    win.raise_()
    app.exec()


if __name__ == "__main__":
    main()

