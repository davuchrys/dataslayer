"""Qt widgets: a frame view and a one-clip video pane."""

from __future__ import annotations

from PySide6.QtCore import QRect, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter
from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from .clips import Clip, behaviors_for
from .decode import ClipFrames, decode_image_sequence

CHEAT_COLOR = QColor(214, 74, 74)
NORMAL_COLOR = QColor(74, 160, 96)


class FrameView(QWidget):
    """Draws one RGB frame, letterboxed, with an optional overlay caption."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._image: QImage | None = None
        self._buffer: bytes | None = None  # QImage does not own its pixel data
        self._overlay = ""
        self.setMinimumSize(320, 180)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setAutoFillBackground(True)

    def set_frame(self, frame, overlay: str = "") -> None:
        height, width = frame.shape[:2]
        self._buffer = frame.tobytes()
        self._image = QImage(self._buffer, width, height, width * 3, QImage.Format.Format_RGB888)
        self._overlay = overlay
        self.update()

    def clear(self, message: str) -> None:
        self._image = None
        self._buffer = None
        self._overlay = message
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(16, 16, 18))
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        if self._image is not None:
            target = self._fit(self._image.width(), self._image.height())
            painter.drawImage(target, self._image)

        if self._overlay:
            painter.setPen(QColor(230, 230, 230))
            font = QFont()
            font.setPointSize(12)
            painter.setFont(font)
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self._overlay)
        painter.end()

    def _fit(self, image_w: int, image_h: int) -> QRect:
        if not image_w or not image_h:
            return self.rect()
        scale = min(self.width() / image_w, self.height() / image_h)
        w, h = int(image_w * scale), int(image_h * scale)
        return QRect((self.width() - w) // 2, (self.height() - h) // 2, w, h)


class VideoPane(QWidget):
    """One clip: selectors, frame view, and per-clip info line."""

    clipChanged = Signal(object)  # emits Clip | None

    def __init__(self, index, default_label: int, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._index = index
        self._frames: ClipFrames | None = None
        self._clip: Clip | None = None
        self._subject = index.subjects[0]
        self._angle = "front"

        self.caption = QLabel("no clip")
        self.caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
        font = self.caption.font()
        font.setBold(True)
        self.caption.setFont(font)

        self.class_combo = QComboBox()
        self.class_combo.addItem("normal (0)", 0)
        self.class_combo.addItem("cheat (1)", 1)
        self.class_combo.setCurrentIndex(1 if default_label else 0)

        self.behavior_combo = QComboBox()
        self._refresh_behaviors()

        self.view = FrameView()
        self.view.clear("loading...")

        self.info = QLabel("-")
        self.info.setWordWrap(True)
        mono = QFont("monospace")
        mono.setStyleHint(QFont.StyleHint.Monospace)
        self.info.setFont(mono)

        selects = QFormLayout()
        selects.setContentsMargins(0, 0, 0, 0)
        selects.addRow("class", self.class_combo)
        selects.addRow("behaviour", self.behavior_combo)

        controls = QHBoxLayout()
        controls.setContentsMargins(0, 0, 0, 0)
        controls.addWidget(QLabel("clip"))
        controls.addLayout(selects, 1)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.addWidget(self.caption)
        layout.addLayout(controls)
        layout.addWidget(self.view, 1)
        layout.addWidget(self.info)

        self.class_combo.currentIndexChanged.connect(self._refresh_behaviors)
        self.behavior_combo.currentIndexChanged.connect(self._emit_selection)

        line = QFrame()
        line.setFrameShape(QFrame.Shape.VLine)

    # -- selection ---------------------------------------------------------
    @property
    def label(self) -> int:
        return int(self.class_combo.currentData())

    @property
    def behavior(self) -> str:
        return str(self.behavior_combo.currentData())

    @property
    def clip(self) -> Clip | None:
        return self._clip

    @property
    def frames(self) -> ClipFrames | None:
        return self._frames

    @property
    def count(self) -> int:
        return self._frames.count if self._frames else 0

    @property
    def fps(self) -> float:
        return self._frames.fps if self._frames else 30.0

    def set_subject_angle(self, subject: int, angle: str) -> None:
        self._subject = subject
        self._angle = angle
        self._emit_selection()

    def select(self, label: int, behavior: str) -> None:
        """Programmatically pick a class+behaviour (used by the pair presets)."""
        self.class_combo.blockSignals(True)
        self.class_combo.setCurrentIndex(1 if label else 0)
        self.class_combo.blockSignals(False)
        self._refresh_behaviors()
        pos = self.behavior_combo.findData(behavior)
        if pos >= 0:
            self.behavior_combo.blockSignals(True)
            self.behavior_combo.setCurrentIndex(pos)
            self.behavior_combo.blockSignals(False)
        self._emit_selection()

    def _refresh_behaviors(self) -> None:
        current = self.behavior_combo.currentData()
        self.behavior_combo.blockSignals(True)
        self.behavior_combo.clear()
        for behavior in behaviors_for(int(self.class_combo.currentData())):
            self.behavior_combo.addItem(behavior, behavior)
        pos = self.behavior_combo.findData(current)
        if pos >= 0:
            self.behavior_combo.setCurrentIndex(pos)
        self.behavior_combo.blockSignals(False)

    def _emit_selection(self) -> None:
        clip = self._index.get(self._subject, self.label, self.behavior, self._angle)
        self.clipChanged.emit(clip)

    # -- display -----------------------------------------------------------
    def set_clip(self, clip: Clip | None) -> None:
        self._clip = clip
        self._frames = None
        if clip is None:
            self.caption.setText("clip not found")
            self.view.clear("no clip for this combination")
            self.info.setText("-")
            return
        self.caption.setText(clip.caption)
        self.caption.setStyleSheet(
            f"color: {'#d64a4a' if clip.label else '#4aa060'};"
        )
        self.caption.setToolTip(clip.tooltip)
        self.view.clear("decoding...")

    def set_frames(self, frames: ClipFrames | None) -> None:
        self._frames = frames
        if frames is None or self._clip is None:
            self.info.setText("-")
            return
        self.info.setText(
            f"{frames.width}x{frames.height}  frames={frames.count}  "
            f"fps={frames.fps:.2f}  {frames.duration:.2f}s"
        )

    def show_frame(self, index: int) -> None:
        if self._frames is None:
            return
        last = self._frames.count - 1
        index = max(0, min(index, last))
        self.view.set_frame(self._frames.frames[index], "END" if index == last else "")


class TestPane(QWidget):
    """One test sequence (30 jpgs) played back as a 1-second clip."""

    def __init__(self, test_index, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._test_index = test_index
        self._frames: ClipFrames | None = None

        self.combo = QComboBox()
        self.combo.setEditable(True)  # type to filter 1515 sequences
        self.combo.addItems(test_index.names)
        self.combo.currentTextChanged.connect(self.load)

        self.caption = QLabel("test sequence")
        self.caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
        font = self.caption.font()
        font.setBold(True)
        self.caption.setFont(font)

        self.view = FrameView()
        self.view.clear("no sequence")

        self.info = QLabel("-")
        mono = QFont("monospace")
        mono.setStyleHint(QFont.StyleHint.Monospace)
        self.info.setFont(mono)

        controls = QHBoxLayout()
        controls.setContentsMargins(0, 0, 0, 0)
        controls.addWidget(QLabel("sequence"))
        controls.addWidget(self.combo, 1)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.addWidget(self.caption)
        layout.addLayout(controls)
        layout.addWidget(self.view, 1)
        layout.addWidget(self.info)

        if test_index.names:
            self.load(test_index.names[0])

    @property
    def frames(self) -> ClipFrames | None:
        return self._frames

    @property
    def count(self) -> int:
        return self._frames.count if self._frames else 0

    @property
    def fps(self) -> float:
        return self._frames.fps if self._frames else 30.0

    def load(self, name: str) -> None:
        seq = self._test_index.get(name.strip())
        if seq is None:
            self._frames = None
            self.view.clear("sequence not found")
            self.info.setText("-")
            self.caption.setText("test sequence")
            return
        self._frames = decode_image_sequence(seq.path)
        self.caption.setText(f"TEST \u00b7 {seq.name}")
        self.info.setText(
            f"{self._frames.width}x{self._frames.height}  frames={self._frames.count}  "
            f"fps={self._frames.fps:.0f}  {self._frames.duration:.2f}s  ({seq.path})"
        )
        self.show_frame(0)

    def show_frame(self, index: int) -> None:
        if self._frames is None:
            return
        last = self._frames.count - 1
        index = max(0, min(index, last))
        self.view.set_frame(self._frames.frames[index], "END" if index == last else "")
