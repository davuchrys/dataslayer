"""Manual interval annotator for the cheat actions in the train clips.

Why this exists: FAQ 36.1-36.3 and 44.1-44.3 say a test sequence is labelled by the
behaviour *visible in its 30 frames* - neutral writing inside a cheat video is labelled
normal - and sequences are cut from the whole video. So the training target for a
1-second window is "does this window show the behaviour", not "which folder was this
video in". FAQ 14.2 explicitly permits annotating action start/end manually and using
that only to pick the right 1-second segment, keeping the original label.

FAQ 45: the annotation must be **manual** - no model or VLM may propose the labels.
This tool therefore only records what a human marks.

Usage::

    uv run python -m tools.annotator
    uv run python -m tools.annotator --clips cheat     # default
    uv run python -m tools.annotator --clips all

Keys
----
    space        play / pause            ← / →      step one frame
    shift+←/→    step one second         home/end   first / last frame
    [            mark interval start     ]          mark interval end
    backspace    delete last interval    n / p      next / previous clip
    return       save and go to the next unannotated clip

Intervals are stored as half-open frame ranges ``[start, end)`` in
``annotations/cheat_intervals.json``, which is tracked by git so the manual work is
never lost.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PySide6.QtCore import QThread, QTimer, Qt, Signal
from PySide6.QtGui import QFont, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMainWindow,
    QPushButton,
    QSlider,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from tools.clips import Clip, ClipIndex
from tools.viewer.decode import ClipFrames, decode
from tools.viewer.widgets import FrameView

ANNOTATIONS = Path("annotations/cheat_intervals.json")
SPEEDS = (("0.25x", 0.25), ("0.5x", 0.5), ("1x", 1.0), ("2x", 2.0), ("4x", 4.0))


class AnnotationStore:
    """clip_id -> {"fps": float, "n_frames": int, "intervals": [[start, end), ...]}"""

    def __init__(self, path: Path | str = ANNOTATIONS) -> None:
        self.path = Path(path)
        self.data: dict[str, dict] = {}
        if self.path.exists():
            self.data = json.loads(self.path.read_text())

    def get(self, clip_id: str) -> list[list[int]]:
        return self.data.get(clip_id, {}).get("intervals", [])

    def set(self, clip_id: str, fps: float, n_frames: int, intervals: list[list[int]]) -> None:
        if intervals:
            self.data[clip_id] = {
                "fps": round(float(fps), 3),
                "n_frames": int(n_frames),
                "intervals": sorted([int(a), int(b)] for a, b in intervals),
            }
        else:
            self.data.pop(clip_id, None)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(dict(sorted(self.data.items())), indent=1))


class AspectBox(QWidget):
    """Centres a 16:9 child inside whatever space the layout gives it."""

    def __init__(self, child: QWidget, aspect: float = 16 / 9, parent=None) -> None:
        super().__init__(parent)
        self._child = child
        self._aspect = aspect
        child.setParent(self)
        self.setMinimumSize(320, 180)

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        width = self.width()
        height = int(round(width / self._aspect))
        if height > self.height():
            height = self.height()
            width = int(round(height * self._aspect))
        x = (self.width() - width) // 2
        y = (self.height() - height) // 2
        self._child.setGeometry(x, y, width, height)
        super().resizeEvent(event)


def sort_clips(clips: list[Clip], mode: str) -> list[Clip]:
    """Order the working list.

    ``subject``  - finish one subject before the next (default).
    ``behaviour``- sweep every subject for one action+angle, then move on, which keeps
                   the definition of a boundary fresh instead of switching behaviour
                   every clip.
    """
    if mode == "behaviour":
        return sorted(clips, key=lambda c: (c.behavior, c.angle, c.subject))
    return sorted(clips, key=lambda c: (c.subject, c.angle, c.behavior))


def group_label(clip: Clip, mode: str) -> str:
    return (f"{clip.behavior} / {clip.angle}" if mode == "behaviour"
            else f"subject_{clip.subject:02d}")


class ClipLoader(QThread):
    loaded = Signal(int, object)
    failed = Signal(int, str)

    def __init__(self, token: int, clip: Clip, width: int, parent=None) -> None:
        super().__init__(parent)
        self._token, self._clip, self._width = token, clip, width

    def run(self) -> None:
        try:
            self.loaded.emit(self._token, decode(self._clip.path, self._width))
        except Exception as exc:
            self.failed.emit(self._token, f"{type(exc).__name__}: {exc}")


class AnnotatorWindow(QMainWindow):
    def __init__(self, index: ClipIndex, store: AnnotationStore, clips: list[Clip],
                 width: int = 640, group: str = "subject") -> None:
        super().__init__()
        self.setWindowTitle("Data Slayer 4.0 - cheat interval annotator")
        self.resize(1280, 800)
        self.setMinimumSize(1000, 640)

        self._index = index
        self._store = store
        self._group = group
        self._clips = sort_clips(clips, group)
        self._pos = 0
        self._frames: ClipFrames | None = None
        self._frame = 0
        self._pending_start: int | None = None
        self._intervals: list[list[int]] = []
        self._playing = False
        self._width = width
        self._token = 0
        self._loader: ClipLoader | None = None

        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.timeout.connect(self._tick)

        self.caption = QLabel("-")
        bold = self.caption.font()
        bold.setBold(True)
        self.caption.setFont(bold)
        self.caption.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.view = FrameView()
        self.view.clear("loading...")

        mono = QFont("monospace")
        mono.setStyleHint(QFont.StyleHint.Monospace)

        self.time_label = QLabel("frame -/-  0.00s")
        self.time_label.setFont(mono)

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.sliderMoved.connect(self.seek)

        self.interval_list = QListWidget()
        self.interval_list.setFont(mono)
        self.interval_list.setMinimumWidth(280)

        self.hint = QLabel("no intervals yet - press [ then ]")
        self.hint.setWordWrap(True)

        self.progress_label = QLabel("-")
        self.progress_label.setFont(mono)

        self.speed_combo = QComboBox()
        for name, value in SPEEDS:
            self.speed_combo.addItem(name, value)
        self.speed_combo.setCurrentIndex(2)
        self.speed_combo.currentIndexChanged.connect(lambda _=0: self._restart_timer())

        self.autoplay_next = QCheckBox("autoplay next clip")
        self.autoplay_next.setChecked(True)

        self.order_combo = QComboBox()
        self.order_combo.addItem("order: subject", "subject")
        self.order_combo.addItem("order: behaviour", "behaviour")
        self.order_combo.setCurrentIndex(1 if group == "behaviour" else 0)
        self.order_combo.currentIndexChanged.connect(self._on_order_changed)

        self.jump_combo = QComboBox()
        self.jump_combo.setMinimumWidth(190)
        self.jump_combo.currentIndexChanged.connect(self._on_jump)

        transport = QHBoxLayout()
        transport.addWidget(self._button("play", self.toggle_play, 70))
        transport.addWidget(self._button("\u23ee", lambda: self.seek(0), 34))
        transport.addWidget(self._button("\u25c0", lambda: self.step(-1), 34))
        transport.addWidget(self._button("\u25b6", lambda: self.step(1), 34))
        transport.addWidget(self._button("\u23ed", lambda: self.seek(self._last()), 34))
        transport.addWidget(self.slider, 1)
        transport.addWidget(self.time_label)
        transport.addWidget(QLabel("speed"))
        transport.addWidget(self.speed_combo)

        marking = QHBoxLayout()
        marking.addWidget(self._button("mark start  [", self.mark_start, 120))
        marking.addWidget(self._button("mark end  ]", self.mark_end, 120))
        marking.addWidget(self._button("delete  backspace", self.delete_last, 150))
        marking.addWidget(self.progress_label, 1)
        marking.addWidget(self.autoplay_next)

        navigation = QHBoxLayout()
        navigation.addWidget(self._button("previous  p", self.previous_clip, 110))
        navigation.addWidget(self._button("next  n", self.next_clip, 110))
        navigation.addWidget(self._button("save + next  return", self.save_and_next, 160))
        navigation.addStretch(1)
        navigation.addWidget(QLabel("jump to"))
        navigation.addWidget(self.jump_combo)
        navigation.addWidget(self.order_combo)

        side = QGroupBox("intervals for this clip")
        side_layout = QVBoxLayout(side)
        side_layout.addWidget(self.interval_list, 1)
        side_layout.addWidget(self.hint)

        video = AspectBox(self.view)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(video)
        splitter.addWidget(side)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        splitter.setSizes([940, 320])

        central = QWidget()
        layout = QVBoxLayout(central)
        layout.addWidget(self.caption)
        layout.addWidget(splitter, 1)
        layout.addLayout(transport)
        layout.addLayout(marking)
        layout.addLayout(navigation)
        self.setCentralWidget(central)

        self.status = self.statusBar()
        self.status.showMessage("space play  [ ] mark  backspace undo  n/p clip  return save+next")

        for key, slot in (
            ("Space", self.toggle_play),
            ("Left", lambda: self.step(-1)),
            ("Right", lambda: self.step(1)),
            ("Shift+Left", lambda: self.step(-30)),
            ("Shift+Right", lambda: self.step(30)),
            ("Home", lambda: self.seek(0)),
            ("End", lambda: self.seek(self._last())),
            ("[", self.mark_start),
            ("]", self.mark_end),
            ("Backspace", self.delete_last),
            ("N", self.next_clip),
            ("P", self.previous_clip),
            ("Return", self.save_and_next),
        ):
            QShortcut(QKeySequence(key), self, slot)

        self._refresh_jump_combo()
        self.load_clip(0)

    # -- helpers -----------------------------------------------------------
    def _button(self, text: str, slot, width: int) -> QPushButton:
        button = QPushButton(text)
        button.setFixedWidth(width)
        button.clicked.connect(slot)
        return button

    @property
    def clip(self) -> Clip:
        return self._clips[self._pos]

    def _clip_id(self, clip: Clip | None = None) -> str:
        c = clip or self.clip
        return f"{c.subject:02d}_{c.angle}_{c.behavior}"

    def _last(self) -> int:
        return max(0, (self._frames.count if self._frames else 1) - 1)

    def _fps(self) -> float:
        return self._frames.fps if self._frames else 30.0

    # -- clip loading ------------------------------------------------------
    def load_clip(self, pos: int) -> None:
        self.pause()
        self._pos = max(0, min(pos, len(self._clips) - 1))
        clip = self.clip
        clip_id = self._clip_id()
        self._intervals = [list(iv) for iv in self._store.get(clip_id)]
        self._pending_start = None
        self._frames = None
        self._frame = 0
        self.caption.setText(
            f"{clip.caption}   [{self._pos + 1}/{len(self._clips)}]   "
            f"{group_label(clip, self._group)}   {clip_id}"
        )
        self.view.clear("decoding...")
        self._refresh_intervals()
        self._update_progress()
        if hasattr(self, "jump_combo"):
            self._sync_jump_combo(clip_id)

        self._token += 1
        self._loader = ClipLoader(self._token, clip, self._width, self)
        self._loader.loaded.connect(self._on_loaded)
        self._loader.failed.connect(self._on_failed)
        self._loader.finished.connect(self._loader.deleteLater)
        self._loader.start()

    def _on_loaded(self, token: int, frames: ClipFrames) -> None:
        if token != self._token:
            return
        self._frames = frames
        self.slider.blockSignals(True)
        self.slider.setRange(0, self._last())
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self._render()
        if self.autoplay_next.isChecked():
            self.play()

    def _on_failed(self, token: int, message: str) -> None:
        if token == self._token:
            self.view.clear(f"decode failed\n{message}")
            self.status.showMessage(f"decode failed: {message}", 8000)

    def _save_current(self) -> None:
        if self._frames is not None:
            self._store.set(self._clip_id(), self._fps(), self._frames.count, self._intervals)

    # -- navigation --------------------------------------------------------
    def _refresh_jump_combo(self, keep: str | None = None) -> None:
        """Offer the groups of the active ordering: subjects, or behaviours."""
        self.jump_combo.blockSignals(True)
        self.jump_combo.clear()
        if self._group == "behaviour":
            for behaviour in sorted({c.behavior for c in self._clips}):
                self.jump_combo.addItem(behaviour, behaviour)
        else:
            for subject in sorted({c.subject for c in self._clips}):
                self.jump_combo.addItem(f"subject_{subject:02d}", subject)
        self._sync_jump_combo(keep)
        self.jump_combo.blockSignals(False)

    def _sync_jump_combo(self, clip_id: str | None = None) -> None:
        """Point the combo at whatever clip is loaded, without triggering a jump."""
        clip = next((c for c in self._clips if self._clip_id(c) == clip_id), None) if clip_id else self.clip
        if clip is None:
            return
        key = clip.behavior if self._group == "behaviour" else clip.subject
        position = self.jump_combo.findData(key)
        if position >= 0:
            self.jump_combo.blockSignals(True)
            self.jump_combo.setCurrentIndex(position)
            self.jump_combo.blockSignals(False)

    def _on_jump(self, _index: int) -> None:
        value = self.jump_combo.currentData()
        if value is None:
            return
        for position, clip in enumerate(self._clips):
            match = clip.behavior == value if self._group == "behaviour" else clip.subject == value
            if match:
                if position != self._pos:
                    self.load_clip(position)
                    self.status.showMessage(f"jumped to {self._clip_id()}", 4000)
                return

    def _on_order_changed(self, _index: int) -> None:
        mode = str(self.order_combo.currentData())
        if mode == self._group:
            return
        current = self.clip
        self._save_current()
        self._store.save()
        self._group = mode
        self._clips = sort_clips(self._clips, mode)
        position = next((i for i, c in enumerate(self._clips) if self._clip_id(c) == self._clip_id(current)), 0)
        self._refresh_jump_combo(self._clip_id(current))
        self.load_clip(position)
        self.status.showMessage(f"ordered by {mode} - still on {self._clip_id(current)}", 4000)

    def next_clip(self) -> None:
        if self._pos + 1 < len(self._clips):
            self.load_clip(self._pos + 1)

    def previous_clip(self) -> None:
        self.load_clip(self._pos - 1)

    def save_and_next(self) -> None:
        self._save_current()
        self._store.save()
        self._update_progress()
        for offset in range(1, len(self._clips)):
            pos = (self._pos + offset) % len(self._clips)
            if not self._store.get(self._clip_id(self._clips[pos])):
                self.load_clip(pos)
                self.status.showMessage(f"saved - jumped to next unannotated clip ({pos + 1})", 4000)
                return
        self.status.showMessage("saved - every clip in this list now has an interval", 5000)

    def _update_progress(self) -> None:
        done = sum(1 for c in self._clips if self._store.get(self._clip_id(c)))
        self.progress_label.setText(f"annotated {done}/{len(self._clips)}")

    # -- marking -----------------------------------------------------------
    def mark_start(self) -> None:
        self._pending_start = self._frame
        self._render()
        self.hint.setText(f"start marked at frame {self._frame} - press ] to close it")
        self.status.showMessage(f"start marked at frame {self._frame} ({self._frame / self._fps():.2f}s)", 4000)

    def mark_end(self) -> None:
        if self._frames is None:
            return
        start = self._pending_start if self._pending_start is not None else self._frame
        lo, hi = sorted((start, self._frame))
        if hi - lo < 2:
            self.status.showMessage("interval must span at least 2 frames", 4000)
            return
        self._intervals.append([lo, hi + 1])  # half-open, inclusive end frame
        self._intervals.sort()
        self._pending_start = None
        self._save_current()
        self._store.save()
        self._refresh_intervals()
        self._update_progress()
        if hasattr(self, "jump_combo"):
            self._sync_jump_combo()   # no clip_id here: sync to the loaded clip
        self._render()
        self.status.showMessage(
            f"interval {lo}-{hi} kept ({(hi - lo + 1) / self._fps():.2f}s)", 4000
        )

    def delete_last(self) -> None:
        if self._pending_start is not None:
            self._pending_start = None
        elif self._intervals:
            self._intervals.pop()
        else:
            self.status.showMessage("nothing to delete", 3000)
            return
        self._save_current()
        self._store.save()
        self._refresh_intervals()
        self._update_progress()
        if hasattr(self, "jump_combo"):
            self._sync_jump_combo()   # no clip_id here: sync to the loaded clip
        self._render()

    def _refresh_intervals(self) -> None:
        self.hint.setText(
            "no intervals yet - press [ then ]"
            if not self._intervals else f"{len(self._intervals)} interval(s) marked"
        )
        self.interval_list.clear()
        fps = self._fps()
        for start, end in self._intervals:
            self.interval_list.addItem(
                f"{start:4d} - {end - 1:4d}   {start / fps:6.2f}s - {(end - 1) / fps:6.2f}s"
            )

    # -- playback ----------------------------------------------------------
    def _render(self) -> None:
        if self._frames is None:
            return
        self._frame = max(0, min(self._frame, self._last()))
        overlay = ""
        for start, end in self._intervals:
            if start <= self._frame < end:
                overlay = "CHEAT INTERVAL"
                break
        if self._pending_start is not None and self._frame == self._pending_start:
            overlay = "start"
        self.view.set_frame(self._frames.frames[self._frame], overlay)
        self.time_label.setText(
            f"frame {self._frame + 1}/{self._frames.count}  {self._frame / self._fps():.2f}s"
        )
        self.slider.blockSignals(True)
        self.slider.setValue(self._frame)
        self.slider.blockSignals(False)

    def seek(self, frame: int) -> None:
        self._frame = max(0, min(int(frame), self._last()))
        self._render()

    def step(self, delta: int) -> None:
        self.pause()
        self.seek(self._frame + delta)

    def toggle_play(self) -> None:
        self.pause() if self._playing else self.play()

    def play(self) -> None:
        if self._frames is None:
            return
        self._playing = True
        self._restart_timer()

    def pause(self) -> None:
        self._playing = False
        self.timer.stop()

    def _restart_timer(self) -> None:
        interval = 1000.0 / (self._fps() * float(self.speed_combo.currentData()))
        self.timer.start(max(4, int(round(interval))))

    def _tick(self) -> None:
        if self._frame >= self._last():
            self.pause()
            return
        self._frame += 1
        self._render()

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        self.pause()
        self._save_current()
        self._store.save()
        if self._loader is not None:
            self._loader.wait(5000)
        super().closeEvent(event)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tools.annotator", description=__doc__,
                                    formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path,
                        default=Path(__file__).resolve().parents[1] / "data" / "raw" / "train")
    parser.add_argument("--annotations", type=Path, default=ANNOTATIONS)
    parser.add_argument("--clips", choices=("cheat", "all"), default="cheat",
                        help="which clips to walk through (default: the 208 cheat clips)")
    parser.add_argument("--width", type=int, default=640, help="decode width (default 640)")
    parser.add_argument("--group", choices=("subject", "behaviour"), default="subject",
                        help="ordering: finish a subject, or sweep all subjects for one action")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        index = ClipIndex(args.data)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    clips = [c for c in index.clips if args.clips == "all" or c.label == 1]

    app = QApplication(sys.argv[:1])
    window = AnnotatorWindow(index, AnnotationStore(args.annotations), clips,
                             width=args.width, group=args.group)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
