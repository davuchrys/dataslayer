"""Clip discovery for the Data Slayer 4.0 train set.

The on-disk tree (``data/raw/train/{normal,cheat}/subject_<N>/<angle>_<Behavior>.MOV``)
is the single source of truth for label, angle and behaviour. Nothing here writes
to ``data/`` - see AGENTS.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ANGLES: tuple[str, ...] = ("front", "side")

NORMAL_BEHAVIORS: tuple[str, ...] = (
    "Writing_Answers",
    "Thinking",
    "Looking_Around",
    "Checking_Smartwatch",
)
CHEAT_BEHAVIORS: tuple[str, ...] = (
    "Looking_Under_the_Desk",
    "Reading_Hidden_Notes",
    "Repeated_Peeking",
    "Using_Smartwatch",
)

# Cheat behaviour -> the normal behaviour it is easiest to confuse it with.
# Sourced from the description in Overview.md ("menoleh karena berpikir ...",
# "mengecek waktu melalui smartwatch ...").
CONFUSABLE: dict[str, str] = {
    "Using_Smartwatch": "Checking_Smartwatch",
    "Repeated_Peeking": "Looking_Around",
    "Looking_Under_the_Desk": "Writing_Answers",
    "Reading_Hidden_Notes": "Writing_Answers",
}


def behaviors_for(label: int) -> tuple[str, ...]:
    return CHEAT_BEHAVIORS if label else NORMAL_BEHAVIORS


@dataclass(frozen=True)
class Clip:
    path: Path
    subject: int
    angle: str
    behavior: str
    label: int  # 0 = normal, 1 = cheat (from the class directory)

    @property
    def subject_name(self) -> str:
        return f"subject_{self.subject}"

    @property
    def clip_id(self) -> str:
        """Cache key for this clip: ``<NN>_<angle>_<Behavior>``, zero-padded subject."""
        return f"{self.subject:02d}_{self.angle}_{self.behavior}"

    @property
    def class_name(self) -> str:
        return "cheat" if self.label else "normal"

    @property
    def caption(self) -> str:
        return f"{self.class_name.upper()} \u00b7 {self.behavior} \u00b7 {self.angle}"

    @property
    def tooltip(self) -> str:
        return f"{self.path}\nlabel={self.label} subject={self.subject} angle={self.angle}"


class ClipIndex:
    """Read-only lookup over the provided train clips."""

    def __init__(self, train_root: Path | str) -> None:
        self.train_root = Path(train_root)
        self._by_key: dict[tuple[int, int, str, str], Clip] = {}
        self._scan()

    def _scan(self) -> None:
        for label, class_name in ((0, "normal"), (1, "cheat")):
            for path in sorted((self.train_root / class_name).glob("subject_*/*.MOV")):
                stem = path.stem
                angle, _, behavior = stem.partition("_")
                if angle not in ANGLES or not behavior:
                    continue
                try:
                    subject = int(path.parent.name.split("_", 1)[1])
                except (IndexError, ValueError):
                    continue
                clip = Clip(path=path, subject=subject, angle=angle, behavior=behavior, label=label)
                self._by_key[(subject, label, behavior, angle)] = clip
        if not self._by_key:
            raise FileNotFoundError(
                f"no clips found under {self.train_root}/{{normal,cheat}}/subject_*/ - "
                "pass --data pointing at data/raw/train"
            )

    @property
    def clips(self) -> list[Clip]:
        return list(self._by_key.values())

    @property
    def subjects(self) -> list[int]:
        return sorted({c.subject for c in self._by_key.values()})

    def get(self, subject: int, label: int, behavior: str | None = None, angle: str = "front") -> Clip | None:
        behaviors = behaviors_for(label)
        candidates = [behavior] if behavior in behaviors else behaviors
        for b in candidates:
            clip = self._by_key.get((subject, label, b, angle))
            if clip is not None:
                return clip
        return None


@dataclass(frozen=True)
class TestSeq:
    path: Path

    @property
    def name(self) -> str:
        return self.path.name


class TestIndex:
    """Read-only lookup over the provided test sequences."""

    def __init__(self, test_root: Path | str) -> None:
        self.test_root = Path(test_root)
        self.sequences = sorted(p for p in self.test_root.iterdir() if p.is_dir()) if self.test_root.is_dir() else []

    @property
    def names(self) -> list[str]:
        return [p.name for p in self.sequences]

    def get(self, name: str) -> TestSeq | None:
        for path in self.sequences:
            if path.name == name:
                return TestSeq(path)
        return None
