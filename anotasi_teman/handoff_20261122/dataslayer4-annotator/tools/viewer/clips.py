"""Backwards-compatible re-export; clip discovery lives in tools/clips.py."""

from tools.clips import (  # noqa: F401
    ANGLES,
    CHEAT_BEHAVIORS,
    CONFUSABLE,
    NORMAL_BEHAVIORS,
    Clip,
    ClipIndex,
    TestIndex,
    TestSeq,
    behaviors_for,
)
