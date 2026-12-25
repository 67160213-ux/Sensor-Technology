"""Emotion labeling constants and self-report validation."""

from __future__ import annotations

from typing import Dict

POSITIVE = 1
NEGATIVE = 0
NEUTRAL = -1
UNKNOWN = -2

LABEL_NAMES: Dict[int, str] = {
    POSITIVE: "POSITIVE",
    NEGATIVE: "NEGATIVE",
    NEUTRAL: "NEUTRAL",
    UNKNOWN: "UNKNOWN",
}

LABEL_FOLDERS: Dict[int, str] = {
    POSITIVE: "positive",
    NEGATIVE: "negative",
    NEUTRAL: "neutral",
    UNKNOWN: "unknown",
}

POSITIVE_SELF_REPORTS = {"happy", "joyful", "satisfied", "relaxed", "excited", "positive"}
NEGATIVE_SELF_REPORTS = {"sad", "unhappy", "disappointed", "stressed", "uncomfortable", "negative"}


def parse_label(value: str | int) -> int:
    """Parse integer or string label into canonical integer constant."""
    if isinstance(value, int):
        if value in LABEL_NAMES:
            return value
        raise ValueError(f"Unsupported emotion label integer: {value}")

    norm = value.strip().lower()
    if norm in {"1", "positive", "pos"} or norm in POSITIVE_SELF_REPORTS:
        return POSITIVE
    if norm in {"0", "negative", "neg"} or norm in NEGATIVE_SELF_REPORTS:
        return NEGATIVE
    if norm in {"-1", "neutral", "exclude"}:
        return NEUTRAL
    if norm in {"-2", "unknown"}:
        return UNKNOWN
    raise ValueError(f"Unsupported emotion label string: {value}")


def is_binary_trainable_label(label: int) -> bool:
    """Only POSITIVE (1) and NEGATIVE (0) are used to train the binary classifier."""
    return label in (POSITIVE, NEGATIVE)
