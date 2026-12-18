"""Combine all published ink predictions of a segment: agreement, dispute and mean maps."""
from __future__ import annotations

import numpy as np

from .predictions import INK_RGB

DISPUTE_RGB = (255, 0, 200)
VIRTUAL = ("@agree", "@dispute", "@mean", "@lines")


def stack(overlays, level: int, ty: int, tx: int) -> np.ndarray:
    return np.stack([ov.tile(level, ty, tx) for ov in overlays])


def mean_map(s: np.ndarray) -> np.ndarray:
    return np.round(s.astype(np.float32).mean(axis=0)).astype(np.uint8)


def _votes(s: np.ndarray, threshold: int) -> tuple[np.ndarray, int]:
    return (s >= threshold).sum(axis=0), s.shape[0]


def agreement_rgba(s: np.ndarray, threshold: int = 128) -> np.ndarray:
    v, n = _votes(s, threshold)
    rgba = np.zeros(s.shape[1:] + (4,), np.uint8)
    on = v > 0
    rgba[on, 0], rgba[on, 1], rgba[on, 2] = INK_RGB
    rgba[..., 3] = np.round(255.0 * v / n).astype(np.uint8)
    return rgba


def dispute_rgba(s: np.ndarray, threshold: int = 128) -> np.ndarray:
    v, n = _votes(s, threshold)
    rgba = np.zeros(s.shape[1:] + (4,), np.uint8)
    split = (v > 0) & (v < n)
    rgba[split, 0], rgba[split, 1], rgba[split, 2] = DISPUTE_RGB
    even = 1.0 - np.abs(2.0 * v / n - 1.0)
    rgba[..., 3] = np.where(split, np.round(255.0 * np.maximum(even, 0.3)), 0).astype(np.uint8)
    return rgba


def mean_rgba(s: np.ndarray, threshold: int = 128) -> np.ndarray:
    from .predictions import colorize
    return colorize(mean_map(s), threshold)
