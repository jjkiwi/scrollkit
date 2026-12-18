"""Suppress the papyrus fibre grid in a 2D image with an FFT notch.

Papyrus is two crossed layers of fibres, so a flattened segment is covered by near-horizontal and
near-vertical stripes; their energy sits on the two frequency axes. Ink strokes, especially diagonals
and curves, spread their energy over other directions and survive the notch.
"""
from __future__ import annotations

import numpy as np

MARGIN = 64            # px read around a tile so the filter has context and tiles do not seam
KEEP = 0.015           # cycles/px: slower variations (overall brightness) are never touched
ANGLE = np.deg2rad(3)  # angular half-width of the notch around each axis
MIN_WIDTH = 0.003      # cycles/px: notch width close to the origin


def _freqs(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    fy = np.fft.fftfreq(shape[0])[:, None]
    fx = np.fft.fftfreq(shape[1])[None, :]
    return fy, fx


def axes_gain(shape: tuple[int, int], strength: float, width_px: float | None = None,
              keep_radius_px: float | None = None) -> np.ndarray:
    """Gain in FFT layout: 1 everywhere except soft notches along both frequency axes."""
    s = float(np.clip(strength, 0, 100)) / 100.0
    if s == 0:
        return np.ones(shape, np.float32)
    fy, fx = _freqs(shape)
    r = np.hypot(fy, fx)
    on_y = np.exp(-0.5 * (fx / np.maximum(MIN_WIDTH, np.tan(ANGLE) * np.abs(fy))) ** 2)  # horizontal fibres
    on_x = np.exp(-0.5 * (fy / np.maximum(MIN_WIDTH, np.tan(ANGLE) * np.abs(fx))) ** 2)  # vertical fibres
    notch = np.maximum(on_y, on_x) * (r > KEEP)
    return (1.0 - s * notch).astype(np.float32)


def learned_gain(tile_power: np.ndarray, bg_power: np.ndarray, strength: float, floor: float = 0.15) -> np.ndarray:
    """Spectral subtraction: remove the share of each frequency that the background (between text lines) has."""
    s = float(np.clip(strength, 0, 100)) / 100.0
    with np.errstate(divide="ignore", invalid="ignore"):
        g = 1.0 - s * np.where(tile_power > 0, bg_power / tile_power, 0.0)
    g = np.clip(g, floor, 1.0)
    g.flat[0] = 1.0  # never touch the mean
    return g.astype(np.float32)


def power(img: np.ndarray) -> np.ndarray:
    a = img.astype(np.float32)
    return np.abs(np.fft.fft2(a - a.mean())) ** 2


def filter_image(img: np.ndarray, gain: np.ndarray) -> np.ndarray:
    if np.all(gain == 1):
        return img
    a = img.astype(np.float32)
    m = a.mean()
    out = np.real(np.fft.ifft2(np.fft.fft2(a - m) * gain)) + m
    return np.clip(np.round(out), 0, 255).astype(np.uint8)
