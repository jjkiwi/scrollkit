"""Suppress the papyrus fibre grid in a 2D image with an FFT notch.

Papyrus is two crossed layers of fibres, so a flattened segment is covered by near-horizontal and
near-vertical stripes; their energy sits on the two frequency axes. Ink strokes, especially diagonals
and curves, spread their energy over other directions and survive the notch.
"""
from __future__ import annotations

import numpy as np

MARGIN = 128           # px read around a tile so the filter has context and tiles do not seam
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


def taper(n: int, margin: int) -> np.ndarray:
    """1-D Tukey window: 1 over the centre, cosine fade to 0 across `margin` px at both ends.
    Tapering the window before the FFT removes the wrap-around edge that otherwise leaks into tiles."""
    t = np.ones(n, np.float32)
    ramp = 0.5 - 0.5 * np.cos(np.pi * (np.arange(margin) + 0.5) / margin)
    t[:margin] = ramp
    t[n - margin:] = ramp[::-1]
    return t


def filter_window(src: np.ndarray, gain: np.ndarray, margin: int) -> np.ndarray:
    """Filter a tile window (tile + margin on every side) with a tapered FFT; returns the full window."""
    if np.all(gain == 1):
        return src
    a = src.astype(np.float32)
    m = a.mean()
    w = taper(a.shape[0], margin)[:, None] * taper(a.shape[1], margin)[None, :]
    out = np.real(np.fft.ifft2(np.fft.fft2((a - m) * w) * gain)) + m
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


AXES_LEN = 95   # px; the spatial kernel reaches 2 * 47 px, inside MARGIN, so tiles match one big render exactly


def _box(a: np.ndarray, n: int, axis: int) -> np.ndarray:
    r = n // 2
    pad = [(0, 0), (0, 0)]
    pad[axis] = (r + 1, r)
    c = np.cumsum(np.pad(a, pad, mode="reflect"), axis=axis)
    hi = np.take(c, np.arange(n, n + a.shape[axis]), axis=axis)
    lo = np.take(c, np.arange(0, a.shape[axis]), axis=axis)
    return (hi - lo) / n


def axes_filter(img: np.ndarray, strength: float, length: int = AXES_LEN) -> np.ndarray:
    """Spatial fibre filter: the horizontal fibre component is what survives a long horizontal average but not
    a square one (and likewise vertically); subtract both. Finite kernel, so no tile seams."""
    s = float(np.clip(strength, 0, 100)) / 100.0
    if s == 0:
        return img
    a = img.astype(np.float64)   # float64: running sums must not lose precision on large windows
    bx, by = _box(a, length, 1), _box(a, length, 0)
    bxy = _box(bx, length, 0)
    out = a - s * (bx + by - 2 * bxy)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)
