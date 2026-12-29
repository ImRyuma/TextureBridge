"""Composites Painter's layers the way Painter does, in numpy."""

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

CORES = os.cpu_count() or 1  # large processors count each core twice, which makes nothing faster here
THREADS = min(CORES, max(8, CORES // 2))
BAND = 1 << 18  # values computed at once, which fit in the cache of a processor


def is_uniform(part):
    first = part[0, 0]
    if not (part[::64, ::64] == first).all():
        return False
    with ThreadPoolExecutor(THREADS) as pool:
        return all(pool.map(lambda start: (part[start : start + 256] == first).all(), range(0, len(part), 256)))


def by_bands(function, *images):
    """function(*images) for a function that works pixel by pixel, in several threads; an image of one row is the same for all."""
    if min(image.ndim for image in images) < 2:
        return function(*images)
    height = max(len(image) for image in images)
    step = max(BAND * height // max(image.size for image in images), 2)
    if height <= step:
        return function(*images)

    def compute(start):
        return function(*(image if len(image) == 1 else image[start : start + step] for image in images))

    first = compute(0)
    whole = [np.empty((height, *part.shape[1:]), part.dtype) if len(part) > 1 else part for part in (first if isinstance(first, tuple) else (first,))]

    def put(start, found):
        for image, part in zip(whole, found if isinstance(found, tuple) else (found,)):
            if len(image) > 1:
                image[start : start + step] = part

    put(0, first)
    with ThreadPoolExecutor(THREADS) as pool:
        list(pool.map(lambda start: put(start, compute(start)), range(step, height, step)))
    return tuple(whole) if isinstance(first, tuple) else whole[0]


def linear_to_srgb(v):
    return np.where(v <= 0.0031308, v * 12.92, 1.055 * np.maximum(v, 0.0031308) ** (1 / 2.4) - 0.055)


def unpack(normal):
    return normal * 2 - 1


def pack(normal):
    return normal / np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-6) * 0.5 + 0.5


def oriented(base, detail):
    """Reoriented normal mapping."""
    t = unpack(base) + np.array([0, 0, 1], np.float32)
    u = unpack(detail) * np.array([-1, -1, 1], np.float32)
    return pack(t * (t * u).sum(-1, keepdims=True) - u * t[..., 2:])


def combined(below, layer):
    a, b = unpack(below), unpack(layer)
    return pack(np.concatenate([a[..., :2] + b[..., :2], a[..., 2:] * b[..., 2:]], -1))


def safe_divide(a, b):
    return a / np.maximum(b, 1e-6)


def signed_divide(a, b):
    """Heights can be negative."""
    return np.minimum(a / np.where(np.abs(b) < 1e-6, 1e-6, b), 1)


def burn(below, layer):
    return np.maximum(1 - (1 - below) / np.where(np.abs(layer) < 1e-6, 1e-6, layer), 0)


def dodge(below, layer):
    return signed_divide(below, 1 - layer)


def overlay(below, layer):
    return np.where(below < 0.5, 2 * below * layer, 1 - 2 * (1 - below) * (1 - layer))


def soft_light(below, layer):
    return np.where(layer < 0.5, 2 * below * layer + below**2 * (1 - 2 * layer), 2 * below * (1 - layer) + np.sqrt(np.maximum(below, 0)) * (2 * layer - 1))


def hsv_mode(hue, saturation, value):
    """Blend by hue, saturation and value, each taken from the layer when true. Painter's result is twice as bright."""

    def blend(below, layer):
        def value_of(c):
            return c.max(-1, keepdims=True)

        def saturation_of(c):
            return 1 - safe_divide(c.min(-1, keepdims=True), value_of(c))

        source = layer if hue else below
        low, high = source.min(-1, keepdims=True), value_of(source)
        pure = safe_divide(source - low, high - low)  # the hue: from 0 to 1, or 0 for grays
        s = np.where(high > low, saturation_of(layer if saturation else below), 0)
        return 2 * value_of(layer if value else below) * (1 - s * (1 - pure))

    return blend


BLENDS = {
    "Below": lambda b, s: b,
    "Replace": lambda b, s: s,
    "Normal": lambda b, s: s,
    "Darken": np.minimum,
    "Multiply": lambda b, s: b * s,
    "ColorBurn": burn,
    "LinearBurn": lambda b, s: b + s - 1,
    "Lighten": np.maximum,
    "Screen": lambda b, s: b + s - b * s,
    "ColorDodge": dodge,
    "LinearDodge": lambda b, s: b + s,
    "Overlay": overlay,
    "SoftLight": soft_light,
    "HardLight": lambda b, s: overlay(s, b),
    "VividLight": lambda b, s: np.where(s < 0.5, burn(b, 2 * s), dodge(b, 2 * s - 1)),
    "LinearLight": lambda b, s: np.where(s < 0.5, np.maximum(b + 2 * s - 1, 0), np.minimum(b + 2 * s - 1, 1)),
    "PinLight": lambda b, s: np.where(s < 0.5, np.minimum(b, 2 * s), np.maximum(b, 2 * s - 1)),
    "Difference": lambda b, s: np.abs(b - s),
    "Exclusion": lambda b, s: b + s - 2 * b * s,
    "Divide": signed_divide,
    "InverseDivide": lambda b, s: signed_divide(s, b),
    "Subtract": lambda b, s: b - s,
    "InverseSubtract": lambda b, s: s - b,
    "SignedAddition": lambda b, s: b + 2 * s - 1,
    "Color": hsv_mode(True, True, False),
    "Saturation": hsv_mode(False, True, False),
    "Value": hsv_mode(False, False, True),
    "Tint": hsv_mode(True, False, False),
    "NormalMapCombine": combined,
    "NormalMapDetail": oriented,
    "NormalMapInverseDetail": lambda b, s: oriented(s, b),
}


COLOR_MODES = {"Color", "Saturation", "Value", "Tint"}
GRAY_MODES = {"Color": "Below", "Saturation": "Below", "Tint": "Below", "Value": "Normal"}  # a gray has no hue


def is_supported(mode, kind):
    # Painter blends the transparent parts of colors in another way with the modes made for normals
    # and what TextureCraft keeps as three channels cannot take only its value from a layer
    return mode in BLENDS and (kind == "normal" or not mode.startswith("NormalMap")) and (kind, mode) != ("data", "Value")


def over(below, layer, alpha, mode, kind):
    """`layer` (values, straight) with `alpha` blended over `below` (values, alpha)."""
    return by_bands(lambda *images: over_at_once(*images, mode, kind), *below, layer, alpha)


def over_at_once(values, coverage, layer, alpha, mode, kind):
    a, b = alpha[..., None], coverage[..., None]
    if kind in ("scalar", "signed"):
        mode = GRAY_MODES.get(mode, mode)
    blended = BLENDS[mode](values, layer)
    if kind in ("color", "scalar", "data") or mode in COLOR_MODES:
        blended = np.clip(blended, 0, 1)
    out = a + b * (1 - a)
    mixed = (1 - a) * b * values + a * (1 - b) * layer + a * b * blended
    return np.where(out > 0, mixed / np.maximum(out, 1e-9), values), out[..., 0]
