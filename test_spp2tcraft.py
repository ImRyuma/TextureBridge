"""Checks of the pixel encoding, without Painter: python test_spp2tcraft.py"""

import json
import re
import struct
from pathlib import Path

import imagecodecs
import numpy as np

from spp2tcraft import (
    TABLES, blend_mode, blends_alike, encode_mesh_map, encode_png, encode_tiles, encode_values, furbrush_curve, height_detail, levels_curve, light_map, tone_curve,
    uniform_value,
)  # fmt: skip
from spp_stack import oriented, pack

# One half-covered sRGB texel in the second tile of the second row
values = np.zeros((128, 192, 3), np.uint16)
coverage = np.zeros((128, 192), np.uint16)
values[70, 65], coverage[70, 65] = 65535, 32768
data = encode_tiles(values, coverage, "color")
assert struct.unpack_from("<4s5I", data) == (b"TCTX", 1, 192, 128, 4, 1)
assert struct.unpack_from("<2I", data, 24) == (1, 1)
assert len(data) == 24 + 8 + 64 * 64 * 4 * 2
assert struct.unpack_from("<4H", data, 32 + (6 * 64 + 1) * 8) == (32768,) * 4

# Laid over a backdrop it covers everything: half white over half gray, and the backdrop alone
data = encode_tiles(values, coverage, "color", (0.5, 0.5, 0.5))
assert struct.unpack_from("<4s5I", data) == (b"TCTX", 1, 192, 128, 4, 6)
fifth = 24 + 4 * (8 + 64 * 64 * 8)
assert struct.unpack_from("<2I", data, fifth) == (1, 1)
assert struct.unpack_from("<4H", data, fifth + 8 + (6 * 64 + 1) * 8) == (49152,) * 3 + (65535,)
assert struct.unpack_from("<4H", data, fifth + 8) == (32768,) * 3 + (65535,)

# Colors are stored linear, heights signed
gray = np.full((128, 128, 3), 32768, np.uint16)
full = np.full((128, 128), 65535, np.uint16)
assert abs(uniform_value(gray, full, "color")[0] - 0.214) < 0.001
assert abs(uniform_value(gray[..., :1], full, "signed")[0]) < 0.001
assert uniform_value(values[:128, :128], full, "color") is None

data = encode_mesh_map(np.full((128, 256), 65535, np.uint16), 3)
assert struct.unpack_from("<4s5I3f", data) == (b"TCTX", 1, 256, 128, 3, 0, 1.0, 1.0, 1.0)
assert len(data) == 24 + 256 * 128 * 3 * 4

assert blend_mode("Linear dodge (Add)") == "LinearDodge"
assert blend_mode("Signed addition (AddSub)") == "SignedAddition"
assert blend_mode("Normal map inverse detail") == "NormalMapInverseDetail"

# What Painter's Furbrush subtracts, measured there: (hardness, peak, pattern, result)
for hardness, peak, pattern, expected in [(0.53, 0.32, 512 / 1023, 0.0796), (0.53, 0.32, 960 / 1023, 0.6661), (0.0, 0.5, 64 / 1023, 0.4868), (0.75, 0.32, 704 / 1023, 0.8097), (0.53, 0.32, 0.2, 0.0)]:
    for strength, invert in [(1.0, 0), (0.5, 0), (0.5, 1)]:
        low, high, at_low, at_high = furbrush_curve(hardness, peak, strength, invert)
        result = np.interp(pattern, [low, high], [at_low, at_high])
        assert abs(result - strength * (1 - expected if invert else expected)) < 0.002

# Darker then brighter gives the lit color back
unlit, lit = np.array([[20000, 40000]], np.uint16), np.array([[30000, 10000]], np.uint16)
darker, brighter = light_map(lit, unlit)
linear = TABLES["color"]
assert np.allclose(linear[unlit] * (darker / 65535) / (brighter / 65535), linear[lit], atol=1e-4)

# A filter becomes a curve only when every pixel follows it
grays = np.random.default_rng(1).permutation(np.arange(65536, dtype=np.uint16)).reshape(256, 256)
curve = tone_curve(grays, 65535 - grays)["Levels"]
assert np.allclose([curve[key] for key in ("in_low", "in_high", "out_low", "out_high")], (0, 1, 1, 0), atol=1e-3)
steps = tone_curve(grays, np.where(grays > 30000, 65535, 0).astype(np.uint16))["Filter"]["GradientMap"]
assert len(steps["colors"]) == len(steps["positions"]) <= 10
assert tone_curve(grays, np.roll(grays, 1)) is None  # reads a neighbor
assert tone_curve(np.where(grays > 30000, 65535, 0), grays) is None  # too few grays to tell
levels = {"input_min": 0.2, "input_max": 0.8, "gamma": 1.5, "output_min": 0.1, "output_max": 0.9}
after = (0.1 + 0.8 * np.clip((grays / 65535 - 0.2) / 0.6, 0, 1) ** (1 / 1.5)) * 65535
assert levels_curve(grays, after, levels)["Levels"]["gamma"] == 1.5
assert levels_curve(grays, grays, levels) is None

# A blend mode is kept only when Painter's clamping changes nothing
below, layer = np.array([0.3, 0.8]), np.array([0.4, 0.5])
assert blends_alike("LinearDodge", "scalar", below[:1], layer[:1], 0.5, np.array([0.5]))
assert not blends_alike("LinearDodge", "scalar", below, layer, 0.5, np.array([0.5, 0.9]))
assert not blends_alike("Saturation", "color", below, layer, 1.0, layer)
dark, light = np.array([0.002]), np.array([1.0])
assert not blends_alike("SoftLight", "color", dark, light, 0.13, 0.87 * dark + 0.13 * np.sqrt(dark))
assert blends_alike("SoftLight", "color", dark + 0.4, light, 0.13, 0.87 * (dark + 0.4) + 0.13 * np.sqrt(dark + 0.4))
encoded = np.array([0, 10000, 65535])
assert abs(encode_values(linear[encoded], "color").astype(int) - encoded).max() <= 1

# An image of a single color, which numpy keeps as one repeated pixel
flat = np.broadcast_to(np.uint16([65535, 0, 257]), (8, 8, 3)), np.broadcast_to(np.uint16(514), (8, 8))
assert (imagecodecs.png_decode(encode_png(*flat)) == [255, 0, 1, 2]).all()

# The height detail layer turns TextureCraft's slopes, between both neighbors, into Painter's, under the Normal channel
height = np.random.default_rng(0).uniform(0, 0.01, (300, 64)).astype(np.float32)
height[:, 32:] = 0.005
left, right, up, down = (np.roll(height, step, axis) for step, axis in ((1, 1), (-1, 1), (1, 0), (-1, 0)))
flat = np.ones_like(height)
painter, texturecraft = (pack(np.dstack([x * 0.64, y * 3, flat])) for x, y in ((left - height, height - up), ((left - right) / 2, (down - up) / 2)))
channel = np.broadcast_to(pack(np.array([0.2, -0.1, 1])), painter.shape)
shown, coverage = height_detail(height, channel)
assert np.abs(oriented(texturecraft, oriented(channel, shown / 65535)) - oriented(painter, channel)).max() < 1e-3
assert coverage[:, 1:31].any() and not coverage[:, 34:62].any()

# Every language has every text, with the same places to fill in
texts = {path.stem: json.loads(path.read_text("utf-8")) for path in Path(__file__).with_name("lang").glob("*.json")}
places = {code: {key: sorted(re.findall(r"{\w+}", text)) for key, text in one.items()} for code, one in texts.items()}
assert all(one == places["en"] for one in places.values())
used = set(re.findall(r"data-(?:t|label)=\"(\w+)\"|\bt\('(\w+)'", Path(__file__).with_name("ui.html").read_text("utf-8")))
assert {key for pair in used for key in pair if key} <= places["en"].keys()
print("ok")
