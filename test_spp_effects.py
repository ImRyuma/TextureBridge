"""Checks of spp_effects on made-up data: python test_spp_effects.py"""

import lzma
import struct

import numpy as np

import spp_effects as fx

BASECOLOR, HEIGHT, ROUGHNESS, NORMAL = 1, 2, 128, 1 << 22
rng = np.random.default_rng(0)
gray = rng.random((64, 64, 1), np.float32)
color = rng.random((64, 64, 3), np.float32)
opaque = np.ones((64, 64), np.float32)


def refuses(call, *args, **kwargs):
    try:
        call(*args, **kwargs)
    except fx.Unsupported:
        return True
    return False


def close(a, b, tolerance=1e-4):
    return np.abs(np.asarray(a) - b).max() <= tolerance


EVERY_CHANNEL = {"blendingMode": 1, "opacity": 1.0, "channelTypes": 2**64 - 1}


def filter_action(name, blends=(EVERY_CHANNEL,), sources=(), **settings):
    tweaks = [{"identifier": key, "value": value} for key, value in {"$outputsize": (8, 8), **settings}.items()]
    procedural = {"urlToSbsRes": f"resource://shelf/{name}/{name}?version=0", "tweaks": tweaks, "sourcesInputs": list(sources)}
    return {"": "DataActionFilterProcedural", "procedural": procedural, "perChannelBlending": list(blends)}


def filtered(name, values, bit=fx.MASK, alpha=opaque, **settings):
    return fx.apply_filter(filter_action(name, **settings), (values, alpha), bit, None, None)


# Placement
still, drawn = fx.placed(color, (64, 64))
assert close(still, color, 0) and drawn.all()
turned, _ = fx.placed(color, (64, 64), rotation=np.pi / 2)
assert close(turned, np.rot90(color, 1), 1e-3) or close(turned, np.rot90(color, -1), 1e-3)
moved, _ = fx.placed(color, (64, 64), offset=(0.25, 0))
assert close(moved, np.roll(color, 16, 1), 1e-3)
_, drawn = fx.placed(color, (64, 64), scale=(2, 2), wrap=fx.NO_REPEAT)
assert drawn[16:48, 16:48].all() and drawn.sum() == 32 * 32
assert close(fx.placed(np.full((200, 90, 1), 0.3, np.float32), (64, 32), (1.7, 0.6), 0.4)[0], 0.3)
assert close(fx.box_reduced(gray, 0, 48).mean(), gray.mean()) and close(fx.box_reduced(gray, 0, 32)[0], gray[:2].mean(0))

# Sources
placement = {"rotation": 0.0, "scaleFactors": (1.0, 1.0), "translation": (0.0, 0.0), "scaleMode": 0}
fill = {"projection": 0, "uvTransformation": placement, "uvSamplingWrap": 3, "filtering": 2}
plain = {"": "DataSourceUniform", "color": (0.2, 0.5, 0.8), "opacity": 1.0, "action": fill}
values, alpha = fx.fill_source(plain, BASECOLOR, (8, 4), None)
assert values.shape == (8, 4, 3) and alpha.shape == (8, 4) and close(values[0, 0], [0.4845, 0.7354, 0.9063])
assert close(fx.fill_source(plain, ROUGHNESS, (8, 4), None)[0], 0.5)
assert close(fx.fill_source(plain, NORMAL, (8, 4), None)[0][0, 0], [0.2, 0.5, 0.8])


class Project:
    def __init__(self, pixels):
        self.pixels = pixels

    def image(self, url):
        return self.pixels, {}


pixels = rng.integers(0, 256, (64, 64, 4), np.uint8)
bitmap = {"": "DataSourceBitmap", "action": fill, "bitmap": {"urlToBitmapRes": "x", "alphaType": 0, "colorSpaceOverride": None}}
values, alpha = fx.fill_source(bitmap, BASECOLOR, (64, 64), Project(pixels))
assert close(values, pixels[..., :3] / 255) and close(alpha, pixels[..., 3] / 255)
mean = pixels[..., :3].mean(-1, keepdims=True) / 255
assert close(fx.fill_source(bitmap, ROUGHNESS, (64, 64), Project(pixels))[0], mean)
assert close(fx.fill_source(bitmap, HEIGHT, (64, 64), Project(pixels))[0], mean * 2 - 1)
assert close(fx.fill_source(bitmap, NORMAL, (64, 64), Project(pixels))[0][..., 1], 1 - pixels[..., 1] / 255)
assert refuses(fx.fill_source, {**bitmap, "action": {**fill, "projection": 2}}, BASECOLOR, (64, 64), Project(pixels))
assert refuses(fx.fill_source, bitmap, BASECOLOR, (64, 64), Project(pixels.astype(np.float16)))
assert refuses(fx.fill_source, {"": "DataSourceReference", "action": fill}, BASECOLOR, (64, 64), None)


# Archives
def archive(files):
    """A .7z with its files in one LZMA stream."""
    options = {"id": lzma.FILTER_LZMA1, "lc": 3, "lp": 0, "pb": 2, "dict_size": 1 << 16}
    content = b"".join(files.values())
    packed = lzma.compress(content, lzma.FORMAT_RAW, filters=[options])

    def number(value):
        return b"\xff" + struct.pack("<Q", value)

    names = b"\0" + "".join(name + "\0" for name in files).encode("utf-16-le")
    coder = b"\x23\x03\x01\x01\x05" + bytes([93]) + struct.pack("<I", 1 << 16)
    sizes = b"\x08\x0d" + number(len(files)) + b"\x09" + b"".join(number(len(data)) for data in list(files.values())[:-1]) + b"\0"
    streams = b"\x06" + number(0) + b"\x01\x09" + number(len(packed)) + b"\0" + b"\x07\x0b\x01\0\x01" + coder + b"\x0c" + number(len(content)) + b"\0" + sizes + b"\0"
    header = b"\x01\x04" + streams + b"\x05" + number(len(files)) + b"\x11" + number(len(names)) + names + b"\0\0"
    return b"7z\xbc\xaf\x27\x1c\0\x04" + bytes(4) + struct.pack("<2QI", len(packed), len(header), 0) + packed + header


made = {"a/graph.sbsasm": bytes(rng.integers(0, 9, 500, np.uint8)), "a/graph.xml": b"<x/>"}
assert fx.read_7z(archive(made)) == made
for broken in (b"PK", archive(made)[:90]):
    try:
        fx.read_7z(broken)
    except (ValueError, struct.error, lzma.LZMAError, LookupError):
        continue
    raise AssertionError("a broken archive was read")

# Levels and comparison
neutral = {"inputMinimum": (0.0,) * 3, "inputMaximum": (1.0,) * 3, "gamma": (1.0,) * 3, "outputMinimum": (0.0,) * 3, "outputMaximum": (1.0,) * 3, "clamp": 0}
action = {"": "DataActionFilterLevels", "channelTypes": ROUGHNESS, "levels": {**neutral, "inputMinimum": (0.2,) * 3, "inputMaximum": (0.7,) * 3}}
assert close(fx.apply_filter(action, (gray, opaque), ROUGHNESS, None, None)[0], np.clip((gray - 0.2) / 0.5, 0, 1))
assert fx.apply_filter(action, (color, opaque), BASECOLOR, None, None)[0] is color
compare = {"": "DataActionFilterCompareOp", "layerChannel": 2, "operandLeft": 3, "operandRight": 2, "constantValue": 0.4, "operation": 2, "hardness": 1.0, "tolerance": 0.1}
assert close(fx.apply_filter(compare, (gray, opaque), fx.MASK, None, None)[0], gray > 0.4)
compare["operandLeft"] = 0
assert refuses(fx.apply_filter, compare, (gray, opaque), fx.MASK, None, None)
found = fx.apply_filter(compare, (gray, opaque), fx.MASK, None, None, lambda what, which: (gray if (what, which) == ("below", 2) else None, opaque))
assert close(found[0], gray > 0.4)

# Filters
assert close(filtered("invert", color, BASECOLOR, invert=1)[0], 1 - color)
assert close(filtered("invert", gray * 2 - 1, HEIGHT, invert=1)[0], 1 - gray * 2)
half = [{"blendingMode": 1, "opacity": 0.5, "channelTypes": 0}]
assert close(filtered("invert", gray, invert=1, blends=half)[0], 0.5)
flat, faded = np.full((64, 64, 3), 0.3, np.float32), np.broadcast_to(np.linspace(0, 1, 64, dtype=np.float32), (64, 64))
blurred, alpha = filtered("blur", flat, BASECOLOR, faded, intensity=30.0, blur_tilling=0)
assert close(blurred, 0.3, 1e-3) and np.ptp(alpha) < 1
wrapped = filtered("blur", gray, intensity=30.0, blur_tilling=1)[0]
assert close(wrapped.mean(), gray.mean()) and wrapped.std() < gray.std() / 3
kernel = np.zeros((64, 64, 1), np.float32)
kernel[32, 32] = 1
assert close(fx.averaged(kernel, 6.4, 0, 1, True)[32, 28:37, 0], np.array([0, 0.7, 1, 1, 1, 1, 1, 0.7, 0]) / 6.4)
assert close(filtered("sharpen", flat, BASECOLOR, intensity=2.0)[0], flat)
assert filtered("sharpen", gray, ROUGHNESS, intensity=2.0)[0] is gray
assert close(filtered("hsl_perceptive", color, BASECOLOR, mode=0, hue=0.5, saturation=0.5, luminosity=0.5)[0], color, 1e-3)
assert close(filtered("mirror", gray, draw_debug=0, mirror_type=0, axis_x=0.5, axis_y=0.5, invert_x=0, invert_y=0, corner_type=0)[0][:, 32:], gray[:, 31::-1])
steps = {"tile_safe_rotation": 1, "rotation": 0.0, "scale": (1.0, 1.0), "repeat_mode": 1, "flip_mode": 1}
assert close(filtered("transform", gray, offset=(0.0, 0.0), **steps)[0], gray[:, ::-1], 1e-3)
assert refuses(filtered, "transform", gray, offset=(0.0, 0.0), **{**steps, "rotation": 0.1})
assert refuses(filtered, "blur_directional", gray, intensity=4.0, mblurangle=0.1)
assert refuses(filtered, "invert", gray, invert=1, unknown=2) and refuses(filtered, "clouds_1", gray)
fur = {"invert": 0, "cutoff_high": 1.0, "cutoff_low": 0.0, "Fur_Strengh": 0.0, "Pattern_Hardness": 0.5, "Pattern_Peak": 0.3}
assert close(filtered("Furbrush_Filter", gray, **fur)[0], gray)
assert fx.filter_name(filter_action("blur")) == "blur"
empty = {"": "DataActionFilterProcedural", "uid": 1, "procedural": None}  # no filter chosen yet
content = np.zeros((2, 2, 1), np.float32), np.ones((2, 2), np.float32)
assert fx.apply_filter(empty, content, fx.MASK, None, None) is content
selection = {"": "DataActionFilterColorSelection", "uid": 2}
assert [effect["name"] for effect in fx.spp_project.effects({"items": [None, empty, selection]})] == ["Filter", "Color selection"]
print("ok")
