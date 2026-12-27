"""Checks of spp_effects on made-up data: python test_spp_effects.py"""

import lzma
import struct

import numpy as np

import spp_effects as fx
import spp_generators
import spp_substance as noise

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
spots = rng.random((64, 64, 1), np.float32) > 0.99
rows, columns = np.nonzero(spots[..., 0])
down, across = (abs(np.arange(64)[(slice(None), *[None] * (2 - axis))] - places) for axis, places in ((0, rows), (1, columns)))
apart = np.sqrt(down**2 + across**2).min(-1)[..., None]
across_edges = np.sqrt(np.minimum(down, 64 - down) ** 2 + np.minimum(across, 64 - across) ** 2).min(-1)[..., None]
flat_bevel = {"uv_tiling": 0, "bevel_mode": 0, "smoothing": 0.0, "non_uniform_blur": 0}
spots = spots.astype(np.float32)
assert close(filtered("bevel", spots, distance=1.0, **flat_bevel)[0], np.clip(1 - apart / 6.4, 0, 1))
assert close(filtered("bevel", 1 - spots, distance=-1.0, **{**flat_bevel, "uv_tiling": 1})[0], np.clip(across_edges / 6.4, 0, 1))
assert filtered("bevel", gray, distance=0.0, **flat_bevel)[0].shape == gray.shape
kernel[32, 32], kernel[36, 36] = 1, 0
angular = filtered("bevel", kernel, distance=1.0, **{**flat_bevel, "bevel_mode": 1})[0]
assert close(angular[36, 36], 1 - 4 / 6.4) and close(angular[32, 36], angular[36, 36])
smoothed = filtered("bevel", 1 - kernel, distance=0.001, **{**flat_bevel, "smoothing": 2.0})[0]
assert smoothed[32, 32] == 0 and 0.5 < smoothed[32, 33] < 1 and close(smoothed[:28], 1)
assert refuses(filtered, "bevel", gray[:32], alpha=opaque[:32], distance=1.0, **flat_bevel)
outline = {"mask_position": 1, "switch": 0, "input_threshold": 1.0, "width": 0.25, "blur": 0.0, "curve": 0.0}
line = filtered("mask_outline", kernel, **outline)[0][32, 32:42, 0]
assert close(line, np.clip([0, *(8 - np.arange(1, 10)) / 7], 0, 1))
assert refuses(filtered, "mask_outline", kernel, **{**outline, "blur": 0.5}) and refuses(filtered, "mask_outline", kernel, ROUGHNESS, **outline)
fur = {"invert": 0, "cutoff_high": 1.0, "cutoff_low": 0.0, "Fur_Strengh": 0.0, "Pattern_Hardness": 0.5, "Pattern_Peak": 0.3}
assert close(filtered("Furbrush_Filter", gray, **fur)[0], gray)
assert fx.filter_name(filter_action("blur")) == "blur"
empty = {"": "DataActionFilterProcedural", "uid": 1, "procedural": None}  # no filter chosen yet
content = np.zeros((2, 2, 1), np.float32), np.ones((2, 2), np.float32)
assert fx.apply_filter(empty, content, fx.MASK, None, None) is content
selection = {"": "DataActionFilterColorSelection", "uid": 2}
assert [effect["name"] for effect in fx.spp_project.effects({"items": [None, empty, selection]})] == ["Filter", "Color selection"]

# Generators: the expected values were read in masks made by Painter
SMALL = (64, 64)
flat_maps = {"world_space_normals": (0.5, 1.0, 0.5), "position": (0.5, 0.2, 0.5), "curvature": (0.4,), "ambient_occlusion": (0.3,), "thickness": (0.6,)}


def generated(name, values, images=flat_maps):
    procedural = filter_action(name, sources=[{"input": {"identifier": key}, "source": {"": key}} for key in images], **values)["procedural"]
    return spp_generators.generated(procedural, SMALL, lambda source: np.float32(images[source[""]]).reshape(1, 1, -1))


def settings(name, **changed):
    neutral = {"balance": 0.5, "contrast": 0.0, "curvature_mode": 4, "texture_scale": 1.0, "texture2_scale": 1.0}
    expected = spp_generators.GENERATORS[name][1].split()
    return {**{key: next((value for end, value in neutral.items() if key.endswith(end)), 0) for key in expected}, **changed}


sunny = {"invert": 0, "Horizontal_Angle": 0.25, "Highlight_Glossiness": 0.0, "Highlight_Level": 0.0}
assert close(generated("light", {**sunny, "Vertical_Angle": 0.75, "light_attenuation": 0.0}), 0, 1e-3)  # from below
assert close(generated("light", {**sunny, "Vertical_Angle": 0.25, "light_attenuation": 0.0}), 1, 1e-3)
assert refuses(generated, "light", {**sunny, "Vertical_Angle": 0.75})
assert close(generated("mg_ambient_occlusion", settings("mg_ambient_occlusion")), 0.3)
assert close(generated("mg_ambient_occlusion", settings("mg_ambient_occlusion", ao_invert=1, global_invert=1)), 0.3)
assert close(generated("mg_curvature", settings("mg_curvature", curvature_sharp=1.0)), 1 - 2 * (127 / 255) * 0.6, 1e-3)
details = settings("mg_curvature", visibleifMicro=1, microdetails_normal=1, microdetails_curvature_type=1)
assert refuses(generated, "mg_curvature", details)
assert close(generated("mg_position", settings("mg_position", position_direction_topbottom_opacity=1.0, position_balance=0.8)), 0.2**5.8)
editor = settings("mg_mask_editor", thickness_opacity=1.0, ao_opacity=0.5, ao_blendmode=3)
assert close(generated("mg_mask_editor", editor), 0.6 * 0.65)
old_editor = {old: editor[new] for old, new in zip(spp_generators.OLD_EDITOR, spp_generators.EDITOR)}
assert len(spp_generators.OLD_EDITOR) == len(spp_generators.EDITOR) and close(generated("mg_mask_editor", old_editor), 0.6 * 0.65)
textured = settings("mg_ambient_occlusion", texture_opacity=0.5, texture_blendmode=1, texture_scale=3.0)
assert close(generated("mg_ambient_occlusion", textured, {**flat_maps, "texture": (0.2, 0.4, 0.6)}), 0.5)
assert close(generated("mg_ambient_occlusion", {**textured, "texture_triplanar": 1}, {**flat_maps, "texture": (0.2, 0.4, 0.6)}), 0.5)
assert refuses(generated, "mg_ambient_occlusion", textured)
ramp = {"invert": 0, "Position": 0.5, "contrast": 0.0, "point_1_world": (0.5, 0.0, 0.5), "point_2_world": (0.5, 0.4, 0.5)}
assert close(generated("3d_linear_gradient", ramp), 0.5)
border = filter_action("mg_uv_border_distance", invert=0, position=0.5, contrast=0.0, Intensity=0.0, distance=0.25)["procedural"]
half = np.zeros((*SMALL, 1), np.float32)
half[:, :32] = 1
near = spp_generators.generated(border, SMALL, None, lambda: half)[5, :, 0]
assert close(near[28:33], (0.5, 0.625, 0.75, 0.875, 0)) and near[0] == near[31]
# Graphs: a size function, an input and a levels that inverts it
def graph(*nodes, output, functions=b""):
    """The .sbsasm of nodes given as lists of words, behind `functions`, with one output (uid 9)."""
    code, positions = bytearray(0x34) + functions, []
    for words in nodes:
        positions.append(len(code) - 0x34)
        code += b"".join(struct.pack("<f" if isinstance(word, float) else "<I", word) for word in words)
    struct.pack_into("<I", code, 0x2C, len(code) - 0x34)
    code += struct.pack("<2HI", 1, 0, 9)
    table = len(code) - 0x34
    code += struct.pack(f"<{len(nodes)}I", *positions)
    outputs = len(code) - 0x34
    code += struct.pack("<2I", 0, output)
    return bytes(code) + struct.pack("<4I", len(nodes), table, outputs, 0)


class Shelf(Project):
    is_directx = False

    def __init__(self, code, output):
        inputs = b'<input uid="7" identifier="input"/><input uid="8" identifier="$outputsize"/>'
        self.data = archive({"a/graph.sbsasm": code, "a/graph.xml": b'<output uid="9" identifier="%s"/>' % output + inputs})

    def resource(self, url):
        return self.data


size = struct.pack("<2HI", 1, 2 | 1 << 6 | 2 << 8 | 2 << 10, 8)  # get2i[$outputsize]
invert = [0x0039001F, 0x140, 0, 0, *[1.0] * 4, *[0.0] * 4]
shelf = Shelf(graph([0x00390021, 7, 0], invert, output=1, functions=size), b"output")
corrected = filter_action("color_correct")
assert close(fx.apply_filter(corrected, (color, opaque), BASECOLOR, shelf, None)[0], 1 - color)
rough = gray, opaque
assert fx.apply_filter(corrected, rough, ROUGHNESS, shelf, None) is rough
assert refuses(fx.apply_filter, corrected, rough, fx.MASK, shelf, None)
assert refuses(fx.apply_filter, corrected, (color, opaque * 0.5), BASECOLOR, shelf, None)
assert refuses(fx.apply_filter, corrected, (color, opaque), BASECOLOR, Shelf(graph([0x0039003E, 0], output=0, functions=size), b"output"), None)

# A material with a constant roughness and nothing else
skin = {"": "DataSourceProcedural", "opacity": 1.0, "action": fill, "procedural": filter_action("skin_human_flat")["procedural"]}
shelf = Shelf(graph([0x0130000C, 0.25], output=0), b"roughness")
assert close(fx.fill_source(skin, ROUGHNESS, (8, 8), shelf)[0], 0.25)
assert refuses(fx.fill_source, skin, HEIGHT, (8, 8), shelf)

# Rows and columns give the same as the points they stand for
x, y = np.linspace(-0.3, 1.4, 50)[None], np.linspace(-0.6, 1.2, 40)[:, None]
for repeats in ((True, False), (False, True)):
    assert np.array_equal(fx.bilinear(color, x, y, repeats), fx.bilinear(color, *(np.array(at) for at in np.broadcast_arrays(x, y)), repeats))

# Computed noises: a function of a graph (2 * 3 + the first random number), the seeds of a tree, one pattern across the edge
code = struct.pack("<H", 6) + b"".join(
    [b"\x00\x09" + struct.pack("<f", 2), b"\x00\x09" + struct.pack("<f", 3), b"\x14\x09\0\0\1\0", b"\x00\x09" + struct.pack("<f", 1)]
    + [b"\x32\x05\3\0", b"\x12\x09\2\0\4\0"]
)
draw = noise.Random(1, noise.NODE_RANDOM)
assert close(noise.evaluate(noise.read_function(code, 0), {}, {}, {}, draw), 6 + (0xF8A3ED + 0xA01D31) % 2**24 / 2**24, 1e-6)
draw = noise.TreeRandom(np.array([0, 1]), noise.PATTERN_RANDOM, noise.QUADRANT[0])
assert close(draw()[:, 0] * 2**24, [0xC72D, 0xD7FCD1 + 0xC72D], 2) and draw().shape == (2, 1)
assert refuses(noise.evaluate, [(0x3F, 1, 1, ())], {}, {}, {}, None)
for turn in (0.0, 0.25, 0.1):
    spot = np.zeros((64, 64))
    noise.splat(spot, np.add, noise.PATTERNS[2], 0.0, 0.5, 0.25, 0.25, turn, 0.5)
    assert close(spot, spot[:, ::-1]) and close(spot, spot[::-1]) and close(spot.max(), 0.5, 1e-2) and spot[32, 32] == 0
assert refuses(noise.image_of, b"", "", (), (64, 32)) and refuses(noise.image_of, bytes(64), "", (), (64, 64))
print("ok")
