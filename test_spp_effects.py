"""Checks of spp_effects on made-up data: python test_spp_effects.py"""

import itertools
import lzma
import struct
from types import SimpleNamespace

import numpy as np

import spp_effects as fx
import spp_fxmap
import spp_generators
import spp_graph
import spp_pixels
import spp_shapes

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
    return {"": "DataActionFilterProcedural", "channelTypes": 2**64 - 1, "procedural": procedural, "perChannelBlending": list(blends)}


def filtered(name, values, bit=fx.MASK, alpha=opaque, **settings):
    return fx.apply_filter(filter_action(name, **settings), (values, alpha), bit, None, None)


# Large images are cut in bands, one for each thread: nothing may change
wide = np.random.default_rng(1).random((700, 512, 3), np.float32)
for mode in (0, 1):
    settings = dict(mode=mode, hue=0.7, saturation=0.8, luminosity=0.4)
    assert (filtered("hsl_perceptive", wide, BASECOLOR, np.ones((700, 512), np.float32), **settings)[0] == fx.hsl_perceptive(wide, settings).astype(np.float32)).all()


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
unbaked = {**bitmap, "bitmap": {**bitmap["bitmap"], "urlToBitmapRes": "resourcealias:Curvature"}}
for shown in (0, 255):  # by the version of Painter, see SppFile.missing_map
    assert [part.item() * 255 for part in fx.fill_source(unbaked, fx.MASK, (64, 64), Project(np.full((1, 1, 1), shown, np.uint8)))] == [shown, shown]
assert refuses(fx.fill_source, unbaked, ROUGHNESS, (64, 64), Project(pixels))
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
assert close(filtered("hsl_perceptive", color, BASECOLOR, mode=0, hue=0.5, saturation=0.5, luminosity=0.5)[0], color, 1e-3)
assert close(filtered("hsl_perceptive", np.full((4, 4, 3), 0.6, np.float32), BASECOLOR, mode=0, hue=0.5, saturation=0.5, luminosity=0.3)[0], 0.2)
assert close(filtered("mirror", gray, draw_debug=0, mirror_type=0, axis_x=0.5, axis_y=0.5, invert_x=0, invert_y=0, corner_type=0)[0][:, 32:], gray[:, 31::-1])
steps = {"tile_safe_rotation": 1, "rotation": 0.0, "scale": (1.0, 1.0), "repeat_mode": 1, "flip_mode": 1}
assert close(filtered("transform", gray, offset=(0.0, 0.0), **steps)[0], gray[:, ::-1], 1e-3)
assert refuses(filtered, "transform", gray, offset=(0.0, 0.0), **{**steps, "rotation": 0.1})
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
assert refuses(filtered, "mask_outline", kernel, ROUGHNESS, **outline)
fur = {"invert": 0, "cutoff_high": 1.0, "cutoff_low": 0.0, "Fur_Strengh": 0.0, "Pattern_Hardness": 0.5, "Pattern_Peak": 0.3}
assert close(filtered("Furbrush_Filter", gray, **fur)[0], gray)
assert fx.filter_name(filter_action("blur")) == "blur"
empty = {"": "DataActionFilterProcedural", "uid": 1, "procedural": None}  # no filter chosen yet
content = np.zeros((2, 2, 1), np.float32), np.ones((2, 2), np.float32)
assert fx.apply_filter(empty, content, fx.MASK, None, None) is content
selection = {"": "DataActionFilterColorSelection", "uid": 2}
assert [effect["name"] for effect in fx.spp_project.effects({"items": [None, empty, selection]})] == ["Filter", "Color selection"]
ids = np.zeros((4, 4, 3), np.uint8)
ids[:2, :, 0], ids[2:, :2, 0] = 255, 204  # 0, 0.2 and 1 away from red
chosen = {**selection, "sourceBitmap": {"urlToBitmapRes": "ids", "alphaType": 0}, "selectedColors": [{"value": (1.0, 0.0, 0.0)}], "outputColor": (1.0,) * 3}
for more, expected in (
    ({"tolerance": 0.1, "hardness": 1.0, "backgroundColor": 1}, (1, 0, 0)),
    ({"tolerance": 0.4, "hardness": 0.0, "backgroundColor": 1}, (1, 0.5, 0)),
    ({"tolerance": 0.1, "hardness": 1.0}, (1, 0.3, 0.3)),  # what is below stays around the selection
):
    found = fx.apply_filter({**chosen, **more}, (np.full((4, 4, 1), 0.3, np.float32), np.ones((4, 4), np.float32)), fx.MASK, Project(ids), None)[0]
    assert close(found[[0, 3, 3], [0, 0, 3], 0], expected)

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
assert close(fx.apply_filter(filter_action("warp", intensity=1.0), rough, fx.MASK, shelf, None)[0], 1 - gray)  # by its own graph
assert refuses(fx.apply_filter, corrected, (color, opaque * 0.5), BASECOLOR, shelf, None)
assert refuses(fx.apply_filter, corrected, (color, opaque), BASECOLOR, Shelf(graph([0x0039003E, 0], output=0, functions=size), b"output"), None)

lighting, emissive = filter_action("baked_lighting_stylized"), next(bit for bit, name in fx.spp_project.CHANNEL_NAMES.items() if name.lower() == "emissive")
glow = color, opaque * 0.5
assert fx.apply_filter(lighting, glow, emissive, Shelf(graph([0x0130000C, 0.25], output=0), b"basecolor"), None) is glow
assert refuses(fx.apply_filter, lighting, glow, emissive, Shelf(graph([0x0130000C, 0.25], output=0), b"output"), None)

# A filter leaves the channels that are off, sharpens the alpha apart, and sees normals in the format of DirectX
off = {**filter_action("sharpen", intensity=2.0), "channelTypes": ROUGHNESS}
assert fx.apply_filter(off, (color, opaque), BASECOLOR, None, None)[0] is color
dot = np.zeros((8, 8), np.float32)
dot[4, 4] = 0.25
assert filtered("sharpen", np.full((8, 8, 1), 0.5, np.float32), ROUGHNESS, dot, intensity=0.5)[1][4, 4] == 0.75
assert close(filtered("contrast_luminosity", np.float32([[[0.5, 0.75, 1]]]), NORMAL, np.ones((1, 1), np.float32), Contrast=0.0, Luminosity=0.25)[0], [[[0.625, 0.5625, 1]]])

# A filter that changes several channels
finish = Shelf(graph([0x0130000C, 0.25], output=0), b"roughness")
assert close(fx.apply_filter(filter_action("finish_rough", switch=0, triplanar=0), rough, ROUGHNESS, finish, None)[0], 0.25)
assert refuses(fx.apply_filter, filter_action("finish_rough", switch=1, triplanar=0), rough, ROUGHNESS, finish, None)

# A material with a constant roughness and nothing else
skin = {"": "DataSourceProcedural", "opacity": 1.0, "action": fill, "procedural": filter_action("human_skin_back")["procedural"]}
shelf = Shelf(graph([0x0130000C, 0.25], output=0), b"roughness")
assert close(fx.fill_source(skin, ROUGHNESS, (8, 8), shelf)[0], 0.25)
assert refuses(fx.fill_source, skin, HEIGHT, (8, 8), shelf)
skin["procedural"] = filter_action("gold_clean")["procedural"]
assert refuses(fx.fill_source, skin, HEIGHT, (8, 8), Shelf(graph([0x0130000C, 0.25], output=0), b"height"))  # a channel that was seen to differ from Painter

# Rows and columns give the same as the points they stand for
x, y = np.linspace(-0.3, 1.4, 50)[None], np.linspace(-0.6, 1.2, 40)[:, None]
for repeats in ((True, False), (False, True)):
    assert np.array_equal(fx.bilinear(color, x, y, repeats), fx.bilinear(color, *(np.array(at) for at in np.broadcast_arrays(x, y)), repeats))

# Nodes, on one white pixel: sharpened, the distance to it, its slopes along x, and a gradient with plain keys
point = np.zeros((8, 8, 1), np.float32)
point[4, 4] = 1


def node(*words):
    about = b'<output uid="9" identifier="output"/><input uid="7" identifier="input"/><input uid="8" identifier="$outputsize"/>'
    code = graph([0x00390020, 7, 0], list(words), output=1, functions=size)
    return spp_graph.Run(spp_graph.Graph(code, about), {}, {"input": point}, (8, 8)).image(1)[4, 2:7, 0]


assert close(node(0x1330331A, 0, 2.0), [0, -2, 9, -2, 0])
assert close(node(0x0310332A, 6, 0, 64.0), [0, 0.5, 1, 0.5, 0])
assert close(node(0x03303310, 2, 0, 0, 2.0), [0, 0, 3, -2, 0])
assert close(node(0x03303310, 0x82, 0, 0, 2.0, 1.0), [0, 0, 3, 0, 0])  # a white shadow

# A function: if true or false, 2, else 3
code = b"\x06\0" + b"\x40\x04\xff\xff" + b"\x40\x04\0\0" + b"\x5b\x08\0\0\1\0" + b"\x00\x09" + struct.pack("<f", 2) + b"\x00\x09" + struct.pack("<f", 3) + struct.pack("<4H", 0x0D09, 2, 3, 4)
assert spp_graph.BLENDS[8](np.float32([0, 0.2, 0]), np.float32([0, 0.4, 1])).tolist() == [1, 0.5, 0]  # nothing divided by nothing is white
words = struct.pack("<2If", 0, 1, 0.75)  # a gradient whose row is given
rows = SimpleNamespace(graph=SimpleNamespace(code=words, word=lambda at: struct.unpack_from("<I", words, at)[0]), image=[np.full((4, 4, 1), 0.5, np.float32), np.float32([[[0]] * 4, [[1]] * 4])].__getitem__)
rows.sized, rows.fitted = lambda settings, flags, size: size, lambda x, size: x
assert close(spp_graph.Run.node_26(rows, spp_graph.Settings(rows, 0), 0x219, (4, 4)), 1)
ends = [np.float32([[[0], [0.5], [1]]] * 3), np.float32([[[0], [1], [2], [3]], [[9]] * 4])]  # it goes from the center of the first texel to that of the last, in the first row unless told
rows.image = ends.__getitem__
assert close(spp_graph.Run.node_26(rows, spp_graph.Settings(rows, 0), 0x19, (3, 3))[..., 0], [[0, 1.5, 3]] * 3)
assert spp_graph.Run.node_17 is spp_graph.Run.node_16 and spp_graph.RAW[3] == (4, np.uint8)
found = spp_graph.Graph(graph([0x0130000C, 0.25], output=0), b"")
found.code = code + b"\0" * 8
assert [operands[0] for operation, _, _, operands in found.function(0) if operation == 0] == [True, False, 2, 3]
# rand(1), rand(1), a vector of both and its second number: the first one is not drawn
random = [(0, 1, 1, (1.0,)), (0x32, 1, 1, (0,)), (0x32, 1, 1, (0,)), (13, 2, 1, (1, 2)), (16, 1, 1, (3, 1))]
assert [operation is None for operation, *_ in spp_graph.without_unused(random)] == [False, True, False, False, False]
# A pixel processor of one value draws the numbers of the pixel at (0, 0)
one = spp_graph.Run(SimpleNamespace(defaults={}), {}, {}, (4, 4))
drawn = one.compute(spp_graph.Function([(0, 1, 1, (1.0,)), (0x32, 1, 1, (0, frozenset()))]), np.zeros((1, 1, 2), np.float32))
assert drawn == spp_graph.PixelRandom(0, np.zeros((1, 1, 2), np.float32))()
# A variable of two components draws what its first one needs, then what the second one still needs: here (a, b) * c takes a, c and b
ordered = [(0, 1, 1, (1.0,)), (0x32, 1, 1, (0,)), (0x32, 1, 1, (0,)), (13, 2, 1, (1, 2)), (0x32, 1, 1, (0,)), (0x14, 2, 1, (3, 4)), (7, 2, 1, (5, 0)), (0, 1, 1, (1.0,))]
numbers = SimpleNamespace(orders={}, function=lambda at: spp_graph.without_unused(ordered))
assert spp_graph.Graph.order_of_numbers(numbers, 0) == [1, 4, 2]
# A substance blurs across the edges of the axis it repeats alone, 0x100 for the columns
corner = np.zeros((64, 64, 1), np.float32)
corner[0, 0] = 1
for flags, found in ((0x100, [0, 63]), (0x200, [0])):
    values = iter((1, 0, 40.0, 0.0))  # how, source, intensity, angle
    settings = SimpleNamespace(word=lambda: next(values), value=lambda how, default, width=1: np.float32([next(values)]) if width == 1 else np.ones(2, np.float32))
    run = SimpleNamespace(sized=lambda *_: (64, 64), aspect=lambda *_: np.ones(2, np.float32), fitted=lambda x, size: x, image=lambda index: corner)
    lit = spp_graph.Run.node_16(run, settings, flags, (64, 64))[0, :, 0] > 0
    assert lit[found].all() and lit[63] == (63 in found)
# The transparency of a material goes with its values
half = np.dstack([np.full((2, 2, 3), 0.25, np.float32), np.full((2, 2, 1), 0.5, np.float32)])
before = spp_graph.graph_of, spp_graph.output_of
spp_graph.graph_of, spp_graph.output_of = lambda *_: SimpleNamespace(spaces={}), lambda *_: half
named = {"urlToSbsRes": "pkg:///iron_shiny?version=1", "tweaks": []}
values, alpha = spp_graph.material(named, 1, (2, 2), SimpleNamespace(resource=lambda url: b""), "basecolor")
assert values.shape == (2, 2, 3) and (alpha == 0.5).all()
spp_graph.graph_of, spp_graph.output_of = before
# A blur between the eighths of a turn: the same amount of light, along the direction
spot = np.zeros((64, 64, 1), np.float32)
spot[32, 32] = 1
turn = {"intensity": 48, "mblurangle": 1 / 16}
assert np.array_equal(fx.blur_directional(spot, turn), fx.blur_directional(spot, turn, wrap=False))  # nothing near the edges
try:
    fx.blur_directional(np.roll(spot, 30, 1), turn, wrap=False)
    raise AssertionError("the edges are not known")
except fx.Unsupported:
    pass
spot = fx.blur_directional(spot, turn)[..., 0]
assert abs(spot.sum() - 1) < 1e-3 and spot[36, 42] > 0.01 > spot[28, 42]
# The numbers that choose an image have 23 bits
assert spp_fxmap.Numbers(np.array([0]), spp_fxmap.INDEX_RANDOM)()[0, 0] * 2**24 == 0x6EF35E
# A gradient goes through 256 values: a step between two of them is a slope
assert abs(spp_graph.through_keys(np.float32([0.5]), np.array([0, 32768, 32769, 65535]), np.array([0, 0, 1, 1]))[0] - 0.5) < 0.01
# A number in the branch that is not taken is not drawn: here for the second pattern
choice = [(1, 1, 1, (10,)), (0, 1, 1, (1.0,)), (0x21, 2, 0, (0, 1)), (0x32, 1, 1, (1,)), (9, 1, 1, (2, 3, 1)), (0x32, 1, 1, (1,)), (0x12, 1, 1, (4, 5))]
used = spp_graph.without_unused(choice)
assert used[3][3] == (1, {(2, True)}) and used[5][3] == (1, frozenset())
numbers = spp_fxmap.Numbers(np.array([7, 7]), spp_fxmap.SIZE_RANDOM)
first, second = numbers(np.array([True, False])), numbers()
assert second[1] == first[0] != second[0]

# Pattern maps: one pattern across the edge, then patterns side by side, which share no pixel
for turn in (0.0, 0.25, 0.1):
    spot = np.zeros((64, 64, 1), np.float32)
    given = (np.float32([[0.5]]), np.float64([[0.0, 0.5]]), np.float64([[0.25, 0.25]]), np.float64([[turn]]), np.zeros((1, 1)))
    spp_fxmap.draw_patterns(spot, 2, False, *given, (True, True))
    assert close(spot, spot[:, ::-1]) and close(spot, spot[::-1]) and close(spot.max(), 0.5, 1e-2) and spot[32, 32] == 0
tiles = np.zeros((8, 8, 1), np.float32)
places = np.float64([(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)])
spp_fxmap.draw_patterns(tiles, 0, False, np.ones((4, 1), np.float32), places, np.full((4, 2), 0.25), np.zeros((4, 1)), np.zeros((4, 1)), (False, False))
assert (tiles == 1).all()
# A node with an extra seed and nothing but another node below it
words = {0x34: 0x20018, 0x38: 8, 0x3C: 12, 0x40: 7}
tree = spp_fxmap.Tree(SimpleNamespace(graph=SimpleNamespace(word=words.__getitem__)))
assert tree.parts(0) == ([], [12])
# A pattern whose image is past the last one shows that one
tree = spp_fxmap.Tree(SimpleNamespace(graph=SimpleNamespace(word=lambda at: 0)), [None, None])
tree.pattern(0x80 | 5 << 8, 0, np.array([1]), np.float64([[0.5, 0.5]]), np.zeros((1, 1)), 0)
assert tree.found[0][0][0] == -2
numbers = spp_fxmap.Numbers(np.array([0, 1]), spp_fxmap.BRANCH_RANDOM)
assert close(numbers()[:, 0] * 2**24, [0xC72D, 0xD7FCD1 + 0xC72D], 2)
assert spp_fxmap.step(spp_fxmap.step(12345, spp_fxmap.QUADRANT[0]), spp_fxmap.LEAVE_QUADRANT) == 12345
assert refuses(spp_graph.kept, b"", (), (64, 32)) and refuses(spp_graph.kept, bytes(64), (), (64, 64))
# --- Shapes: outlines, lines, texts --------------------------------------------------------------

square = np.float64([(1, 1), (3, 1), (3, 2.5), (1, 2.5)])
expected = np.zeros((4, 4))
expected[1, 1:3], expected[2, 1:3] = 1, 0.5
assert close(spp_shapes.filled([square], (4, 4)), expected) and close(spp_shapes.filled([square[::-1]], (4, 4)), expected)
assert close(spp_shapes.filled([square, square[::-1]], (4, 4)), 0)  # a hole
assert spp_shapes.filled([], (2, 2)).max() == 0
assert np.array_equal(np.argwhere(spp_shapes.traced(np.float64([(0, 1.5), (4, 1.5)]), (4, 4))), [(1, 0), (1, 1), (1, 2), (1, 3)])


def font():
    """A made-up TrueType font: "A" is a box of one em by half an em, "B" the same half as high, "AB" get closer by a quarter."""
    box = struct.pack(">h4h", 1, 0, 0, 500, 1000) + struct.pack(">HH4B", 3, 0, *[1] * 4) + struct.pack(">8h", 0, 0, 500, 0, 0, 1000, 0, -1000)
    half = struct.pack(">h4h", -1, 0, 0, 500, 1000) + struct.pack(">2H2b", 2 | 64, 1, 0, 0) + struct.pack(">2h", 16384, 8192)
    segments = struct.pack(">7H", 4, 32, 0, 4, 0, 0, 0) + struct.pack(">2H", 66, 0xFFFF) + b"\0\0" + struct.pack(">2H", 65, 0xFFFF) + struct.pack(">2h", 1 - 65, 1) + b"\0" * 4
    tables = {
        b"OS/2": b"\0" * 68 + struct.pack(">2h", 750, -250),
        b"cmap": struct.pack(">2H", 0, 1) + struct.pack(">2HI", 3, 1, 12) + segments,
        b"glyf": box + half,
        b"head": b"\0" * 18 + struct.pack(">H", 1000) + b"\0" * 30 + struct.pack(">h", 1) + b"\0\0",
        b"hhea": b"\0" * 4 + struct.pack(">3h", 750, -250, 0) + b"\0" * 24 + struct.pack(">H", 3),
        b"hmtx": struct.pack(">6H", 0, 0, 500, 0, 500, 0),
        b"kern": struct.pack(">2H", 0, 1) + struct.pack(">3H", 0, 20, 1) + struct.pack(">4H", 1, 0, 0, 0) + struct.pack(">2Hh", 1, 2, -250),
        b"loca": struct.pack(">4I", 0, 0, len(box), len(box + half)),
    }
    head, data = struct.pack(">I4H", 0x10000, len(tables), 0, 0, 0), b""
    for name, table in tables.items():
        head += name + struct.pack(">3I", 0, 12 + 16 * len(tables) + len(data), len(table))
        data += table
    return head + data


letters = spp_shapes.Font(font())
assert letters.characters == {65: 1, 66: 2} and letters.pairs == {(1, 2): -0.25} and letters.width(1) == 0.5
assert close(letters.outlines(1)[0], [(0, 0), (0, 1), (0.5, 1), (0.5, 0)]) and close(letters.outlines(2)[0][2], (0.5, 0.5))
assert spp_shapes.line_of(letters, "AB")[1] == 0.75 and refuses(spp_shapes.Font, b"OTTO" + bytes(60))
assert close(spp_shapes.curved(np.float64([(0, 0), (1, 0), (1, 1)]), np.array([1, 0, 1]))[4], (0.75, 0.25))
drawn = spp_shapes.substance_text(letters, "A", 0.5, 0, (0, 0), (8, 8))
expected = np.zeros((8, 8))
expected[:4, 4:6] = 1
assert close(drawn, expected)
text = {"text": "A", "autoSize": 0, "autoPadding": (0, 0), "size": 0.5, "lineSpacing": 1.0, "letterSpacing": 0.0, "horizontalAlignment": 0, "verticalAlignment": 1, "offset": (0, 0)}
expected = np.zeros((8, 8))
expected[1:5, :2] = 1
assert close(spp_shapes.source_text(letters, text, (8, 8)), expected)
assert spp_shapes.source_text(letters, {**text, "autoSize": 255}, (8, 8)).sum() > 16

# A white triangle in the upper left half with a black line along its left side: the words of the node, then the function of its size
shapes = struct.pack("<I", 0xFFFFFF << 3 | 3) + struct.pack("<I6H", 3 << 3 | 1, 0, 0, 65535, 0, 0, 65535) + struct.pack("<2I4H", 3, 2 << 3 | 2, 0, 0, 0, 65535)
found = spp_graph.Graph(graph([0x0010220A, 0, 0], output=0), b"")
at = found.nodes[0] - spp_graph.BASE + 12
found.code = found.code[: at + spp_graph.BASE - 8] + struct.pack("<2I", at, at + len(shapes)) + shapes
image = spp_graph.Run(found, {}, {}, (4, 4)).image(0)[..., 0]
assert np.array_equal(image, [[0, 1, 1, 0], [0, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]), image

# The numbers of a color are drawn component by component: the first one also needs the third number here
number = lambda: (0x32, 1, 1, (0,))  # noqa: E731
mixed = [(0, 1, 1, np.float32([1])), number(), number(), number(), (0x14, 1, 1, (1, 3)), (13, 2, 1, (4, 2))]
found.instructions = lambda at: list(mixed)
assert found.order_of_numbers(0) == [1, 3, 2]
mixed = [*mixed[:4], (13, 2, 1, (1, 2)), (13, 3, 1, (4, 3))]
found.functions.clear()
assert found.order_of_numbers(1) is None
# The second number of a vector is read first, in a branch: the first pattern draws both, the second one none, then all one more
mixed = [(1, 1, 1, (10,)), (0, 1, 1, np.float32([1])), (0x21, 1, 0, (0, 1)), (0x32, 1, 1, (1,)), (0x32, 1, 1, (1,)), (13, 2, 1, (3, 4))]
mixed += [(16, 1, 1, (5, 1)), (16, 1, 1, (5, 0)), (0x13, 1, 1, (6, 7)), (9, 1, 1, (2, 8, 1)), (0x32, 1, 1, (1,)), (13, 2, 1, (9, 10))]
found.functions.clear()
assert found.order_of_numbers(2) == [4, 3, 10]
number = lambda state: (state, spp_fxmap.step(state, spp_fxmap.VALUE_RANDOM))[1]  # noqa: E731
first, second, third = number(7), number(number(7)), number(number(number(7)))
numbers = spp_fxmap.Numbers(np.array([7, 7]), spp_fxmap.VALUE_RANDOM)
numbers.order = found.order_of_numbers(2)
runner = spp_graph.Run(SimpleNamespace(defaults={}), {}, {}, (4, 4))
result = runner.compute(found.function(2), system={10: np.float32([[0], [2]])}, random=numbers) * spp_fxmap.FULL
assert np.array_equal(result, np.float32([[first - second, third], [spp_fxmap.FULL, first]]))

# The first pixels of noise at 256 x 256, as Painter draws them: with the seeds 0 and 5
corner = np.stack(np.meshgrid(*[(np.arange(2, dtype=np.float32) + 0.5) / 256] * 2), -1)
drawn = spp_graph.PixelRandom(0, corner)
assert (drawn()[..., 0] * 2**23).tolist() == [[4310273, 2131713], [5317393, 7471985]]
assert np.array_equal(drawn(np.array([[False, True]] * 2))[..., 0] * 2**23 == 4310273, [[True, False], [False, False]])
assert (spp_graph.PixelRandom(5, corner)()[0, :, 0] * 2**23).tolist() == [6838793, 7291735]

# Patterns in C are those of numpy: every shape, gray and colored images, added, the highest, over each other, repeated or not, with broken places
if spp_fxmap.library:
    count = 60
    places, halves, turns, given = rng.random((count, 2)) * 1.4 - 0.2, rng.random((count, 2)) ** 2 * 0.5 + 0.004, rng.random((count, 1)), rng.random((count, 1))
    places[3], halves[5, 0], turns[7] = np.nan, 0, np.nan
    pictures = [rng.random((side, 2 * side, 4)).astype(np.float32) for side in (8, 4)]
    kinds = [[kind] for kind in (0, *spp_fxmap.ROUND, *spp_fxmap.FLAT)] + [pictures, [picture[..., :1] for picture in pictures]]
    line = np.zeros((16, 8, 1), np.float32)
    line[2:9, 3] = 0.8  # what is around it is not read
    kinds += [[line, line[::2]], [line[:, :3], line]]
    for number, stamps in enumerate(kinds):
        for channels, is_highest in ((1, False), (1, True), (4, False), (4, True)):
            is_over = channels == 4 and is_highest
            shown, frame = [((True, True), (1, 1)), ((True, False), (1, 1)), ((False, False), (0.5, 0.7))][number % 3]
            chosen, values = rng.integers(0, len(stamps), count), rng.random((count, channels)).astype(np.float32)
            start = rng.random((24, 40, channels)).astype(np.float32)
            expected, fast = start.copy(), start.copy()
            with np.errstate(invalid="ignore"):
                spp_fxmap.draw_in_c(fast, is_highest, is_over, stamps, chosen, values, places, halves, turns, given, shown, (0.1, 0.2), frame)
                if is_over:
                    spp_fxmap.draw_over(expected, stamps, chosen, values, places, halves, turns, given, shown, (0.1, 0.2), frame)
                else:
                    for level, stamp in enumerate(stamps):
                        spp_fxmap.draw_patterns(expected, stamp, is_highest, *(part[chosen == level] for part in (values, places, halves, turns, given)), shown, (0.1, 0.2), frame)
            assert np.abs(expected - fast).max() < 1e-4 and np.abs(fast - start).max() > 0.01, (number, channels, is_highest, np.abs(expected - fast).max())

# Places and sizes that no image can hold are refused before they are counted with integers
for place, half in ((np.nan, 0.1), (np.inf, 0.1), (0.5, np.inf), (1e300, 0.1), (0.5, 1e18), (0.5, 4e18)):
    many = [np.full((3, 2), place), np.full((3, 2), half), np.zeros((3, 1))]
    with np.errstate(all="ignore"):
        assert refuses(spp_fxmap.copies, *many, (True, True), (0, 0), np.ones(2))
        if np.isfinite((place, half)).all() and half > 1:
            assert refuses(spp_fxmap.boxes_of, (8, 8), 0, np.ones((3, 1)), *many, (True, True), (0, 0), (1, 1))

# The images of nodes are kept for those that read the same settings
memory = spp_graph.Memory()
memory.keep(3, {"a": 1, "b": 2.5}, {"b"}, np.float32([[[0.2]]]), 0.1)
memory.keep(3, {"a": 1, "b": 7}, {"a", "b"}, np.float32([[[1]]]), 0.2)
assert memory.find(3, {"a": 5, "b": 2.5})[0] == np.float32(0.2) and memory.find(3, {"a": 1, "b": 7})[1] == {"a", "b"}
assert memory.find(3, {"a": 2, "b": 7}) is None and memory.find(4, {"a": 1, "b": 7}) is None and memory.size == 2
memory.MOST = 1
memory.keep(5, {"a": 1}, {"a"}, np.float32([[[1]]]), 0.3)
assert list(memory.images)[0][0] == 5 and memory.size == 1 and memory.find(3, {"a": 1, "b": 7}) is None

# A loop of pixels: s = 0, then s += 1 until s > x; each pixel leaves it at its own turn
loop = [(1, 2, 1, (8,)), (16, 1, 1, (0, 0)), (0, 1, 1, np.float32([0])), (7, 1, 1, (2, 5))]
loop += [(4, 1, 1, (5,)), (0x1F, 2, 0, (4, 1)), (0, 1, 1, np.float32([1])), (0x12, 1, 1, (4, 6)), (7, 1, 1, (7, 5))]
loop += [(spp_graph.LOOP, 1, 1, (3, 5, 8, 0, 0)), (4, 1, 1, (5,)), (12, 1, 1, (9, 10))]
places = np.float32([[[0, 0], [1.5, 0], [6, 0]]])
turns = spp_graph.Run(found, {}, {}, (1, 3)).compute(spp_graph.without_unused(loop), places, rows=np.s_[:], slots={})
assert turns[0, :, 0].tolist() == [1, 2, 7], turns

# What takes too much memory is refused before it is asked for
assert spp_graph.Function([(0, 4, 1, np.zeros(4)), (0, 1, 1, np.zeros(1)), (0x12, 4, 1, (0, 1)), (0x17, 4, 1, (2,))]).most_held() == 8
tree = spp_fxmap.Tree(SimpleNamespace(graph=None))
for counts in (spp_fxmap.MOST_PATTERNS * 2, 1e30, np.nan):
    tree.word, tree.compute = lambda at: 1, lambda *_, counts=counts: np.float32([[counts]])
    try:
        tree.iterate(0x8B, 0, np.array([1]), np.zeros((1, 2)), np.zeros((1, 1)), 0)
        raise AssertionError("too many patterns")
    except fx.Unsupported as error:
        assert "too many" in str(error)

# Each operation of the pixel processors in C is that of numpy, on odd numbers too, and so is the loop above
if spp_pixels.library:
    pictures = [rng.random((8, 16, 1)).astype(np.float32), rng.random((5, 3, 4)).astype(np.float32), rng.random((1, 1, 4)).astype(np.float32)]
    x, y = np.meshgrid((np.arange(300, dtype=np.float32) + 0.5) / 300, (np.arange(6, dtype=np.float32) + 0.5) / 6)
    run = spp_graph.Run(found, {}, {}, (6, 300))

    def compare(code, name):
        code = [*code, (0x11, 1, 1, (len(code) - 1,))] if code[-1][2] == 2 else code
        function = spp_graph.without_unused(code)
        with np.errstate(all="ignore"):
            slow = np.broadcast_to(run.compute(function, np.stack([x, y], -1), pictures, np.s_[:], slots={}), (6, 300, code[-1][1] if code[-1][2] else 1))
        fast = spp_pixels.drawn(function, lambda instruction: run.compute(spp_graph.Function([instruction])), {}, pictures, (6, 300), 0)
        assert np.allclose(*(np.nan_to_num(image, nan=7, posinf=1e9, neginf=-1e9) for image in (slow, fast)), 1e-5, 1e-5), name

    for odd in (0.0, -2.5, 3e9, 1e-30, np.nan):
        # 3 and 4: numbers from -7 to 7 and an odd one, 6 and 7: whole ones from -7 to 6, 8 and 9: truths, 10 and 11: a pair, a triple
        start = [(1, 2, 1, (8,)), (0, 2, 1, np.float32([14, 14])), (0, 2, 1, np.float32([-7, -7])), (0x14, 2, 1, (0, 1)), (0x12, 2, 1, (3, 2))]
        start += [(0, 1, 1, np.float32([odd])), (16, 1, 1, (4, 0)), (16, 1, 1, (4, 1)), (0x11, 1, 2, (6,)), (0x11, 1, 2, (7,)), (0x1F, 2, 0, (6, 7)), (0x21, 2, 0, (6, 5)), (13, 2, 1, (6, 5)), (13, 3, 1, (4, 7))]
        for operation in (*spp_pixels.UNARY, 0x26, 0x27, 0x32):
            compare([*start, (operation, 1, 1, (6,))], (odd, operation))
        for operation in (*spp_pixels.BINARY, *spp_pixels.TESTS, 0x2E):
            for operands in ((6, 7), (5, 6), (7, 5)):
                compare([*start, (operation, 2 if operation == 0x2E else 1, 0 if operation in spp_pixels.TESTS else 1, operands)], (odd, operation, operands))
            if operation not in (0x2E, 0x36):
                compare([*start, (operation, 1, 0 if operation in spp_pixels.TESTS else 2, (8, 9))], (operation, "whole"))
        for operation, kind, operands in ((0x17, 2, (8,)), (0x23, 2, (8,)), (0x1A, 0, (10, 11)), (0x1B, 0, (10, 11)), (0x1C, 0, (10,)), (0x2D, 1, (12,)), (0x18, 1, (4, 12)), (0x18, 1, (13, 13)), (9, 1, (10, 6, 5)), (12, 1, (5, 6))):
            compare([*start, (operation, 1, kind, operands)], (odd, operation))
        compare([*start, (0x2F, 2, 1, (4, 12, 6))], (odd, "mix"))
        for image in range(3):
            for is_smooth in (0, 1):
                compare([*start, (0x34, 4, 1, (3, image, is_smooth))], (image, is_smooth))
    compare(loop[:-1] + [(12, 1, 1, (9, 10))], "loop")

# Patterns with colors go over each other in order, by the alpha of their value
canvas = np.zeros((2, 2, 4), np.float32)
values, whole = np.float32([(1, 0, 0, 1), (0, 1, 0, 0.5)]), np.ones((2, 2))
spp_fxmap.draw_over(canvas, [0], np.zeros(2, int), values, whole / 2, whole / 2, np.zeros((2, 1)), np.zeros((2, 1)), (False, False), (0, 0), np.ones(2))
assert close(canvas, (0.5, 0.5, 0, 1))
# The blurs and warps of pixels.c are those of numpy
if spp_pixels.library:
    chance = np.random.default_rng(1)
    for shape in ((90, 70, 1), (5, 7, 4), (150, 40, 3)):
        image, by = chance.random(shape, np.float32), chance.random((*shape[:2], 2), np.float32)
        for wrap, length, way in itertools.product((False, True), (1.3, 3, 7.6, 90.5), ((0, 1), (1, 0), (1, 1), (-1, 1))):
            assert abs(spp_pixels.averaged(image, length, *way, wrap) - fx.box_averaged(image, length, *way, wrap)).max() < 2e-6
        for repeats in ((1, 1), (0, 1), (0, 0)):
            right, down = ((by - fx.shifted(by, *step, True))[..., 0] * np.float32(0.4) for step in ((0, -1), (-1, 0)))
            expected = spp_graph.by_rows(lambda x, y, rows: spp_graph.read_at(image, x + right[rows], y + down[rows], repeats), shape[:2])
            assert abs(spp_pixels.warped(image, by, 0.4, 0.4, repeats) - expected).max() < 1e-6
    image[2, 3] = np.nan
    assert spp_pixels.averaged(image, 5, 1, 1, True) is None  # it would spread along the line

print("ok")
