"""Checks of the conversion without Painter; needs neither Painter nor a project."""

import io
import json
import struct
import tempfile
import zipfile
from pathlib import Path

import h5py
import numpy as np

import spp_brush
import spp_contents
import spp_effects
import spp_fills
import spp_masks
import spp_offline
import spp_presets
import spp_stack
from spp2tcraft import Choices

SIZE = (32, 32)


def square_mesh(material=0, parts=1):
    """Two triangles over the left half of the UV square, as a .glb, for each mesh part."""
    uv = np.float32([[0, 0], [0.5, 0], [0.5, 1], [0, 1]]).tobytes()
    faces = np.uint32([0, 1, 2, 0, 2, 3]).tobytes()
    primitive = {"attributes": {"TEXCOORD_0": 0}, "indices": 1, "material": 0}
    gltf = {
        "meshes": [{"primitives": [{"attributes": {"TEXCOORD_0": 0}, "indices": 1, "material": material}]}],
        "meshes": [{"name": "part", "primitives": [primitive] * parts}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC2"},
            {"bufferView": 1, "componentType": 5125, "count": 6, "type": "SCALAR"},
        ],
        "bufferViews": [{"buffer": 0, "byteLength": len(uv)}, {"buffer": 0, "byteOffset": len(uv), "byteLength": len(faces)}],
    }
    text = json.dumps(gltf).encode()
    return b"glTF" + struct.pack("<IIII", 2, 0, len(text), 0x4E4F534A) + text + struct.pack("<II", len(uv + faces), 0x4E4942) + uv + faces


def test_islands():
    for number in (0, 3):  # the materials before it are not on the mesh
        inside = spp_offline.islands(square_mesh(number), 0, SIZE)
        assert inside[:, :16].all() and not inside[:, 17:].any()
    right, down = (spp_offline.islands(square_mesh(), 0, SIZE, joined=axis) for axis in (1, 0))
    assert not right[:, 0].any() and right[:, 1:16].mean() > 0.9 and not right[:, 17:].any()
    assert not down[0].any() and down[1:, :16].mean() > 0.9 and not down[:, 17:].any()
    # The mesh is in the first UV tile: at the bottom left of three columns and two rows
    tiled = spp_offline.islands(square_mesh(parts=2), 0, (64, 96), grid=(0, 1, 3, 2))
    assert tiled[32:, :16].all() and not tiled[:32].any() and not tiled[:, 17:].any()


def test_padding_goes_on_around_the_islands():
    inside = np.zeros((40, 40), bool)
    inside[10:14, 10:14] = True
    source = spp_offline.padding_source(np.flatnonzero(inside), (40, 40)).reshape(40, 40)
    assert inside.reshape(-1)[source].all()
    assert (source[inside] == np.flatnonzero(inside)).all()
    assert source[12, 15] == 12 * 40 + 13


def test_color_modes_are_twice_as_bright():
    below, layer = np.float32([[[0.139, 0.186, 0.458]]]), np.float32([[[0.1, 0.319, 0.019]]])
    for mode, expected in (("Color", (0.287, 0.916, 0.055)), ("Value", (0.194, 0.259, 0.638)), ("Tint", (0.448, 0.916, 0.278))):
        assert np.abs(spp_stack.BLENDS[mode](below, layer) - expected).max() < 0.01, mode


def layer(uid, color, opacity=1.0, mode=2, kind="DataSourceUniform"):
    linear = tuple(spp_offline.decoded(np.float32(color), "color").tolist())  # as the document keeps it
    source = {"": kind, "channelTypes": 1, "color": linear, "opacity": 1.0, "uid": uid + 2}
    fill = {"": "DataActionFill", "uid": uid + 1, "enabled": 255, "tags": 0, "projection": 0, "uvSamplingWrap": 3, "perChannelBlending": [], "sources": [source]}
    blending = [{"channelTypes": 1, "blendingMode": mode, "opacity": opacity}]
    return {
        "": "DataLayerColor", "uid": uid, "label": f"layer {uid}", "enabled": 255, "maskActions": None, "maskEnabled": 255, "maskInitial": 1,
        "enabledMeshDefault": 255, "enabledMeshList": [], "perChannelBlending": blending, "actions": {"items": [fill]},
    }  # fmt: skip


class Project:
    """What the converter uses of an SppFile, with `final` as the finished base color."""

    def __init__(self, layers, final):
        stack = {"channels": [{"type": 1, "userName": "", "format": 0}], "stack": {"items": layers}}
        self.materials = [{"uid": 1, "sceneMaterialName": "m", "useUVTiles": 0, "resolutionLog2": (5, 5), "stacks": [stack]}]
        self.final = final
        self.is_directx, self.versions = False, {}

    def mesh(self):
        return square_mesh(), ["m"]

    def image(self, url):
        return np.linspace(0, 65535, SIZE[1], dtype=np.uint16)[None, :, None].repeat(SIZE[0], 0).repeat(3, 2), None

    def is_current(self, material, bit, tile=None):
        return True

    def cached(self, material, tile=None, bits=None):
        return {1: (self.final, np.ones(SIZE, np.float32))}


def converted(layers, final, choices=Choices()):
    """(converter, base color its layers give) after `prepare`."""
    project = Project(layers, final)
    converter = spp_offline.OfflineConverter(project, spp_offline.Renderer(project), None, None, choices, lambda line: None)
    details, document = spp_offline.spp_project.read_project(project)
    converter.details, converter.modes = details["layers"], document["modes"]
    material = document["materials"][0]
    converter.prepare(material)
    state = np.zeros((*SIZE, 3), np.float32), np.zeros(SIZE, np.float32)
    for found in material["stacks"][0]["layers"]:
        blend = converter.modes[str(found["uid"])]["basecolor"]
        if found["enabled"] and blend["mode"] != "Disable" and found["uid"] not in choices.skipped_layers:
            values, alpha = converter.export(found["uid"], "basecolor", "color")
            state = spp_stack.over(state, spp_offline.decoded(values / 65535, "color"), alpha / 65535 * blend["opacity"] / 100, blend["mode"], "color")
    return converter, material["stacks"][0]["layers"], spp_offline.encoded(state[0], "color")


def linear_mix(a, b, amount):
    mixed = spp_offline.decoded(np.float32(a), "color") * (1 - amount) + spp_offline.decoded(np.float32(b), "color") * amount
    return np.broadcast_to(spp_offline.encoded(mixed, "color"), (*SIZE, 3)).astype(np.float32)


RED, GREEN, BLUE = (0.8, 0.2, 0.1), (0.1, 0.7, 0.2), (0.2, 0.3, 0.9)
UNKNOWN = "DataSourceVectorial"


def test_layers_that_can_be_computed_stay():
    final = linear_mix(RED, BLUE, 0.5)
    converter, layers, result = converted([layer(10, RED), layer(20, BLUE, 0.5)], final)
    assert [found["uid"] for found in layers] == [10, 20] and not converter.warnings
    assert np.abs(result - final).max() < 0.002


def test_a_layer_that_cannot_be_computed_is_made_up_for():
    # The hidden recipe: green over the lower half
    final = linear_mix(RED, BLUE, 0.5).copy()
    final[16:] = linear_mix(GREEN, BLUE, 0.5)[16:]
    converter, layers, result = converted([layer(10, RED), layer(15, GREEN, kind=UNKNOWN), layer(20, BLUE, 0.5)], final)
    assert [found["name"] for found in layers if found["enabled"]] == ["layer 10", "layer 15", "layer 20"] and len(layers) == 3
    assert not converter.warnings  # it holds what it shows
    values, alpha = converter.export(15, "basecolor", "color")
    assert not alpha[:16].any() and np.abs(values[16:] / 65535 - GREEN).max() < 0.005
    assert np.abs(result - final).max() < 0.005


def test_the_result_is_corrected_where_it_differs():
    final = linear_mix(RED, RED, 0).copy()
    final[:8, :8] = GREEN
    _, layers, result = converted([layer(10, RED)], final)
    assert layers[-1]["name"] == spp_offline.RESULT_NAME
    assert np.abs(result - final).max() < 0.002


def test_a_skipped_layer_does_not_come_back():
    final = linear_mix(RED, BLUE, 0.5)
    for kind in ("DataSourceUniform", "DataSourceUnknown"):  # one that can be computed, one that cannot
        _, layers, result = converted([layer(10, RED), layer(20, BLUE, 0.5, kind=kind)], final, Choices(skipped_layers={20}))
        assert spp_offline.RESULT_NAME not in [found["name"] for found in layers]
        assert np.abs(result - RED).max() < 0.002


def gray_fill(uid, gray, mode="Normal", opacity=1.0, **more):
    source = {"": "DataSourceUniform", "channelTypes": 0, "color": (gray,) * 3, "opacity": 1.0, "uid": uid + 1}
    blending = [{"blendingMode": spp_offline.spp_project.MODES.index(mode), "channelTypes": 0, "opacity": opacity}]
    given = {"": "DataActionFill", "uid": uid, "enabled": 255, "tags": 0, "projection": 0, "uvSamplingWrap": 3, "perChannelBlending": blending, "sources": [source]}
    return {**given, "label": f"fill {uid}", **more}


def test_every_action_of_a_mask_becomes_an_effect():
    limits = {"inputMinimum": 0.5, "inputMaximum": 1.0, "gamma": 1.0, "outputMinimum": 0.0, "outputMaximum": 1.0}
    levels = {"": "DataActionFilterLevels", "uid": 40, "label": "", "levels": {"clamp": 1, **{name: (value,) * 3 for name, value in limits.items()}}}
    unknown = gray_fill(50, 0.1, label="unknown")
    unknown["sources"][0][""] = "DataSourceSmudge"
    anchor = {"": "DataActionAnchor", "uid": 60, "label": "point"}
    reader = gray_fill(80, 0, "Multiply")
    reader["sources"][0] |= {"": "DataSourceReference", "reference": {"source": 60, "bindings": []}, "alphaMatte": 0, "levels": dict(levels["levels"], inputMinimum=(0.0,) * 3)}
    below, above = layer(10, RED), layer(20, BLUE)
    below["maskInitial"] = 0
    below["maskActions"] = {"items": [gray_fill(12, 0.8), gray_fill(30, 0.9, "Linear dodge"), gray_fill(32, 0.3, "Multiply", 0.5, enabled=0), gray_fill(34, 0.85, "Multiply"), levels, anchor]}
    above["maskActions"] = {"items": [gray_fill(70, 0.5), reader, unknown]}
    project = Project([below, above], None)
    converter = spp_offline.OfflineConverter(project, spp_offline.Renderer(project), None, None, Choices(), lambda line: None)
    files = {}
    converter.write = lambda name, encode, *args: files.update({name: args})

    mask, covers_all = converter.mask(10)
    effects = mask["effects"]
    # Going over white is limited at once in Painter, at the end in TextureCraft
    assert [effect["name"] for effect in effects] == ["fill 12", "fill 30", "fill 32", "Clamp", "fill 34", "Levels", "point"] and not covers_all
    assert [effect["visible"] for effect in effects] == [True, True, False, True, True, True, True]
    assert effects[2]["blend"] == "Multiply" and effects[2]["opacity"] == 0.5 and np.allclose(effects[1]["kind"]["Fill"]["source"]["Uniform"], 0.9)
    assert abs(converter.renderer.mask(below) - 0.7).max() < 1e-3 and abs(effects[5]["kind"]["Levels"]["in_low"] - 0.5) < 1e-3

    effects = converter.mask(20)[0]["effects"]
    assert effects[1]["kind"]["Fill"]["source"] == {"Anchor": {"anchor": converter.anchors[60], "channel": "BaseColor"}} and effects[1]["blend"] == "Multiply"
    assert effects[2]["name"] == "unknown (not computed)" and not effects[2]["visible"] and "unknown (smudge)" in converter.incomplete[0]
    assert not files


def test_an_anchor_point_inside_a_mask_stays_live_with_its_levels():
    below, above = layer(10, RED), layer(20, BLUE)
    below["maskActions"] = {"items": [gray_fill(12, 0.8), {"": "DataActionAnchor", "uid": 60, "label": "point"}, gray_fill(30, 0.5)]}
    limits = {"inputMinimum": 0.5, "inputMaximum": 1.0, "gamma": 1.0, "outputMinimum": 0.0, "outputMaximum": 1.0}
    reader = gray_fill(80, 0)
    chosen = {"clamp": 1, **{name: (value,) * 3 for name, value in limits.items()}}
    reader["sources"][0] |= {"": "DataSourceReference", "reference": {"source": 60, "bindings": []}, "alphaMatte": 0, "levels": chosen}
    above["maskActions"] = {"items": [reader]}
    project = Project([below, above], None)
    converter = spp_offline.OfflineConverter(project, spp_offline.Renderer(project), None, None, Choices(), lambda line: None)
    converter.material = project.materials[0]
    converter.mask(10)
    fill, levels = converter.mask(20)[0]["effects"]
    assert fill["kind"]["Fill"]["source"]["Anchor"]["anchor"] == converter.anchors[60] and abs(levels["kind"]["Levels"]["in_low"] - 0.5) < 1e-3
    assert abs(converter.renderer.mask(above) - 0.6).max() < 1e-3
    converter.empty.add((10, spp_offline.bit_of("user0")))
    assert converter.export(10, "user0 green", "scalar")[0].shape == (*SIZE, 1)  # nothing in a channel split in three


def generator_fill(uid, name, maps, **changed):
    neutral = {"balance": 0.5, "contrast": 0.0, "curvature_mode": 4, "texture_scale": 1.0}
    keys = spp_offline.spp_generators.GENERATORS[name][1].split()
    values = {key: changed.get(key, next((value for end, value in neutral.items() if key.endswith(end)), 0)) for key in keys}
    inputs = [{"input": {"identifier": key}, "source": {"": "map", "map": key}} for key in maps]
    found = gray_fill(uid, 0)
    found["sources"][0] |= {"": "DataSourceProcedural", "procedural": {"name": name, "values": values, "sourcesInputs": inputs}}
    return found


def test_generators_are_live_when_alike_and_hidden_beside_their_pixels_otherwise():
    maps = {key: np.random.default_rng(1).random((*SIZE, 1), np.float32) for key in ("ambient_occlusion", "curvature")}
    base, module = layer(10, RED), spp_offline.spp_generators
    base["maskActions"] = {
        "items": [
            generator_fill(20, "mg_ambient_occlusion", maps, ao_balance=0.4, ao_invert=1),
            generator_fill(30, "mg_curvature", maps, curvature_medium=1.0),
        ]
    }
    project = Project([base], None)
    renderer = spp_offline.Renderer(project)
    converter = spp_offline.OfflineConverter(project, renderer, None, None, Choices(), lambda line: None)
    converter.write, converter.stored_map = (lambda *args: None), maps.get
    renderer.generator_source = lambda size, part=None: lambda source: maps[source["map"]]
    name, settings = spp_offline.spp_project.substance_name, spp_offline.spp_effects.settings_of
    try:
        spp_offline.spp_project.substance_name = lambda procedural: procedural["name"]
        module.settings_of = spp_offline.spp_effects.settings_of = lambda procedural: procedural["values"]
        live, pixels, hidden = converter.mask(10)[0]["effects"]
    finally:
        spp_offline.spp_project.substance_name = name
        module.settings_of = spp_offline.spp_effects.settings_of = settings
    generator = live["kind"]["Generator"]
    assert generator["kind"] == "AmbientOcclusion" and generator["section"]["balance"] == 0.4 and generator["section"]["invert"]
    assert converter.results == {20: "editable", 30: "pixels"} and pixels["kind"] == "Paint" and pixels["visible"]
    assert hidden["kind"]["Generator"]["detail"]["weights"][4] == 1 and not hidden["visible"] and converter.twins == 1


def test_generators_of_a_content_are_read_from_the_mask_of_a_layer_below():
    maps = {"ambient_occlusion": np.random.default_rng(1).random((*SIZE, 1), np.float32)}
    base, module = layer(10, RED), spp_offline.spp_generators
    drawn = generator_fill(20, "mg_ambient_occlusion", maps, ao_balance=0.4)
    drawn["sources"][0]["channelTypes"] = spp_offline.EVERY_CHANNEL
    base["actions"]["items"].append(drawn)
    project = Project([base], None)
    renderer = spp_offline.Renderer(project)
    converter = spp_offline.OfflineConverter(project, renderer, None, None, Choices(), lambda line: None)
    converter.material, converter.write, converter.stored_map = project.materials[0], (lambda *args: None), maps.get
    renderer.generator_source = lambda size, part=None: lambda source: maps[source["map"]]
    name, settings = spp_offline.spp_project.substance_name, spp_offline.spp_effects.settings_of
    try:
        spp_offline.spp_project.substance_name = lambda procedural: procedural["name"]
        module.settings_of = spp_offline.spp_effects.settings_of = lambda procedural: procedural["values"]
        builder = spp_offline.spp_contents.ContentBuilder(converter, base, {"BaseColor": {"mode": "Normal", "opacity": 1}})
        assert builder.channel("basecolor", ("BaseColor", "baseColor", "color"), False)
    finally:
        spp_offline.spp_project.substance_name = name
        module.settings_of = spp_offline.spp_effects.settings_of = settings
    (_, mask, anchors, is_live), = builder.helpers.values()
    generator, _, curve, color = mask["effects"]
    assert is_live and generator["kind"]["Generator"]["kind"] == "AmbientOcclusion" and generator["visible"]
    assert "Levels" in curve["kind"] and color["id"] == anchors["color"]  # its gray is in sRGB
    assert builder.join()[2][-1]["kind"]["Material"]["sources"] == {"BaseColor": {"Anchor": {"anchor": color["id"], "channel": "BaseColor"}}}


def test_a_fill_draws_a_substance_from_the_maps_it_reads():
    given = [{"input": {"identifier": "position"}, "source": {"": "DataSourceUniform", "color": (0.5, 0.5, 1.0)}}]
    drawn, action = {"urlToSbsRes": "/drawn?version=1.sbsar", "sourcesInputs": given}, layer(10, RED)["actions"]["items"][0]
    action["uvTransformation"] = {"rotation": 0, "translation": (0, 0), "scaleFactors": (1, 1)}
    assert spp_offline.reads_images(action, drawn, 1) and not spp_offline.reads_images(action, {**drawn, "sourcesInputs": []}, 1)
    assert not spp_offline.reads_images({**action, "projection": 2}, drawn, 1)
    assert not spp_offline.reads_images(action, {**drawn, "urlToSbsRes": "/baked_lighting_stylized?version=1.sbsar"}, spp_effects.MASK)
    read = spp_offline.Renderer(Project([], None)).generator_source(SIZE)
    assert read(given[0]["source"]).tolist() == [[[0.5, 0.5, 1.0]]]


def test_a_generator_reads_a_layer_that_is_not_everywhere():
    """Black shows around what it holds, or a flat normal in the format of DirectX."""
    renderer = spp_offline.Renderer(Project([], None))
    plain = {"inputMinimum": [0] * 4, "inputMaximum": [1] * 4, "gamma": [1] * 4, "outputMinimum": [0] * 4, "outputMaximum": [1] * 4, "clamp": 0}
    half = np.float32([[1, 0]])
    for bit, held, expected in ((2, [0.8], [[0.8], [0]]), (spp_offline.bit_of("normal"), [0.6, 0.9, 1], [[0.6, 0.1, 1], [0.5, 0.5, 1]])):
        renderer.anchors, renderer.materials = {5: ({"uid": 1}, "actions", None)}, {1: {"stacks": [{"channels": [{"type": bit, "format": 0}]}]}}
        renderer.anchor = lambda source, channel, held=held: (np.tile(np.float32(held), (1, 2, 1)), half)
        source = {"": "DataSourceReference", "opacity": 1, "alphaMatte": 0, "levels": plain, "reference": {"source": 5, "bindings": [{"output": 0, "source": bit}]}}
        assert np.allclose(renderer.generator_source(SIZE)(source)[0], expected)


def test_an_action_without_equivalent_becomes_its_own_pixels():
    project = Project([layer(10, RED)], None)
    converter = spp_offline.OfflineConverter(project, spp_offline.Renderer(project), None, None, Choices(), lambda line: None)
    files = []
    converter.write = lambda name, encode, *args: files.append(args)
    project.materials[0]["stacks"][0]["stack"]["items"][0]["maskActions"] = {"items": []}
    builder = spp_masks.MaskBuilder(converter, converter.renderer.layers[10])
    before = np.full((*SIZE, 1), 0.8, np.float32)
    drawn = np.full((*SIZE, 1), 0.9, np.float32), np.zeros(SIZE, np.float32)
    drawn[1][:8] = 0.5
    after = spp_stack.over((before, np.ones(SIZE, np.float32)), *drawn, "LinearDodge", "scalar")[0]
    assert not builder.draw("dodge", gray_fill(1, 0.9), drawn, before, after, True, "Linear dodge", 1.0)
    values, coverage = (part / 65535 for part in files[0][:2])
    assert builder.effects[0]["kind"] == "Paint" and builder.effects[0]["blend"] == "Normal" and not coverage[8:].any()
    assert np.abs(before + (values - before) * coverage[..., None] - after).max() < 1e-3


def test_images_and_blurs_as_texturecraft_draws_them():
    image = np.random.default_rng(2).uniform(0, 1, (8, 8, 1)).astype(np.float32)
    for turned, wrap in ((0.0, spp_effects.REPEAT), (0.4, spp_effects.NO_REPEAT)):
        action = {"uvTransformation": {"scaleFactors": (2.0, 1.5), "rotation": turned, "translation": (0.1, -0.2)}}
        expected, drawn = spp_effects.placed(image, SIZE, (2.0, 1.5), turned, (0.1, -0.2), wrap)
        values, inside = spp_fills.shown_image(image, spp_fills.place_of(action), SIZE, spp_fills.WRAPS[wrap], "BilinearHq")
        assert (inside == drawn).mean() > 0.99 and np.abs(values - expected)[drawn == 1].max() < 1e-3
    dot = np.zeros((*SIZE, 1), np.float32)
    dot[0, 16] = 1
    assert abs(spp_masks.box_blurred(dot, 2, True).sum() - 1) < 1e-4 and spp_masks.box_blurred(dot, 2, False).sum() < 0.7


def test_a_layer_with_an_image_stays_a_fill():
    y, x = np.mgrid[:32, :16]  # one texel for each of the texture
    pixels = np.stack([x * 16, y * 8, np.full_like(x, 90), np.where(x < 8, 255, 64)], -1).astype(np.uint8)
    pictured, uid = layer(10, RED), 10
    fill = pictured["actions"]["items"][0]
    space = {"main": 0, "workflowLegacy": 0}
    fill["sources"][0] |= {"": "DataSourceBitmap", "bitmap": {"urlToBitmapRes": "resource://x/leaf?version=1.image", "alphaType": 0, "colorSpaceOverride": space}}
    fill |= {"filtering": 2, "uvTransformation": {"scaleFactors": (2.0, 1.0), "rotation": 0.0, "translation": (0.25, 0.0), "scaleMode": 0}}
    project = Project([pictured], None)
    project.image = lambda url: (pixels, None)
    converter = spp_offline.OfflineConverter(project, spp_offline.Renderer(project), None, None, Choices(), lambda line: None)
    converter.material, files = project.materials[0], {}
    converter.write = lambda name, encode, *args: files.update({name: args})
    channels = {"basecolor": spp_offline.CHANNELS["basecolor"]}
    images = {"basecolor": converter.export(uid, "basecolor", "color")}
    given = {"id": 5, "name": "leaf", "mask": None}
    assert converter.live_fill(uid, given, channels, images)
    found = given["kind"]["Fill"]
    image, alpha = found["sources"]["BaseColor"]["Image"]["name"], given["mask"]["effects"][0]
    assert found["projection"]["Uv"]["scale"] == [2, 1] and {f"resources/{image}", f"resources/{alpha['kind']['Fill']['source']['Image']['name']}"} == set(files)
    assert alpha["blend"] == "Multiply" and alpha["kind"]["Fill"]["projection"] == found["projection"] and image.startswith("leaf")
    fill["sources"][0]["bitmap"]["colorSpaceOverride"] = {"main": 0, "workflowLegacy": spp_effects.LEGACY_LINEAR}
    given = {"id": 6, "name": "leaf", "mask": None}
    assert not converter.live_fill(uid, given, channels, images)  # not what Painter shows: hidden above its pixels
    assert "kind" not in given and not converter.layers[converter.beside[6]]["visible"]


def test_a_selection_on_the_baked_colors_stays_live():
    project = Project([masked := layer(10, RED)], None)
    pixels = np.zeros((*SIZE, 3), np.uint8)
    pixels[:8] = 255, 0, 0
    project.image = lambda url: (pixels, None)
    source = {"urlToBitmapRes": "ids", "alphaType": 0}
    selection = {"": "DataActionFilterColorSelection", "uid": 40, "label": "", "sourceBitmap": source, "selectedColors": [{"value": (1.0, 0, 0)}], "outputColor": (1.0,) * 3}
    masked["maskActions"], masked["maskInitial"] = {"items": [{**selection, "tolerance": 0.1, "hardness": 1.0}]}, 0
    project.materials[0]["additionalMaps"] = [{"usage": 0, "urlToBitmapRes": "ids"}]
    converter = spp_offline.OfflineConverter(project, spp_offline.Renderer(project), None, None, Choices(), lambda line: None)
    converter.write = lambda name, encode, *args: None
    for baked in (pixels / np.float32(255), None):
        converter.stored_map = lambda name: baked
        kind = converter.mask(10)[0]["effects"][0]["kind"]
        assert kind == ({"ColorSelection": {"colors": [[1.0, 0, 0]], "tolerance": 0.1}} if baked is not None else "Paint")


def test_the_height_is_corrected_where_its_slope_would_show():
    final = np.zeros((*SIZE, 1), np.float32)
    final[:8, :8] = 0.001
    project = Project([], final)
    project.materials[0]["stacks"][0]["channels"][0]["type"] = 2
    project.materials[0]["resolutionLog2"] = (12, 12)
    project.cached = lambda material, tile=None, bits=None: {2: (final, np.ones(SIZE, np.float32))}
    converter = spp_offline.OfflineConverter(project, spp_offline.Renderer(project), None, None, Choices(), lambda line: None)
    converter.material = project.materials[0]
    assert converter.correct({"name": "m"}, [], {"bits": [2]}, {})


def test_finished_normals_keep_their_direction():
    normal = spp_stack.pack(np.float32([[[0.25, 0.5, 1]]]))
    longer = (normal * 2 - 1) * 2 / 2 + 0.5
    assert longer.max() > 1
    project = Project([], None)
    project.cached = lambda material, tile=None, bits=None: {1 << 22: (np.broadcast_to(longer, (*SIZE, 3)), np.ones(SIZE, np.float32))}
    converter = spp_offline.OfflineConverter(project, spp_offline.Renderer(project), None, None, Choices(), lambda line: None)
    converter.material = project.materials[0]
    (image,) = converter.correct({"name": "m"}, [], {"bits": [1 << 22]}, {})[0].values()
    assert np.abs(image[0] - normal).max() < 1e-3


def test_the_method_of_the_normals_is_the_one_of_the_project():
    project = Project([], None)
    for setting, is_sharp in (({}, False), ({"height2NormalMethod": 0}, False), ({"height2NormalMethod": 1}, True)):
        project.materials[0] |= setting
        assert spp_offline.spp_project.read_project(project)[1]["materials"][0]["is_sharp"] == is_sharp


def test_half_recomputed_textures():
    size, half = (128, 128), 64
    block, spp_offline.BLOCK = spp_offline.BLOCK, half
    try:
        ramp = np.broadcast_to(np.linspace(0.3, 0.6, 128, dtype=np.float32)[:, None, None], (*size, 1))
        joined = [np.ones(size, bool)] * 2
        old = ramp.copy()
        old[:half, half:] *= 0.5
        assert spp_offline.out_of_date(old, joined, ramp) == (True, {(0, 1)})
        assert spp_offline.out_of_date(old, joined, np.zeros_like(ramp)) == (True, set())  # the layers prove nothing
        assert not spp_offline.out_of_date(ramp, joined, ramp)[0]
        assert not spp_offline.out_of_date(old, joined, old)[0]  # the layers have the same corner
        side = ramp.copy()
        side[:, half:] *= 0.5
        crossing = side.copy()
        crossing[:half] *= 0.7
        for natural in (side, crossing):
            assert not spp_offline.out_of_date(natural, joined)[0]
        assert not spp_offline.out_of_date(old, [np.zeros(size, bool)] * 2)[0]  # other UV islands start there
    finally:
        spp_offline.BLOCK = block


def test_a_filter_reads_the_other_channels_of_its_layer():
    project = Project([{**layer(10, RED), "actions": {"items": []}}], None)
    project.materials[0]["stacks"][0]["channels"].append({"type": 128, "userName": "", "format": 0})
    renderer = spp_offline.Renderer(project)
    items = layer(10, RED)["actions"]["items"]
    items[0]["sources"][0]["channelTypes"] = 1 | 128
    values, alpha = renderer.before(renderer.layers[10], items, 128)
    assert values.shape == (*SIZE, 1) and np.abs(values - np.mean(items[0]["sources"][0]["color"])).max() < 1e-6 and alpha.all()
    assert renderer.before(renderer.layers[10], items, 2) is None and renderer.before(renderer.layers[10], [], 128) is None


def test_bands_change_nothing():
    noise = np.random.default_rng(0).random((600, 300, 4), np.float32)
    plain = np.float32([[[0.2, 0.5, 0.7]]]), np.ones((1, 1), np.float32)
    for below in ((noise[::-1, :, :3], noise[::-1, :, 3]), plain):
        for layer in ((noise[..., :3], noise[..., 3]), (noise[..., :3], plain[1])):
            found = spp_stack.over(below, *layer, "Overlay", "color"), spp_stack.over_at_once(*below, *layer, "Overlay", "color")
            assert all(np.array_equal(a, b) for a, b in zip(*found, strict=True))


def test_images_are_kept_compressed():
    size, spp_offline.KEPT_SIZE = spp_offline.KEPT_SIZE, 5000
    try:
        images = spp_offline.Images()
        added = {n: (np.full((*SIZE, 1), n, np.float32), np.eye(32, dtype=np.float32)) for n in range(4)} | {4: None, 5: np.random.default_rng(0).random(SIZE)}
        for key, image in added.items():
            images[key] = image
        assert 5 in images.last and 0 in images.packed and images[4] is None
        for key in range(4):
            assert all((a == b).all() and a.dtype == b.dtype for a, b in zip(images[key], added[key], strict=True))
        assert 5 not in images  # it does not get smaller
    finally:
        spp_offline.KEPT_SIZE = size


def test_images_are_computed_again_when_what_they_read_changes():
    renderer = spp_offline.Renderer(Project([layer(10, RED), layer(20, BLUE)], None))
    computed = []

    def shown(uid):
        def compute():
            computed.append(uid)
            return renderer.is_shown(renderer.layers[uid], 1)
        return renderer.keep(("outer", uid), lambda: np.array([renderer.keep(("inner", uid), lambda: np.array([compute()]))[0]]))[0]

    assert shown(10) and shown(20) and computed == [10, 20]
    renderer.hidden.add(20)
    assert shown(10) and not shown(20) and computed == [10, 20, 20]
    renderer.left_out.add((10, 1))
    assert not shown(10) and not shown(20) and computed == [10, 20, 20, 10]
    renderer.hidden.discard(20)
    assert shown(20) and computed == [10, 20, 20, 10]


def test_only_what_is_lost_is_listed():
    final = linear_mix(RED, BLUE, 0.5).copy()
    final[16:] = linear_mix(GREEN, BLUE, 0.5)[16:]
    hidden, unused = {**layer(11, GREEN, kind=UNKNOWN), "enabled": 0}, layer(12, GREEN, mode=0, kind=UNKNOWN)
    lost = [layer(uid, GREEN, kind=UNKNOWN) for uid in range(100, 170, 10)]
    converter, layers, _ = converted([layer(10, RED), hidden, unused, *lost, layer(20, BLUE, 0.5)], final)
    assert len(converter.warnings) == 1 and converter.warnings[0].endswith("vectorial: layer 100, layer 110, layer 120, layer 130, layer 140… (+2)")
    # A layer whose loss does not show
    assert not converted([layer(10, RED), layer(15, RED, kind=UNKNOWN)], linear_mix(RED, RED, 0))[0].warnings


def test_a_damaged_texture_set_does_not_stop_the_others():
    class Damaged(spp_offline.Converter):
        def mesh(self):
            return b"", ["bad", "good"]

        def convert_set(self, material, index, number):
            self.add_layer(material["name"], "Paint", {})
            if material["name"] == "bad":
                raise KeyError("missing")
            return {"name": material["name"], "material": index}

    names = ["bad", "good"]
    project = {"layers": {}, "uv_tiles": {}, "is_directx": False, "materials": {name: name for name in names}}, {"modes": {}, "materials": [{"name": name} for name in names]}
    with io.BytesIO() as file, zipfile.ZipFile(file, "w") as archive:
        converter = Damaged(None, archive, None, Choices(), lambda line: None)
        converter.convert(project, "x")
        written = json.loads(archive.read("project.json"))
    assert [found["name"] for found in written["texture_sets"]] == ["good"] and [found["name"] for found in written["layers"].values()] == ["good"]
    assert converter.warnings == ["texture set \"bad\" could not be converted: 'missing'"]


def test_user_channels_in_color():
    user = 1 << 14
    image = layer(10, RED)
    image["actions"]["items"][0]["sources"][0] |= {"channelTypes": user, "color": RED}
    project = Project([image], None)
    project.materials[0]["stacks"][0]["channels"] = [{"type": user, "userName": "Shine", "format": 2, "userIsColorManaged": 0}]
    project.cached = lambda *_, **__: {user: (np.broadcast_to(np.float32(RED), (*SIZE, 3)), np.ones(SIZE, np.float32))}
    converter = spp_offline.OfflineConverter(project, spp_offline.Renderer(project), None, None, Choices(), lambda line: None)
    details, document = spp_offline.spp_project.read_project(project)
    converter.details, converter.modes = details["layers"], document["modes"]
    converter.prepare(document["materials"][0])
    names = document["materials"][0]["stacks"][0]["channels"]
    assert names == ["user0", "user0 green", "user0 blue"] and not converter.warnings
    assert [round(converter.export(10, name, "scalar")[0][0, 0, 0] / 65535, 3) for name in names] == list(RED)
    assert converter.modes["10"]["user0 blue"]["mode"] == "Normal"
    converter.channel_map(names, document["materials"][0]["stacks"][0]["labels"])
    assert converter.warnings[1] == 'channel "Shine green" became User 1'


def folder(uid, layers, actions=(), mode=2):
    return {**layer(uid, RED, mode=mode), "": "DataLayerGroup", "subStack": {"items": layers}, "actions": {"items": list(actions)}}


def test_only_the_channels_that_need_it_are_merged_in_a_folder():
    user = 1 << 14
    for mode in ("Color", "Passthrough"):
        children = [layer(30, RED), layer(40, BLUE, 0.5)]
        group = folder(20, children, mode=spp_offline.spp_project.MODES.index(mode))
        for found in (group, *children):
            found["perChannelBlending"].append({"channelTypes": user, "blendingMode": 2, "opacity": 1.0})
        for found in children:
            source = found["actions"]["items"][0]["sources"][0]
            found["actions"]["items"][0]["sources"].append({**source, "channelTypes": user, "color": (0.5,) * 3, "uid": found["uid"] + 3})
        project = Project([group], None)
        project.materials[0]["stacks"][0]["channels"].append({"type": user, "userName": "", "format": 0})
        converter = spp_offline.OfflineConverter(project, spp_offline.Renderer(project), None, None, Choices(), lambda line: None)
        details, document = spp_offline.spp_project.read_project(project)
        converter.details, converter.modes, converter.material = details["layers"], document["modes"], project.materials[0]
        converter.set_name, files = "m", {}
        converter.write = lambda name, encode, *args: files.update({name: args})
        converter.blended = lambda *_: None
        source = document["materials"][0]["stacks"][0]["layers"][0]
        ids, _ = converter.convert_layer(source, {"basecolor": ("BaseColor", "baseColor", "color"), "user0": ("User0", "user0", "scalar")}, 0, {})
        kept = converter.layers[ids[0]]
        assert kept["visible"] and len(kept["kind"]["Group"]["children"]) == 2
        if mode == "Passthrough":
            assert len(ids) == 1 and set(kept["channels"]) == {"BaseColor", "User0"}
            assert not converter.exports_below(source)  # or the merged layer would hide what is below it
        else:
            assert len(ids) == 2 and set(kept["channels"]) == {"User0"} and set(converter.layers[ids[1]]["channels"]) == {"BaseColor"}
            assert "BaseColor merged into one layer" in converter.warnings[0]


INVERSION = {name: (value,) * 3 for name, value in {"inputMinimum": 0, "inputMaximum": 1, "gamma": 1, "outputMinimum": 1, "outputMaximum": 0}.items()} | {"clamp": 0}
INVERT = {"": "DataActionFilterLevels", "uid": 90, "enabled": 255, "channelTypes": 1, "levels": INVERSION}


def inverted(color):
    return spp_offline.encoded(1 - spp_offline.decoded(np.float32(color), "color"), "color")


def test_geometry_mask():
    for is_default, listed, names in ((255, ["part"], []), (0, ["part"], ["part"]), (255, [], None)):
        masked = {**layer(10, GREEN), "enabledMeshDefault": is_default, "enabledMeshList": [{"value": name} for name in listed], "geometryMaskType": 1, "enabledGeometryMask": 255}
        renderer = spp_offline.Renderer(Project([masked], None))
        assert renderer.parts(masked) == names
        shown = renderer.alpha(masked)
        assert names is None and shown is None or shown[:, 17:].max() == 0 and shown[:, :16].min() == bool(names)


def test_uv_tiles_are_side_by_side():
    below, above = layer(10, RED), layer(20, BLUE)
    above |= {"enabledUVTileList": [{"value": (1, 1)}], "enabledUVTileDefault": 0, "geometryMaskType": 0, "enabledGeometryMask": 255}
    project = Project([below, above], None)
    tile = {"resolutionLog2": (0, 0), "resolutionOverridden": 0}
    project.materials[0] |= {"useUVTiles": 255, "uvTiles": [{**tile, "indices": place} for place in ((0, 0), (1, 1))]}
    pixels = np.zeros((*SIZE, 3), np.uint8)
    pixels[:, :16] = 255
    project.image = lambda url: (pixels, {})
    converter = spp_offline.OfflineConverter(project, spp_offline.Renderer(project), None, None, Choices(), lambda line: None)
    converter.write = lambda *_: None
    renderer, material = converter.renderer, project.materials[0]
    assert renderer.size(material) == (64, 64)
    shown = renderer.alpha(above)
    assert shown[:32, 32:].all() and shown.sum() == 32 * 32 and renderer.alpha(below) is None  # the highest row of tiles on top
    mask, covers_all = converter.mask(20)
    assert [effect["name"] for effect in mask["effects"]] == ["UV tile mask"] and mask["background"] == "White" and not covers_all

    # An image that does not repeat is seen from each tile at its own place
    placed = {"scaleFactors": (1, 1), "rotation": 0.0, "translation": (0, 0), "scaleMode": 0}
    source = {"": "DataSourceBitmap", "uid": 90, "channelTypes": 1, "bitmap": {"urlToBitmapRes": "x", "alphaType": 0, "colorSpaceOverride": None}}
    fill = {"projection": 0, "uvSamplingWrap": 0, "filtering": 2, "uvTransformation": placed}
    values, alpha = renderer.fill(fill, source, 1, (64, 64), material)
    assert alpha[32:, :32].all() and alpha.sum() == 32 * 32 and values[40, 8, 0] > 0.99 and values[40, 24, 0] == 0
    # "Fill (match per UV Tile)" shows it whole in each
    values, alpha = renderer.fill({**fill, "projection": 6}, {**source, "uid": 91}, 1, (64, 64), material)
    assert alpha.sum() == 2 * 32 * 32 and values[40, 8, 0] > 0.99 and values[8, 40, 0] > 0.99 and values[8, 56, 0] == 0

    # A generator is computed tile by tile, in Painter's pixels and for its hidden equivalent
    texture = {"": "DataSourceBitmap", "bitmap": source["bitmap"]}
    generator = generator_fill(30, "mg_curvature", (), curvature_medium=1.0)
    generator["sources"][0]["procedural"]["sourcesInputs"] = [{"input": {"identifier": key}, "source": texture} for key in ("curvature", "ambient_occlusion")]
    below["maskActions"] = {"items": [generator]}
    names, settings = spp_offline.spp_project.substance_name, spp_offline.spp_effects.settings_of
    try:
        spp_offline.spp_project.substance_name = lambda procedural: procedural["name"]
        spp_offline.spp_generators.settings_of = spp_offline.spp_effects.settings_of = lambda procedural: procedural["values"]
        builder = spp_masks.MaskBuilder(converter, below)
        converter.stored_map = lambda key: np.ones((64, 64, 1), np.float32)
        effects, shown = builder.twin(generator["sources"][0]["procedural"], True)
        found, _ = renderer.fill(generator, generator["sources"][0], spp_offline.MASK, (64, 64), material)
    finally:
        spp_offline.spp_project.substance_name = names
        spp_offline.spp_generators.settings_of = spp_offline.spp_effects.settings_of = settings
    assert found.shape == (64, 64, 1) and np.array_equal(found[32:, :32], found[:32, 32:]) and np.ptp(found[32:, :32]) > 0.5 and not found[:32, :32].any()
    assert effects and np.broadcast_to(shown, (64, 64, 1)).shape == (64, 64, 1)


def test_effects_of_a_folder_change_it_and_what_it_shows_through():
    for mode in (2, 25):  # Normal, Passthrough
        group = folder(20, [layer(30, BLUE, 0.5)], [INVERT], mode)
        renderer = spp_offline.Renderer(Project([layer(10, RED), group], None))
        values, _ = renderer.composite([layer(10, RED), group], 1, None)
        below = spp_offline.decoded(np.float32(RED), "color")
        result = inverted(BLUE) if mode == 2 else inverted(linear_mix(RED, BLUE, 0.5)[0, 0])
        amount = 0.5 if mode == 2 else 1
        assert np.allclose(values[0, 0], below * (1 - amount) + spp_offline.decoded(result, "color") * amount, atol=1e-3), mode


def test_anchor_points():
    anchored = layer(10, RED)
    anchored["actions"]["items"] += [{"": "DataActionAnchor", "uid": 40, "enabled": 255}, INVERT]
    renderer = spp_offline.Renderer(Project([anchored], None))
    source = {"alphaMatte": 0, "opacity": 1, "levels": {**INVERSION, "outputMinimum": (0,) * 3, "outputMaximum": (1,) * 3}, "reference": {"source": 40, "bindings": []}}
    red = spp_offline.decoded(np.float32(RED), "color")

    def read(bit, **changed):
        used = {**source, **changed}
        return spp_offline.spp_effects.referenced(used, renderer.anchor(used, bit), bit)[0]

    assert np.allclose(read(1), RED, atol=1e-3)  # before the effect above the anchor point
    roughness = {"source": 40, "bindings": [{"output": 128, "source": 1}]}
    assert np.allclose(read(128, reference=roughness), red.mean(), atol=1e-3)
    assert np.allclose(read(spp_offline.MASK, levels=INVERSION), 1 - red.mean(), atol=1e-3)
    assert read(spp_offline.MASK, reference={"source": 40, "bindings": [{"output": 0, "source": 128}]}) == 0


def test_size_of_a_substance_in_a_brush_alpha():
    def size(about, wires, tail=b""):
        spp_offline.spp_effects.read_7z = lambda data: {"brush.xml": about + b'<output uid="1" width="2048"\n height="1024" mipmaps="0">' + tail}
        return spp_offline.Renderer(Project([], None)).brush_size({"urlToSbsRes": ""}, wires)

    read_7z = spp_offline.spp_effects.read_7z
    project = Project.resource if hasattr(Project, "resource") else None
    Project.resource = lambda self, url: b""
    try:
        assert size(b"", 19) == (1024, 2048)  # which it cannot change
        assert size(b"", 19, b'<input identifier="$outputsize">') == (512, 512)
        assert size(b"", 0, b'<input identifier="$outputsize">') == (256, 256)
    finally:
        spp_offline.spp_effects.read_7z = read_7z
        if project:
            Project.resource = project
        else:
            del Project.resource


def test_brush_alphas_that_are_refused():
    renderer = spp_offline.Renderer(Project([], None))
    source = {"": "DataSourceBitmap", "uid": 1, "opacity": 1.0, "bitmap": {"uid": 2}}
    gray, read_image = np.full((4, 4, 3), 0.5, np.float32), spp_offline.spp_effects.read_image
    reads = []
    try:
        spp_offline.spp_effects.read_image = lambda bitmap, spp: reads.append(bitmap) or (gray, np.ones((4, 4, 1)))
        assert np.allclose(renderer.brush(source).levels[0], 0.5)
        renderer.brush({**source, "uid": 7, "bitmap": {"uid": 8}})
        assert len(reads) == 1  # each action has a copy of its source, with other uids
        red = gray * (1, 0, 0)
        spp_offline.spp_effects.read_image = lambda bitmap, spp: (red, np.ones((4, 4, 1)))
        assert np.allclose(renderer.brush({**source, "bitmap": {"uid": 2, "url": "red"}}).levels[0], 0.5 / 3)  # the mean of its colors
        spp_offline.spp_effects.read_image = lambda bitmap, spp: (gray, np.full((4, 4, 1), 254 / 255))
        assert np.allclose(renderer.brush({**source, "bitmap": {"uid": 2, "url": "nearly"}}).levels[0], 0.5)  # what 8 bits make of 1
        spp_offline.spp_effects.read_image = lambda bitmap, spp: (gray, np.zeros((4, 4, 1)))
        for refused in ({"opacity": 0.5}, {"bitmap": {"uid": 2, "url": "clear"}}, {"": "DataSourceProcedural", "strokeWires": 512, "procedural": {"tweaks": []}}, {"": "DataSourceReference"}):
            try:
                renderer.brush({**source, **refused})
            except spp_offline.spp_effects.Unsupported:
                continue
            raise AssertionError(refused)
    finally:
        spp_offline.spp_effects.read_image = read_image


def test_a_brush_follows_a_stroke_by_its_path_inputs():
    follows = lambda wires, *names: spp_offline.follows_stroke({"strokeWires": wires, "procedural": {"tweaks": [{"identifier": name, "value": 0} for name in names]}})  # noqa: E731
    assert [follows(0b11010010, "hardness"), follows(0b11010010, "pathCorner"), follows(0b100000000, "hardness"), follows(0b10111, "pathCorner")] == [False, True, True, False]


def test_brushes_computed_again_for_each_stamp():
    renderer, drawn = spp_offline.Renderer(Project([], None)), []
    renderer.pictures = lambda source, channel: drawn.append(sorted((t["identifier"], t["value"]) for t in source["procedural"]["tweaks"])) or len(drawn)
    tweaks = [{"identifier": "$randomseed", "value": 9}, {"identifier": "stampIndex", "value": 5}, {"identifier": "scale", "value": 2}]
    source = {"": "DataSourceProcedural", "strokeWires": 3, "stampCycleCount": 3, "randomDrawsCountLog2": 6, "procedural": {"tweaks": tweaks}}
    numbers = np.array([[1234, stamp] for stamp in range(4)])
    looks, at = renderer.brush(source, 1).used(numbers)
    assert at.tolist() == [0, 1, 2, 0] and len(looks) == 3 and sorted(drawn) == [[("$randomseed", 9), ("scale", 2), ("stampIndex", i)] for i in range(3)]
    drawn.clear()
    renderer.brush({**source, "strokeWires": 7}, 1).used(numbers)
    assert sorted(drawn) == sorted([("$randomseed", seed), ("scale", 2), ("stampIndex", i)] for seed, i in ((31, 0), (40, 1), (24, 2), (18, 0)))
    drawn.clear()
    renderer.brush({**source, "strokeWires": 5}, 1).used(numbers)
    assert {tweak for given in drawn for tweak in given if tweak[0] != "$randomseed"} == {("scale", 2), ("stampIndex", 5)} and len(drawn) == 4
    drawn.clear()
    renderer.brush({**source, "procedural": {"tweaks": [*tweaks, {"identifier": "stampCycleCount", "value": 20}]}}, 1).used(numbers[:1])
    assert ("stampCycleCount", 3) in drawn[0]


def test_paint_of_a_gray_channel_has_one_value():
    project = Project([layer(10, RED)], None)
    renderer, render_paint = spp_offline.Renderer(project), spp_offline.spp_brush.render_paint
    renderer.surface = (1, SIZE), type("Surface", (), {"pixels": np.arange(SIZE[0] * SIZE[1])}), np.arange(SIZE[0] * SIZE[1]).reshape(SIZE)
    spp_offline.spp_brush.render_paint = lambda strokes, size, below, surface, channels, read, told: {channels[0]: (np.zeros((*size, 3), np.float32), np.ones(size, np.float32))}
    try:
        for bit, parts in ((1, 3), (2, 1), (128, 1)):
            assert renderer.strokes({"items": []}, None, bit, SIZE, project.materials[0])[0].shape[-1] == parts, bit
        spp_offline.spp_brush.render_paint = lambda strokes, size, below, surface, channels, read, told: {channels[0]: (np.full((*size, 3), 0.2140411, np.float32), np.ones(size, np.float32))}
        assert np.allclose(renderer.strokes({"items": []}, None, 1, SIZE, project.materials[0])[0], 0.5, atol=1e-4)  # colors come in linear light
    finally:
        spp_offline.spp_brush.render_paint = render_paint


def test_long_strokes_say_how_far_they_are():
    project, lines = Project([layer(10, RED)], None), []
    renderer, render_paint, clock = spp_offline.Renderer(project), spp_offline.spp_brush.render_paint, spp_offline.time.monotonic
    converter = spp_offline.OfflineConverter(project, renderer, None, None, Choices(), lines.append)
    renderer.surface = (1, SIZE), type("Surface", (), {"pixels": np.arange(SIZE[0] * SIZE[1])}), np.arange(SIZE[0] * SIZE[1]).reshape(SIZE)
    now = iter((0, 1, 5, 5, 6, 10, 10))

    def painted(strokes, size, below, surface, channels, read, told):
        for share in (0.1, 0.42, 0.5, 0.9):
            told(share)
        return {channels[0]: (np.zeros((*size, 3), np.float32), np.ones(size, np.float32))}

    spp_offline.spp_brush.render_paint, spp_offline.time.monotonic = painted, lambda: next(now)
    try:
        converter.progress("    Fur")
        renderer.strokes({"items": []}, None, 1, SIZE, project.materials[0])
    finally:
        spp_offline.spp_brush.render_paint, spp_offline.time.monotonic = render_paint, clock
    assert lines == ["    Fur", " Fur 42 %", " Fur 90 %"]  # one space: a line with two is one more layer done


def test_a_folder_of_an_old_project_has_no_actions():
    group = folder(20, [layer(30, RED)])
    del group["actions"]
    assert not spp_offline.Renderer(Project([group], None)).has_effects(group)


def test_replace_changes_the_transparency():
    values, alpha = spp_offline.replaced((np.float32([[[0.2]]]), np.ones((1, 1))), (np.float32([[[0.6]]]), np.full((1, 1), 0.5)), 0.5)
    assert np.allclose(values, 0.4) and np.allclose(alpha, 0.75)


def rebuilt(layers, uid, recovered=()):
    """(converter, layers TextureCraft gets for the layer `uid`, pixels written by file name)."""
    project = Project(layers, None)
    converter = spp_offline.OfflineConverter(project, spp_offline.Renderer(project), None, None, Choices(), lambda line: None)
    details, document = spp_offline.spp_project.read_project(project)
    converter.details, converter.modes, converter.material = details["layers"], document["modes"], project.materials[0]
    converter.set_name, files = "m", {}
    converter.details_of_tiles = {}
    converter.write = lambda name, encode, *args: files.update({name: args})
    converter.blended = lambda *_: None
    converter.renderer.recovered = dict(recovered)
    for source in document["materials"][0]["stacks"][0]["layers"]:
        ids, _ = converter.convert_layer(source, {"basecolor": ("BaseColor", "baseColor", "color")}, 0, {})
        found = [converter.layers[layer_id] for layer_id in ids] if source["uid"] == uid else found if source["uid"] > uid else None
    return converter, found, files


def hsl(uid, hue, saturation, luminosity, **more):
    tweaks = [{"identifier": name, "value": value} for name, value in {"mode": 1, "hue": hue, "saturation": saturation, "luminosity": luminosity}.items()]
    procedural = {"urlToSbsRes": "resource://shelf/hsl_perceptive/hsl_perceptive?version=0", "tweaks": tweaks, "sourcesInputs": []}
    return {"": "DataActionFilterProcedural", "uid": uid, "enabled": 255, "channelTypes": 2**64 - 1, "procedural": procedural, "perChannelBlending": [], **more}


def test_every_action_of_a_content_becomes_an_effect():
    painted = layer(10, (0.7, 0.4, 0.2))
    hidden = {**layer(40, BLUE)["actions"]["items"][0], "enabled": 0}
    painted["actions"]["items"] += [hidden, hsl(60, 0.6, 0.4, 0.6), INVERT]
    converter, (found,), files = rebuilt([painted], 10)
    fill, change, invert = found["content_effects"]
    assert "Fill" in found["kind"] and "Material" in fill["kind"] and not fill["visible"] and not files
    assert change["visible"] and invert["kind"]["Levels"]["affects"] == "BaseColor" and invert["kind"]["Levels"]["out_low"] == 1
    # What TextureCraft makes of them is what Painter shows
    color = np.float32([[found["kind"]["Fill"]["sources"]["BaseColor"]["Uniform"]]])
    given = spp_offline.encoded(1 - spp_contents.changed_hsl(color, change["kind"]["Filter"]["Hsl"]), "color")
    assert np.abs(given - converter.renderer.content(converter.renderer.layers[10], 1)[0]).max() < 0.005
    assert converter.results[60] == converter.results[41] == converter.results[90] == "editable"


def test_a_generator_gives_a_layer_no_new_channel():
    given = layer(10, (0.7, 0.4, 0.2))
    given["actions"]["items"][0]["sources"][0]["channelTypes"] = 1
    generator = layer(20, BLUE)["actions"]["items"][0]
    generator["sources"][0]["channelTypes"] = spp_offline.EVERY_CHANNEL
    given["actions"]["items"].append(generator)
    renderer = rebuilt([given], 10)[0].renderer
    renderer.materials[10]["stacks"][0]["channels"].append({**renderer.materials[10]["stacks"][0]["channels"][0], "type": 2})
    assert renderer.content(renderer.layers[10], 1) is not None and renderer.content(renderer.layers[10], 2) is None


def test_a_light_does_not_make_up_for_what_is_wrong_below():
    light = layer(20, BLUE, 0.6, 25)
    converter, *_ = converted([layer(10, RED)], np.broadcast_to(np.float32(RED), (*SIZE, 3)))
    converter.renderer.materials[20] = converter.material
    root = [converter.renderer.layers[10], light]
    for factor, is_possible in ((0.7, True), (0.2, False)):  # 0.4 of what is below shows through the light
        final = np.broadcast_to(spp_offline.encoded(spp_offline.decoded(np.float32(RED), "color") * factor, "color"), (*SIZE, 3))
        assert converter.unlight(light, root, (final, np.ones(SIZE, np.float32))) == is_possible


def test_recovered_strokes_are_in_the_mask():
    painted = {"": "DataActionGroup", "uid": 50, "enabled": 255, "perChannelBlending": [], "subStack": {"uid": 51, "items": [{"": "DataActionPaint", "enabled": 255}]}}
    given = {**layer(10, RED), "maskEnabled": 255, "maskInitial": 0.0, "maskActions": {"items": [painted]}}
    converter = rebuilt([layer(10, RED)], 10)[0]
    renderer, refusal = converter.renderer, spp_offline.spp_brush.refusal
    renderer.strokes = lambda group, below, bit, size, material: (np.zeros((*size, 1), np.float32), np.zeros(size, np.float32))
    try:
        spp_offline.spp_brush.refusal = lambda action, read=None: "not known"
        renderer.recovered = {(converter.last_paint(given), spp_offline.MASK): (np.array([3]), np.float32([0.5]))}
    finally:
        spp_offline.spp_brush.refusal = refusal
    assert renderer.mask(given).reshape(-1)[:5].tolist() == [0, 0, 0, 0.5, 0]


def test_what_the_finished_texture_told_is_an_effect_of_its_own():
    given = layer(10, RED)
    given["actions"]["items"].append(hsl(60, 0.6, 0.4, 0.6))
    told = np.array([3, 40]), np.float32([BLUE, GREEN]), np.ones(2, np.float32)
    _, (found,), files = rebuilt([given], 10, {(10, 1): told})
    change, result = found["content_effects"]
    ((_, coverage, _),) = files.values()
    assert "Filter" in change["kind"] and change["visible"] and result["name"] == spp_offline.RESULT_NAME and result["kind"] == "Paint"
    assert set(np.flatnonzero(coverage)) == {3, 40}


def test_a_texture_set_without_a_mesh_is_refused():
    try:
        spp_offline.scene_index(type("Scene", (), {"materials": [("m", 5)]}), {"sceneMaterialUID": 6})
        raise AssertionError
    except spp_effects.Unsupported:
        pass


def test_a_pattern_in_color_has_one_alpha():
    kept, spp_effects.substance_image = spp_effects.substance_image, lambda *_: np.full((*SIZE, 3), 0.5, np.float32)
    try:
        action = {"projection": 0, "uvSamplingWrap": 3, "filtering": spp_effects.SHARP, "uvTransformation": {"scaleMode": 0, "rotation": 0, "scaleFactors": (1, 1), "translation": (0, 0)}}
        values, alpha = spp_effects.fill_source({"": "DataSourceProcedural", "action": action, "procedural": {"urlToSbsRes": "resource://shelf/x/x?version=0"}}, 1, SIZE, None)
    finally:
        spp_effects.substance_image = kept
    assert values.shape == (*SIZE, 3) and alpha.shape == SIZE


def test_strokes_over_the_colors_below_need_them():
    blend = [{"channelTypes": 0xFFFFFFFF, "blendingMode": spp_offline.spp_project.MODES.index("Passthrough"), "opacity": 1.0}]
    paint = {"": "DataActionGroup", "uid": 21, "enabled": 255, "perChannelBlending": blend, "subStack": {"items": [{}]}}
    above = layer(20, RED)
    for items, expected in (([paint], True), (above["actions"]["items"], False), ([{**paint, "perChannelBlending": []}], False)):
        above["actions"]["items"] = items
        project = Project([layer(10, BLUE), above], None)
        converter = spp_offline.OfflineConverter(project, spp_offline.Renderer(project), None, None, Choices(), lambda line: None)
        assert spp_contents.ContentBuilder(converter, above, {}).needs_below(1) is expected


def test_missing_uv_tiles_do_not_count_as_transparent():
    material = {"useUVTiles": 1, "uvTiles": [{"indices": tile} for tile in ((0, 0), (1, 0), (0, 1))]}
    alpha = np.ones((8, 8), np.float32)
    alpha[:4, 4:] = 0  # the tile 1012
    assert spp_contents.is_opaque(material, alpha) and not spp_contents.is_opaque({}, alpha)
    alpha[0, 0] = 0
    assert not spp_contents.is_opaque(material, alpha)


def test_kept_images_do_not_hold_larger_ones():
    whole = np.ones((64, 64, 3), np.float32), np.ones((64, 64), np.float32)
    assert all(part.base is None for part in spp_offline.shrunk(whole))
    images = spp_offline.Images()
    images["part"] = whole[0][:1, :1], whole[1][:1, :1]
    assert all(part.base is None for part in images["part"])


def test_a_content_over_the_budget_stays_one_image():
    painted = gradient_layer(10)
    painted["actions"]["items"].append(hsl(60, 0.6, 0.4, 0.6))
    budget, spp_contents.CONTENT_MEMORY = spp_contents.CONTENT_MEMORY, -1
    try:
        converter, (found,), files = rebuilt([painted], 10)
    finally:
        spp_contents.CONTENT_MEMORY = budget
    assert converter.flattened == ["layer 10"] and found["kind"] == "Paint" and not found.get("content_effects") and files


def test_an_adjustment_reads_the_stack_through_an_anchor_point():
    adjusted = layer(20, RED, mode=spp_offline.spp_project.MODES.index("Passthrough"))
    for saturation, is_live in ((0.4, True), (0.7, False)):  # Painter saturates in a way of its own
        adjusted["actions"]["items"] = [hsl(60, 0.6, saturation, 0.5)]
        _, (below, found), _ = rebuilt([gradient_layer(10), adjusted], 20)
        assert found["kind"]["Fill"]["sources"]["BaseColor"]["Anchor"]["anchor"] == below["content_effects"][0]["id"]
        assert found["channels"]["BaseColor"]["mode"] == "Normal"
        kinds = [effect["kind"] if effect["kind"] == "Paint" else next(iter(effect["kind"])) for effect in found["content_effects"] if effect["visible"]]
        assert kinds == (["Levels", "Filter", "Filter", "Levels"] if is_live else ["Paint"])
        assert len(found["content_effects"]) == (4 if is_live else 2)


def gradient_layer(uid):
    """A layer whose paint goes from black to white."""
    found = layer(uid, RED)
    found["actions"]["items"][0]["sources"][0] |= {"": "DataSourceBitmap", "bitmap": {"urlToBitmapRes": "x", "alphaType": 0, "colorSpaceOverride": None}}
    found["actions"]["items"][0] |= {"filtering": 2, "uvTransformation": {"scaleFactors": (1, 1), "rotation": 0.0, "translation": (0, 0), "scaleMode": 0}}
    return found


def test_a_layer_of_an_isolated_folder_keeps_its_place():
    """Painter blends it with the folder alone, where TextureCraft shows what is below."""
    children = [layer(30, RED, 0.5), layer(40, GREEN, mode=spp_offline.spp_project.MODES.index("Multiply"))]
    converter, (found,), files = rebuilt([layer(10, BLUE), folder(20, children)], 20)
    assert len(found["kind"]["Group"]["children"]) == 2 and not converter.warnings
    top = converter.layers[found["kind"]["Group"]["children"][1]]
    color = next(args[0][0, 0] / 65535 for name, args in files.items() if name.endswith("baseColor.bin"))
    red, green = (spp_offline.decoded(np.float32(c), "color") for c in (RED, GREEN))
    assert top["channels"]["BaseColor"]["mode"] == "Normal"
    assert np.abs(spp_offline.decoded(np.float32(color), "color") - (green + red * green) / 2).max() < 1e-3


def test_the_mode_of_a_folder_comes_from_its_last_layer():
    children = [layer(30, RED), layer(40, GREEN, 0.5)]
    group = folder(20, children, mode=spp_offline.spp_project.MODES.index("Multiply"))
    converter, (found,), files = rebuilt([layer(10, BLUE), group], 20)
    under, _, _, above, last = (converter.layers[layer_id] for layer_id in found["kind"]["Group"]["children"])
    assert found["channels"]["BaseColor"]["mode"] == "Passthrough" and not converter.warnings and not files
    (effect,) = last["content_effects"]
    assert last["kind"]["Fill"]["sources"]["BaseColor"]["Anchor"]["anchor"] == under["content_effects"][0]["id"]
    assert effect["kind"]["Material"]["sources"]["BaseColor"]["Anchor"]["anchor"] == above["content_effects"][0]["id"]
    assert effect["blend"] == "Multiply" and last["mask"] is None
    # Its effects too
    group["actions"]["items"] = [hsl(60, 0.6, 0.4, 0.5)]
    converter, (found,), files = rebuilt([gradient_layer(10), group], 20)
    names = [converter.layers[layer_id]["name"] for layer_id in found["kind"]["Group"]["children"]]
    assert names[-1].startswith("Blending of the folder") and "Effects of the folder" in names and all(name.startswith("resources") for name in files)


def test_an_instance_stays_one():
    linked = {**layer(20, RED, mode=spp_offline.spp_project.MODES.index("Passthrough")), "": "DataLayerInstance", "model": 30}
    converter, (found,), files = rebuilt([linked, layer(30, GREEN)], 20)
    converter.link_instances()
    assert found["kind"] == {"Instance": {"source": converter.places[30]}} and not files


def test_presets():
    def written(name, preset):
        path = folder / name
        with h5py.File(path, "w") as file:
            file["preset.bin"] = np.zeros(4, "u1")
        spp_presets.read_document = lambda data: json.loads(json.dumps(preset))
        return path

    def project(path):
        with zipfile.ZipFile(path) as archive:
            return json.loads(archive.read("project.json")), archive.namelist()

    emitter = {"": "DataEmitterStroke", "rotation": 0, "rotationJitter": 0, "followPath": 1, "spacing": 0.1, "positionJitter": 0}
    brush = {"": "DataBrushStamp", "alignment": 3, "brushSize": 0.2, "brushSizeSpace": 1, "brushSizeJitter": 0, "flow": 1, "flowJitter": 0, "cullingEnabled": 255, "cullingAngle": 0.5, "stampsEmitter": emitter}
    stroke = {"": "DataActionPaint", "uid": 22, "enabled": 255, "brush": brush, "sourceTransparent": [], "sourceColor": [{"": "DataSourceUniform", "channelTypes": 1, "color": RED}], "sourceStencil": None}
    real = spp_presets.read_document
    try:
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            path, loose = written("dab.sppr", {"": "DataToolPreset", "preset": stroke}), folder / "brushes"
            spp_presets.convert_brushes(path, folder / "dab.tcmat", loose)
            made, names = project(folder / "dab.tcmat")
            (holder,) = [found for found in made["layers"].values() if found["content_effects"]]
            painted = holder["content_effects"][0]["kind"]["Path"][0]["paint"]
            assert not holder["visible"] and np.allclose(painted["values"]["BaseColor"], RED) and f"resources/{painted['brush']['alpha_image']}" in names
            assert json.loads((loose / "dab.tcbrush").read_text())["brush"] == painted["brush"] and (loose / painted["brush"]["alpha_image"]).exists()
            try:
                spp_presets.convert_brushes(written("tape.sppr", {"": "DataToolPreset", "preset": None}), folder / "tape.tcmat", loose)
                raise AssertionError("not a brush")
            except spp_offline.ConversionError as error:
                assert str(error) == "NOT_A_BRUSH" and not (folder / "tape.tcmat").exists()

            painting = layer(20, BLUE)
            painting["actions"]["items"] = [{"": "DataActionGroup", "uid": 21, "enabled": 255, "perChannelBlending": [], "subStack": {"uid": 23, "items": [stroke]}}]
            root = {**layer(5, RED), "": "DataLayerGroup", "label": "coat", "actions": {"items": []}, "subStack": {"items": [layer(10, RED), painting]}}
            warnings = spp_presets.convert_material(written("coat.spsm", {"": "DataLayersPreset", "layerGroup": root}), folder / "coat.tcmat", 64, lambda line: None)
            made, names = project(folder / "coat.tcmat")
            found = {one["name"]: one for one in made["layers"].values()}
            assert "Uniform" in found["layer 10"]["kind"]["Fill"]["sources"]["BaseColor"] and found["layer 20"]["kind"] == "Paint" and found["layer 20"]["visible"]
            assert not any(name.startswith("pixels/") for name in names) and any(line.startswith("1 brush strokes left out") for line in warnings)
    finally:
        spp_presets.read_document = real


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
# Where too many surfaces lie over each other, strokes are painted at half the size
ramp = np.linspace(0, 1, 64, dtype=np.float32)[None, :, None] * np.ones((64, 1, 3), np.float32), np.ones((64, 64), np.float32)
values, alpha = spp_offline.enlarged(spp_offline.reduced(ramp), (64, 64))
assert abs(values - ramp[0]).max() < 0.02 and abs(alpha - 1).max() < 1e-6 and values.shape == (64, 64, 3)
most, spp_brush.MOST_TEXELS = spp_brush.MOST_TEXELS, 10
try:
    corners = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
    spp_brush.Surface([{"material": 0, "positions": corners, "normals": corners * 0 + [0, 0, 1], "uvs": [corners[:, :2]], "faces": np.array([[0, 1, 2]]), "polygons": np.array([0])}], 0, (8, 8), (0, 0, 1, 1))
    raise AssertionError("refused")
except spp_brush.TooManyTexels:
    pass
spp_brush.MOST_TEXELS = most

print("ok")
