"""Checks of the conversion without Painter; needs neither Painter nor a project."""

import json
import struct

import numpy as np

import spp_effects
import spp_masks
import spp_offline
import spp_stack
from spp2tcraft import Choices

SIZE = (32, 32)


def square_mesh(material=0):
    """Two triangles over the left half of the UV square, as a .glb."""
    uv = np.float32([[0, 0], [0.5, 0], [0.5, 1], [0, 1]]).tobytes()
    faces = np.uint32([0, 1, 2, 0, 2, 3]).tobytes()
    primitive = {"attributes": {"TEXCOORD_0": 0}, "indices": 1, "material": 0}
    gltf = {
        "meshes": [{"primitives": [{"attributes": {"TEXCOORD_0": 0}, "indices": 1, "material": material}]}],
        "meshes": [{"name": "part", "primitives": [primitive]}],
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
    names = [found["name"] for found in layers]
    assert names == ["layer 10", "layer 15", spp_offline.RESULT_NAME, "layer 20"], names
    assert [bool(found["enabled"]) for found in layers] == [True, False, True, True]
    assert "vectorial: layer 15" in converter.warnings[0]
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
        values, inside = spp_masks.shown_image(image, spp_masks.place_of(action), SIZE, spp_masks.WRAPS[wrap], "BilinearHq")
        assert (inside == drawn).mean() > 0.99 and np.abs(values - expected)[drawn == 1].max() < 1e-3
    dot = np.zeros((*SIZE, 1), np.float32)
    dot[0, 16] = 1
    assert abs(spp_masks.box_blurred(dot, 2, True).sum() - 1) < 1e-4 and spp_masks.box_blurred(dot, 2, False).sum() < 0.7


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


def test_user_channels_in_color():
    user = 1 << 14
    image = layer(10, RED)
    image["actions"]["items"][0]["sources"][0] |= {"channelTypes": user, "color": RED}
    project = Project([image], None)
    project.materials[0]["stacks"][0]["channels"] = [{"type": user, "userName": "", "format": 2, "userIsColorManaged": 0}]
    project.cached = lambda *_, **__: {user: (np.broadcast_to(np.float32(RED), (*SIZE, 3)), np.ones(SIZE, np.float32))}
    converter = spp_offline.OfflineConverter(project, spp_offline.Renderer(project), None, None, Choices(), lambda line: None)
    details, document = spp_offline.spp_project.read_project(project)
    converter.details, converter.modes = details["layers"], document["modes"]
    converter.prepare(document["materials"][0])
    names = document["materials"][0]["stacks"][0]["channels"]
    assert names == ["user0", "user0 green", "user0 blue"] and not converter.warnings
    assert [round(converter.export(10, name, "scalar")[0][0, 0, 0] / 65535, 3) for name in names] == list(RED)
    assert converter.modes["10"]["user0 blue"]["mode"] == "Normal"


def folder(uid, layers, actions=(), mode=2):
    return {**layer(uid, RED, mode=mode), "": "DataLayerGroup", "subStack": {"items": layers}, "actions": {"items": list(actions)}}


def test_only_the_channels_that_need_it_are_merged_in_a_folder():
    user = 1 << 14
    for mode in ("Multiply", "Passthrough"):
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


def test_paint_of_a_gray_channel_has_one_value():
    project = Project([layer(10, RED)], None)
    renderer, render_paint = spp_offline.Renderer(project), spp_offline.spp_brush.render_paint
    renderer.surface = (1, SIZE), type("Surface", (), {"pixels": np.arange(SIZE[0] * SIZE[1])}), np.arange(SIZE[0] * SIZE[1]).reshape(SIZE)
    spp_offline.spp_brush.render_paint = lambda strokes, size, below, surface, channels: {channels[0]: (np.zeros((*size, 3), np.float32), np.ones(size, np.float32))}
    try:
        for bit, parts in ((1, 3), (2, 1), (128, 1)):
            assert renderer.strokes({"items": []}, None, bit, SIZE, project.materials[0])[0].shape[-1] == parts, bit
        spp_offline.spp_brush.render_paint = lambda strokes, size, below, surface, channels: {channels[0]: (np.full((*size, 3), 0.2140411, np.float32), np.ones(size, np.float32))}
        assert np.allclose(renderer.strokes({"items": []}, None, 1, SIZE, project.materials[0])[0], 0.5, atol=1e-4)  # colors come in linear light
    finally:
        spp_offline.spp_brush.render_paint = render_paint


def test_a_folder_of_an_old_project_has_no_actions():
    group = folder(20, [layer(30, RED)])
    del group["actions"]
    assert not spp_offline.Renderer(Project([group], None)).has_effects(group)


def test_replace_changes_the_transparency():
    values, alpha = spp_offline.replaced((np.float32([[[0.2]]]), np.ones((1, 1))), (np.float32([[[0.6]]]), np.full((1, 1), 0.5)), 0.5)
    assert np.allclose(values, 0.4) and np.allclose(alpha, 0.75)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
    print("ok")
