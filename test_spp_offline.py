"""Checks of the conversion without Painter; needs neither Painter nor a project."""

import json
import struct

import numpy as np

import spp_offline
import spp_stack
from spp2tcraft import Choices

SIZE = (32, 32)


def square_mesh():
    """Two triangles over the left half of the UV square, as a .glb."""
    uv = np.float32([[0, 0], [0.5, 0], [0.5, 1], [0, 1]]).tobytes()
    faces = np.uint32([0, 1, 2, 0, 2, 3]).tobytes()
    gltf = {
        "meshes": [{"primitives": [{"attributes": {"TEXCOORD_0": 0}, "indices": 1, "material": 0}]}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC2"},
            {"bufferView": 1, "componentType": 5125, "count": 6, "type": "SCALAR"},
        ],
        "bufferViews": [{"buffer": 0, "byteLength": len(uv)}, {"buffer": 0, "byteOffset": len(uv), "byteLength": len(faces)}],
    }
    text = json.dumps(gltf).encode()
    return b"glTF" + struct.pack("<IIII", 2, 0, len(text), 0x4E4F534A) + text + struct.pack("<II", len(uv + faces), 0x4E4942) + uv + faces


def test_islands():
    inside = spp_offline.islands(square_mesh(), 0, SIZE)
    assert inside[:, :16].all() and not inside[:, 17:].any()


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


def layer(uid, color, opacity=1.0, mode=2, meshes=()):
    linear = tuple(spp_offline.decoded(np.float32(color), "color").tolist())  # as the document keeps it
    source = {"": "DataSourceUniform", "channelTypes": 1, "color": linear, "opacity": 1.0, "uid": uid + 2}
    fill = {"": "DataActionFill", "uid": uid + 1, "enabled": 255, "tags": 0, "projection": 0, "uvSamplingWrap": 3, "perChannelBlending": [], "sources": [source]}
    blending = [{"channelTypes": 1, "blendingMode": mode, "opacity": opacity}]
    return {
        "": "DataLayerColor", "uid": uid, "label": f"layer {uid}", "enabled": 255, "maskActions": None, "maskEnabled": 255, "maskInitial": 1,
        "enabledMeshDefault": 255, "enabledMeshList": list(meshes), "perChannelBlending": blending, "actions": {"items": [fill]},
    }  # fmt: skip


class Project:
    """What the converter uses of an SppFile, with `final` as the finished base color."""

    def __init__(self, layers, final):
        stack = {"channels": [{"type": 1, "userName": "", "format": 0}], "stack": {"items": layers}}
        self.materials = [{"uid": 1, "sceneMaterialName": "m", "useUVTiles": 0, "resolutionLog2": (5, 5), "stacks": [stack]}]
        self.final = final
        self.is_directx = False

    def mesh(self):
        return square_mesh(), ["m"]

    def is_current(self, material, bit, tile=None):
        return True

    def cached(self, material, tile=None, bits=None):
        return {1: (self.final, np.ones(SIZE, np.float32))}


def converted(layers, final):
    """(converter, base color its layers give) after `prepare`."""
    project = Project(layers, final)
    converter = spp_offline.OfflineConverter(project, spp_offline.Renderer(project), None, None, Choices(), lambda line: None)
    details, document = spp_offline.spp_project.read_project(project)
    converter.details, converter.modes = details["layers"], document["modes"]
    material = document["materials"][0]
    converter.prepare(material)
    state = np.zeros((*SIZE, 3), np.float32), np.zeros(SIZE, np.float32)
    for found in material["stacks"][0]["layers"]:
        blend = converter.modes[str(found["uid"])]["basecolor"]
        if blend["mode"] != "Disable":
            values, alpha = converter.export(found["uid"], "basecolor", "color")
            state = spp_stack.over(state, spp_offline.decoded(values / 65535, "color"), alpha / 65535 * blend["opacity"] / 100, blend["mode"], "color")
    return converter, material["stacks"][0]["layers"], spp_offline.encoded(state[0], "color")


def linear_mix(a, b, amount):
    mixed = spp_offline.decoded(np.float32(a), "color") * (1 - amount) + spp_offline.decoded(np.float32(b), "color") * amount
    return np.broadcast_to(spp_offline.encoded(mixed, "color"), (*SIZE, 3)).astype(np.float32)


RED, GREEN, BLUE = (0.8, 0.2, 0.1), (0.1, 0.7, 0.2), (0.2, 0.3, 0.9)


def test_layers_that_can_be_computed_stay():
    final = linear_mix(RED, BLUE, 0.5)
    converter, layers, result = converted([layer(10, RED), layer(20, BLUE, 0.5)], final)
    assert [found["uid"] for found in layers] == [10, 20] and not converter.warnings
    assert np.abs(result - final).max() < 0.002


def test_a_layer_that_cannot_be_computed_is_made_up_for():
    # The hidden recipe: green over the lower half
    final = linear_mix(RED, BLUE, 0.5).copy()
    final[16:] = linear_mix(GREEN, BLUE, 0.5)[16:]
    converter, layers, result = converted([layer(10, RED), layer(15, GREEN, meshes=["part"]), layer(20, BLUE, 0.5)], final)
    names = [found["name"] for found in layers]
    assert names == ["layer 10", spp_offline.RESULT_NAME, "layer 20"], names
    assert "layer 15 (geometry mask)" in converter.warnings[0]
    assert np.abs(result - final).max() < 0.005


def test_the_result_is_corrected_where_it_differs():
    final = linear_mix(RED, RED, 0).copy()
    final[:8, :8] = GREEN
    _, layers, result = converted([layer(10, RED)], final)
    assert layers[-1]["name"] == spp_offline.RESULT_NAME
    assert np.abs(result - final).max() < 0.002


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
    print("ok")
