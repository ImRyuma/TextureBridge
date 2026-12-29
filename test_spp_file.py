"""Tests of the .spp reader on small projects made here: python test_spp_file.py"""

import json
import struct
import tempfile
from pathlib import Path

import h5py
import imagecodecs
import numpy as np

import spp_file
import spp_project
from spp_file import NORMAL, SppError, SppFile, tile_key

UID = 1234567890123456789


# --- Writers of the formats ------------------------------------------------------------------


def text(value):
    data = value.encode()
    return struct.pack("<I", len(data)) + data


class DocumentWriter:
    """Objects as (class name, [(field, type, value)])."""

    def __init__(self, root):
        self.data, self.classes = bytearray(struct.pack("<5I", spp_file.DOCUMENT_MAGIC, 1, 89, 18, 0)), []
        self.object(root)

    def class_(self, name, fields):
        layout = name, [(field, kind) for field, kind, _ in fields]
        if layout in self.classes:
            self.data += struct.pack("<I", self.classes.index(layout))
            return
        self.classes.append(layout)
        self.data += struct.pack("<I", 0xFFFFFFFF) + text(name) + struct.pack("<I", len(fields))
        for field, kind, _ in fields:
            self.data += text(field) + struct.pack("<I", kind)

    def object(self, value):
        at = len(self.data)
        self.data += bytes(4)
        if value:
            self.class_(*value)
            self.values(value[1])
            struct.pack_into("<I", self.data, at, len(self.data))

    def values(self, fields):
        for _, kind, value in fields:
            if kind == 0x10:
                self.data += text(value)
            elif kind == 0x12:
                self.object(value)
            elif kind in (0x11, 0x13):
                self.data += struct.pack("<I", len(value))
                if kind == 0x11 and value:
                    self.class_(*value[0])
                for item in value:
                    self.object(item) if kind == 0x13 else self.values(item[1])
            else:
                fixed = spp_file.FIXED_STRUCTS.get(kind)
                self.data += fixed.pack(*np.atleast_1d(value).tolist()) if fixed else bytes(4)


def qt_map(**values):
    data = struct.pack(">I", len(values))
    for name, value in values.items():
        name = name.encode("utf-16-be")
        data += struct.pack(">I", len(name)) + name
        if isinstance(value, str):
            value = value.encode("utf-16-be")
            data += struct.pack(">IBI", 10, 0, len(value)) + value
        else:
            data += struct.pack(">IBi", 2, 0, value)
    return data


def lz4_image(pixels, kind):
    raw = pixels.tobytes()
    packed = imagecodecs.lz4_encode(raw)
    return qt_map(format=kind, width=pixels.shape[1], height=pixels.shape[0], compression="lz4", dataSizeLZ4=len(packed), dataSizeRaw=len(raw)) + packed


def jp2_image(pixels, kind, side):
    data, count = b"", 0
    for top in range(0, pixels.shape[0], side):
        for left in range(0, pixels.shape[1], side):
            part = imagecodecs.jpeg2k_encode(pixels[top : top + side, left : left + side], level=0, reversible=True)
            data += struct.pack("<4IQ", left, top, left + side, top + side, len(part)) + part + bytes(-len(part) % 8)
            count += 1
    return qt_map(format=kind, width=pixels.shape[1], height=pixels.shape[0], compression="jp2", tilesCount=count) + data


def cached(pixels, internal_format):
    raw = pixels.tobytes()
    packed = imagecodecs.lz4_encode(raw)
    header = qt_map(width=pixels.shape[1], height=pixels.shape[0], bufferSize=len(raw), internalFormat=internal_format, compression="lz4")
    return header + struct.pack(">I", len(packed)) + packed


def chunk(data):
    return struct.pack("<Q", len(data) + 8) + data


def scene(name="mesh material", unit=100.0, minor=7):
    def array(values, code="f"):
        return struct.pack("<I", len(values)) + np.array(values, f"<{code}4").tobytes()

    identity = np.eye(4, dtype="<f4").tobytes()
    keys = ["ALG_PRE_NORMALIZATION_CENTER", "ALG_PRE_NORMALIZATION_RADIUS"]
    metadata = b"\1\0" + struct.pack("<I", 2) + b"".join(map(text, keys)) + struct.pack("<2I3fIf", 2, 5, 1, 2, 3, 3, 10)
    nothing = b"\0\0"
    if minor < 6:
        metadata = nothing = b""
    child = chunk(text("quad") + identity + struct.pack("<5I", 0, 1, 1, 0, 0) + nothing)
    root = chunk(text("root") + identity + struct.pack("<4I", 1, 0, 0, 1) + child + metadata)
    corners = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]
    flat, along, up = [[0, 0, 1]] * 4, [[1, 0, 0]] * 4, [[0, -1, 0]] * 4
    parts = array(corners) + array(flat) + array(along) + array(up) + struct.pack("<I", 2) + array(corners)
    faces = array([[1, 3, 0, 1, 2], [0, 3, 2, 3, 0]], "u")
    mesh = chunk(text("quad") + struct.pack("<3I", 4, 0, 0x107) + parts + faces + struct.pack("<I", 0))
    label = text(name) + b"\0"
    properties = [chunk(text("?mat.name") + struct.pack("<4I", 0, 0, 3, len(label)) + label), chunk(text("$mat.uid") + struct.pack("<4IQ", 0, 0, 5, 8, UID))]
    material = chunk(struct.pack("<I", 2) + b"".join(properties))
    header = (b"ASSIMP.binary-dump.".ljust(44, b"\0") + struct.pack("<2I", 1, minor)).ljust(448, b"\0") + struct.pack("<f", unit) + b"\xcd" * 60
    return header + chunk(struct.pack("<I", 8) + root + struct.pack("<I", 1) + mesh + struct.pack("<I", 1) + material + bytes(16))


class OldDocumentWriter:
    """The encoding up to Painter 10.0."""

    def __init__(self, root):
        self.data = bytearray(struct.pack("<3I", spp_file.DOCUMENT_MAGIC, 0, 80))
        self.value(0x12, root)

    def value(self, kind, value):
        self.data += bytes([kind])
        if kind in (0x12, 0x14):
            self.data += b"\0" if value else b"\xff"
            if not value:
                return
        at = len(self.data)
        if kind in (0x12, 0x14):
            name, fields = value
            self.data += bytes(4) + text(name) + struct.pack("<H", len(fields))
            for field, field_kind, item in fields:
                self.data += text(field)
                self.value(field_kind, item)
        elif kind in (0x11, 0x13):
            self.data += bytes(4) + struct.pack("<I", len(value))
            for item in value:
                self.value(0x14 if kind == 0x11 else 0x12, item)
        else:
            fixed = spp_file.FIXED_STRUCTS.get(kind)
            self.data += text(value) if kind == 0x10 else struct.pack("<q", value) if kind == 9 else fixed.pack(*np.atleast_1d(value).tolist())
            return
        struct.pack_into("<I", self.data, at, len(self.data))


def document(directx=0, extra=(), stacks=1, normal_url="/normal?version=aa.image", writer=DocumentWriter):
    keys = [("DataStrokeKey", [("position", 2, (i, i + 0.5)), ("time", 1, i), ("type", 9, 0)]) for i in range(5)]
    channels = [("DataChannel", [("type", 0x15, bit), ("userIsColorManaged", 0xA, 0)]) for bit in (1, 1 << 14)]
    stack = ("DataMaterialStack", [("channels", 0x13, channels), ("keys", 0x11, keys)])
    bitmap = ("DataBitmap", [("urlToBitmapRes", 0x10, normal_url)])
    maps = [("DataAdditionalMap", [("urlToBitmapRes", 0x10, url), ("usage", 9, usage)]) for url, usage in (("/ao?version=bb", 1), ("resourcealias:Position", 4))]
    material = [
        ("sceneMaterialName", 0x10, "renamed"),
        ("sceneMaterialUID", 0xC, UID),
        ("normalMapBitmap", 0x12, bitmap),
        ("additionalMaps", 0x11, maps),
        ("stacks", 0x13, [stack] * stacks),
    ]
    root = [("normalMapSyscoord", 9, directx), *extra, ("materials", 0x13, [("DataMaterial", material)])]
    return bytes(writer(("DataDocument", root)).data)


FOLDER = Path(tempfile.mkdtemp())


def project(**parts):
    path = FOLDER / f"{len(list(FOLDER.iterdir()))}.spp"
    with h5py.File(path, "w") as file:
        for name, data in {"paint/document.bin": document(), **parts}.items():
            file[name] = np.frombuffer(data, "u1")
    return SppFile(path)


def fails(message, action):
    try:
        action()
    except SppError as error:
        assert message in str(error), error
    else:
        raise AssertionError(f"no error, expected: {message}")


# --- Tests -----------------------------------------------------------------------------------


def test_document():
    with project() as spp:
        assert not spp.is_directx
        (material,) = spp.materials
        assert material[""] == "DataMaterial" and material["sceneMaterialUID"] == UID
        keys = material["stacks"][0]["keys"]
        assert keys["position"].tolist() == [[i, i + 0.5] for i in range(5)] and keys[3]["time"] == 3
    # Fields that this program does not know, or that an older version did not have
    assert project(**{"paint/document.bin": document(1, extra=[("later", 3, (1, 2, 3)), ("nothing", 0x12, None)])}).document["later"] == (1, 2, 3)
    assert project(**{"paint/document.bin": document(1)}).is_directx


def test_old_document():
    brush = ("DataBrush", [("brushSize", 1, 0.5)])
    fill = ("DataActionFill", [("uvTransformation0", 0x12, ("Data2DTransformation", [("scale", 2, (2, 4))]))])
    extra = [("brush", 0x12, brush), ("fill", 0x12, fill), ("nothing", 0x12, None), ("layer", 0x12, ("DataLayerGroup", []))]
    with project(**{"paint/document.bin": document(1, extra, writer=OldDocumentWriter)}) as old, project(**{"paint/document.bin": document(1, extra)}) as new:
        keys = [spp.materials[0]["stacks"][0].pop("keys") for spp in (old, new)]
        assert old.document == new.document and old.is_directx
        assert all((keys[0][name] == keys[1][name]).all() for name in ("position", "time", "type")) and len(keys[0]) == 5
        found = old.document
    # Old names and missing fields read as Painter 12 writes them
    assert found["brush"][""] == "DataBrushStamp" and found["layer"]["enabledMeshList"] == [] and found["layer"]["enabledMeshDefault"]
    assert found["fill"]["uvTransformation"]["scaleFactors"] == (2, 4) and found["fill"]["uvTransformation"]["scaleMode"] == 0
    good = document(writer=OldDocumentWriter)
    for size in (12, 60, len(good) - 9):
        fails("The document of the project cannot be read", lambda size=size: project(**{"paint/document.bin": good[:size]}).document)


def test_document_of_12_2():
    everything = 2**64 - 1
    fields = [
        ("fill", 0x12, ("DataActionFill", [("channelTypes", 0x16, (1 | 1 << 22, 0b101))])),
        ("all", 0x12, ("DataBlending", [("channelTypes", 0x16, (everything, everything))])),
        ("roughness", 0x12, ("DataChannel", [("type", 9, 7), ("colorProfileOverride", 9, 0)])),
        ("user1", 0x12, ("DataChannel", [("type", 9, 65), ("colorProfileOverride", 9, 2)])),
        ("anchor", 0x12, ("DataReferenceBinding", [("output", 9, -1), ("source", 9, 64)])),
        ("compare", 0x12, ("DataActionFilterCompareOp", [("channelTypes", 0x16, (0, 0)), ("layerChannel", 9, 1)])),
        ("paint", 0x12, ("DataActionPaint", [("sourceTransparent", 0x12, ("DataSourceUniform", [("opacity", 1, 1)]))])),
    ]
    folder = f"texture-cache/{UID}/{tile_key(0, 0)}"
    pixels = cached(np.zeros((1, 1, 2), np.uint8), 0x822B)
    parts = {f"{folder}/7": pixels, f"{folder}/65": pixels, f"{folder}/list": struct.pack(">4Q", 0, 7, 0, 65), "texture-cache/header": qt_map(**{"version.minor": 3})}
    with project(**{"paint/document.bin": document(extra=fields), **parts}) as spp:
        found = spp.document
        assert found["fill"]["channelTypes"] == 1 | 1 << 22 | 1 << 14 | 1 << 16
        assert all(found["all"]["channelTypes"] >> bit & 1 for bit in (0, 14, 21, 63, 72))
        assert found["roughness"]["type"] == 1 << 7 and found["roughness"]["userIsColorManaged"]
        assert found["user1"]["type"] == 1 << 15 and not found["user1"]["userIsColorManaged"]
        assert found["anchor"]["source"] == 1 << 14 and found["paint"]["sourceTransparent"][0]["opacity"] == 1
        assert found["compare"]["layerChannel"] == 1 << 1
        assert set(spp.cached(spp.materials[0])) == {1 << 7, 1 << 15}
        assert spp.is_current(spp.materials[0], 1 << 15) and not spp.is_current(spp.materials[0], 1)


def test_damaged():
    path = FOLDER / "text.spp"
    path.write_text("not a project")
    fails("cannot be read", lambda: SppFile(path))
    fails("cannot be read", lambda: SppFile(FOLDER / "absent.spp"))
    good = document()
    for size in (0, 10, 60, len(good) - 9):
        fails("The document of the project cannot be read", lambda size=size: project(**{"paint/document.bin": good[:size] or b"\0"}).document)
    fails("unknown type 0x63", lambda: project(**{"paint/document.bin": document(extra=[("odd", 0x63, 0)])}).document)
    fails("unknown normal map format", lambda: project(**{"paint/document.bin": document(7)}).is_directx)
    with h5py.File(FOLDER / "other.spp", "w") as file:
        file["data"] = [1]
    fails("not a Substance 3D Painter project", lambda: SppFile(FOLDER / "other.spp"))


def test_images():
    colors = np.random.default_rng(1).integers(0, 65536, (8, 8, 4), np.uint16)
    bgra = np.arange(4 * 4 * 4, dtype=np.uint8).reshape(4, 4, 4)
    tiles = b".S4TID.." + struct.pack(">3I", 1, 0, 1) + struct.pack(">3I", 1, 0, 8) + b"cc.image"
    cut = jp2_image(colors, "RGBA16", 4)[:-40]
    spp = project(
        **{
            "resources/aa.image": lz4_image(bgra, "BGRA8"),
            "resources/cc.image": jp2_image(colors, "RGBA16", 4),
            "resources/dd": jp2_image(colors[..., :3], "RGBA16", 4),
            "resources/ee.image": tiles,
            "resources/ff.image": cut,
            "resources/gg.sbsar": b"7z",
            "resources/hh.image": lz4_image(bgra, "ODD"),
        }
    )
    pixels, info = spp.image("/some name?version=aa.image")
    assert info["format"] == "BGRA8" and np.array_equal(pixels, bgra[..., [2, 1, 0, 3]])
    assert np.array_equal(spp.image("cc")[0], colors)
    opaque = spp.image("dd")[0]
    assert np.array_equal(opaque[..., :3], colors[..., :3]) and (opaque[..., 3] == 65535).all()
    assert np.array_equal(spp.image("ee", (1, 0))[0], colors)
    fails("no UV tile", lambda: spp.image("ee", (0, 0)))
    fails("cannot be read", lambda: spp.image("ff"))
    fails("unknown image format ODD", lambda: spp.image("hh"))
    fails("not in the project", lambda: spp.image("/x?version=zz"))
    assert spp.resource("?version=gg.sbsar") == b"7z" and spp.resource("resourcealias:Normal") is None
    assert (spp.image("resourcealias:Curvature")[0] == 255).all()  # not baked
    spp.missing_map = 0
    assert not spp.image("resourcealias:Curvature")[0].any()


def test_cached():
    assert [tile_key(0, 0), tile_key(0, 1), tile_key(1, 0)] == ["3864292196", "13537199649261162080", "14313749770897085689"]
    color = np.zeros((2, 2, 4), np.uint8)
    color[0] = 255, 0, 188, 255  # the last row of the image
    color[1] = 0, 188, 188, 128  # half covered: linear 0.5 premultiplied by 0.5
    height = np.array([[[0.25, 0.5], [2, 1]]], "<f2")
    folder = f"texture-cache/{UID}/{tile_key(0, 0)}"
    parts = {
        f"{folder}/1": cached(color, 0x8C43),
        f"{folder}/2": cached(height, 0x822F),
        f"{folder}/{1 << 14}": cached(color, 0x8C43),
        f"{folder}/list": struct.pack(">QIQ", 0, 0, 1),
    }
    spp = project(**parts)
    material = spp.materials[0]
    channels = spp.cached(material)
    values, coverage = channels[1]
    assert np.allclose(coverage, [[128 / 255] * 2, [1, 1]]) and np.allclose(values[1, 0], [1, 0, 188 / 255])
    assert np.allclose(values[0, 0], [0, 1, 1], atol=0.01)
    assert np.allclose(channels[1 << 14][0][1, 0], [1, 0, 0.5028], atol=1e-3)  # user channels are data
    assert channels[2][0].ravel().tolist() == [0.5, 2]
    assert spp.is_current(material, 1) and not spp.is_current(material, 2)
    # The list of older versions
    tile = int(tile_key(0, 0))
    for header, listed in (({"version": 3}, struct.pack(">QII", 0, tile, 1)), ({"version": 3, "version.minor": 1}, struct.pack(">4Q", 0, 1, 0, 1 << 22))):
        named = "Mask".encode("utf-16-be")
        named = struct.pack(">I", len(named)) + named + listed[4:]  # the same channel of a second stack
        assert not project(**{"texture-cache/header": qt_map(**header), f"{folder}/list": named}).is_current(spp.materials[0], 1)
        old = project(**{"texture-cache/header": qt_map(**header), f"{folder}/list": named + listed})
        assert old.is_current(material, 1) and not old.is_current(material, 2)
    assert list(spp.cached(material, bits={2})) == [2]
    assert spp.cached(material, (1, 0)) == {} and not spp.is_current(material, 1, (1, 0))
    deep = project(**{f"{folder}/1": cached(np.array([[[0.5, 0, 1, 1]]], "<f2"), 0x881A)}).cached(material)[1][0]
    assert np.allclose(deep, [[[188 / 255, 0, 1]]], atol=0.002)
    assert project(**{f"{folder}/{NORMAL}": cached(np.ones((1, 1, 4), "<f2"), 0x881A)}).cached(material)[NORMAL][0].max() == 1


def test_color_management():
    def config(path):
        return project(**{"paint/document.bin": document(extra=[("colorManagementWorkflow", 9, 1), ("colorManagementOCIO", 0x12, ("DataColorManagementOCIO", [("colorConfigFilepath", 0x10, path)]))])})

    assert not project().has_other_colors and not config("ocio/substance").has_other_colors and config("ocio/aces").has_other_colors


def test_other_stacks_become_hidden_folders():
    def stack(uid, bit, painted):
        layer = {"": "DataLayerColor", "uid": uid + 1, "actions": {"items": [{"": "DataActionGroup", "subStack": {"items": painted}}]}}
        return {"uid": uid, "label": f"stack {uid}", "channels": [{"type": 1}, {"type": bit}], "stack": {"items": [layer]}}

    material = {"stacks": [stack(10, 2, []), stack(20, 1 << 26, []), stack(30, 1 << 7, ["stroke"])]}
    spp_file.joined_stacks(material)
    (joined,) = material["stacks"]
    own, folder = joined["stack"]["items"]  # the second stack is as Painter creates it
    assert own["uid"] == 11 and folder["label"] == "stack 30" and not folder["enabled"] and folder["subStack"]["items"][0]["uid"] == 31
    assert [channel["type"] for channel in joined["channels"]] == [1, 2, 1 << 7] and material["joinedStacks"] == ["stack 30"]


def test_a_lone_uv_tile_is_no_uv_tile():
    def material(*tiles):
        described = [{"indices": tile, "resolutionLog2": (11, 11), "resolutionOverridden": 255} for tile in tiles]
        return {"useUVTiles": 255, "resolutionLog2": (10, 10), "uvTiles": described}

    lone, several = material((0, 0)), material((0, 0), (2, 1))
    for one in (lone, several):
        spp_file.without_lone_tile(one)
    assert not lone["useUVTiles"] and lone["resolutionLog2"] == (11, 11)
    assert spp_project.grid_of(several) == (0, 1, 3, 2) and spp_project.tile_size(several) == (2048, 2048)


def test_baked_maps():
    normal = np.full((4, 4, 4), 1000, np.uint16)
    parts = {"resources/aa.image": lz4_image(normal, "RGBA16"), "resources/bb": lz4_image(np.full((4, 4, 1), 2, np.uint8), "LUM8")}
    spp = project(**parts)
    maps = spp.baked_maps(spp.materials[0])
    assert {name: pixels.shape for name, pixels in maps.items()} == {"normal_base": (4, 4, 3), "ambient_occlusion": (4, 4, 1)}
    assert maps["ambient_occlusion"].dtype == np.uint16 and maps["ambient_occlusion"][0, 0, 0] == 514
    spp = project(**{**parts, "paint/document.bin": document(1)})
    assert spp.baked_maps(spp.materials[0])["normal_base"][0, 0].tolist() == [1000, 64535, 1000]


def test_versions():
    def settings(event, *version):
        names = [f".versionAt{event}/{part}".encode("utf-16-be") for part in ("major", "minor", "patch")]
        return b"".join(struct.pack(">I", len(name)) + name + struct.pack(">IBI", 2, 0, number) for name, number in zip(names, version))

    both = settings("Creation", 9, 1, 2) + settings("LastSave", 12, 2, 0)
    assert project(**{"projectsettings.ini": both}).versions == {"created": "9.1.2", "saved": "12.2.0"}
    assert project(**{"projectsettings.ini": both}).missing_map == 0 and project().missing_map == 255
    assert project(**{"projectsettings.ini": settings("Creation", 2019, 3, 3)}).versions == {"created": "2019.3.3", "saved": None}  # as old ones
    assert project().versions == {"created": None, "saved": None}


def test_mesh():
    glb, names = project(**{"paint/scene.assbin": scene()}).mesh()
    assert names == ["renamed"]
    assert project(**{"paint/scene.assbin": scene(minor=5)}).mesh()[1] == ["renamed"]  # nodes without metadata
    size = struct.unpack_from("<I", glb, 12)[0]
    gltf, data = json.loads(glb[20 : 20 + size]), glb[28 + size :]
    assert struct.unpack_from("<I", glb, 8)[0] == len(glb) and gltf["materials"][0]["name"] == "mesh material"
    assert gltf["nodes"][0]["matrix"][0] == 1 and gltf["nodes"][1] == {"name": "quad", "mesh": 0}
    (primitive,) = gltf["meshes"][0]["primitives"]

    def values(accessor, code="f"):
        view = gltf["bufferViews"][gltf["accessors"][accessor]["bufferView"]]
        return np.frombuffer(data, f"<{code}4", view["byteLength"] // 4, view["byteOffset"]).reshape(gltf["accessors"][accessor]["count"], -1).tolist()

    attributes = primitive["attributes"]
    assert values(attributes["POSITION"]) == [[1, 2, 3], [11, 2, 3], [11, 12, 3], [1, 12, 3]]
    assert values(attributes["TEXCOORD_0"]) == [[0, 1], [1, 1], [1, 0], [0, 0]]
    assert values(attributes["TANGENT"])[0] == [1, 0, 0, -1]
    assert sum(values(primitive["indices"], "u"), []) == [0, 1, 2, 2, 3, 0]
    fails("no mesh", lambda: project().mesh())
    whole = scene()
    for size in range(1, len(whole) - 16, 13):
        fails("The mesh cannot be read", lambda size=size: project(**{"paint/scene.assbin": whole[:size]}).mesh())


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
    print("ok")
