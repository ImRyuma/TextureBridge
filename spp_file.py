"""Read Substance 3D Painter projects (.spp) without Painter: layers, images, finished channels, mesh and baked maps.

An .spp is an HDF5 file. Its document describes its own classes, so files of older versions load with the fields they have.
The document has two encodings: up to Painter 10.0 every object repeats the description, later versions share it.
"""

import json
import struct
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import cached_property

import h5py
import imagecodecs
import numpy as np

from spp_stack import THREADS


class SppError(Exception):
    pass


@contextmanager
def reading(what):
    """Damaged or unexpected data ends as one clear error, whatever the decoder that met it."""
    try:
        yield
    except (struct.error, ArithmeticError, LookupError, ValueError, TypeError, OSError, RuntimeError, MemoryError) as error:
        raise SppError(f"{what} cannot be read: {error}") from error


# --- Document --------------------------------------------------------------------------------

DOCUMENT_MAGIC = 0x1B7C2FDD
# Field type -> (numpy type, number of values)
FIXED_TYPES = {
    0x01: ("<f4", 1),
    0x02: ("<f4", 2),
    0x03: ("<f4", 3),
    0x04: ("<f4", 4),
    0x05: ("<i4", 1),
    0x06: ("<i4", 2),
    0x07: ("<i4", 3),
    0x08: ("<i4", 4),
    0x09: ("<i4", 1),
    0x0A: ("u1", 1),
    0x0B: ("<u4", 1),
    0x0C: ("<u8", 1),
    0x0D: ("<f4", 9),
    0x0E: ("<f4", 16),
    0x0F: ("<u8", 1),
    0x15: ("<u8", 1),
    0x16: ("<u8", 2),
}
STRUCT_CODES = {"<f4": "f", "<i4": "i", "u1": "B", "<u4": "I", "<u8": "Q"}
FIXED_STRUCTS = {kind: struct.Struct(f"<{count}{STRUCT_CODES[code]}") for kind, (code, count) in FIXED_TYPES.items()}
TEXT, STRUCTS, OBJECT, OBJECTS, OBJECT_2 = 0x10, 0x11, 0x12, 0x13, 0x14
# Classes a project can hold by the million: their lists are read as one array with named fields
BULK_CLASSES = {"DataStrokeKey"}


# What older versions named otherwise, or did not have: what Painter 12.0 writes when it opens their projects
RENAMED_CLASSES = {"DataBrush": "DataBrushStamp"}
RENAMED_FIELDS = {"DataActionFill": {"uvTransformation0": "uvTransformation"}, "Data2DTransformation": {"scale": "scaleFactors"}}
PAINT_FIELDS = {"strokes3D": []}
LAYER_FIELDS = {"enabledMeshList": [], "enabledMeshDefault": 255}
ADDED_FIELDS = {
    "DataActionFill": {"cylinderCullingAngle": 1.0, "cylinderHideCaps": 0},
    "Data2DTransformation": {"scaleMode": 0},
    "DataActionClone": PAINT_FIELDS,
    "DataActionEraser": PAINT_FIELDS,
    "DataActionPaint": PAINT_FIELDS,
    "DataActionSmudge": PAINT_FIELDS,
    "DataActionFilterProcedural": {"perChannelBlending": [{"": "DataBlending", "blendingMode": 1, "channelTypes": 0xFFFFFFFFFFFFFFFF, "opacity": 1.0}]},
    "DataBrushStamp": {"paintThrough": 0},
    "DataLayerColor": LAYER_FIELDS,
    "DataLayerGroup": LAYER_FIELDS,
    "DataLayerInstance": LAYER_FIELDS,
}


def channel_mask(mask):
    """Painter 12.2 numbers the channels, with the user channels from 64; before, they were the bits 14 to 21 of a mask."""
    return mask & ~(0xFF << 14) & (1 << 64) - 1 | (mask >> 64 & 0xFF) << 14 | mask >> 72 << 72


def upgraded(value):
    """An object of any version as Painter 12.0 describes it."""
    name = value[""] = RENAMED_CLASSES.get(value[""], value[""])
    for old, new in RENAMED_FIELDS.get(name, {}).items():
        if old in value:
            value[new] = value.pop(old)
    for field, default in ADDED_FIELDS.get(name, {}).items():
        value.setdefault(field, default)
    if name == "DataBitmap" and "colorSpaceOverride" not in value:
        value["colorSpaceOverride"] = {key: value[key] for key in value if key.startswith("colorSpace")}
    if name == "DataProceduralInputsSource" and "input" not in value:
        value["input"] = value["inputs"][0]
    # Painter 12.2
    if isinstance(value.get("channelTypes"), tuple):
        low, high = value["channelTypes"]
        value["channelTypes"] = channel_mask(low | high << 64)
        if name == "DataActionFilterCompareOp":
            value["layerChannel"] = channel_mask(1 << value["layerChannel"]) if value["layerChannel"] >= 0 else 0
    if name == "DataChannel" and "colorProfileOverride" in value:
        value["type"] = channel_mask(1 << value["type"])
        value["userIsColorManaged"] = value["colorProfileOverride"] != 2
    if name == "DataReferenceBinding" and value["output"] == -1:
        value["source"] = channel_mask(1 << value["source"])
    if isinstance(value.get("sourceTransparent"), dict):
        value["sourceTransparent"] = [value["sourceTransparent"]]
    return value


def joined_stacks(material):
    """The stacks of a texture set with material layering as one: the others are hidden folders over the first."""
    first, *others = material["stacks"]
    for stack in others:
        if not any(shows_something(layer) for layer in stack["stack"]["items"]):  # Painter fills each new one with an empty layer
            continue
        blending = [{"": "DataBlending", "blendingMode": 2, "channelTypes": (1 << 64) - 1, "opacity": 1.0}]
        folder = {"": "DataLayerGroup", "uid": stack["uid"], "label": stack["label"] or "Stack", "enabled": 0, "actions": {"items": []}, "subStack": stack["stack"]}
        folder |= {"maskActions": None, "maskEnabled": 0, "maskInitial": 1.0, "perChannelBlending": blending, **LAYER_FIELDS}
        first["stack"]["items"].append(folder)
        known = {channel["type"] for channel in first["channels"]}
        first["channels"] += [channel for channel in stack["channels"] if channel["type"] not in known]
        material.setdefault("joinedStacks", []).append(folder["label"])
    material["stacks"] = [first]


def shows_something(layer):
    actions = (layer.get("actions") or {"items": []})["items"]
    return layer[""] != "DataLayerColor" or any(action[""] != "DataActionGroup" or action["subStack"]["items"] for action in actions)


def without_lone_tile(material):
    """A texture set whose UV tiles are only the usual UV square is one without UV tiles."""
    tiles = material.get("uvTiles") or []
    if material.get("useUVTiles") and [tuple(tile["indices"]) for tile in tiles] == [(0, 0)]:
        material["useUVTiles"] = 0
        if tiles[0]["resolutionOverridden"]:
            material["resolutionLog2"] = tiles[0]["resolutionLog2"]


class DocumentReader:
    def __init__(self, data):
        self.data, self.at, self.classes = data, 20, []
        self.root = self.object()

    def take(self, size):
        start, self.at = self.at, self.at + size
        if self.at > len(self.data):
            raise ValueError("the data ends too early")
        return self.data[start : self.at]

    def number(self):
        return int.from_bytes(self.take(4), "little")

    def text(self):
        return self.take(self.number()).decode("utf-8", "replace")

    def class_(self):
        """A class is described where it is first used, then named by its index."""
        index = self.number()
        if index == 0xFFFFFFFF:
            self.classes.append((self.text(), [(self.text(), self.number()) for _ in range(self.number())]))
            index = -1
        return self.classes[index]

    def object(self):
        end = self.number()  # a position in the data
        if not end:
            return None
        value = self.fields(*self.class_())
        if self.at != end:
            raise ValueError(f"{value['']} ends at {self.at} instead of {end}")
        return value

    def fields(self, name, fields):
        value = {"": name}
        for field, kind in fields:
            fixed = FIXED_STRUCTS.get(kind)
            if fixed:
                numbers = fixed.unpack_from(self.data, self.at)
                self.at += fixed.size
                value[field] = numbers if len(numbers) > 1 else numbers[0]
            elif kind == TEXT:
                value[field] = self.text()
            elif kind in (OBJECT, OBJECT_2):
                value[field] = self.object()
            elif kind == OBJECTS:
                value[field] = [self.object() for _ in range(self.number())]
            elif kind == STRUCTS:
                value[field] = self.structs()
            else:
                raise ValueError(f"unknown type {kind:#x} of {name}.{field}")
        return upgraded(value)

    def structs(self):
        count = self.number()
        if not count:
            return []
        if count > len(self.data):
            raise ValueError("the data ends too early")
        name, fields = self.class_()
        if name in BULK_CLASSES and all(kind in FIXED_TYPES for _, kind in fields):
            dtype = np.dtype([(field, code, size) if size > 1 else (field, code) for field, (code, size) in ((f, FIXED_TYPES[k]) for f, k in fields)])
            return np.frombuffer(self.take(count * dtype.itemsize), dtype)
        return [self.fields(name, fields) for _ in range(count)]


class OldDocumentReader(DocumentReader):
    """The encoding up to Painter 10.0: each value follows its name and type, and each object its class name."""

    def __init__(self, data):
        self.data, self.at = data, 12
        self.root = self.value()

    def value(self):
        kind = self.take(1)[0]
        if kind in (OBJECT, OBJECT_2):
            if self.take(1)[0] == 0xFF:
                return None
            end = self.number()  # a position in the data
            value = {"": self.text()}
            for _ in range(int.from_bytes(self.take(2), "little")):
                field = self.text()
                value[field] = self.value()
            value = upgraded(value)
        elif kind in (OBJECTS, STRUCTS):
            end, count = self.number(), self.number()
            value = self.bulk(end, count) if kind == STRUCTS and count else None
            if value is None:
                value = [self.value() for _ in range(count)]
        elif kind == TEXT:
            return self.text()
        elif kind == 0x09:
            return struct.unpack("<q", self.take(8))[0]
        elif kind in FIXED_STRUCTS:
            numbers = FIXED_STRUCTS[kind].unpack(self.take(FIXED_STRUCTS[kind].size))
            return numbers if len(numbers) > 1 else numbers[0]
        else:
            raise ValueError(f"unknown type {kind:#x}")
        if self.at != end:
            raise ValueError(f"a value ends at {self.at} instead of {end}")
        return value

    def bulk(self, end, count):
        """The items of a bulk class have the same fields, all of a fixed size, so the same layout."""
        start = self.at
        self.take(6)  # type, flag and end
        if self.text() not in BULK_CLASSES:
            self.at = start
            return None
        names, formats, offsets = [], [], []
        for _ in range(int.from_bytes(self.take(2), "little")):
            names.append(self.text())
            kind = self.take(1)[0]
            code, size = ("<i8", 1) if kind == 0x09 else FIXED_TYPES[kind]
            formats.append((code, size) if size > 1 else code)
            offsets.append(self.at - start)
            self.take(np.dtype(formats[-1]).itemsize)
        dtype = np.dtype({"names": names, "formats": formats, "offsets": offsets, "itemsize": self.at - start})
        self.at = start
        return np.frombuffer(self.take(count * dtype.itemsize), dtype)


def read_document(data):
    magic, encoding = struct.unpack_from("<2I", data)
    if magic != DOCUMENT_MAGIC:
        raise ValueError("unknown format")
    return (DocumentReader if encoding else OldDocumentReader)(data).root


# --- Images ----------------------------------------------------------------------------------

# Image format -> (numpy type, components, order of the components in the result)
IMAGE_FORMATS = {
    "LUM8": ("u1", 1, [0]),
    "LUM16": ("<u2", 1, [0]),
    "LUMALPHA8": ("u1", 2, [0, 1]),
    "LUM16F": ("<f2", 1, [0]),
    "LUM32F": ("<f4", 1, [0]),
    "RGBA8": ("u1", 4, [0, 1, 2, 3]),
    "BGRA8": ("u1", 4, [2, 1, 0, 3]),
    "RGBA16": ("<u2", 4, [0, 1, 2, 3]),
    "RGBA16F": ("<f2", 4, [0, 1, 2, 3]),
    "RGBA32F": ("<f4", 4, [0, 1, 2, 3]),
}
TILE_SET_MAGIC = b".S4TID.."


def read_header(data):
    """The named values (a Qt map) in front of an image, and where the pixels start."""
    count, at = struct.unpack_from(">I", data)[0], 4
    values = {}

    def block():
        nonlocal at
        size = struct.unpack_from(">I", data, at)[0]
        at += 4 + size
        return data[at - size : at]

    for _ in range(count):
        name = block().decode("utf-16-be")
        kind = struct.unpack_from(">I", data, at)[0]
        at += 5  # the type and whether the value is null
        if kind in (10, 12):
            values[name] = block().decode("utf-16-be") if kind == 10 else block()
        else:
            code = {1: ">?", 2: ">i", 3: ">I", 4: ">q", 5: ">Q"}[kind]
            values[name] = struct.unpack_from(code, data, at)[0]
            at += struct.calcsize(code)
    return values, at


def read_tile_set(data):
    """The image of each UV tile, for an image that spans several: {(u, v): name}."""
    tiles, at = {}, 20
    for _ in range(struct.unpack_from(">I", data, 16)[0]):
        u, v, size = struct.unpack_from(">3I", data, at)
        at += 12 + size
        tiles[u, v] = data[at - size : at].decode()
    return tiles


def decode_image(data):
    header, at = read_header(data)
    width, height, compression = header["width"], header["height"], header["compression"]
    if header["format"] not in IMAGE_FORMATS:
        raise ValueError(f"unknown image format {header['format']}")
    dtype, components, order = IMAGE_FORMATS[header["format"]]
    if compression == "lz4":
        raw = imagecodecs.lz4_decode(data[at : at + header["dataSizeLZ4"]], out=header["dataSizeRaw"])
        pixels = np.frombuffer(raw, dtype).reshape(height, width, components)
    elif compression == "raw":
        pixels = np.frombuffer(data, dtype, height * width * components, at).reshape(height, width, components)
    elif compression == "jp2" and header["format"] in ("LUM8", "LUM16", "RGBA8", "RGBA16"):
        pixels = np.empty((height, width, components), dtype)
        tiles = []
        for _ in range(header["tilesCount"]):
            *corners, size = struct.unpack_from("<4IQ", data, at)
            tiles.append((*corners, data[at + 24 : at + 24 + size]))
            at += 24 + size + -size % 8
        if sum((right - left) * (bottom - top) for left, top, right, bottom, _ in tiles) != width * height:
            raise ValueError("some tiles are missing")

        def decode(tile):
            left, top, right, bottom, part = tile
            part = imagecodecs.jpeg2k_decode(part).reshape(bottom - top, right - left, -1)
            if part.dtype != pixels.dtype or part.shape[2] not in (components, components - 1 or 1):
                raise ValueError("a tile has another format than the image")
            pixels[top:bottom, left:right, : part.shape[2]] = part
            if part.shape[2] < components:  # an opaque image is stored without its alpha
                pixels[top:bottom, left:right, -1] = np.iinfo(dtype).max

        with ThreadPoolExecutor(THREADS) as pool:
            list(pool.map(decode, tiles))
    else:
        raise ValueError(f"unknown compression {compression} of {header['format']}")
    return pixels[..., order], header


# --- Finished channels -----------------------------------------------------------------------

# OpenGL format of a cached channel -> (numpy type, components with the coverage, value of 1.0)
SRGB8 = 0x8C43
CACHE_FORMATS = {
    SRGB8: ("u1", 4, 255),
    0x822B: ("u1", 2, 255),
    0x822C: ("<u2", 2, 65535),
    0x822F: ("<f2", 2, 1),
    0x8230: ("<f4", 2, 1),
    0x8058: ("u1", 4, 255),
    0x805B: ("<u2", 4, 65535),
    0x881A: ("<f2", 4, 1),
    0x8814: ("<f4", 4, 1),
}
NORMAL = 1 << 22
USER_CHANNELS = {1 << bit for bit in range(14, 22)}


def tile_key(u, v):
    """The name Painter gives a UV tile in the texture cache: boost's 64 bit hash_combine."""
    mask, factor = 2**64 - 1, 0xC6A4A7935BD1E995
    mixed = v * factor & mask
    mixed = (mixed ^ mixed >> 47) * factor & mask
    return str(((u ^ mixed) * factor + 0xE6546B64) & mask)


def srgb_to_linear(v):
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(v):
    return np.where(v <= 0.0031308, v * 12.92, 1.055 * v ** (1 / 2.4) - 0.055)


def decode_cached(data, is_data=False):
    """(straight values, coverage), top row first; `is_data` for a channel that Painter exports without the sRGB curve."""
    header, at = read_header(data)
    if header["compression"] != "lz4" or header["internalFormat"] not in CACHE_FORMATS:
        raise ValueError(f"unknown format {header['internalFormat']:#x} {header['compression']}")
    dtype, components, one = CACHE_FORMATS[header["internalFormat"]]
    is_srgb = header["internalFormat"] == SRGB8
    blocks = []
    while at < len(data):
        size = struct.unpack_from(">I", data, at)[0]
        blocks.append(imagecodecs.lz4_decode(data[at + 4 : at + 4 + size], out=header["bufferSize"]))
        at += 4 + size
    pixels = np.frombuffer(b"".join(blocks), dtype).reshape(header["height"], header["width"], components)[::-1]
    pixels = pixels.astype(np.float32) / np.float32(one)
    values, coverage = pixels[..., :-1], pixels[..., -1]
    # The cache is premultiplied, in linear light for the sRGB texels
    partial = (coverage > 0) & (coverage < 1)
    if partial.any():
        found = values[partial]
        found = (srgb_to_linear(found) if is_srgb else found) / coverage[partial, None]
        values[partial] = linear_to_srgb(found.clip(0, 1)) if is_srgb else found
    if is_srgb and is_data:
        values = srgb_to_linear(values).astype(np.float32)
    elif components == 4 and not is_srgb and not is_data:  # colors of 16 or 32 bits are kept in linear light
        values = linear_to_srgb(values.clip(0, 1)).astype(np.float32)
    return values, coverage


# --- Mesh ------------------------------------------------------------------------------------


class SceneReader:
    """Painter's variant of Assimp's binary dump: chunks without a magic number, 64 bit sizes, counted arrays."""

    def __init__(self, data):
        self.data, self.at = data, 512
        self.has_metadata = struct.unpack_from("<I", data, 48)[0] > 5  # the minor version of the format
        shortened, compressed = struct.unpack_from("<2H", data, 60)
        if not data.startswith(b"ASSIMP.binary-dump") or shortened or compressed:
            raise ValueError("unknown format")
        unit = struct.unpack_from("<f", data, 448)[0]
        self.unit = unit if 0 < unit < float("inf") else 1.0  # in centimeters
        with self.chunk() as end:
            self.number()  # flags
            self.root = self.node()
            self.meshes = [self.mesh() for _ in range(self.number())]
            self.materials = [self.material() for _ in range(self.number())]
            self.at = end  # animations, lights and cameras

    @property
    def normalization(self):
        """The center and radius the vertices were divided by."""
        placement = self.root["metadata"]
        if "ALG_PRE_NORMALIZATION_RADIUS" in placement and "ALG_PRE_NORMALIZATION_CENTER" in placement:
            return np.frombuffer(placement["ALG_PRE_NORMALIZATION_CENTER"], "<f4"), np.frombuffer(placement["ALG_PRE_NORMALIZATION_RADIUS"], "<f4")[0]
        return np.zeros(3, "<f4"), np.float32(1)

    @contextmanager
    def chunk(self):
        end = self.at + struct.unpack_from("<Q", self.data, self.at)[0]
        if end > len(self.data):
            raise ValueError("the data ends too early")
        self.at += 8
        yield end
        if self.at != end:
            raise ValueError(f"a part ends at {self.at} instead of {end}")

    def number(self):
        self.at += 4
        return struct.unpack_from("<I", self.data, self.at - 4)[0]

    def text(self):
        size = self.number()
        self.at += size
        return self.data[self.at - size : self.at].decode("utf-8", "replace")

    def array(self, dtype, width):
        values = np.frombuffer(self.data, dtype, self.number() * width, self.at).reshape(-1, width)
        self.at += values.nbytes
        return values

    def node(self):
        with self.chunk() as end:
            node = {"name": self.text(), "matrix": np.frombuffer(self.data, "<f4", 16, self.at).reshape(4, 4)}
            self.at += 64 + 8  # the matrix, then counts that the lists repeat
            node["meshes"] = self.array("<u4", 1)[:, 0].tolist()
            node["children"] = [self.node() for _ in range(self.number())]
            node["metadata"] = self.metadata() if self.has_metadata else {}
            self.at = end
        return node

    def metadata(self):
        self.at += 2
        if self.data[self.at - 2 : self.at] == b"\0\0":
            return {}
        names = [self.text() for _ in range(self.number())]
        values = {}
        self.number()
        for name in names:
            size = {0: 1, 1: 4, 2: 8, 3: 4, 5: 12, 6: 64}.get(self.number())
            if size is None:
                break
            values[name] = self.data[self.at : self.at + size]
            self.at += size
        return values

    def mesh(self):
        with self.chunk() as end:
            mesh = {"name": self.text()}
            self.number()  # kinds of primitives
            mesh["material"], parts = self.number(), self.number()
            for bit, name in enumerate(("positions", "normals", "tangents")):
                if parts >> bit & 1:
                    mesh[name] = self.array("<f4", 3)
            if "tangents" in mesh:
                mesh["bitangents"] = self.array("<f4", 3)
            for bit in range(16, 24):
                if parts >> bit & 1:
                    self.array("<f4", 4)  # vertex colors
            mesh["uvs"] = []
            for bit in range(8, 16):
                if parts >> bit & 1:
                    self.number()  # components
                    mesh["uvs"].append(self.array("<f4", 3)[:, :2])
            # Each face: whether a polygon starts, its number of corners, the corners
            faces = self.array("<u4", 5)
            if (faces[:, 1] != 3).any() or faces[:, 2:].max(initial=0) >= len(mesh["positions"]):
                raise ValueError(f"{mesh['name']} is not made of triangles")
            mesh["faces"], mesh["polygons"] = faces[:, 2:], np.cumsum(faces[:, 0] != 0)
            self.at = end  # bones
        return mesh

    def material(self):
        """(name, uid in the document or None)"""
        properties = {}
        with self.chunk():
            for _ in range(self.number()):
                with self.chunk():
                    key = self.text()
                    self.at += 12  # semantic, index, type
                    size = self.number()
                    properties[key] = self.data[self.at : self.at + size]
                    self.at += size
        name = properties["?mat.name"]
        uid = properties.get("$mat.uid")
        return name[4 : 4 + struct.unpack_from("<I", name)[0]].decode("utf-8", "replace"), uid and int.from_bytes(uid, "little")


def pack_scene(scene):
    """The scene as one .glb, and the indices of its materials in the order TextureCraft finds them.

    The vertices of an .spp are already placed in the scene, then normalized to a unit sphere.
    """
    center, radius = scene.normalization
    nodes, meshes, accessors, views, binary, order = [], [], [], [], [], []

    def store(values, kind, target, **more):
        data = np.ascontiguousarray(values).tobytes()
        views.append({"buffer": 0, "byteOffset": sum(map(len, binary)), "byteLength": len(data), "target": target})
        binary.append(data)
        component = 5125 if values.dtype.kind == "u" else 5126
        accessors.append({"bufferView": len(views) - 1, "componentType": component, "count": len(values), "type": kind, **more})
        return len(accessors) - 1

    def primitive(mesh):
        if mesh["material"] not in order:
            order.append(mesh["material"])
        positions = (mesh["positions"] * radius + center).astype("<f4")
        bounds = {"min": positions.min(0).tolist(), "max": positions.max(0).tolist()}
        attributes = {"POSITION": store(positions, "VEC3", 34962, **bounds)}
        if "normals" in mesh:
            attributes["NORMAL"] = store(mesh["normals"], "VEC3", 34962)
        if "normals" in mesh and "tangents" in mesh:
            side = (np.cross(mesh["normals"], mesh["tangents"]) * mesh["bitangents"]).sum(1, keepdims=True)
            attributes["TANGENT"] = store(np.hstack([mesh["tangents"], np.where(side < 0, -1, 1)]).astype("<f4"), "VEC4", 34962)
        for number, uv in enumerate(mesh["uvs"]):
            attributes[f"TEXCOORD_{number}"] = store(np.stack([uv[:, 0], 1 - uv[:, 1]], 1), "VEC2", 34962)
        return {"mode": 4, "material": mesh["material"], "indices": store(mesh["faces"].reshape(-1), "SCALAR", 34963), "attributes": attributes}

    def visit(source):
        if not np.allclose(source["matrix"], np.eye(4), atol=1e-5):
            raise ValueError(f"{source['name']} has a transform of its own")
        node = {"name": source["name"]}
        nodes.append(node)
        index = len(nodes) - 1
        primitives = [primitive(scene.meshes[number]) for number in source["meshes"] if len(scene.meshes[number]["faces"])]
        if primitives:
            meshes.append({"name": source["name"], "primitives": primitives})
            node["mesh"] = len(meshes) - 1
        children = [visit(child) for child in source["children"]]
        if children:
            node["children"] = children
        return index

    root = visit(scene.root)
    meters = scene.unit / 100
    nodes[root]["matrix"] = np.diag([meters, meters, meters, 1.0]).ravel().tolist()
    gray = {"baseColorFactor": [0.5, 0.5, 0.5, 1.0], "metallicFactor": 0.0}
    gltf = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": sum(map(len, binary))}],
        "bufferViews": views,
        "accessors": accessors,
        "materials": [{"name": name, "pbrMetallicRoughness": gray} for name, _ in scene.materials],
        "meshes": meshes,
        "nodes": nodes,
        "scenes": [{"nodes": [root]}],
        "scene": 0,
    }
    text = json.dumps(gltf).encode()
    text += b" " * (-len(text) % 4)
    data = b"".join(binary)  # only 4 byte values, so always aligned
    glb = struct.pack("<4s2I", b"glTF", 2, 28 + len(text) + len(data))
    return glb + struct.pack("<I4s", len(text), b"JSON") + text + struct.pack("<I4s", len(data), b"BIN\0") + data, order


# --- Project ---------------------------------------------------------------------------------

# DataAdditionalMap.usage -> Painter mesh map id
BAKED_USAGES = {
    0: "id",
    1: "ambient_occlusion",
    2: "curvature",
    3: "world_space_normals",
    4: "position",
    5: "thickness",
    6: "height",
    7: "bent_normals",
}
MISSING_MAP = "resourcealias:"  # a mesh map that is not baked, see SppFile.missing_map
COLOR_MAPS = {"normal_base", "id", "world_space_normals", "position", "bent_normals"}


class SppFile:
    """An open project. Everything is read on demand and raises SppError when it cannot be."""

    tile = 0, 0  # the UV tile that images are read for, of those that have several

    def __init__(self, path):
        with reading("The project"):
            self.file = h5py.File(path, "r")
            has_document = isinstance(self.file.get("paint/document.bin"), h5py.Dataset)
        if not has_document:
            self.file.close()
            raise SppError("this is not a Substance 3D Painter project")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.file.close()

    def read(self, name):
        """The bytes of a part of the project, or None when it is absent."""
        with reading(name):
            part = self.file.get(name)
            return part[()].tobytes() if isinstance(part, h5py.Dataset) else None

    @cached_property
    def document(self):
        with reading("The document of the project"):
            root = read_document(self.read("paint/document.bin"))
            if not isinstance(root["materials"], list):
                raise ValueError("no texture sets")
            for material in root["materials"]:
                joined_stacks(material)
                without_lone_tile(material)
            return root

    @property
    def materials(self):
        return self.document["materials"]

    @property
    def is_directx(self):
        kind = self.document.get("normalMapSyscoord")
        if kind not in (0, 1):
            raise SppError(f"unknown normal map format {kind}")
        return kind == 1

    @property
    def has_other_colors(self):
        """Whether the project has a color management of its own: all is read as sRGB, which only Painter's own configuration is."""
        chosen = self.document.get("colorManagementOCIO") or {}
        return bool(self.document.get("colorManagementWorkflow")) and chosen.get("colorConfigFilepath") != "ocio/substance"

    @cached_property
    def versions(self):
        """The Painter that created the project and the one that saved it last, as "12.2.0", or None where it is not told."""
        settings = self.read("projectsettings.ini") or b""

        def number(name):
            # Qt's binary settings: the name, the type of the value (4 bytes), a null flag, the value
            name = name.encode("utf-16-be")
            start = settings.find(name) + len(name) + 5
            return int.from_bytes(settings[start : start + 4], "big") if name in settings else None

        def version(event):
            parts = [number(f".versionAt{event}/{part}") for part in ("major", "minor", "patch")]
            return None if None in parts else ".".join(map(str, parts))

        return {"created": version("Creation"), "saved": version("LastSave")}

    # Resources

    def resource(self, url):
        """The raw bytes of an embedded resource, by its URL or its version, or None."""
        version = url.rsplit("version=", 1)[-1].split("&")[0]
        if not version or "/" in version:
            return None
        found = self.read(f"resources/{version}")
        if found is None and "." not in version:
            found = next((self.read(f"resources/{name}") for name in self.resource_names if name.split(".")[0] == version), None)
        return found

    @cached_property
    def resource_names(self):
        with reading("The resources"):
            return list(self.file.get("resources", ()))

    @cached_property
    def missing_map(self):
        """What Painter reads instead of a mesh map that is not baked: white in the textures saved by Painter 11 and before, black since 12."""
        return 255 if int((self.versions["saved"] or "0").split(".")[0]) < 12 else 0

    def image(self, url_or_sha, tile=None):
        """(pixels, header) of an embedded image, top row first; `tile` picks the UV tile of an image that has several."""
        tile = tile or self.tile
        data = self.resource(url_or_sha)
        if data is None and url_or_sha.startswith(MISSING_MAP):
            return np.full((1, 1, 1), self.missing_map, np.uint8), {"color_space": None, "alpha": None}
        if data is None:
            raise SppError(f"the image {url_or_sha} is not in the project")
        with reading(f"The image {url_or_sha}"):
            if data.startswith(TILE_SET_MAGIC):
                name = read_tile_set(data).get(tuple(tile))
                if name is None:
                    raise SppError(f"the image {url_or_sha} has no UV tile {tile}")
                return self.image(name)
            pixels, header = decode_image(data)
        return pixels, {**header, "color_space": header.get("colorSpace"), "alpha": header.get("alphaFormat")}

    # Finished channels

    def cache_folder(self, material, tile):
        return f"texture-cache/{material['sceneMaterialUID']}/{tile_key(*(tile or (0, 0)))}"

    @cached_property
    def cache_version(self):
        header = self.read("texture-cache/header")
        with reading("The finished channels"):
            return read_header(header)[0].get("version.minor", 0) if header else None

    def cached_bit(self, number):
        """The bit of a channel from what the cache calls it."""
        return channel_mask(1 << number) if self.cache_version == 3 else number

    def cached(self, material, tile=None, bits=None):
        """{channel bit: (values, coverage)} as Painter last computed them; `tile` is (u, v), the first one by default,
        and `bits` the channels to read, all by default.

        Normals are not normalized, and in OpenGL format even in a DirectX project.
        """
        folder = self.cache_folder(material, tile)
        with reading(folder):
            names = {self.cached_bit(int(name)): name for name in self.file.get(folder, ()) if name.isdigit()}
        # Painter exports a user channel that is not color managed as linear data
        data = {NORMAL} | {c["type"] for c in material["stacks"][0]["channels"] if c["type"] in USER_CHANNELS and not c.get("userIsColorManaged")}
        channels = {}
        for bit, name in names.items():
            if bits is None or bit in bits:
                with reading(f"{folder}/{name}"):
                    channels[bit] = decode_cached(self.read(f"{folder}/{name}"), bit in data)
        return channels

    def is_current(self, material, bit, tile=None):
        """Whether Painter listed the channel when it saved: False when no visible layer writes it, even if an old one is cached."""
        data = self.read(f"{self.cache_folder(material, tile)}/list") or b""
        with reading("The list of cached channels"):
            entry, at = struct.Struct({0: ">QII", 1: ">QQ", 3: ">QQ"}.get(self.cache_version, ">QIQ")), 0
            while at < len(data):
                length = max(0, *struct.unpack_from(">i", data, at))  # of the name of the stack, the first one has none
                at += length
                if self.cached_bit(entry.unpack_from(data, at)[-1]) == bit and not length:
                    return True
                at += entry.size
            return False

    # Mesh

    def mesh(self):
        """(glb, texture set names in the order TextureCraft finds the materials).

        A texture set can be renamed: the .glb keeps the material names of the mesh, the list has those of the document.
        """
        data = self.read("paint/scene.assbin")
        if data is None:
            raise SppError("the project has no mesh")
        with reading("The mesh"):
            scene = SceneReader(data)
            glb, order = pack_scene(scene)
            names = {material["sceneMaterialUID"]: material["sceneMaterialName"] for material in self.materials}
            return glb, [names.get(uid, name) for name, uid in (scene.materials[index] for index in order)]

    def baked_maps(self, material, tile=(0, 0)):
        """{Painter mesh map id: u16 pixels}, without the maps that are not in the project.

        The normal map is in OpenGL format even in a DirectX project.
        """
        urls = {"normal_base": material["normalMapBitmap"] and material["normalMapBitmap"]["urlToBitmapRes"]}
        for extra in material["additionalMaps"]:
            urls[BAKED_USAGES.get(extra["usage"])] = extra["urlToBitmapRes"]
        maps = {}
        for name, url in urls.items():
            if not name or not url or self.resource(url) is None:
                continue
            pixels = self.image(url, tile)[0][..., : 3 if name in COLOR_MAPS else 1]
            if pixels.dtype == np.uint8:
                pixels = pixels.astype(np.uint16) * 257
            elif pixels.dtype != np.uint16:
                pixels = (pixels.astype(np.float32).clip(0, 1) * 65535 + 0.5).astype(np.uint16)
            if name == "normal_base" and self.is_directx:
                pixels[..., 1] = 65535 - pixels[..., 1]
            maps[name] = pixels
        return maps
