"""Converts an .spp without Painter.

The file holds the finished channels, and every layer as a recipe. The layers that can be computed from their recipe
stay layers. What the others add is worked out from the finished channels and kept in one layer above them.
"""

import json
import lzma
import re
import struct
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from functools import cache, cached_property, partial

import imagecodecs
import numpy as np

import spp_brush
import spp_contents
import spp_effects
import spp_fills
import spp_folders
import spp_generators
import spp_graph
import spp_masks
import spp_project
import spp_recover
from spp2tcraft import CHANNELS, DEFAULTS, MESH_MAPS, ConversionError, Converter, Choices, blend_mode, can_blend_differ, encode_mesh_map, is_light_map, srgb_to_linear, uniform_value
from spp_effects import kind_of
from spp_file import SceneReader, SppError, SppFile
from spp_apart import apart
from spp_stack import THREADS, by_bands, is_supported, is_uniform, linear_to_srgb, over, pack, unpack

UNSUPPORTED = (spp_brush.Unsupported, spp_effects.Unsupported)
MASK = "mask"
TOLERANCE = 3 / 255  # a pixel of the computed stack further than this from Painter's is corrected
BLOCK = 1024  # Painter recomputes a texture by squares of this many pixels, and can save it in between
# shortcut: the layers of larger UV tiles are merged, each image would take over 800 MB; compute tile by tile if one shows up
MAX_TEXELS = 1 << 26
KEPT_SIZE = 1 << 29  # of the last used images, and as much for the compressed ones
RESULT_UID = -1  # below: the layers added by `correct`
RESULT_NAME = "Painter result"
MESH_NAMES = 1  # what a geometry mask lists; the other kind is UV tiles
OTHER_COMPONENTS = "green", "blue"  # user channels of TextureCraft are gray: a color takes two more
LISTED = 5  # layers named in a warning
BITS = {name: bit for bit, name in spp_project.CHANNEL_NAMES.items()}


def bit_of(channel):
    """The bit of a channel name; read_project calls an unknown one "channel" and its bit."""
    return BITS.get(channel) or int(channel.removeprefix("channel"))


def effect_blending(action, bit):
    """(mode, opacity) of a fill, paint or filter inside a layer; in a mask it has a single blending."""
    blends = action.get("perChannelBlending") or []
    if bit != MASK:
        return spp_project.blending(bit, blends)
    if not blends:
        return "Normal", 1.0
    mode = spp_project.MODES[blends[0]["blendingMode"]]
    if mode.startswith("Normal map") or mode == "Passthrough" and action[""] != "DataActionGroup":
        mode = "Normal"
    return mode, blends[0]["opacity"]


def reason_of(error):
    return str(error) if isinstance(error, UNSUPPORTED) else f"{type(error).__name__}: {error}"


TO_LINEAR = srgb_to_linear(np.arange(65536) / 65535).astype(np.float32)


def decoded(values, kind):
    """Blending happens in linear light."""
    return by_bands(lambda part: np.take(TO_LINEAR, as_u16(part)), values) if kind == "color" else values


def encoded(values, kind):
    return by_bands(lambda part: linear_to_srgb(part).astype(np.float32), values) if kind == "color" else values


def normalized(values, kind):
    """Painter keeps blended normals of any length, even with components over 1; only their direction counts, on the outer side."""
    return pack(np.maximum(unpack(values), np.float32([-np.inf, -np.inf, 1e-3]))) if kind == "normal" else values


def shrunk(image):
    """An image (values, alpha) of a single color as one pixel, which numpy stretches where needed: most layers are."""
    if image is None or image[1].shape == (1, 1):
        return image
    values, alpha = image
    return (values[:1, :1].copy(), alpha[:1, :1].copy()) if is_uniform(values) and is_uniform(alpha) else image  # a view would keep it all in memory


def taken(values, places):
    """values[places] in one row, in several threads."""
    places, step = places.reshape(-1), 1 << 18
    found = np.empty((len(places), *values.shape[1:]), values.dtype)

    def take(start):
        found[start : start + step] = values[places[start : start + step]]

    with ThreadPoolExecutor(THREADS) as pool:
        list(pool.map(take, range(0, len(places), step)))
    return found


def reduced(image):
    """An image (values, alpha) at half its size."""
    values, alpha = image
    less = averaged(alpha[..., None], 2)
    return averaged(values * alpha[..., None], 2) / np.maximum(less, 1e-6), less[..., 0]


def enlarged(image, size):
    values, alpha = image
    x, y = (np.arange(size[1])[None] + 0.5) / size[1], (np.arange(size[0])[:, None] + 0.5) / size[0]
    whole = np.concatenate([values * alpha[..., None], alpha[..., None]], -1)
    with ThreadPoolExecutor(THREADS) as pool:
        found = np.concatenate(list(pool.map(lambda start: spp_effects.bilinear(whole, x, y[start : start + 256], (False, False)), range(0, size[0], 256))))
    return found[..., :-1] / np.maximum(found[..., -1:], 1e-6), found[..., -1]


def parts_of(image):
    return image if isinstance(image, tuple) else () if image is None else (image,)


class Images:
    """Computed images: the last used ones as they are, those used longer ago compressed (most are largely plain).

    Each kind goes up to KEPT_SIZE. The largest compressed images are forgotten first, they would push out many others.
    """

    def __init__(self):
        self.last, self.packed = {}, {}
        self.last_size = self.packed_size = 0

    def __contains__(self, key):
        return key in self.last or key in self.packed

    def __getitem__(self, key):
        if key in self.last:
            self.last[key] = image = self.last.pop(key)
            return image
        packed = self.packed.pop(key)
        self.packed_size -= sum(len(data) for data, *_ in packed)
        parts = [np.frombuffer(imagecodecs.lz4_decode(data, out=size), dtype).reshape(shape) for data, size, dtype, shape in packed]
        self[key] = image = tuple(parts) if len(parts) > 1 else parts[0]
        return image

    def __setitem__(self, key, image):
        if any(part.base is not None and part.base.nbytes > 2 * part.nbytes for part in parts_of(image) if isinstance(part.base, np.ndarray)):
            image = tuple(part.copy() for part in image) if isinstance(image, tuple) else image.copy()
        self.last[key] = image
        self.last_size += sum(part.nbytes for part in parts_of(image))
        for oldest in list(self.last)[:-1]:
            if self.last_size <= KEPT_SIZE:
                break
            parts = parts_of(self.last[oldest])
            if sum(part.size for part in parts) > 64:  # the plain ones can stay
                del self.last[oldest]
                self.last_size -= sum(part.nbytes for part in parts)
                self.packed[oldest] = [(imagecodecs.lz4_encode(np.ascontiguousarray(part)), part.nbytes, part.dtype, part.shape) for part in parts]
                self.packed_size += sum(len(data) for data, *_ in self.packed[oldest])
        while self.packed_size > KEPT_SIZE:
            sizes = {key: sum(len(data) for data, *_ in parts) for key, parts in self.packed.items()}
            largest = max(sizes, key=sizes.get)
            del self.packed[largest]
            self.packed_size -= sizes[largest]


def use_maps(value, material):
    """Point the images that stand for a mesh map ("resourcealias:Curvature") at the one of a texture set."""
    if isinstance(value, dict):
        url = value.get("urlToBitmapRes")
        name = value.get("alias") or isinstance(url, str) and url.partition("resourcealias:")[2].partition("?")[0]
        if name:
            value["alias"] = name
            found = [extra["urlToBitmapRes"] for extra in material["additionalMaps"] if spp_effects.ALIASES.get(name) == extra["usage"]]
            value["urlToBitmapRes"] = next(filter(None, found), f"resourcealias:{name}")
        for inner in value.values():
            use_maps(inner, material)
    elif isinstance(value, list):
        for inner in value:
            use_maps(inner, material)


def reads_images(action, procedural, bit):
    """Whether the substance of a fill is drawn from its mesh maps and images, which are those of the texture set as it is."""
    if spp_generators.is_known(procedural) or not procedural["sourcesInputs"] or spp_project.is_generator(action):
        return spp_generators.is_known(procedural) or bool(procedural["sourcesInputs"])
    name, placed = spp_project.substance_name(procedural), action["uvTransformation"]
    if name == "baked_lighting_stylized" and not any(given["input"]["identifier"] == "micro_normal" for given in procedural["sourcesInputs"]):
        return False  # shortcut: its other version does not match Painter in a mask, find which image it lacks to lift this
    is_plain = action["projection"] == 0 and not placed["rotation"] and not any(placed["translation"]) and all(scale == 1 for scale in placed["scaleFactors"])
    return is_plain and (bit == MASK or name not in spp_graph.MATERIALS)


BRUSHES, LOOKS = 16, 256  # images of brush alphas kept at once, and those of a single one
INDEX_WIRE, RANDOM_WIRE = 2, 4
PLAIN_WIRES = 1 | INDEX_WIRE | 16  # what Painter gives to the substance of a brush for each stamp
PATH_WIRES = 64 | 128  # the same, about the path of the stroke


def scene_index(scene, material):
    """Which material of the mesh a texture set is for; a mesh imported again can leave a texture set without any."""
    uids = [uid for _, uid in scene.materials]
    if material["sceneMaterialUID"] not in uids:
        raise spp_effects.Unsupported("texture set that is not on the mesh")
    return uids.index(material["sceneMaterialUID"])


def cropped(image, part):
    """A part of an image (values, alpha), given as slices, or None for all of it."""
    return image if image is None or part is None or image[1].shape == (1, 1) else (image[0][part], image[1][part])


def side_by_side(images, parts, size):
    """One image (values, alpha) made of those of the UV tiles; None is an empty tile."""
    found = [image for image in images if image is not None]
    if not found:
        return None
    if len(found) == len(images) and all(image is found[0] or image[1].shape == (1, 1) and all((a == b).all() for a, b in zip(image, found[0])) for image in found):
        if found[0][1].shape == (1, 1):
            return found[0]
    values, alpha = np.zeros((*size, max(image[0].shape[-1] for image in found)), np.float32), np.zeros(size, np.float32)
    for image, part in zip(images, parts):
        if image is not None:
            values[part], alpha[part] = image
    return values, alpha


def stretched(image, size):
    return np.broadcast_to(image[0], (*size, image[0].shape[-1])), np.broadcast_to(image[1], size)


EVERY_CHANNEL = 2**64 - 1  # what the source of a generator says it is for


def is_counted(source):
    """Whether the substance of a brush gets the number of each stamp."""
    return source[""] == "DataSourceProcedural" and bool(source.get("strokeWires", 0) & INDEX_WIRE) and any(tweak["identifier"] == "stampIndex" for tweak in source["procedural"]["tweaks"])


def follows_stroke(source):
    """Whether the image of a brush changes along a stroke in a way that is not computed."""
    wires = source.get("strokeWires", 0) & ~(PLAIN_WIRES | RANDOM_WIRE)
    return bool(wires & ~PATH_WIRES) or bool(wires) and any(tweak["identifier"].lower().startswith(("path", "stroke")) for tweak in source["procedural"]["tweaks"])


class Renderer:
    """Computes layers and stacks from their recipes; values are encoded as Painter exports them.

    Images are (values, alpha), and one pixel when uniform, see `shrunk`.
    """

    def __init__(self, spp):
        self.spp = spp
        self.hidden = set()
        self.left_out = set()  # (uid, channel bit) that cannot be computed
        self.can_skip = False  # whether paint is computed without the strokes that cannot be
        self.recovered = {}  # (uid, MASK or channel bit) -> (pixels, their values) that the finished textures told, see spp_recover
        self.layers, self.materials, self.anchors = {}, {}, {}
        self.folders = {}  # uid of a layer -> the folder it is in
        self.placed = None  # the spp_fills.Geometry of that surface
        self.surface = None, None, None  # what the strokes are cast on and the padding, for the last texture set
        self.too_large = {}  # (uid of a material, size) -> why nothing is cast on it at this size
        self.kept = Images()  # many take seconds and are used several times
        self.told = lambda percent: None  # hears how far the strokes of a paint effect are, when they take more than seconds
        self.brushes, self.brush_colors, self.changing = {}, {}, {}  # see `brush`
        self.variants = {}  # what was computed -> [({(name of a set, item): whether it was in the set}, key in `kept`)]
        self.asked = [{}]  # the same for the images being computed
        scene = cache(lambda: SceneReader(spp.read("paint/scene.assbin")))
        for material in spp.materials:
            for layer in spp_project.walk(material["stacks"][0]["stack"]["items"]):
                self.layers[layer["uid"]], self.materials[layer["uid"]] = layer, material
                layer.setdefault("actions", {"items": []})  # the folders of old projects have none
                if spp_project.is_folder(layer):
                    self.folders |= {child["uid"]: layer for child in layer["subStack"]["items"]}
                for place in ("actions", "maskActions"):
                    use_maps([action for action in (layer.get(place) or {"items": []})["items"] if action[""] != "DataActionGroup"], material)
                    for position, action in enumerate(items := (layer.get(place) or {"items": []})["items"]):
                        if action[""] == "DataActionFill" and "uvTransformation" in action:
                            action["uvTransformation"] = spp_fills.in_repeats(action, scene)
                        if action[""] == "DataActionAnchor":
                            is_last = not any(later.get("enabled", True) for later in items[position + 1 :])
                            self.anchors[action["uid"]] = layer, place, None if is_last else position

    def size(self, material):
        """(height, width) of the images, with the UV tiles side by side."""
        (width, height), (_, _, columns, rows) = spp_project.tile_size(material), spp_project.grid_of(material)
        return height * rows, width * columns

    def by_tile(self, material, compute):
        """The image that `compute` gives for one UV tile after the other, from its place in the whole image (None for all of it)
        and its (column, row) in UV."""
        if not material.get("useUVTiles"):
            return compute(None, (0, 0))
        (width, height), (left, top, _, _) = spp_project.tile_size(material), spp_project.grid_of(material)
        tiles = [tuple(tile["indices"]) for tile in material["uvTiles"]]
        parts = [np.s_[(top - v) * height : (top - v + 1) * height, (u - left) * width : (u - left + 1) * width] for u, v in tiles]
        images = []
        try:
            for part, self.spp.tile in zip(parts, tiles):
                images.append(compute(part, self.spp.tile))
        finally:
            self.spp.tile = 0, 0
        return side_by_side(images, parts, self.size(material))

    def is_in(self, name, item):
        """Whether an item is in `hidden` or `left_out`, which the images being computed then depend on."""
        found = self.asked[-1][name, item] = item in getattr(self, name)
        return found

    def is_visible(self, node):
        return bool(node.get("enabled", True)) and not self.is_in("hidden", node["uid"])

    def has_effects(self, folder):
        return any(self.is_visible(action) and action[""] != "DataActionAnchor" for action in folder["actions"]["items"])

    def is_shown(self, layer, bit):
        mode, opacity = spp_project.blending(bit, layer["perChannelBlending"])
        return self.is_visible(layer) and mode != "Disable" and opacity > 0 and not self.is_in("left_out", (layer["uid"], bit))

    def keep(self, key, compute):
        """The image `compute` gives, computed again only when a layer it depends on was hidden, shown or left out since."""
        variants = self.variants.setdefault(key, [])
        for asked, place in variants:
            if place in self.kept and all((item in getattr(self, name)) == found for (name, item), found in asked.items()):
                self.asked[-1].update(asked)
                return self.kept[place]
        self.asked.append({})
        try:
            value = compute()
        finally:
            asked = self.asked.pop()
            self.asked[-1].update(asked)
        # The content of a layer is often the very image of its fill
        place = next((place for place, image in self.kept.last.items() if image is value), (key, frozenset(asked.items())))
        if place not in self.kept:
            self.kept[place] = value
        variants[:] = [variant for variant in variants if variant[0] != asked] + [(asked, place)]
        return value

    def mask(self, layer, end=None):
        """The mask of a layer, or the first `end` actions of it."""

        def compute():
            initial = np.full((1, 1, 1), layer["maskInitial"], np.float32), np.ones((1, 1), np.float32)
            values, alpha = self.actions(layer, layer["maskActions"]["items"][:end], MASK, initial)
            found = np.clip(values[..., 0] * alpha, 0, 1)
            if end is None and self.is_in("recovered", (layer["uid"], MASK)):
                pixels, told = self.recovered[layer["uid"], MASK]
                found = np.array(np.broadcast_to(found, self.size(self.materials[layer["uid"]])))
                found.reshape(-1)[pixels] = told
            return found

        return self.keep(("mask", layer["uid"], end), compute)

    @cached_property
    def mesh(self):
        return self.spp.mesh()

    def parts(self, layer):
        """The names of the meshes the geometry mask of a layer shows, or None for all."""
        listed = {box["value"] for box in layer["enabledMeshList"]}
        if not listed and layer["enabledMeshDefault"]:
            return None
        names = {mesh["name"] for mesh in read_glb(self.mesh[0])[0]["meshes"]}
        if layer["geometryMaskType"] != MESH_NAMES or not layer["enabledGeometryMask"] or not layer["enabledMeshDefault"] and not listed <= names:
            raise spp_effects.Unsupported("geometry mask")
        shown = names - listed if layer["enabledMeshDefault"] else listed
        folder = self.folders.get(layer["uid"])
        while folder:  # meshes can overlap in the UV square: the masks of the folders limit the meshes, not the pixels
            limit = self.parts(folder)
            shown = shown if limit is None else shown.intersection(limit)
            folder = self.folders.get(folder["uid"])
        return sorted(shown)

    def tile_mask(self, layer):
        """Where the UV tiles are that a layer shows on, or None for all."""
        material = self.materials[layer["uid"]]
        listed = {tuple(box["value"]) for box in layer.get("enabledUVTileList", ())}
        is_shown = bool(layer.get("enabledUVTileDefault", True))
        if not material.get("useUVTiles") or layer.get("geometryMaskType") == MESH_NAMES or not listed and is_shown:
            return None
        if not layer.get("enabledGeometryMask", True):
            raise spp_effects.Unsupported("geometry mask")
        plain = {shown: (np.full((1, 1, 1), shown, np.float32), np.ones((1, 1), np.float32)) for shown in (False, True)}
        return self.by_tile(material, lambda _, tile: plain[(tile in listed) != is_shown])[0][..., 0]

    def alpha(self, layer):
        mask = self.mask(layer) if layer["maskActions"] is not None and layer["maskEnabled"] else None
        if (tiles := self.tile_mask(layer)) is not None:
            mask = tiles if mask is None else mask * tiles
        parts = self.parts(layer)
        if parts is None:
            return mask
        material = self.materials[layer["uid"]]

        def compute():
            glb, names = self.mesh
            return islands(glb, names.index(material["sceneMaterialName"]), self.size(material), parts, grid=spp_project.grid_of(material)).astype(np.float32)

        shown = self.keep(("parts", material["uid"], *parts), compute)
        return shown if mask is None else shown * mask

    def content(self, layer, bit, end=None):
        """What a layer shows by itself in a channel, without its mask, or None for nothing; or the first `end` actions of it."""
        def compute():
            if end is not None or not self.is_in("recovered", (layer["uid"], bit)):
                return shrunk(self.compute_content(layer, bit, end))
            pixels, values, alpha = self.recovered[layer["uid"], bit]
            size = self.size(self.materials[layer["uid"]])
            try:
                found = self.compute_content(layer, bit, end)
            except UNSUPPORTED:
                found = None
            found = found or (np.zeros((1, 1, values.shape[-1]), np.float32), np.zeros((1, 1), np.float32))
            found = tuple(np.array(part) for part in stretched(found, size))
            found[0].reshape(-1, values.shape[-1])[pixels], found[1].reshape(-1)[pixels] = values, alpha
            return found

        return self.keep(("content", layer["uid"], bit, end), compute)

    def in_texture_set(self, layer, material):
        """A copy of a layer of another texture set, to compute it as if it were one of `material`."""
        copy = {**layer, "uid": (layer["uid"], material["uid"])}
        if spp_project.is_folder(layer):
            copy["subStack"] = {"items": [self.in_texture_set(child, material) for child in layer["subStack"]["items"]]}
        items = [action for place in ("actions", "maskActions") for action in (layer.get(place) or {"items": []})["items"]]
        if layer[""] == "DataLayerInstance" or any(action[""] == "DataActionGroup" and action["subStack"]["items"] for action in items):
            raise spp_effects.Unsupported("paint of another texture set")
        for place in ("actions", "maskActions"):
            if copy.get(place):
                copy[place] = deepcopy(copy[place])  # its mesh maps are others
                use_maps(copy[place], material)
        self.materials[copy["uid"]] = material
        return copy

    def compute_content(self, layer, bit, end):
        kind = kind_of(bit, self.materials[layer["uid"]])
        channel = next(c for c in self.materials[layer["uid"]]["stacks"][0]["channels"] if c["type"] == bit)
        if kind == "scalar" and channel["format"] in spp_project.COLOR_FORMATS and not spp_project.is_folder(layer):
            raise spp_effects.Unsupported("gray channel in color")
        if kind == "data" and channel.get("userIsColorManaged"):
            raise spp_effects.Unsupported("color managed user channel")
        if layer[""] == "DataLayerInstance":
            model = self.layers[layer["model"]]
            if self.materials[layer["uid"]] is not self.materials[model["uid"]]:
                model = self.in_texture_set(model, self.materials[layer["uid"]])
            if spp_project.blending(bit, layer["perChannelBlending"])[0] != "Passthrough":
                return self.content(model, bit)
            below = self.below(layer, bit)
            found = self.composite([model], bit, below)
            return found and (encoded(found[0], kind), found[1])
        return self.actions(layer, layer["actions"]["items"][:end], bit, self.start(layer, bit))

    def start(self, layer, bit):
        """What the effects of a layer or folder are applied on."""
        is_through = spp_project.blending(bit, layer["perChannelBlending"])[0] == "Passthrough"
        if spp_project.is_folder(layer):
            is_empty = not self.has_effects(layer) or not is_through
            found = self.composite(layer["subStack"]["items"], bit, None if is_empty else self.below(layer, bit))
        elif is_through:
            found = self.below(layer, bit)
        else:
            return None
        return found and (encoded(found[0], kind_of(bit, self.materials[layer["uid"]])), found[1])

    def actions(self, layer, items, bit, state, first=0):
        """Apply fills, paint, filters... in order over `state`, which already has those before `first`."""
        material = self.materials[layer["uid"]]
        size, kind = self.size(material), kind_of(bit, material)
        for position, action in enumerate(items):
            if position < first or not self.is_visible(action):
                continue
            name = action[""]
            if name == "DataActionAnchor":
                continue
            mode, opacity = effect_blending(action, bit)
            if name == "DataActionGroup":
                if not action["subStack"]["items"]:
                    continue
                below = state if mode == "Passthrough" else None
                drawn = self.paint(action["subStack"], below, bit, size, material)
            elif name == "DataActionFill":
                sources = [source for source in action["sources"] if bit == MASK or source["channelTypes"] & bit]
                if position and state is None and bit != MASK and sources and sources[0]["channelTypes"] == EVERY_CHANNEL:
                    continue  # a generator changes the channels the layer has, and gives it no other
                drawn = self.fill(action, sources[0], bit, size, material) if sources else None
            else:
                if state is not None:

                    def read(what, which, before=items[:position]):
                        return self.before(layer, before, which) if what == "before" else self.read(layer, what, which)

                    def filtered(part, _, whole=stretched(state, size), read=read):
                        return spp_effects.apply_filter(action, cropped(whole, part), bit, self.spp, material, lambda *asked: self.read_part(read, part, *asked))

                    state = self.by_tile(material, filtered)
                continue
            if drawn is None:
                continue
            if position == 0 and bit == MASK or state is None or mode == "Passthrough":
                state = drawn if state is None or name == "DataActionGroup" and mode == "Passthrough" else self.over(state, drawn, "Normal", 1.0, kind)
            else:
                state = self.over(state, drawn, blend_mode(mode), opacity, kind)
        return state

    def read_part(self, read, part, what, which):
        return read(what, which)[part] if what == "mesh" and part else cropped(read(what, which), part)

    def before(self, layer, items, bit):
        """Another channel of a layer under a filter, or None when the texture set or the layer has none."""
        material = self.materials[layer["uid"]]
        if not any(channel["type"] == bit for channel in material["stacks"][0]["channels"]):
            return None
        found = self.actions(layer, items, bit, self.start(layer, bit))
        return found and stretched(found, self.size(material))

    def mesh_image(self, material, name):
        """The "normals" or "tangents" of the mesh, in the world, and what Painter has around the UV islands."""
        size, scene = self.size(material), SceneReader(self.spp.read("paint/scene.assbin"))
        meshes = [{**mesh, "normals": mesh[name]} for mesh in scene.meshes if name in mesh]
        surface = spp_brush.Surface(meshes, scene_index(scene, material), size, spp_project.grid_of(material))
        image = np.tile(np.float32([0, -1 if name == "normals" else 0, 0, 1]), (size[0] * size[1], 1))
        image[surface.pixels[surface.texel_pixel], :3] = surface.normals
        return image.reshape(*size, 4)

    def over(self, below, drawn, mode, opacity, kind):
        if not is_supported(mode, kind):
            raise spp_effects.Unsupported(f"{mode} blend mode")
        values, alpha = over((decoded(below[0], kind), below[1]), decoded(drawn[0], kind), drawn[1] * opacity, mode, kind)
        return encoded(values, kind), alpha

    def anchor(self, source, bit):
        """What an anchor point holds for a channel or a mask, with colors in linear light, or None."""
        uid = source["reference"]["source"]
        if uid not in self.anchors:
            raise spp_effects.Unsupported("missing anchor point")
        layer, place, end = self.anchors[uid]
        if place == "maskActions":
            return self.mask(layer, end)[..., None], np.ones((1, 1), np.float32)
        channel, material = spp_effects.anchored_channel(source, bit), self.materials[layer["uid"]]
        is_known = any(channel == known["type"] for known in material["stacks"][0]["channels"])
        found = self.content(layer, channel, end) if is_known else None
        if found is None and bit == MASK and not source["alphaMatte"]:  # a channel that the layer does not have is black
            return np.zeros((1, 1, 1), np.float32), np.ones((1, 1), np.float32)
        return found and (decoded(found[0], kind_of(channel, material)), found[1])

    def read(self, layer, what, which):
        """What a filter reads besides the image it changes, see spp_effects.apply_filter."""
        if what == "mesh":
            material = self.materials[layer["uid"]]
            return self.keep(("mesh", which, material["uid"]), lambda: self.mesh_image(material, which))
        if what == "anchor":
            found = self.anchor(which, MASK)
        elif what == "layer":
            found = self.content(layer, which)
        else:
            found = self.below(layer, which)
            found = found and (encoded(found[0], kind_of(which, self.materials[layer["uid"]])), found[1])
        if found is None:
            raise spp_effects.Unsupported("reads an empty channel")
        return stretched(found, self.size(self.materials[layer["uid"]]))

    def paint(self, group, below, bit, size, material):
        if below is not None and below[1].shape == (1, 1) and below[1][0, 0] == 1:
            # Every stroke mixes in linear light, so what is over a plain color follows from the strokes alone, that masks need too
            kind = "scalar" if bit == MASK else kind_of(bit, material)
            drawn, alpha = self.paint(group, None, bit, size, material)
            alpha = alpha[..., None]
            return encoded(decoded(drawn, kind) * alpha + decoded(below[0], kind) * (1 - alpha), kind), np.ones(size, np.float32)

        def compute():
            drawn = self.strokes(group, below, bit, size, material)
            if bit != MASK or not self.is_in("recovered", (group["uid"], MASK)):
                return drawn
            pixels, told = self.recovered[group["uid"], MASK]
            drawn = tuple(np.array(part) for part in drawn)
            drawn[0].reshape(-1)[pixels], drawn[1].reshape(-1)[pixels] = told, 1
            return drawn

        return compute() if below is not None else self.keep(("paint", group["uid"], bit), compute)

    @cached_property
    def bounds(self):
        return spp_fills.Bounds(SceneReader(self.spp.read("paint/scene.assbin")))

    def geometry(self, material):
        surface, padding = self.surface_of(material, self.size(material))
        if not self.placed or self.placed.surface is not surface:
            self.placed = spp_fills.Geometry(surface, padding)
        return self.placed

    def strokes(self, group, below, bit, size, material):
        strokes = group["items"]
        if self.can_skip:
            strokes = [action for action in strokes if not spp_brush.refusal(action, self.brush)]
        spp_brush.check_actions(strokes, self.brush)  # before the slow part
        kind = "scalar" if bit == MASK else kind_of(bit, material)
        half = tuple(length // 2 for length in size)
        try:
            surface, padding = self.surface_of(material, size)
        except spp_brush.TooManyTexels:  # shortcut: less sharp, cast on some of the faces at a time to keep the size
            if min(half) < 512:
                raise
            return enlarged(self.strokes(group, below and reduced(stretched(below, size)), bit, half, material), size)
        below = below and stretched((decoded(below[0], kind), below[1]), size)  # the colors of the brushes are in linear light
        heard = time.monotonic()

        def told(share):
            nonlocal heard
            if time.monotonic() - heard > 2:
                heard = time.monotonic()
                self.told(int(100 * share))

        try:
            values, alpha = spp_brush.render_paint(strokes, size, below and {bit: below}, surface, [bit], self.brush, told)[bit]
        finally:
            apart.stop()
        values = encoded(values, kind)
        if kind in ("scalar", "signed"):
            values = values[..., :1]  # brushes keep three equal values
        return taken(values.reshape(-1, values.shape[-1]), padding).reshape(values.shape), taken(alpha.reshape(-1), padding).reshape(size)

    def brush(self, source, channel=None):
        """The image of a brush alpha, see spp_brush.brush_alpha, or those of the components of its color in a channel."""
        if channel == ():
            return self.check_brush_color(source)
        if is_counted(source) or source[""] == "DataSourceProcedural" and source.get("strokeWires", 0) & RANDOM_WIRE:
            return self.changing_brush(source, channel)
        return self.fixed_brush(source, channel)

    def changing_brush(self, source, channel):
        """What `brush` gives for a substance that Painter computes again for some stamps, with other random numbers or with the number of the stamp."""
        key = spp_brush.alike(source) + str(channel or "")
        if key not in self.changing:
            still, drawn, count = {**source, "strokeWires": source["strokeWires"] & ~RANDOM_WIRE}, {}, 1 << source["randomDrawsCountLog2"]
            is_random, cycle = bool(source["strokeWires"] & RANDOM_WIRE), max(source.get("stampCycleCount", 1), 1) if is_counted(source) else 1
            if is_random and not channel:
                try:
                    self.brush_substance(source["procedural"], self.brush_size(source["procedural"], source["strokeWires"]), False)
                    is_random = False
                    if cycle == 1:
                        return self.fixed_brush(still, channel)
                except spp_effects.Unsupported as error:
                    if "random numbers" not in str(error):
                        raise

            def draw(look):
                if look not in drawn:
                    if len(drawn) == LOOKS:
                        raise spp_effects.Unsupported("brush alpha with random numbers")
                    tweaks = {tweak["identifier"]: tweak for tweak in source["procedural"]["tweaks"]}
                    given = {"$randomseed": look // cycle} if is_random else {}
                    if cycle > 1:
                        given["stampIndex"] = look % cycle
                    if cycle > 1 and "stampCycleCount" in tweaks:  # the one of the file is only the first one of the substance
                        given["stampCycleCount"] = cycle
                    tweaks.update((name, {"identifier": name, "value": value}) for name, value in given.items())
                    drawn[look] = self.pictures({**still, "procedural": {**source["procedural"], "tweaks": list(tweaks.values())}}, channel)
                return drawn[look]

            while len(self.changing) >= 2:  # they are large: the color and the alpha of the last brush
                del self.changing[next(iter(self.changing))]

            def which(seeds, stamps):
                numbers = spp_brush.number_of(seeds, stamps) & (count - 1 if count > 1 else 0xFFFFFFFF) if is_random else 0
                return numbers * cycle + np.asarray(stamps) % cycle

            self.changing[key] = spp_brush.Looks(which, draw)
        return self.changing[key]

    def pictures(self, source, channel):
        """What `brush` gives, for strokes.c alone, which takes less memory."""

        def picture(image):
            found = spp_brush.Picture(image)
            found.native, found.levels = found.native, None
            return found

        if not channel:
            return picture(self.brush_image(source, is_look=True))
        color, alpha = self.brush_color(source, channel)
        parts = [picture(color[..., 0])] * color.shape[2] if (color == color[..., :1]).all() else [picture(part) for part in np.moveaxis(color, 2, 0)]
        return [*parts, alpha if alpha is None else picture(alpha)]

    def fixed_brush(self, source, channel):
        """What `brush` gives for a brush whose stamps are all the same."""
        key = spp_brush.alike(source) + str(channel or "")  # each action has its own copy
        if key not in self.brushes:
            if len(self.brushes) == BRUSHES:
                del self.brushes[next(iter(self.brushes))]
            try:
                if channel:
                    if key not in self.brush_colors:  # some take a minute to draw
                        self.brush_colors[key] = tuple(part if part is None else part.astype(np.float16) for part in self.brush_color(source, channel))
                    color, alpha = self.brush_colors[key]
                    self.brushes[key] = [*(spp_brush.Picture(part) for part in np.moveaxis(color, 2, 0)), alpha if alpha is None else spp_brush.Picture(alpha)]
                else:
                    self.brushes[key] = spp_brush.Picture(self.brush_image(source))
            except spp_effects.Unsupported as error:
                self.brushes[key] = error
        if isinstance(self.brushes[key], Exception):
            raise self.brushes[key]
        return self.brushes[key]

    def check_brush_color(self, source):
        """Raise Unsupported when `brush_color` would, without drawing it; whether it changes from stamp to stamp."""
        if source["opacity"] != 1 or source.get("resolutionOverride", {"mode": 0})["mode"]:
            raise spp_effects.Unsupported("opacity or size of a brush color")
        if source[""] not in ("DataSourceBitmap", "DataSourceProcedural"):
            raise spp_effects.Unsupported("material brush")
        if source[""] == "DataSourceProcedural" and source["mode"] == 1 and spp_project.substance_name(source["procedural"]) not in spp_graph.MATERIALS:
            raise spp_effects.Unsupported(f"material brush {spp_project.substance_name(source['procedural'])}")
        wires = source.get("strokeWires", 0) if source[""] == "DataSourceProcedural" else 0
        if source[""] == "DataSourceProcedural" and follows_stroke(source):
            raise spp_effects.Unsupported("material brush that follows the stroke")
        return bool(wires & RANDOM_WIRE) or is_counted(source)

    def brush_color(self, source, channel):
        """(pixels, opacity or None) of the color of a brush in a channel (or MASK), in linear light."""
        self.check_brush_color(source)
        kind = spp_effects.kind_of(channel)
        if source[""] == "DataSourceBitmap":
            pixels, alpha = spp_effects.read_image(source["bitmap"], self.spp)
            return spp_effects.as_channel(pixels, kind, spp_effects.color_space(source["bitmap"])), alpha[..., 0] if alpha.min() < 1 else None
        procedural = source["procedural"]
        size = self.brush_size(procedural, source.get("strokeWires", 0))
        if source["mode"] != 1:
            pixels = spp_effects.substance_image(procedural, size, self.spp, False)
            return spp_effects.as_channel(pixels[..., :3], kind, (0, 0)), pixels[..., 3] if pixels.shape[-1] == 4 else None
        outputs, clear = procedural["outputs"], procedural["outputIdentifierAlpha"]
        output = outputs[procedural["monoChannelOutputIndex"]] if channel == MASK else next(output for output in outputs if output["channelTypes"] & channel)
        color, alpha = spp_graph.material(procedural, channel, size, self.spp, output["identifier"])
        if any(clear == output["identifier"] for output in outputs):
            alpha = alpha * spp_graph.material(procedural, MASK, size, self.spp, clear)[0][..., :1]
        return color, alpha[..., 0] if alpha.min() < 1 else None

    def brush_image(self, source, is_look=False):
        """The gray pixels of a brush alpha, or of one of those of a brush that changes from stamp to stamp."""
        if source["opacity"] != 1 or source.get("resolutionOverride", {"mode": 0})["mode"]:
            raise spp_effects.Unsupported("opacity or size of a brush alpha")
        if source[""] == "DataSourceBitmap":
            pixels, alpha = spp_effects.read_image(source["bitmap"], self.spp)
            if (pixels * (1 - alpha)).max() > 1 / 255:  # shortcut: compare one with Painter to lift this
                raise spp_effects.Unsupported("brush alpha with transparency")
        elif source[""] == "DataSourceProcedural":
            procedural, wires = source["procedural"], source.get("strokeWires", 0)
            if follows_stroke(source):
                raise spp_effects.Unsupported("brush alpha that follows the stroke")
            size = self.brush_size(procedural, wires)
            if wires & RANDOM_WIRE or any(given["source"] for given in procedural.get("sourcesInputs") or ()):
                pixels = self.brush_substance(procedural, size, is_look)
            else:
                pixels = spp_effects.substance_image(procedural, size, self.spp)
        elif source[""] == "DataSourceText":
            return spp_effects.text_image(source, (512, 512), self.spp) * np.float32(np.mean(source["foregroundColor"]))
        else:
            raise spp_effects.Unsupported("anchor point as brush alpha")
        return pixels.mean(-1)

    def brush_size(self, procedural, wires):
        """(height, width) that Painter gives to a substance in a brush alpha: as measured on 60 of them."""
        try:
            files = spp_effects.read_7z(self.spp.resource(procedural["urlToSbsRes"]) or b"")
            about = next(content for path, content in files.items() if path.endswith(".xml"))
        except (ValueError, LookupError, StopIteration, struct.error, lzma.LZMAError) as error:
            raise spp_effects.Unsupported("brush alpha that is not read") from error
        fixed = re.search(rb'<output [^>]*width="(\d+)"\s+height="(\d+)"', about)
        if fixed and b'"$outputsize"' not in about:
            return int(fixed[2]), int(fixed[1])
        return (512, 512) if wires else (256, 256)  # Painter gives no wire to the brushes of older projects

    def brush_substance(self, procedural, size, is_look):
        """A brush alpha made from an image, or that Painter computes again for some stamps with other random numbers: `is_look` when these are given."""
        rows, columns = ((np.arange(length) + 0.5) / length for length in size)
        images = {
            given["input"]["identifier"]: spp_effects.bilinear(self.brush_image(given["source"])[..., None], columns[None], rows[:, None], (False, False))
            for given in procedural.get("sourcesInputs") or ()
            if given["source"]
        }
        try:
            graph, found = spp_graph.graph_of(procedural, self.spp), []
            if is_look:
                return spp_graph.Run(graph, dict(spp_graph.given_to(procedural)), images, size).output(next(iter(graph.outputs)))[..., :3]
            for number in (0.1, 0.45, 0.85):
                run = spp_graph.Run(graph, {**spp_effects.settings_of(procedural), "$randomseed": int(number * 1000)}, images, size)
                run.trial = lambda is_drawn=True, number=number: np.float32(number)
                found.append(run.output(next(iter(graph.outputs))))
        except (LookupError, ValueError, TypeError, struct.error) as error:
            raise spp_effects.Unsupported("brush alpha that is not read") from error
        if any(image.shape[:2] != size or (image != found[0]).any() for image in found):
            raise spp_effects.Unsupported("brush alpha with random numbers")
        return found[0][..., :3]

    def surface_of(self, material, size):
        """(what strokes are cast on, the pixels that go on around the UV islands)"""
        if (material["uid"], size) in self.too_large:
            raise spp_brush.TooManyTexels(self.too_large[material["uid"], size])
        if self.surface[0] != (material["uid"], size):
            self.surface = None, None, None  # not two at a time
            self.placed = None
            scene = SceneReader(self.spp.read("paint/scene.assbin"))
            try:
                surface = spp_brush.Surface(scene.meshes, scene_index(scene, material), size, spp_project.grid_of(material))
            except spp_brush.TooManyTexels as error:
                self.too_large[material["uid"], size] = str(error)
                raise
            self.surface = (material["uid"], size), surface, padding_source(surface.pixels, size)
        return self.surface[1:]

    def fill(self, action, source, bit, size, material):
        if source[""] == "DataSourceReference":
            if not source["reference"]["source"]:
                return None  # no anchor point was chosen
            found = self.anchor(source, bit)
            if found is None and bit == MASK:
                raise spp_effects.Unsupported("reads an empty channel")
            return found and shrunk(spp_effects.referenced(source, found, bit, material))
        size = spp_project.tile_size(material)[::-1]
        if source[""] == "DataSourceProcedural" and reads_images(action, source["procedural"], bit):
            compute = lambda part, _: shrunk(self.generator(source["procedural"], bit, material, size, part))  # noqa: E731
            return self.keep(("generator", source["uid"], bit, size), lambda: self.by_tile(material, compute))
        if action["projection"] not in (0, spp_effects.PER_TILE):  # through the mesh, for all the UV tiles
            compute = lambda: shrunk(spp_effects.fill_source({**source, "action": action}, bit, size, self.spp, lambda: self.geometry(material), material))  # noqa: E731
            return self.keep(("fill", source["uid"], bit, size), compute)
        drawn = {}

        def compute(_, tile):
            placed = self.placed_in(action, tile)
            place = placed["uvTransformation"]["translation"] if source[""] == "DataSourceProcedural" else tile
            if place not in drawn:  # most tiles look the same
                drawn[place] = shrunk(spp_effects.fill_source({**source, "action": placed}, bit, size, self.spp, material=material))
            return drawn[place]

        return self.keep(("fill", source["uid"], bit, size), lambda: self.by_tile(material, compute))

    def placed_in(self, action, tile):
        """A fill as it is seen from a UV tile."""
        if tile == (0, 0) or action["projection"] == spp_effects.PER_TILE:
            return action
        placed = action["uvTransformation"]
        is_same = action["uvSamplingWrap"] == spp_effects.REPEAT and not placed["rotation"] and all(scale == int(scale) for scale in placed["scaleFactors"])
        moved = placed["translation"] if is_same else tuple(at - by for at, by in zip(placed["translation"], tile))
        return {**action, "uvTransformation": {**placed, "translation": moved}}

    def generator_source(self, size, part=None):
        """What reads the images of a generator, see spp_generators.generated. `part` is that of a UV tile in the whole image."""

        def read(source):
            """The pixels of a mesh map or of a texture, colors in linear light."""
            name = source[""]
            if name == "DataSourceBitmap":
                return spp_effects.read_image(source["bitmap"], self.spp)[0]
            if name == "DataSourceProcedural":
                return spp_effects.substance_image(source["procedural"], size, self.spp)
            if name == "DataSourceUniform":
                return np.float32(source["color"])[None, None]
            if name == "DataSourceReference" and not source["reference"]["source"]:
                return np.zeros((1, 1, 1), np.float32)
            if name != "DataSourceReference":
                raise spp_effects.Unsupported("image of a generator")
            found = cropped(self.anchor(source, MASK), part)
            layer, place, _ = self.anchors[source["reference"]["source"]]
            kind = "scalar" if place == "maskActions" else kind_of(spp_effects.anchored_channel(source, MASK), self.materials[layer["uid"]])
            if found is None:
                found = np.zeros((1, 1, 3 if kind in ("color", "normal", "data") else 1), np.float32), np.zeros((1, 1), np.float32)
            if kind == "normal" and not source["alphaMatte"]:  # over a flat one, in the format of DirectX
                values = spp_effects.levels(found[0], source["levels"])
                return (0.5 + (values * (1, -1, 1) + (0, 1, 0) - 0.5) * found[1][..., None] + (0, 0, 0.5) * (1 - found[1][..., None])).astype(np.float32)
            if kind == "data" or kind == "normal":
                raise spp_effects.Unsupported("anchor point option")
            gray, _ = spp_effects.referenced(source, found, MASK)
            if found[0].shape[-1] == 1:
                return gray
            if source["alphaMatte"]:
                raise spp_effects.Unsupported("anchor point option")
            return spp_effects.levels(found[0], source["levels"]) * found[1][..., None]

        return read

    def generator(self, procedural, bit, material, size, part=None):
        kind, read = kind_of(bit, material), self.generator_source(size, part)
        mesh_mask = lambda: self.mesh_mask(material, self.size(material))[part or ()]  # noqa: E731
        pixels = None
        if spp_generators.is_known(procedural):
            try:
                pixels = spp_generators.generated(procedural, size, read, mesh_mask)
            except spp_effects.Unsupported:  # what only its graph can do, like small details
                pass
        if pixels is None:
            images = {given["input"]["identifier"]: partial(read, given["source"]) for given in procedural["sourcesInputs"] if given["source"]}
            pixels = spp_graph.image(procedural, size, self.spp, {**images, "mesh_uv_mask": mesh_mask})
        values = spp_effects.as_channel(pixels, kind, (0, 0))
        return encoded(values, kind) if kind == "color" else values, np.ones(size, np.float32)

    def mesh_mask(self, material, size):
        def compute():
            glb, names = self.mesh
            return islands(glb, names.index(material["sceneMaterialName"]), size, grid=spp_project.grid_of(material))[..., None]

        return self.keep(("mesh mask", material["uid"], size), compute).astype(np.float32)

    def below(self, layer, bit):
        """The stack under a layer."""
        material = self.materials[layer["uid"]]
        return self.composite(material["stacks"][0]["stack"]["items"], bit, None, layer["uid"])

    def composite(self, layers, bit, state, until=None):
        """Blend `layers` (bottom to top) over `state`; values are linear. Stops under the layer `until`."""
        if not layers:
            return state
        kind = kind_of(bit, self.materials[layers[0]["uid"]])
        for layer in layers:
            if layer["uid"] == until:
                break
            contains_end = until is not None and spp_project.is_folder(layer) and any(l["uid"] == until for l in spp_project.walk([layer]))
            mode, opacity = spp_project.blending(bit, layer["perChannelBlending"])
            if not contains_end and not self.is_shown(layer, bit):
                continue
            if spp_project.is_folder(layer) and (mode == "Passthrough" or contains_end):
                drawn = self.composite(layer["subStack"]["items"], bit, state, until)
                if contains_end:
                    return drawn
                if self.has_effects(layer):
                    drawn = self.actions(layer, layer["actions"]["items"], bit, drawn and (encoded(drawn[0], kind), drawn[1]))
                    drawn = drawn and (decoded(drawn[0], kind), drawn[1])
            else:
                drawn = self.content(layer, bit)
                drawn = drawn and (decoded(drawn[0], kind), drawn[1])
            if drawn is None:
                continue
            alpha = self.alpha(layer)
            if mode == "Replace":
                state = replaced(state, drawn, opacity * (1 if alpha is None else alpha))
                continue
            if mode == "Passthrough":
                state = drawn if state is None or alpha is None and opacity == 1 else faded(state, drawn, opacity * (1 if alpha is None else alpha))
                continue
            if not is_supported(blend_mode(mode), kind):
                raise spp_effects.Unsupported(f"{mode} blend mode")
            if state is None:
                state = np.zeros_like(drawn[0]), np.zeros_like(drawn[1])
            state = over(state, drawn[0], drawn[1] * opacity * (1 if alpha is None else alpha), blend_mode(mode), kind)
        return state


def faded(before, after, amount):
    """From the stack `before` a Passthrough layer to the one `after` it."""
    amount = np.asarray(amount, np.float32)
    alpha = before[1] * (1 - amount) + after[1] * amount
    premultiplied = before[0] * (before[1] * (1 - amount))[..., None] + after[0] * (after[1] * amount)[..., None]
    return premultiplied / np.maximum(alpha, 1e-9)[..., None], alpha


def replaced(before, after, amount):
    """The stack `before` with its colors and its transparency changed into those of a layer in Replace mode."""
    amount = np.asarray(amount, np.float32)
    before = before or (np.zeros_like(after[0]), np.zeros_like(after[1]))
    return before[0] + (after[0] - before[0]) * amount[..., None], before[1] + (after[1] - before[1]) * amount


def read_glb(glb):
    length = int.from_bytes(glb[12:16], "little")
    return json.loads(glb[20 : 20 + length]), memoryview(glb)[28 + length :]


def islands(glb, material, size, parts=None, joined=None, grid=(0, 0, 1, 1)):
    """Where the UV triangles of a material are, as a boolean image; `material` counts them in the order of SppFile.mesh.

    `parts` are the names of the meshes, by default all. `joined` (0: down, 1: right) keeps the pixels that share a triangle
    with the one before them along this axis. `grid` is that of the UV tiles, see spp_project.grid_of.
    """
    gltf, binary = read_glb(glb)

    def accessor(index):
        found = gltf["accessors"][index]
        view = gltf["bufferViews"][found["bufferView"]]
        kind = np.dtype({5126: "<f4", 5125: "<u4", 5123: "<u2"}[found["componentType"]])
        width = {"SCALAR": 1, "VEC2": 2}[found["type"]]
        start = view.get("byteOffset", 0) + found.get("byteOffset", 0)
        return np.ndarray((found["count"], width), kind, binary, start, (view.get("byteStride") or kind.itemsize * width, kind.itemsize))

    material = list(dict.fromkeys(p["material"] for mesh in gltf["meshes"] for p in mesh["primitives"]))[material]
    height, width = size[::-1] if joined == 0 else size
    origin, block = np.float32([-grid[0], grid[1]]), np.float32([size[1] / grid[2], size[0] / grid[3]])
    edges = np.zeros((height, width + 1), np.int32)  # +1 where a span starts, -1 after its end
    for primitive in (p for mesh in gltf["meshes"] if parts is None or mesh["name"] in parts for p in mesh["primitives"] if p["material"] == material):
        uv = (accessor(primitive["attributes"]["TEXCOORD_0"]) + origin) * block - 0.5
        uv = uv[:, ::-1] if joined == 0 else uv
        corners = uv[accessor(primitive["indices"])[:, 0].astype(int)].reshape(-1, 3, 2)
        # Each triangle is a span on each row it crosses
        first, last = np.ceil(corners[..., 1].min(1)).clip(0).astype(int), np.floor(corners[..., 1].max(1)).clip(max=height - 1).astype(int)
        counts = (last - first + 1).clip(0)
        owner = np.repeat(np.arange(len(corners)), counts)
        row = np.arange(counts.sum()) - np.repeat(counts.cumsum() - counts, counts) + first[owner]
        left, right = np.full(len(row), np.inf), np.full(len(row), -np.inf)
        for a, b in ((0, 1), (1, 2), (2, 0)):
            (ax, ay), (bx, by) = corners[owner, a].T, corners[owner, b].T
            is_crossed = (np.minimum(ay, by) <= row) & (row <= np.maximum(ay, by)) & (ay != by)
            x = np.where(is_crossed, ax + (row - ay) * (bx - ax) / np.where(ay == by, 1, by - ay), np.nan)
            left, right = np.fmin(left, x), np.fmax(right, x)
        start, end = np.ceil(left).clip(0, width) + (joined is not None), (np.floor(right) + 1).clip(0, width)
        is_filled = end > start
        np.add.at(edges, (row[is_filled], start[is_filled].astype(int)), 1)
        np.add.at(edges, (row[is_filled], end[is_filled].astype(int)), -1)
    found = edges.cumsum(1)[:, :-1] > 0
    return found.T if joined == 0 else found


def cuts(image, joined, line):
    """The rows where an image jumps between the columns `line` - 1 and `line` and is smooth beside them, and the most
    rows that do so at a column near by."""
    strip = np.s_[:, line - 16 : line + 16]
    steps = np.abs(np.diff(image[strip].astype(np.float32), axis=1)).max(-1)
    near = np.max([np.roll(steps, by, 1) for by in (-3, -2, -1, 1, 2, 3)], 0)
    is_cut = (steps > 4 / 255) & (steps > 3 * near) & joined[strip][:, 1:]
    counts = is_cut.sum(0)
    return is_cut[:, 15], max(*counts[3:12], *counts[19:28])


def out_of_date(final, joined, computed=None):
    """Whether Painter saved a finished texture half recomputed, and its old blocks as {(row, column)}.

    `joined` are the pixels of the same triangle as the one before them, down and right. Without `computed`, what the
    layers give, nothing is known of the blocks.
    shortcut: a side is only seen where it turns a corner inside the texture, so a whole old half is missed, and so is
    a block all around which others are old; to change when such a project shows up.
    """
    borders = {}  # (axis across, line, block along) -> (whether it jumps, where the pixel before and the one after are not what the layers give)
    for axis in (0, 1):
        turned = (lambda image: image) if axis else (lambda image: image.swapaxes(0, 1))
        image, along = turned(final), turned(joined[axis])
        for line in range(BLOCK, image.shape[1], BLOCK):
            for start in range(0, image.shape[0], BLOCK):
                part = np.s_[start : start + BLOCK]
                found, usual = cuts(image[part], along[part], line)
                if computed is not None:
                    ours = turned(computed)[part]
                    found &= np.abs(ours[:, line].astype(np.float32) - ours[:, line - 1]).max(-1) <= 4 / 255
                linked = along[part][:, line].sum()
                if found.sum() >= max(24, linked * 0.05, 5 * usual):
                    gaps = [np.abs(image[part][found, at] - ours[found, at]).max(-1) > TOLERANCE for at in (line - 1, line)] if computed is not None else None
                    borders[axis, line // BLOCK, start // BLOCK] = True, gaps
                elif linked >= 64 and found.sum() <= linked * 0.02:
                    borders[axis, line // BLOCK, start // BLOCK] = False, None
    is_found, old = False, set()
    for row in range(1, final.shape[0] // BLOCK):
        for column in range(1, final.shape[1] // BLOCK):
            # A repeated image can have its own seams here, but on every side of the crossing
            sides = [borders.get(key, (None, None)) for key in ((1, column, row - 1), (1, column, row), (0, row, column - 1), (0, row, column))]
            if all(is_cut is not False for is_cut, _ in sides):
                continue
            for down in (0, 1):
                for right in (0, 1):
                    beside, above = sides[down], sides[2 + right]
                    if not (beside[0] and above[0]):
                        continue
                    is_found = True
                    if computed is None:
                        continue
                    # Old when the layers match what is around the block and not the block. Where a missing layer shows,
                    # both sides differ and say nothing
                    votes = [((gaps[at] & ~gaps[1 - at]).sum(), (gaps[1 - at] & ~gaps[at]).sum()) for (_, gaps), at in ((beside, right), (above, down))]
                    if all(against >= max(12, 9 * for_) for against, for_ in votes):
                        old.add((row - 1 + down, column - 1 + right))
    return is_found, old


def padding_source(inside, size):
    """For each pixel the index of a near one among `inside`: paint has to go on around the UV islands, or seams show."""
    height, width = size
    source = np.full(size, -1, np.int32)
    flat = source.reshape(-1)
    flat[inside] = inside
    # Exact near the islands, which are in the same block as each pixel to fill or in the next one
    near = (source >= 0).reshape(height // 8, 8, width // 8, 8).any((1, 3))
    for axis in (0, 1):
        near = near | np.roll(near, 1, axis) | np.roll(near, -1, axis)
    y, x = np.nonzero(near.repeat(8, 0).repeat(8, 1) & (source < 0))
    for _ in range(8):
        for down, right in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            found = flat[(y - down) % height * width + (x - right) % width]
            flat[y * width + x] = found
            is_empty = found < 0
            y, x = y[is_empty], x[is_empty]
    levels = [source]
    while max(levels[-1].shape) > 1:  # then whatever is in the same block
        fine = np.pad(levels[-1], [(0, length % 2) for length in levels[-1].shape], constant_values=-1)
        levels.append(fine.reshape(fine.shape[0] // 2, 2, fine.shape[1] // 2, 2).max((1, 3)))
    coarse = levels.pop()
    while levels:
        fine = levels.pop()
        coarse = np.where(fine < 0, coarse.repeat(2, 0).repeat(2, 1)[: fine.shape[0], : fine.shape[1]], fine)
    return coarse.reshape(-1)


class OfflineConverter(Converter):
    PLACE = f'is shown by "{RESULT_NAME}"'  # where what cannot be computed is

    def __init__(self, spp, renderer, *args):
        super().__init__(None, *args)
        self.spp, self.renderer = spp, renderer
        renderer.can_skip = True
        progress, shown = self.progress, ""

        def remembered(line):
            nonlocal shown
            shown = line.strip()
            progress(line)

        self.progress, renderer.told = remembered, lambda percent: progress(f" {shown} {percent} %")
        self.stacks, self.brushes = {}, None
        self.partial, self.old = set(), {}  # (uid, channel bit) of what the finished textures completed, their old blocks by bit
        self.changed = set()  # the channels of the texture set that "Painter result" visibly changes
        self.colored = set()  # its user channels that are not gray
        self.corrections = {}  # (uid of the added layer, channel) -> (values, alpha)
        self.lit = {}  # uid of a lighting layer -> (lit, unlit) base colors
        self.glb, self.mesh_materials = renderer.mesh
        self.incomplete = []  # what the masks lack
        self.twins = 0  # generators kept as pixels, with one of TextureCraft hidden beside them
        self.empty = set()  # (uid, channel bit) that have nothing to export
        self.mask_images, self.image_memory = {}, 0
        self.content_memory = 0  # what the separate effects of layers added so far, see `live_content`
        self.flattened = []  # the layers that would take more
        self.isolated = set()  # (uid of a folder, channel) whose mode comes from its last layer
        self.instances = {}  # TextureCraft layer -> uid of the layer it shows again
        self.places = {}  # uid of a layer -> its only layer in TextureCraft

    def show(self, uid, visible):
        (self.renderer.hidden.discard if visible else self.renderer.hidden.add)(uid)

    def as_opengl(self, values, kind):
        return values  # SppFile and Renderer already give OpenGL normals

    def mesh(self):
        return self.glb, self.mesh_materials

    def has_paint(self, uid):
        first = self.renderer.layers[uid]["actions"]["items"][0]
        return first[""] != "DataActionGroup" or bool(first["subStack"]["items"])

    def exports_below(self, source):
        return not source.get("layers") or bool(self.details[str(source["uid"])].get("is_merged"))  # a folder without effects is computed alone

    def export(self, uid, channel, kind, bits=None):
        channel, _, part = channel.partition(" ")
        bit = MASK if channel == MASK else bit_of(channel)
        if uid in self.lit and channel == "basecolor":
            is_lit = not self.renderer.hidden & {effect["uid"] for effect in self.details[str(uid)]["content_effects"]}
            found = self.lit[uid][0 if is_lit else 1]
        elif isinstance(uid, str):
            found = self.renderer.composite(self.stacks[uid], bit, None)
            found = found and (encoded(found[0], kind_of(bit, self.material)), found[1])
        elif (uid, bit) in self.empty:
            found = None
        elif uid <= RESULT_UID:
            found = self.corrections.get((uid, channel))
        elif bit == MASK:
            mask = self.renderer.mask(self.renderer.layers[uid])
            found = mask[..., None], np.ones_like(mask)
        else:
            try:
                found = self.renderer.content(self.renderer.layers[uid], bit)
            except Exception:
                # `prepare` left the layers it concerns out, except where the channel is disabled
                found = None
        if found is None:
            found = np.zeros((1, 1, 3 if kind in ("color", "normal") else 1)), np.zeros((1, 1))
        values, alpha = found
        if kind == "scalar":
            component = OTHER_COMPONENTS.index(part) + 1 if part and values.shape[-1] > 1 else 0  # nothing is one black value
            values = values[..., component : component + 1]
        if kind == "signed":
            values = values * 0.5 + 0.5
        return stretched((by_bands(as_u16, values), by_bands(as_u16, alpha)), self.renderer.size(self.material))

    def live_fill(self, uid, layer, channels, images):
        """Make a layer that is only a fill one of TextureCraft, with its colors, images and projection; whether it could be done."""
        found = self.renderer.layers.get(uid)  # none for the layer that makes up for the others
        items = [action for action in ((found or {}).get("actions") or {"items": []})["items"] if action.get("enabled", True)]
        if not found or spp_project.is_folder(found) or len(items) != 1 or items[0][""] != "DataActionFill" or not images:
            return False
        action, sources, extras, places = items[0], {}, {}, []
        alphas = [alpha for _, alpha in images.values()]
        if any(np.abs(alpha[::4, ::4].astype(np.int32) - alphas[0][::4, ::4]).max() > 655 for alpha in alphas[1:]):
            return False  # what is seen of a fill is the same in every channel
        for painter_id, (values, alpha) in images.items():
            channel, _, kind = channels[painter_id]
            bit = bit_of(painter_id.partition(" ")[0])
            source = next((source for source in action["sources"] if source["channelTypes"] & bit), None)
            if source is None or painter_id.count(" ") or kind_of(bit, self.material) == "data":
                return False
            if source[""] == "DataSourceUniform":
                sources[channel] = {"Uniform": uniform_value(values, np.full_like(alpha, 65535), kind)}
                live = spp_fills.live_color(self, action, alpha / np.float32(65535))
            else:
                live = spp_fills.live_image(self, action, source, kind, (values / np.float32(65535), alpha / np.float32(65535)), 0.02)
                sources[channel] = live and live["source"]
                if live and kind == "signed":
                    levels = {"in_low": 0.0, "in_high": 1.0, "gamma": 1.0, "out_low": -1.0, "out_high": 1.0, "affects": channel, "clamp": False}
                    extras.setdefault("content_effects", []).append(self.effect(f"{channel} from -1 to 1", {"Levels": levels}))
            if not live:
                return False
            places.append(live)
        samplings = [live["sampling"] for live, source in zip(places, sources.values()) if "Image" in source]
        if any(live["projection"] != places[0]["projection"] for live in places) or any(sampling != samplings[0] for sampling in samplings):
            return False
        sampling = samplings[0] if samplings else places[0]["sampling"]
        is_exact = all(live["is_exact"] for live in places)
        if not is_exact:  # its pixels are shown, with this one hidden above
            anchors = dict(self.anchors)
            mask = self.mask(uid)[0] if layer["mask"] else None  # its own copy
            self.anchors = anchors
            shown, layer = layer, {**layer, "id": self.new_id(), "name": f"{layer['name']} (live, close)", "visible": False, "mask": mask}
        clear = next((live["alpha"] for live in places if live["alpha"]), None)
        if clear:  # TextureCraft ignores the alpha of an image
            mask = layer["mask"] or {"enabled": True, "background": "White", "effects": []}
            if not mask["enabled"]:
                return False
            fill = {"Fill": {"source": {"Image": {"name": clear}}, "projection": places[0]["projection"], "sampling": sampling}}
            limited = [self.effect("Clamp", {"Filter": {"Clamp": {"min": 0.0, "max": 1.0}}})] if mask["effects"] else []
            layer["mask"] = {**mask, "effects": [*mask["effects"], *limited, self.effect("Image alpha", fill, "Multiply")]}
        layer |= {"kind": {"Fill": {"sources": sources, "projection": places[0]["projection"], **({"sampling": sampling} if sampling else {})}}, **extras}
        if not is_exact:
            self.layers[layer["id"]] = layer
            self.beside[shown["id"]] = layer["id"]
        return is_exact

    def mask(self, uid):
        layer = self.renderer.layers[uid]
        if layer["maskActions"] is None:  # only shown on some UV tiles
            layer = {**layer, "maskActions": {"items": []}, "maskEnabled": 255, "maskInitial": 1}
        builder = spp_masks.MaskBuilder(self, layer)
        found = builder.build()
        if builder.missing:
            line = f"{layer['label']} without {', '.join(builder.missing)}"
            self.incomplete += [line] if line not in self.incomplete else []
        return found

    def mask_image(self, key, image, name="mask"):
        """The name of an image (from 0 to 1) that masks and fills share, or None when TextureCraft would need too much memory."""
        if key not in self.mask_images:
            memory = 16 * image.shape[0] * image.shape[1]
            if self.image_memory + memory > spp_fills.IMAGE_MEMORY:
                return None
            self.image_memory += memory
            self.mask_images[key] = f"{re.sub(r'[^A-Za-z0-9_-]+', '_', name)[:60]}_{len(self.mask_images) + 1}.png"
            pixels = np.ascontiguousarray(as_u16(image[..., 0] if image.shape[-1] == 1 else image))
            bytes_ = ((pixels.astype(np.uint32) + 128) // 257).astype(np.uint8)
            pixels = bytes_ if (np.abs(bytes_ * np.int32(257) - pixels) <= 2).all() else pixels
            self.write(f"resources/{self.mask_images[key]}", imagecodecs.png_encode, pixels)
        return self.mask_images[key]

    def blended_apart(self, uid, painter_id, kind, mode, values, coverage):
        layer, bit = self.renderer.layers.get(uid), bit_of(painter_id.partition(" ")[0])
        if not layer or mode in ("Normal", "Replace", "Passthrough", "Disable") or kind != kind_of(bit, self.material):
            return None
        folder = self.renderer.folders.get(uid)
        while folder and (blending := spp_project.blending(bit, folder["perChannelBlending"]))[0] == "Passthrough":
            folder = self.renderer.folders.get(folder["uid"])
        if folder and blending[0] != "Normal" and (folder["uid"], CHANNELS.get(painter_id.lower(), [None])[0]) not in self.isolated or not folder and CHANNELS.get(painter_id.lower(), [None])[0] not in self.mixed:
            return None
        if not is_supported(mode, kind) or self.content_memory > spp_contents.CONTENT_MEMORY:
            return None
        items = folder["subStack"]["items"] if folder else self.material["stacks"][0]["stack"]["items"]
        size, below = self.renderer.size(self.material), self.renderer.composite(items, bit, None, uid)
        if below is None or not below[1].any():
            return None
        amount = coverage / np.float32(65535)
        mask = self.renderer.alpha(layer)
        amount = amount if mask is None else amount * mask
        if ((1 - below[1]) * amount).max() < 1 / 255 and not can_blend_differ(mode, kind):
            return True
        # Over transparency a layer shows its own color
        drawn = values / np.float32(65535)
        drawn = decoded(drawn * 2 - 1 if kind == "signed" else drawn, kind)
        opaque = np.ones((1, 1), np.float32)
        blended, _ = over((below[0], opaque), drawn, opaque, mode, kind)
        result = drawn + (blended - drawn) * below[1][..., None]
        result = encoded(np.clip(normalized(result, kind), -1 if kind == "signed" else 0, 1), kind)
        result, _ = stretched((as_u16(result * 0.5 + 0.5 if kind == "signed" else result), below[1]), size)
        self.content_memory += spp_contents.weight(coverage, result.shape[-1])
        return result

    def convert_layer(self, source, channels, depth, inherited):
        uid = source["uid"]
        layer = self.renderer.layers.get(uid)
        if layer and self.is_linked(layer, channels):
            self.progress(f"  {'  ' * depth}{source['name']}")
            mask = self.mask(uid)[0] if source["hasMask"] else None
            layer_id = self.add_layer(source["name"], {"Instance": {"source": None}}, {}, visible=source["enabled"], mask=mask)
            self.instances[layer_id], self.results[uid] = layer["model"], "editable"
            content = {}
            for painter_id, (channel, _, _) in channels.items() if source["enabled"] else ():
                below = self.renderer.composite([self.renderer.layers[layer["model"]]], bit_of(painter_id), None)
                if below and below[1].any():
                    content[channel] = inherited.get(channel, "Normal"), mask is None and bool(below[1].min() == 1)
            return [layer_id], content
        ids, content = super().convert_layer(source, channels, depth, inherited)
        if len(ids) == 1:
            self.places[uid] = ids[0]
        return ids, content

    def apart(self, uid, channels, folder_modes):
        folder = self.renderer.layers[uid]
        outer = self.renderer.folders.get(uid)
        found = {}
        for channel in spp_folders.channels_apart(folder, channels, folder_modes):
            bit = next(bit_of(painter_id.partition(" ")[0]) for painter_id, known in channels.items() if known[0] == channel)
            above = outer
            while above and spp_project.blending(bit, above["perChannelBlending"])[0] == "Passthrough":
                above = self.renderer.folders.get(above["uid"])
            if above:  # composited apart itself: the last layer would read more than Painter does, unless this hides it all
                inside = self.renderer.composite(above["subStack"]["items"], bit, None, uid)
                if inside is None or inside[1].min() < 0.996 or self.renderer.alpha(above) is not None and self.renderer.alpha(above).min() < 1:
                    continue
            found[channel] = folder_modes[channel]
            self.isolated.add((uid, channel))
        return found

    def end_folder(self, uid, channels, children, blends, apart, unfaithful):
        end = spp_folders.FolderEnd(self, self.renderer.layers[uid], channels, children)
        added = {channel: mode for channel, mode in apart.items() if channel not in unfaithful}
        try:
            if self.renderer.has_effects(self.renderer.layers[uid]) and not end.change(blends):
                return True
            return unfaithful | end.blend(added)
        except UNSUPPORTED:
            return True

    def is_linked(self, layer, channels):
        """Whether an instance can be one in TextureCraft, which follows the blending of its source, and its mask when it has none of its own."""
        model = self.renderer.layers.get(layer["model"]) if layer[""] == "DataLayerInstance" else None
        if not model or not model["enabled"] or layer["maskActions"] is not None and model["maskActions"] is not None:
            return False
        sets = [self.renderer.materials[one["uid"]] for one in (layer, model)]
        if any(one["useUVTiles"] for one in sets) or model["uid"] in self.choices.skipped_layers or layer["uid"] in self.choices.frozen:
            return False
        if self.choices.texture_sets is not None and sets[1]["sceneMaterialName"] not in self.choices.texture_sets or sets[1]["sceneMaterialName"] not in self.mesh_materials:
            return False
        if self.renderer.parts(layer) is not None or spp_project.is_folder(model) and self.renderer.has_effects(model):
            return False
        for painter_id, (_, _, kind) in channels.items():
            bit = bit_of(painter_id.partition(" ")[0])
            if spp_project.blending(bit, layer["perChannelBlending"]) != ("Passthrough", 1) or (layer["uid"], bit) in self.renderer.left_out:
                return False
            mode, folders = blend_mode(spp_project.blending(bit, model["perChannelBlending"])[0]), []
            for inner in spp_project.walk([model]):
                inner_mode = blend_mode(spp_project.blending(bit, inner["perChannelBlending"])[0])
                if inner_mode == "Passthrough" and not spp_project.is_folder(inner) or can_blend_differ(inner_mode, kind):
                    return False
            for folder in (self.renderer.folders.get(one["uid"]) for one in (layer, model)):
                while folder:
                    folders.append(folder)
                    folder = self.renderer.folders.get(folder["uid"])
            # What the place of the source or of the instance would change in how it is blended
            if folders and mode not in ("Normal", "Passthrough", "Disable"):
                return False
            if any(spp_project.blending(bit, folder["perChannelBlending"])[0] not in ("Normal", "Passthrough") for folder in folders):
                return False
        return True

    def link_instances(self):
        for layer_id, uid in self.instances.items():
            if layer_id not in self.layers:  # of a texture set that could not be converted
                continue
            layer, place = self.layers[layer_id], self.places.get(uid)
            if place in self.layers:
                layer["kind"]["Instance"]["source"] = place
            else:
                layer["kind"] = "Paint"
                self.warnings.append(f'instance "{layer["name"]}": empty, its source did not stay one layer')

    def has_hidden(self, uid):
        layer = self.renderer.layers.get(uid)
        if not layer or uid in self.choices.frozen or not spp_contents.has_several(layer):
            return False
        # Nor does what cannot be computed show anywhere else
        is_lost = any(lost == uid for lost, _ in self.empty)
        return is_lost or any(not action.get("enabled", True) and action[""] != "DataActionAnchor" for action in layer["actions"]["items"])

    def live_content(self, source, layer, channels, images, recolored):
        uid = source["uid"]
        painter_layer = self.renderer.layers.get(uid)
        if not painter_layer or uid in self.lit or uid in self.choices.frozen or not spp_contents.has_several(painter_layer):
            return None
        # With the channels where only what is hidden would show
        wanted = [painter_id for painter_id, known in channels.items() if painter_id in images or known[0] in layer["channels"]]
        if not wanted or any(kind_of(bit_of(painter_id.partition(" ")[0]), self.material) == "data" for painter_id in wanted):
            return None
        if self.content_memory > spp_contents.CONTENT_MEMORY:
            self.flattened.append(painter_layer["label"])
            return None
        builder = spp_contents.ContentBuilder(self, painter_layer, layer["channels"])
        try:
            for painter_id in wanted:
                if channels[painter_id][0] in recolored:
                    builder.recolor(painter_id, channels[painter_id], images[painter_id])
                elif not builder.channel(painter_id, channels[painter_id], self.modes[str(uid)][painter_id]["mode"] == "Passthrough"):
                    return None
                else:
                    builder.complete()
        except UNSUPPORTED:
            return None
        flat = sum(spp_contents.weight(coverage, values.shape[-1]) for values, coverage in images.values())
        self.content_memory += max(builder.added - flat, 0)
        layer["kind"], layer_id, layer["content_effects"], anchor = builder.join()
        layer["id"] = layer_id or layer["id"]
        helpers = [self.add_layer(f"{layer['name']} ({name})", "Paint", {}, mask=mask) for name, mask, anchors, _ in builder.helpers.values() if anchors]
        if not anchor:
            return helpers
        blends = {channel: {"mode": "Normal", "opacity": 1.0} for channel in builder.through}
        return [self.add_layer(f"{layer['name']} (stack below)", "Paint", blends, content_effects=[anchor]), *helpers]

    def records(self, layer):
        """Whether TextureCraft reads the anchor points in the mask of a layer."""
        return bool(layer["enabled"] and layer["maskEnabled"])

    def convert(self, project, name):
        if self.spp.has_other_colors:
            self.warnings.append("the project uses color management (OCIO or ACES), its colors were read as sRGB and may look different")
        super().convert(project, name)
        if self.incomplete:
            self.warnings.append(f"masks without the actions that could not be computed: {'; '.join(self.incomplete)}")
        if self.flattened:
            self.warnings.append(f"kept as one image each, for the memory of TextureCraft: {', '.join(self.flattened)}")
        if self.twins:
            self.warnings.append(f"{self.twins} generators kept as pixels, each with a hidden one of TextureCraft beside it")

    def convert_set(self, material, index, number):
        texture_set = super().convert_set(material, index, number)
        if brushes := self.brush_layer(material["name"]):
            texture_set["stack"].insert(0, brushes["id"])
            self.layers[brushes["id"]] = brushes
            self.warnings.append(f'"{material["name"]}": the brushes of its strokes are in the hidden layer "{brushes["name"]}": {len(brushes["content_effects"])}{self.brushes.missing(self.stacks[material["name"]])}')
        return texture_set

    def brush_layer(self, name):
        import spp_presets  # which imports this module

        self.brushes = self.brushes or spp_presets.ProjectBrushes(self)
        return self.brushes.layer(spp_presets.used_brushes(self.stacks[name])) if name in self.stacks else None

    def finished(self, name, channel, kind):
        bit = bit_of(channel)
        if self.skipped(self.stacks[name]) or not self.is_saved(bit):
            return self.export(name, channel, kind)
        values, alpha = self.saved(bit)
        return as_u16(values * 0.5 + 0.5 if kind == "signed" else normalized(values, kind)), as_u16(alpha)

    def is_saved(self, bit):
        """Whether the file has the finished channel, in a UV tile at least."""
        tiles = [tuple(tile["indices"]) for tile in self.material["uvTiles"]] if self.material["useUVTiles"] else [None]
        return any(self.spp.is_current(self.material, bit, tile) for tile in tiles)

    def saved(self, bit):
        """The finished channel of the file at the size of the texture set."""

        def read(_, tile):
            if self.material["useUVTiles"] and not self.spp.is_current(self.material, bit, tile):
                return None
            return resized(self.spp.cached(self.material, tile, {bit})[bit], spp_project.tile_size(self.material)[::-1])

        return self.renderer.by_tile(self.material, read)

    def skipped(self, root):
        """The uids of the layers left out by choice, with those in their folders."""
        return {inner["uid"] for layer in spp_project.walk(root) if layer["uid"] in self.choices.skipped_layers for inner in spp_project.walk([layer])}

    def prepare(self, material):
        """Leave out what cannot be computed and add what makes up for it."""
        self.material = next(m for m in self.spp.materials if m["sceneMaterialName"] == material["name"])
        self.renderer.surface, self.renderer.kept = (None, None, None), Images()  # those of the last texture set are of no more use
        if self.material["useUVTiles"] and not self.keeps_tiled_layers(material["name"]):
            return
        if joined := self.material.get("joinedStacks"):
            self.warnings.append(f'"{material["name"]}": TextureCraft has no material layering, the stacks {", ".join(joined)} are in hidden folders')
        stack, root = material["stacks"][0], self.material["stacks"][0]["stack"]["items"]
        self.stacks[material["name"]] = root
        skipped = self.skipped(root)
        self.renderer.hidden -= skipped  # Painter's result has them
        missing = self.find_missing(root, stack)
        self.renderer.left_out |= missing.keys()
        self.recover(root, stack, missing)
        added = self.correct(material, root, stack, missing)
        self.renderer.hidden |= skipped
        if missing and not any(self.is_saved(bit) for bit in stack["bits"]):
            self.warnings.append(f'"{material["name"]}": the file has no finished textures, save it again in Painter')
            self.changed = set(stack["bits"])
        names = dict(zip(stack["bits"], stack["channels"]))
        gone = {uid for uid, _ in missing if all((uid, bit) in missing or self.modes[str(uid)][names[bit]]["mode"] == "Disable" for bit in names)}
        # Kept in their place with what can be computed, hidden, or without channels when others read an anchor point of their mask
        hidden = {uid for uid in gone if not self.has_mask_anchor(self.renderer.layers[uid])}
        lost = {}
        for (uid, bit), reason in missing.items():
            if reason and bit in self.changed:
                lost.setdefault(uid, reason)
            if uid not in hidden:
                self.modes[str(uid)][names[bit]]["mode"] = "Disable"
        for uid, bit in sorted(self.partial, key=str):  # some of their strokes are not in the layer
            if bit in self.changed:
                lost.setdefault(uid, self.skipped_strokes(self.renderer.layers[uid]))
        for reason in dict.fromkeys(lost.values()):
            labels = [self.renderer.layers[uid]["label"] for uid in lost if lost[uid] == reason]
            described = ", ".join(labels[:LISTED]) + (f"… (+{len(labels) - LISTED})" if len(labels) > LISTED else "")
            self.warnings.append(f'"{material["name"]}": could not be computed without Painter and {self.PLACE}: {reason}: {described}')

        tiled = {layer["uid"] for layer in spp_project.walk(root) if self.on_some_tiles(layer)}

        def kept(layers):
            """The layers, without showing those in `hidden`."""
            return [
                {**layer, "enabled": bool(layer["enabled"] and layer["uid"] not in hidden), "hasMask": layer["hasMask"] or layer["uid"] in tiled, **({"layers": kept(layer["layers"])} if "layers" in layer else {})}
                for layer in layers
            ]

        layers = []
        for position in range(len(root) + 1):
            if position in added:
                layers.append(self.result_layer(added[position], stack))
            if position < len(root):
                layers += kept([stack["layers"][position]])
        stack["layers"] = layers
        for name in [names[bit] for bit in stack["bits"] if bit in self.colored]:
            for part in OTHER_COMPONENTS:
                stack["channels"].append(f"{name} {part}")
                for modes in self.modes.values():
                    if name in modes:
                        modes[f"{name} {part}"] = dict(modes[name])

    def on_some_tiles(self, layer):
        try:
            return self.renderer.tile_mask(layer) is not None
        except spp_effects.Unsupported:
            return False

    def has_mask_anchor(self, layer):
        actions = (layer["maskActions"] or {"items": []})["items"]
        return bool(layer["enabled"]) and any(action[""] == "DataActionAnchor" and action.get("enabled", True) for action in actions)

    def result_layer(self, images, stack):
        """A paint layer with the given images, by channel bit."""
        uid = RESULT_UID - len(self.corrections)
        names = dict(zip(stack["bits"], stack["channels"]))
        self.corrections |= {(uid, names[bit]): image for bit, image in images.items()}
        self.modes[str(uid)] = {name: {"mode": "Normal" if bit in images else "Disable", "opacity": 100} for bit, name in names.items()}
        self.details[str(uid)] = {"mask_enabled": False, "meshes": None, "content_effects": [], "mask_effects": [], "is_plain_image": False}
        return {"uid": uid, "name": RESULT_NAME, "enabled": True, "hasMask": False}

    def correct(self, material, root, stack, missing):
        """{position in the stack: {channel bit: image}} that turns the computed layers into Painter's result."""
        added, self.changed, self.colored = {}, set(), set()
        size = self.renderer.size(self.material)
        grid = spp_project.grid_of(self.material)
        inside = islands(self.glb, self.mesh_materials.index(material["name"]), size, grid=grid)
        joined = [islands(self.glb, self.mesh_materials.index(material["name"]), size, joined=axis, grid=grid) for axis in (0, 1)] if min(size) > BLOCK else None
        half_saved = []
        light, skipped = self.light_layer(root, stack), self.skipped(root)
        for bit in stack["bits"]:
            kind = kind_of(bit, self.material)
            blocked = [
                position
                for position, layer in enumerate(root)
                if any(missing.get((found["uid"], bit)) for found in spp_project.walk([layer]))
                and spp_project.blending(bit, layer["perChannelBlending"])[0] != "Disable"
            ]
            if light and bit != 1 and root.index(light) in blocked:
                blocked.remove(root.index(light))
            completed = [position for position, layer in enumerate(root) if any((found["uid"], bit) in self.partial for found in spp_project.walk([layer]))]
            if not self.is_saved(bit) or not blocked and any((uid, bit) in missing for uid in skipped):
                continue
            try:
                final = self.finished_channel(bit)
            except (SppError, KeyError) as error:
                self.warnings.append(f'"{material["name"]}": the finished {spp_project.CHANNEL_NAMES.get(bit, bit)} cannot be read ({error})')
                self.changed.add(bit)
                continue
            if kind == "data" and (np.abs(final[0] - final[0][..., :1]).max(-1) > TOLERANCE)[inside].any():
                self.colored.add(bit)
            old = self.old[bit] if bit in self.old else self.old_blocks(final, joined, root, bit) if joined else None
            if old is not None:
                half_saved.append(spp_project.CHANNEL_NAMES.get(bit, str(bit)))
            if light and bit == 1 and blocked == [root.index(light)] and not any(position < blocked[0] for position in completed) and self.unlight(light, root, final):
                missing.pop((light["uid"], 1))
                continue
            position = max(blocked + completed) + 1 if blocked or completed else len(root)
            while (target := self.unblended(final, root[position:], bit)) is None:
                position += 1
            below = self.renderer.composite(root[:position], bit, None) or (np.zeros((1, 1, target[0].shape[-1])), np.zeros((1, 1)))
            below = stretched(below, size)
            tolerance = self.tolerance(bit, size)

            def gaps(step):
                every = np.s_[::step, ::step]
                values, alpha, is_covered = (image[every] for image in target)
                is_covered = is_covered.copy()  # an old block is left to the layers
                for row, column in old or ():
                    is_covered[tuple(np.s_[at * BLOCK // step : (at + 1) * BLOCK // step] for at in (row, column))] = True

                def differs(values, alpha, is_covered, below, below_alpha):
                    gap = np.abs(encoded(values, kind) - encoded(normalized(below, kind), kind)).max(-1)
                    return ~is_covered & (alpha > 0) & ((gap > tolerance) | (np.abs(alpha - below_alpha) > TOLERANCE))

                found = by_bands(differs, values, alpha, is_covered, below[0][every], below[1][every])
                return found if blocked else found & inside[every]

            if not blocked and gaps(4).sum() <= inside[::4, ::4].sum() * 0.0005:
                continue
            differs, (values, alpha, _) = gaps(1), target
            if (differs & inside).sum() > inside.sum() * 0.0005:
                self.changed.add(bit)
            if differs.any():
                added.setdefault(position, {})[bit] = encoded(values, kind), np.where(differs, alpha, 0)
        if half_saved:
            self.warnings.append(
                f'"{material["name"]}": Painter saved {", ".join(half_saved)} half recomputed: open the project in Painter, '
                "wait until it has finished computing and save it again to get the exact result"
            )
        return added

    def finished_channel(self, bit):
        values, alpha = self.saved(bit)
        return values[..., :1] if kind_of(bit, self.material) == "scalar" else values, alpha  # like Painter's export of a user channel in color

    def unknowns(self, root, stack, missing):
        """What the finished textures may tell: strokes that were skipped, and contents that cannot be computed."""
        renderer, size, found = self.renderer, self.renderer.size(self.material), []
        for layer in spp_project.walk(root):
            if not layer["enabled"] or layer["uid"] in self.choices.skipped_layers:
                continue
            modes = {bit: spp_project.blending(bit, layer["perChannelBlending"])[0] for bit in stack["bits"]}
            for place in ("maskActions", "actions"):
                groups = [action for action in (layer[place] or {"items": []})["items"] if action[""] == "DataActionGroup" and action.get("enabled", True)]
                strokes = [stroke for group in groups for stroke in group["subStack"]["items"] if stroke["enabled"]]
                refused = [stroke for stroke in strokes if spp_brush.refusal(stroke, renderer.brush)]
                if not refused or place == "maskActions" and not layer["maskEnabled"]:
                    continue
                try:
                    surface, padding = renderer.surface_of(self.material, size)
                    shown = spp_brush.reach(refused, surface)
                except spp_brush.TooManyTexels:
                    shown = None
                if shown is not None:
                    everywhere = np.zeros(size[0] * size[1], bool)
                    everywhere[surface.pixels] = shown
                    shown = everywhere[padding]
                if place == "maskActions":
                    found.append(spp_recover.Unknown(layer, MASK, shown))
                    continue
                for bit in modes:
                    colors = spp_brush.colors_of(strokes, refused, bit)
                    if colors is not None and modes[bit] not in ("Disable", "Passthrough") and (layer["uid"], bit) not in missing:
                        found.append(spp_recover.Unknown(layer, bit, shown, colors))
            for bit in modes:
                if missing.get((layer["uid"], bit)) and modes[bit] != "Passthrough" and is_supported(blend_mode(modes[bit]), kind_of(bit, self.material)) and not spp_project.is_folder(layer):
                    try:
                        renderer.alpha(layer)
                    except Exception:  # it is the mask that is not known
                        continue
                    found.append(spp_recover.Unknown(layer, bit, None))
        return found

    def recover(self, root, stack, missing):
        """Complete the layers with what the finished textures tell of them; what stays wrong is for `correct`."""
        self.partial, self.old, self.renderer.recovered = set(), {}, {}
        unknowns, size = self.unknowns(root, stack, missing), self.renderer.size(self.material)
        if not unknowns:
            return
        known = {unknown.key for unknown in unknowns}
        reached = np.zeros(size[0] * size[1], bool)
        for unknown in unknowns:
            reached |= True if unknown.reach is None else unknown.reach
        joined = [islands(self.glb, self.mesh_materials.index(self.material["sceneMaterialName"]), size, joined=axis, grid=spp_project.grid_of(self.material)) for axis in (0, 1)] if min(size) > BLOCK else None
        wrong, bits = np.zeros(size[0] * size[1], bool), []
        for bit in stack["bits"]:
            kind = kind_of(bit, self.material)
            if kind == "normal" or not self.is_saved(bit) or any(reason and at == bit and (uid, at) not in known for (uid, at), reason in missing.items()):
                continue
            try:
                final = self.finished_channel(bit)
                if joined:
                    self.old[bit] = self.old_blocks(final, joined, root, bit)
                values, alpha = stretched(self.renderer.composite(root, bit, None) or (np.zeros((1, 1, final[0].shape[-1])), np.zeros((1, 1))), size)
            except (SppError, KeyError, *UNSUPPORTED):
                continue
            gap = (np.abs(encoded(values, kind) - final[0]).max(-1) * (final[1] > 0) > self.tolerance(bit, size)) | (np.abs(alpha - final[1]) > TOLERANCE)
            for row, column in self.old.get(bit) or ():
                gap[row * BLOCK : (row + 1) * BLOCK, column * BLOCK : (column + 1) * BLOCK] = False
            wrong |= gap.reshape(-1) & reached
            bits.append(bit)
        pixels = np.flatnonzero(wrong)
        if len(pixels):
            targets = {}
            for bit in bits:
                values, alpha = self.finished_channel(bit)
                targets[bit] = decoded(values.reshape(-1, values.shape[-1])[pixels], kind_of(bit, self.material)), alpha.reshape(-1)[pixels]
            told = spp_recover.recover(
                self.renderer, root, pixels, targets, unknowns, lambda values, bit: encoded(values, kind_of(bit, self.material)), {bit: self.tolerance(bit, size) for bit in bits}
            )
            for (uid, what), image in told.items():
                if what == MASK:
                    uid = self.last_paint(self.renderer.layers[uid]) or uid
                else:
                    image = image[0], encoded(image[1], kind_of(what, self.material)), image[2]
                self.renderer.recovered[uid, what] = image
                if missing.pop((uid, what), None):
                    self.renderer.left_out.discard((uid, what))
                    self.empty.discard((uid, what))
        for unknown in unknowns:
            uid, what = unknown.key
            if what == MASK or unknown.key in self.renderer.recovered or unknown.reach is not None:
                self.partial |= {(uid, bit) for bit in (stack["bits"] if what == MASK else [what])}

    def skipped_strokes(self, layer):
        """Why strokes of a layer could not be computed."""
        groups = [action for place in ("actions", "maskActions") for action in (layer[place] or {"items": []})["items"] if action[""] == "DataActionGroup"]
        return " + ".join(sorted({reason for group in groups for stroke in group["subStack"]["items"] if (reason := spp_brush.refusal(stroke, self.renderer.brush))}))

    def last_paint(self, layer):
        """The uid, as `paint` knows it, of the paint that decides alone of a mask where it covers it, or None."""
        shown = [action for action in layer["maskActions"]["items"] if action.get("enabled", True) and action[""] != "DataActionAnchor"]
        if shown and shown[-1][""] == "DataActionGroup" and (len(shown) == 1 or effect_blending(shown[-1], MASK) in (("Normal", 1), ("Passthrough", 1))):
            return shown[-1]["subStack"]["uid"] if any(spp_brush.refusal(stroke, self.renderer.brush) for stroke in shown[-1]["subStack"]["items"]) else None
        return None

    def tolerance(self, bit, size):
        """The normals are made of the slopes of the height."""
        return min(TOLERANCE, 200 * TOLERANCE / max(size)) if kind_of(bit, self.material) == "signed" else TOLERANCE

    def old_blocks(self, final, joined, root, bit):
        """The blocks of a finished channel that Painter had not recomputed yet when it saved, None when it had finished."""
        kind = kind_of(bit, self.material)
        shown = final[0] * final[1][..., None]
        if not out_of_date(shown, joined)[0]:
            return None
        values, alpha = self.renderer.composite(root, bit, None) or (np.zeros((1, 1, shown.shape[-1])), np.zeros((1, 1)))
        computed = stretched((encoded(values, kind) * alpha[..., None], alpha), shown.shape[:2])[0]
        is_found, old = out_of_date(shown, joined, computed)
        return old if is_found else None

    def unblended(self, final, above, bit):
        """The stack under the layers `above`, whose blending gave `final`: linear values, alpha and where they hide it.

        None when a layer cannot be undone.
        """
        kind = kind_of(bit, self.material)
        values, alpha = decoded(final[0], kind), final[1]
        is_covered = np.zeros(alpha.shape, bool)
        for layer in reversed(above):
            mode, opacity = spp_project.blending(bit, layer["perChannelBlending"])
            if not self.renderer.is_shown(layer, bit):
                continue
            if mode == "Passthrough":
                if not spp_project.is_folder(layer) or self.renderer.has_effects(layer) or self.renderer.composite(layer["subStack"]["items"], bit, None):
                    return None
                continue
            drawn = self.renderer.content(layer, bit)
            if drawn is None or not drawn[1].any():
                continue
            mask = self.renderer.alpha(layer)
            amount = (drawn[1] * opacity * (1 if mask is None else mask))[..., None]
            layer_values = decoded(drawn[0], kind)
            if mode == "Normal" or mode == "Replace" and drawn[1].min() == 1:
                values = np.where(amount < 0.98, (values - amount * layer_values) / np.maximum(1 - amount, 0.02), 0)
                is_covered |= amount[..., 0] >= 0.98
            elif mode == "Linear dodge" and kind == "signed":
                values = values - amount * layer_values
            else:
                return None
        low = -1 if kind == "signed" else 0
        return np.clip(normalized(values, kind), low, 1), alpha, is_covered

    def light_layer(self, root, stack):
        """The layer whose only content is a lighting filter over the stack, see `lighting`."""
        for layer in root:
            effects = self.details[str(layer["uid"])]["content_effects"]
            modes = {spp_project.blending(bit, layer["perChannelBlending"])[0] for bit in stack["bits"]}
            if layer["enabled"] and is_light_map(effects, 0, modes) and not self.has_paint(layer["uid"]):
                return layer
        return None

    def unlight(self, light, root, final):
        """Find what the lighting filter made of the stack below from the finished base color."""
        position = root.index(light)
        target = self.unblended(final, root[position + 1 :], 1)
        below = self.renderer.composite(root[:position], 1, None)
        if target is None or below is None:
            return False
        mask = self.renderer.alpha(light)
        opacity = spp_project.blending(1, light["perChannelBlending"])[1]
        amount = np.broadcast_to(opacity * (1 if mask is None else mask), target[1].shape)[..., None]
        is_lit = (amount > 0.02) & ~target[2][..., None]
        lit = np.where(is_lit, (target[0] - (1 - amount) * below[0]) / np.maximum(amount, 0.02), below[0])
        inside = islands(self.glb, self.mesh_materials.index(self.material["sceneMaterialName"]), lit.shape[:2], grid=spp_project.grid_of(self.material))
        if ((lit < -TOLERANCE).any(-1) & inside).sum() > inside.sum() * 0.0005:  # no light does that: what is below is wrong
            return False
        self.lit[light["uid"]] = (encoded(np.clip(lit, 0, 1), "color"), target[1]), (encoded(below[0], "color"), below[1])
        return True

    def find_missing(self, root, stack):
        """{(uid, channel bit): reason} of what cannot be computed; no reason where the layer shows nothing anyway."""
        missing, black, filled = {}, set(), set()  # uids of the black masks, (uid, channel bit) with a content

        def shown(layers, bit):
            """The uids of the layers that show something in a channel."""
            found = set()
            for layer in layers:
                mode, opacity = spp_project.blending(bit, layer["perChannelBlending"])
                if not layer["enabled"] or mode == "Disable" or opacity == 0 or layer["uid"] in self.choices.skipped_layers | black:
                    continue
                inner = shown(layer["subStack"]["items"], bit) if spp_project.is_folder(layer) else set()
                if inner or (layer["uid"], bit) in filled:
                    found |= {layer["uid"], *inner}
            return found

        light = self.is_saved(1) and self.light_layer(root, stack)
        for layer in spp_project.walk(root):
            uid = layer["uid"]
            self.progress(f" {layer['label']}")
            modes = {bit: spp_project.blending(bit, layer["perChannelBlending"])[0] for bit in stack["bits"]}
            has_content = not spp_project.is_folder(layer) or self.renderer.has_effects(layer)
            self.details[str(uid)]["is_merged"] = has_content and spp_project.is_folder(layer)
            try:
                self.details[str(uid)]["meshes"] = self.renderer.parts(layer)
                if layer["maskActions"] is not None and not self.renderer.mask(layer).any() and layer["maskEnabled"]:
                    black.add(uid)
            except Exception as error:  # a project can hold anything: what fails is made up for, and reported
                missing |= {(uid, bit): reason_of(error) for bit in modes}
            for bit, mode in modes.items():
                try:
                    if mode == "Passthrough":
                        if has_content and any((below, bit) in missing for below in shown(root, bit)):
                            raise spp_effects.Unsupported("reads the layers below")
                        if layer is light and bit == 1:  # `unlight` is exact, and takes far less time and memory at 4K
                            raise spp_effects.Unsupported("baked lighting")
                    elif mode != "Disable" and not is_supported(blend_mode(mode), kind_of(bit, self.material)):
                        raise spp_effects.Unsupported(f"{mode} blending")
                    if mode != "Disable" and has_content:
                        found = self.renderer.content(layer, bit)
                        if found and found[1].any():
                            filled.add((uid, bit))
                except Exception as error:
                    filled.add((uid, bit))
                    missing.setdefault((uid, bit), reason_of(error))
                    if mode == "Passthrough" or is_supported(blend_mode(mode), kind_of(bit, self.material)):
                        self.empty.add((uid, bit))
        visible = {bit: shown(root, bit) for bit in stack["bits"]}
        return {(uid, bit): reason if uid in visible[bit] else None for (uid, bit), reason in missing.items()}

    def tile_images(self, name, maps, size):
        material = next(m for m in self.spp.materials if m["sceneMaterialName"] == name)
        self.material = material

        def read(file, kind, u, v):
            source, map_name = next(m[:2] for m in maps if m[2] == file)
            if source == "meshMap":
                image = self.spp.baked_maps(material, (u, v)).get(map_name)
                if image is None:
                    return np.zeros((size, size, 3 if kind == "color" else 1), np.uint16)
                return resized((image, image[..., 0]), (size, size))[0]
            bit = bit_of(map_name)
            default = np.array(DEFAULTS.get(CHANNELS.get(map_name.lower(), [None])[0], (0.0,) * (3 if kind == "color" else 1)), np.float32)
            if self.spp.is_current(material, bit, (u, v)):
                values, alpha = resized(self.spp.cached(material, (u, v), {bit})[bit], (size, size))
                values = normalized(values, kind)
                values = encoded(decoded(values, kind) * alpha[..., None] + default * (1 - alpha[..., None]), kind)
            else:
                values = np.broadcast_to(encoded(default, kind), (size, size, len(default)))
            return as_u16(values * 0.5 + 0.5 if kind == "signed" else values)

        return read

    def keeps_tiled_layers(self, name):
        height, width = self.renderer.size(next(m for m in self.spp.materials if m["sceneMaterialName"] == name))
        if height * width <= MAX_TEXELS:
            return True
        if (told := f'"{name}": its UV tiles are too large to convert every layer, they are merged into one') not in self.warnings:
            self.warnings.append(told)
        return False

    def tiled_maps(self):
        """The baked maps, with those of the UV tiles side by side."""
        tiles, (left, top, columns, rows) = [tuple(tile["indices"]) for tile in self.material["uvTiles"]], spp_project.grid_of(self.material)
        found, limit = {}, 1 << int(np.log2(self.choices.mesh_map_size / max(len(tiles), 1) ** 0.5))
        for tile in tiles:
            for name, image in self.spp.baked_maps(self.material, tile).items():
                if name in MESH_MAPS:
                    side = min(max(image.shape[:2]), limit) if name not in found else found[name].shape[0] // rows
                    if name not in found:
                        found[name] = np.zeros((rows * side, columns * side, image.shape[2]), np.uint16)
                    x, y = (tile[0] - left) * side, (top - tile[1]) * side
                    found[name][y : y + side, x : x + side] = sized(image, side)
        return found

    def mesh_map_ids(self, name):
        self.baked = self.tiled_maps() if self.material["useUVTiles"] else self.spp.baked_maps(self.material)
        return [painter_id for painter_id in self.baked if painter_id in MESH_MAPS]

    def map_size(self):
        """TextureCraft wants a single size."""
        limit = 1 << 30 if self.material["useUVTiles"] else self.choices.mesh_map_size  # see `tiled_maps`
        return min(limit, max((max(self.baked[i].shape[:2]) for i in self.baked if i in MESH_MAPS), default=0))

    def stored_map(self, painter_id):
        """A mesh map as generators read it in the converted project, from 0 to 1, or None."""
        if not self.choices.mesh_maps:
            return None

        def compute():
            known = painter_id in self.mesh_map_ids(None)
            found = sized(self.baked[painter_id], self.map_size()) / np.float32(65535) if known else None
            self.baked = {}  # they are large
            return found

        return self.renderer.keep(("mesh map", self.material["uid"], painter_id), compute)

    def mesh_maps(self, name, index, width, height):
        if not self.choices.mesh_maps:
            return []
        found = []
        ids = self.mesh_map_ids(name)
        size = self.map_size()
        for painter_id in ids:
            map_name, file_id, comps = MESH_MAPS[painter_id]
            image = sized(self.baked.pop(painter_id), size)
            self.write(f"baked/{index}_{file_id}.bin", encode_mesh_map, image, comps)
            found.append(map_name)
        return found


def as_u16(values):
    return by_bands(lambda part: (np.clip(part, 0, 1) * 65535 + 0.5).astype(np.uint16), values)


def averaged(image, step):
    if step == 1:
        return image
    height, width = (length // step * step for length in image.shape[:2])
    blocks = image[:height, :width].reshape(height // step, step, width // step, step, -1)
    return by_bands(lambda part: part.mean((1, 3)).astype(image.dtype), blocks)


def sized(image, size):
    """A baked map with its longest side at `size`."""
    image = averaged(image, max(1, max(image.shape[:2]) // size))
    if max(image.shape[:2]) < size:
        height, width = (length * size // max(image.shape[:2]) for length in image.shape[:2])
        x, y = (np.arange(width)[None] + 0.5) / width, (np.arange(height)[:, None] + 0.5) / height
        image = spp_effects.bilinear(image, x, y, (False, False)).astype(np.uint16)
    return image


def resized(image, size):
    """A finished channel (values, alpha) at the size of its texture set, which Painter may keep smaller."""
    values, alpha = image
    if alpha.shape == size:
        return image
    rows, columns = (np.arange(length) * kept // length for length, kept in zip(size, alpha.shape))
    return values[rows][:, columns], alpha[rows][:, columns]


def read_file(source):
    """What spp2tcraft.read_project gives, from the file."""
    with SppFile(source) as spp:
        details, document = spp_project.read_project(spp)
        details["keeps_tiles"] = True
        fates = {
            action["uid"]: spp_masks.fate(action)
            for material in spp.materials
            for layer in spp_project.walk(material["stacks"][0]["stack"]["items"])
            for action in (layer["maskActions"] or {"items": []})["items"]
        } | {
            action["uid"]: spp_contents.fate(action)
            for material in spp.materials
            for layer in spp_project.walk(material["stacks"][0]["stack"]["items"])
            for action in (layer.get("actions") or {"items": []})["items"]
        }
        for effect in (effect for layer in details["layers"].values() for effect in layer["mask_effects"] + layer["content_effects"]):
            effect["fate"] = fates.get(effect["uid"], "pixels")
        for material in spp.materials:
            for layer in spp_project.walk(material["stacks"][0]["stack"]["items"]):
                info = details["layers"][str(layer["uid"])]
                if layer[""] == "DataLayerInstance":
                    info["fate"] = "test"
                elif info["fill"] == "SourceUniformColor" and info["content_effects"]:
                    info["fate"] = "editable"
                elif info["fill"] == "SourceBitmap" and not (info["is_plain_image"] and not info["content_effects"]):
                    info["fate"] = "test" if layer["actions"]["items"][0]["projection"] == 0 else "pixels"
        return details, document


def convert_file(source, output, choices=None, progress=print):
    """Convert an .spp without Painter; returns the converter, for its warnings and results."""
    if output.exists():
        raise ConversionError(f"{output} already exists")
    partial = output.with_name(output.name + ".part")
    try:
        with SppFile(source) as spp, zipfile.ZipFile(partial, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive, ThreadPoolExecutor(1) as pool:
            converter = OfflineConverter(spp, Renderer(spp), archive, pool, choices or Choices(), progress)
            converter.convert(spp_project.read_project(spp), source.stem)
        partial.rename(output)
    finally:
        partial.unlink(missing_ok=True)
    return converter
