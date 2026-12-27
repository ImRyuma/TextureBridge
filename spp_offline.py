"""Converts an .spp without Painter.

The file holds the finished channels, and every layer as a recipe. The layers that can be computed from their recipe
stay layers. What the others add is worked out from the finished channels and kept in one layer above them.
"""

import json
import zipfile
from concurrent.futures import ThreadPoolExecutor
from functools import cached_property

import imagecodecs
import numpy as np

import spp_brush
import spp_effects
import spp_generators
import spp_masks
import spp_project
from spp2tcraft import CHANNELS, DEFAULTS, MESH_MAPS, ConversionError, Converter, Choices, blend_mode, encode_mesh_map, is_light_map, srgb_to_linear
from spp_effects import kind_of
from spp_file import SceneReader, SppError, SppFile
from spp_stack import by_bands, is_supported, linear_to_srgb, over, pack, unpack

UNSUPPORTED = (spp_brush.Unsupported, spp_effects.Unsupported)
MASK = "mask"
TOLERANCE = 3 / 255  # a pixel of the computed stack further than this from Painter's is corrected
BLOCK = 1024  # Painter recomputes a texture by squares of this many pixels, and can save it in between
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
    is_uniform = all((part[::64, ::64] == part[0, 0]).all() and (part == part[0, 0]).all() for part in (values, alpha))
    return (values[:1, :1], alpha[:1, :1]) if is_uniform else image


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


def stretched(image, size):
    return np.broadcast_to(image[0], (*size, image[0].shape[-1])), np.broadcast_to(image[1], size)


class Renderer:
    """Computes layers and stacks from their recipes; values are encoded as Painter exports them.

    Images are (values, alpha), and one pixel when uniform, see `shrunk`.
    """

    def __init__(self, spp):
        self.spp = spp
        self.hidden = set()
        self.left_out = set()  # (uid, channel bit) that cannot be computed
        self.layers, self.materials, self.anchors = {}, {}, {}
        self.folders = {}  # uid of a layer -> the folder it is in
        self.surface = None, None, None  # what the strokes are cast on and the padding, for the last texture set
        self.kept = Images()  # many take seconds and are used several times
        self.variants = {}  # what was computed -> [({(name of a set, item): whether it was in the set}, key in `kept`)]
        self.asked = [{}]  # the same for the images being computed
        for material in spp.materials:
            for layer in spp_project.walk(material["stacks"][0]["stack"]["items"]):
                self.layers[layer["uid"]], self.materials[layer["uid"]] = layer, material
                layer.setdefault("actions", {"items": []})  # the folders of old projects have none
                if spp_project.is_folder(layer):
                    self.folders |= {child["uid"]: layer for child in layer["subStack"]["items"]}
                for place in ("actions", "maskActions"):
                    for position, action in enumerate(items := (layer.get(place) or {"items": []})["items"]):
                        if action[""] == "DataActionAnchor":
                            is_last = not any(later.get("enabled", True) for later in items[position + 1 :])
                            self.anchors[action["uid"]] = layer, place, None if is_last else position

    def size(self, material):
        width, height = (1 << size for size in material["resolutionLog2"])
        return height, width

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
            return np.clip(values[..., 0] * alpha, 0, 1)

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

    def alpha(self, layer):
        mask = self.mask(layer) if layer["maskActions"] is not None and layer["maskEnabled"] else None
        parts = self.parts(layer)
        if parts is None:
            return mask
        material = self.materials[layer["uid"]]

        def compute():
            glb, names = self.mesh
            return islands(glb, names.index(material["sceneMaterialName"]), self.size(material), parts).astype(np.float32)

        shown = self.keep(("parts", material["uid"], *parts), compute)
        return shown if mask is None else shown * mask

    def content(self, layer, bit, end=None):
        """What a layer shows by itself in a channel, without its mask, or None for nothing; or the first `end` actions of it."""
        return self.keep(("content", layer["uid"], bit, end), lambda: shrunk(self.compute_content(layer, bit, end)))

    def in_texture_set(self, layer, material):
        """A copy of a layer of another texture set, to compute it as if it were one of `material`."""
        copy = {**layer, "uid": (layer["uid"], material["uid"])}
        if spp_project.is_folder(layer):
            copy["subStack"] = {"items": [self.in_texture_set(child, material) for child in layer["subStack"]["items"]]}
        items = [action for place in ("actions", "maskActions") for action in (layer.get(place) or {"items": []})["items"]]
        if layer[""] == "DataLayerInstance" or any(action[""] == "DataActionGroup" and action["subStack"]["items"] for action in items):
            raise spp_effects.Unsupported("paint of another texture set")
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

    def actions(self, layer, items, bit, state):
        """Apply fills, paint, filters... in order over `state`."""
        material = self.materials[layer["uid"]]
        size, kind = self.size(material), kind_of(bit, material)
        for position, action in enumerate(items):
            if not self.is_visible(action):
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
                drawn = self.fill(action, sources[0], bit, size, material) if sources else None
            else:
                if state is not None:

                    def read(what, which, before=items[:position]):
                        return self.before(layer, before, which) if what == "before" else self.read(layer, what, which)

                    state = spp_effects.apply_filter(action, stretched(state, size), bit, self.spp, material, read)
                continue
            if drawn is None:
                continue
            if position == 0 and bit == MASK or state is None or mode == "Passthrough":
                state = drawn if state is None or name == "DataActionGroup" and mode == "Passthrough" else self.over(state, drawn, "Normal", 1.0, kind)
            else:
                state = self.over(state, drawn, blend_mode(mode), opacity, kind)
        return state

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
        surface = spp_brush.Surface(meshes, [uid for _, uid in scene.materials].index(material["sceneMaterialUID"]), size)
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
        if below is not None:
            return self.strokes(group, below, bit, size, material)
        return self.keep(("paint", group["uid"], bit), lambda: self.strokes(group, None, bit, size, material))

    def strokes(self, group, below, bit, size, material):
        strokes = group["items"]
        spp_brush.check_actions(strokes)  # before the slow part
        if self.surface[0] != (material["uid"], size):
            self.surface = None, None, None  # not two at a time
            scene = SceneReader(self.spp.read("paint/scene.assbin"))
            index = [uid for _, uid in scene.materials].index(material["sceneMaterialUID"])
            surface = spp_brush.Surface(scene.meshes, index, size)
            self.surface = (material["uid"], size), surface, padding_source(surface.pixels, size)
        _, surface, padding = self.surface
        kind = "scalar" if bit == MASK else kind_of(bit, material)
        below = below and stretched((decoded(below[0], kind), below[1]), size)  # the colors of the brushes are in linear light
        values, alpha = spp_brush.render_paint(strokes, size, below and {bit: below}, surface, [bit])[bit]
        values = encoded(values, kind)
        if kind in ("scalar", "signed"):
            values = values[..., :1]  # brushes keep three equal values
        return values.reshape(-1, values.shape[-1])[padding].reshape(values.shape), alpha.reshape(-1)[padding].reshape(size)

    def fill(self, action, source, bit, size, material):
        if source[""] == "DataSourceReference":
            if not source["reference"]["source"]:
                return None  # no anchor point was chosen
            found = self.anchor(source, bit)
            if found is None and bit == MASK:
                raise spp_effects.Unsupported("reads an empty channel")
            return found and shrunk(spp_effects.referenced(source, found, bit, material))
        if source[""] == "DataSourceProcedural" and spp_generators.is_known(source["procedural"]):
            return self.keep(("generator", source["uid"], bit, size), lambda: shrunk(self.generator(source["procedural"], bit, material, size)))
        return self.keep(("fill", source["uid"], bit, size), lambda: shrunk(spp_effects.fill_source({**source, "action": action}, bit, size, self.spp, material=material)))

    def generator(self, procedural, bit, material, size):
        kind = kind_of(bit, material)

        def read(source):
            """The pixels of a mesh map or of a texture, colors in linear light."""
            name = source[""]
            if name == "DataSourceBitmap":
                return spp_effects.read_image(source["bitmap"], self.spp)[0]
            if name == "DataSourceProcedural":
                return spp_effects.substance_image(source["procedural"], size, self.spp)
            if name == "DataSourceUniform" and not any(source["color"]) or name == "DataSourceReference" and not source["reference"]["source"]:
                return np.zeros((1, 1, 1), np.float32)
            if name != "DataSourceReference":
                raise spp_effects.Unsupported("generator without its mesh map")
            found = self.anchor(source, MASK)
            layer, place, _ = self.anchors[source["reference"]["source"]]
            is_plain = place == "maskActions" or kind_of(spp_effects.anchored_channel(source, MASK), self.materials[layer["uid"]]) in ("scalar", "color")
            if not is_plain or found is None or found[1].min() < 1:
                raise spp_effects.Unsupported("generator on a transparent layer")
            gray, _ = spp_effects.referenced(source, found, MASK)
            if found[0].shape[-1] == 1:
                return gray
            if source["alphaMatte"]:
                raise spp_effects.Unsupported("anchor point option")
            return spp_effects.levels(found[0], source["levels"])

        pixels = spp_generators.generated(procedural, size, read, lambda: self.mesh_mask(material, size))
        values = spp_effects.as_channel(pixels, kind, (0, 0))
        return encoded(values, kind) if kind == "color" else values, np.ones(size, np.float32)

    def mesh_mask(self, material, size):
        def compute():
            glb, names = self.mesh
            return islands(glb, names.index(material["sceneMaterialName"]), size)[..., None]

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


def islands(glb, material, size, parts=None, joined=None):
    """Where the UV triangles of a material are, as a boolean image; `material` counts them in the order of SppFile.mesh.

    `parts` are the names of the meshes, by default all. `joined` (0: down, 1: right) keeps the pixels that share a triangle
    with the one before them along this axis.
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
    edges = np.zeros((height, width + 1), np.int32)  # +1 where a span starts, -1 after its end
    for primitive in (p for mesh in gltf["meshes"] if parts is None or mesh["name"] in parts for p in mesh["primitives"] if p["material"] == material):
        uv = accessor(primitive["attributes"]["TEXCOORD_0"]) * np.array(size[::-1], np.float32) - 0.5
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
    def __init__(self, spp, renderer, *args):
        super().__init__(None, *args)
        self.spp, self.renderer = spp, renderer
        self.stacks = {}
        self.changed = set()  # the channels of the texture set that "Painter result" visibly changes
        self.colored = set()  # its user channels that are not gray
        self.corrections = {}  # (uid of the added layer, channel) -> (values, alpha)
        self.lit = {}  # uid of a lighting layer -> (lit, unlit) base colors
        self.glb, self.mesh_materials = renderer.mesh
        self.incomplete = []  # what the masks lack
        self.empty = set()  # (uid, channel bit) that have nothing to export
        self.mask_images, self.image_memory = {}, 0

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

    def mask(self, uid):
        layer = self.renderer.layers[uid]
        builder = spp_masks.MaskBuilder(self, layer)
        found = builder.build()
        if builder.missing:
            line = f"{layer['label']} without {', '.join(builder.missing)}"
            self.incomplete += [line] if line not in self.incomplete else []
        return found

    def mask_image(self, key, image):
        """The name of an image (from 0 to 1) that masks share, or None when TextureCraft would need too much memory."""
        if key not in self.mask_images:
            memory = 16 * image.shape[0] * image.shape[1]
            if self.image_memory + memory > spp_masks.IMAGE_MEMORY:
                return None
            self.image_memory += memory
            self.mask_images[key] = f"mask_{len(self.mask_images) + 1}.png"
            pixels = np.ascontiguousarray(as_u16(image[..., 0] if image.shape[-1] == 1 else image))
            pixels = (pixels // 257).astype(np.uint8) if not (pixels % 257).any() else pixels
            self.write(f"resources/{self.mask_images[key]}", imagecodecs.png_encode, pixels)
        return self.mask_images[key]

    def records(self, layer):
        """Whether TextureCraft reads the anchor points in the mask of a layer."""
        return bool(layer["enabled"] and layer["maskEnabled"])

    def convert(self, project, name):
        super().convert(project, name)
        if self.incomplete:
            self.warnings.append(f"masks without the actions that could not be computed: {'; '.join(self.incomplete)}")

    def finished(self, name, channel, kind):
        bit = bit_of(channel)
        if self.skipped(self.stacks[name]) or not self.spp.is_current(self.material, bit):
            return self.export(name, channel, kind)
        values, alpha = resized(self.spp.cached(self.material, bits={bit})[bit], self.renderer.size(self.material))
        return as_u16(values * 0.5 + 0.5 if kind == "signed" else normalized(values, kind)), as_u16(alpha)

    def skipped(self, root):
        """The uids of the layers left out by choice, with those in their folders."""
        return {inner["uid"] for layer in spp_project.walk(root) if layer["uid"] in self.choices.skipped_layers for inner in spp_project.walk([layer])}

    def prepare(self, material):
        """Leave out what cannot be computed and add what makes up for it."""
        self.material = next(m for m in self.spp.materials if m["sceneMaterialName"] == material["name"])
        self.renderer.surface, self.renderer.kept = (None, None, None), Images()  # those of the last texture set are of no more use
        if self.material["useUVTiles"]:
            return
        stack, root = material["stacks"][0], self.material["stacks"][0]["stack"]["items"]
        self.stacks[material["name"]] = root
        skipped = self.skipped(root)
        self.renderer.hidden -= skipped  # Painter's result has them
        missing = self.find_missing(root, stack)
        self.renderer.left_out |= missing.keys()
        added = self.correct(material, root, stack, missing)
        self.renderer.hidden |= skipped
        if missing and not any(self.spp.is_current(self.material, bit) for bit in stack["bits"]):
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
            if uid not in hidden or (uid, bit) in self.empty:
                self.modes[str(uid)][names[bit]]["mode"] = "Disable"
        for reason in dict.fromkeys(lost.values()):
            labels = [self.renderer.layers[uid]["label"] for uid in lost if lost[uid] == reason]
            described = ", ".join(labels[:LISTED]) + (f"… (+{len(labels) - LISTED})" if len(labels) > LISTED else "")
            self.warnings.append(f'"{material["name"]}": could not be computed without Painter and is shown by "{RESULT_NAME}": {reason}: {described}')

        def kept(layers):
            """The layers, without showing those in `hidden`."""
            return [
                {**layer, "enabled": bool(layer["enabled"] and layer["uid"] not in hidden), **({"layers": kept(layer["layers"])} if "layers" in layer else {})}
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
        inside = islands(self.glb, self.mesh_materials.index(material["name"]), size)
        joined = [islands(self.glb, self.mesh_materials.index(material["name"]), size, joined=axis) for axis in (0, 1)] if min(size) > BLOCK else None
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
            if not self.spp.is_current(self.material, bit) or not blocked and any((uid, bit) in missing for uid in skipped):
                continue
            try:
                final = resized(self.spp.cached(self.material, bits={bit})[bit], size)
            except (SppError, KeyError) as error:
                self.warnings.append(f'"{material["name"]}": the finished {spp_project.CHANNEL_NAMES.get(bit, bit)} cannot be read ({error})')
                self.changed.add(bit)
                continue
            if kind == "scalar":
                final = final[0][..., :1], final[1]  # like Painter's export of a user channel in color
            if kind == "data" and (np.abs(final[0] - final[0][..., :1]).max(-1) > TOLERANCE)[inside].any():
                self.colored.add(bit)
            old = self.old_blocks(final, joined, root, bit) if joined else None
            if old is not None:
                half_saved.append(spp_project.CHANNEL_NAMES.get(bit, str(bit)))
            if light and bit == 1 and blocked == [root.index(light)] and self.unlight(light, root, final):
                missing.pop((light["uid"], 1))
                continue
            position = max(blocked) + 1 if blocked else len(root)
            while (target := self.unblended(final, root[position:], bit)) is None:
                position += 1
            below = self.renderer.composite(root[:position], bit, None) or (np.zeros((1, 1, target[0].shape[-1])), np.zeros((1, 1)))
            below = stretched(below, size)

            # The normals are made of the slopes of the height
            tolerance = min(TOLERANCE, 200 * TOLERANCE / max(size)) if kind == "signed" else TOLERANCE

            def gaps(step):
                every = np.s_[::step, ::step]
                values, alpha, is_covered = (image[every] for image in target)
                gap = np.abs(encoded(values, kind) - encoded(normalized(below[0][every], kind), kind)).max(-1)
                is_covered = is_covered.copy()  # an old block is left to the layers
                for row, column in old or ():
                    is_covered[tuple(np.s_[at * BLOCK // step : (at + 1) * BLOCK // step] for at in (row, column))] = True
                found = ~is_covered & (alpha > 0) & ((gap > tolerance) | (np.abs(alpha - below[1][every]) > TOLERANCE))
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

        light = self.spp.is_current(self.material, 1) and self.light_layer(root, stack)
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

    def mesh_map_ids(self, name):
        self.baked = self.spp.baked_maps(self.material)
        return [painter_id for painter_id in self.baked if painter_id in MESH_MAPS]

    def map_size(self):
        """TextureCraft wants a single size."""
        return min(self.choices.mesh_map_size, max((max(self.baked[i].shape[:2]) for i in self.baked if i in MESH_MAPS), default=0))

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
    return (np.clip(values, 0, 1) * 65535 + 0.5).astype(np.uint16)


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
        fates = {
            action["uid"]: spp_masks.fate(action)
            for material in spp.materials
            for layer in spp_project.walk(material["stacks"][0]["stack"]["items"])
            for action in (layer["maskActions"] or {"items": []})["items"]
        }
        for effect in (effect for layer in details["layers"].values() for effect in layer["mask_effects"]):
            effect["fate"] = fates.get(effect["uid"], "pixels")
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
