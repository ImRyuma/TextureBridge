"""Converts an .spp without Painter.

The file holds the finished channels, and every layer as a recipe. The layers that can be computed from their recipe
stay layers. What the others add is worked out from the finished channels and kept in one layer above them.
"""

import json
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import spp_brush
import spp_effects
import spp_project
from spp2tcraft import CHANNELS, DEFAULTS, MESH_MAPS, ConversionError, Converter, Choices, blend_mode, encode_mesh_map, is_light_map, srgb_to_linear
from spp_file import SceneReader, SppError, SppFile
from spp_stack import is_supported, linear_to_srgb, over

UNSUPPORTED = (spp_brush.Unsupported, spp_effects.Unsupported)
MASK = "mask"
TOLERANCE = 3 / 255  # a pixel of the computed stack further than this from Painter's is corrected
COLOR_FORMATS = (0, 2, 4, 6, 8)  # of a channel in the document
KEPT_SIZE = 1 << 30
RESULT_UID = -1  # below: the layers added by `correct`
RESULT_NAME = "Painter result"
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


def kind_of(bit):
    return "scalar" if bit == MASK else CHANNELS.get(spp_project.CHANNEL_NAMES.get(bit, "").lower(), (0, 0, "scalar"))[2]


TO_LINEAR = srgb_to_linear(np.arange(65536) / 65535).astype(np.float32)


def decoded(values, kind):
    """Blending happens in linear light."""
    return TO_LINEAR[as_u16(values)] if kind == "color" else values


def encoded(values, kind):
    return linear_to_srgb(values).astype(np.float32) if kind == "color" else values


def shrunk(image):
    """An image (values, alpha) of a single color as one pixel, which numpy stretches where needed: most layers are."""
    if image is None or image[1].shape == (1, 1):
        return image
    values, alpha = image
    is_uniform = all((part[::64, ::64] == part[0, 0]).all() and (part == part[0, 0]).all() for part in (values, alpha))
    return (values[:1, :1], alpha[:1, :1]) if is_uniform else image


def parts_of(image):
    return image if isinstance(image, tuple) else () if image is None else (image,)


def shorten(images):
    """Forget the oldest images of a dict beyond KEPT_SIZE bytes, except the last one."""
    size = sum(part.nbytes for image in images.values() for part in parts_of(image))
    while len(images) > 1 and size > KEPT_SIZE:
        size -= sum(part.nbytes for part in parts_of(images.pop(next(iter(images)))))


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
        self.surface = None, None, None  # what the strokes are cast on and the padding, for the last texture set
        self.painted = {}  # paint groups of the last texture set
        self.kept = {}  # the last computed images, by what they depend on: many take seconds and are used several times
        for material in spp.materials:
            for layer in spp_project.walk(material["stacks"][0]["stack"]["items"]):
                self.layers[layer["uid"]], self.materials[layer["uid"]] = layer, material
                for place in ("actions", "maskActions"):
                    for action in (layer.get(place) or {"items": []})["items"]:
                        if action[""] == "DataActionAnchor":
                            self.anchors[action["uid"]] = layer, place

    def size(self, material):
        width, height = (1 << size for size in material["resolutionLog2"])
        return height, width

    def is_visible(self, node):
        return bool(node.get("enabled", True)) and node["uid"] not in self.hidden

    def is_shown(self, layer, bit):
        mode, opacity = spp_project.blending(bit, layer["perChannelBlending"])
        return self.is_visible(layer) and mode != "Disable" and opacity > 0 and (layer["uid"], bit) not in self.left_out

    def keep(self, key, compute, depends_on_layers=True):
        if depends_on_layers:
            key = (*key, frozenset(self.hidden), len(self.left_out))
        if key not in self.kept:
            value = compute()
            self.kept[key] = value
            shorten(self.kept)
        return self.kept[key]

    def mask(self, layer):
        def compute():
            initial = np.full((1, 1, 1), layer["maskInitial"], np.float32), np.ones((1, 1), np.float32)
            values, alpha = self.actions(layer, layer["maskActions"]["items"], MASK, initial)
            return np.clip(values[..., 0] * alpha, 0, 1)

        return self.keep(("mask", layer["uid"]), compute)

    def alpha(self, layer):
        return self.mask(layer) if layer["maskActions"] is not None and layer["maskEnabled"] else None

    def content(self, layer, bit):
        """What a layer shows by itself in a channel, without its mask, or None for nothing."""
        return self.keep(("content", layer["uid"], bit), lambda: shrunk(self.compute_content(layer, bit)))

    def compute_content(self, layer, bit):
        kind = kind_of(bit)
        channel = next(c for c in self.materials[layer["uid"]]["stacks"][0]["channels"] if c["type"] == bit)
        if kind == "scalar" and channel["format"] in COLOR_FORMATS and not spp_project.is_folder(layer):
            raise spp_effects.Unsupported("user channel in color")
        if layer[""] == "DataLayerInstance":
            model = self.layers[layer["model"]]
            if self.materials[layer["uid"]] is not self.materials[model["uid"]]:
                raise spp_effects.Unsupported("instance of another texture set")
            if spp_project.blending(bit, layer["perChannelBlending"])[0] != "Passthrough":
                return self.content(model, bit)
            below = self.below(layer, bit)
            found = self.composite([model], bit, below)
            return found and (encoded(found[0], kind), found[1])
        if spp_project.is_folder(layer):
            found = self.composite(layer["subStack"]["items"], bit, None)
            return found and (encoded(found[0], kind), found[1])
        below = None
        if spp_project.blending(bit, layer["perChannelBlending"])[0] == "Passthrough":
            found = self.below(layer, bit)
            below = found and (encoded(found[0], kind), found[1])
        return self.actions(layer, layer["actions"]["items"], bit, below)

    def actions(self, layer, items, bit, state):
        """Apply fills, paint, filters... in order over `state`."""
        material = self.materials[layer["uid"]]
        size, kind = self.size(material), kind_of(bit)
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
                drawn = self.fill(action, sources[0], bit, size) if sources else None
            else:
                if state is not None:
                    state = spp_effects.apply_filter(action, stretched(state, size), bit, self.spp, material, lambda what, which: self.read(layer, what, which))
                continue
            if drawn is None:
                continue
            if position == 0 or state is None or mode == "Passthrough":
                state = drawn if state is None or name == "DataActionGroup" and mode == "Passthrough" else self.over(state, drawn, "Normal", 1.0, kind)
            else:
                state = self.over(state, drawn, blend_mode(mode), opacity, kind)
        return state

    def over(self, below, drawn, mode, opacity, kind):
        if not is_supported(mode, kind):
            raise spp_effects.Unsupported(f"{mode} blend mode")
        values, alpha = over((decoded(below[0], kind), below[1]), decoded(drawn[0], kind), drawn[1] * opacity, mode, kind)
        return encoded(values, kind), alpha

    def anchor(self, source):
        """The layer an anchor point is on, and where in it."""
        uid = source["reference"]["source"]
        if uid not in self.anchors:
            raise spp_effects.Unsupported("missing anchor point")
        return self.anchors[uid]

    def read(self, layer, what, which):
        """What a filter reads besides the image it changes, see spp_effects.apply_filter."""
        if what == "anchor":
            anchored, place = self.anchor(which)
            bindings = which["reference"]["bindings"]
            channel = bindings[0]["source"] if bindings else 1
            found = (self.mask(anchored)[..., None], np.ones((1, 1), np.float32)) if place == "maskActions" else self.content(anchored, channel)
        elif what == "layer":
            found = self.content(layer, which)
        else:
            found = self.below(layer, which)
            found = found and (encoded(found[0], kind_of(which)), found[1])
        if found is None:
            raise spp_effects.Unsupported("reads an empty channel")
        return stretched(found, self.size(self.materials[(layer or anchored)["uid"]]))

    def paint(self, group, below, bit, size, material):
        # Strokes over a plain color, as in most masks, give the same whatever is hidden
        plain_below = "nothing" if below is None else (*below[0].ravel(), *below[1].ravel()) if below[1].shape == (1, 1) else None
        key = "paint", group["uid"], bit, plain_below
        if key in self.painted:
            return self.painted[key]
        strokes = group["items"]
        spp_brush.check_actions(strokes)  # before the slow part
        if self.surface[0] != (material["uid"], size):
            self.painted.clear()
            scene = SceneReader(self.spp.read("paint/scene.assbin"))
            index = [uid for _, uid in scene.materials].index(material["sceneMaterialUID"])
            surface = spp_brush.Surface(scene.meshes, index, size)
            self.surface = (material["uid"], size), surface, padding_source(surface.pixels, size)
        _, surface, padding = self.surface
        values, alpha = spp_brush.render_paint(strokes, size, below and {bit: stretched(below, size)}, surface, [bit])[bit]
        drawn = values.reshape(-1, values.shape[-1])[padding].reshape(values.shape), alpha.reshape(-1)[padding].reshape(size)
        if plain_below is not None:
            self.painted[key] = drawn
            shorten(self.painted)
        return drawn

    def fill(self, action, source, bit, size):
        if source[""] == "DataSourceReference":
            if bit == MASK:
                return spp_effects.referenced(source, self.read(None, "anchor", source), bit)
            if any(binding["source"] != bit for binding in source["reference"]["bindings"]):
                raise spp_effects.Unsupported("anchor point of another channel")
            layer, place = self.anchor(source)
            limits = [value for key, value in sorted(source["levels"].items()) if isinstance(value, tuple)]
            if place == "maskActions" or source["alphaMatte"] or source["opacity"] != 1 or limits != [(1, 1, 1), (1, 1, 1), (0, 0, 0), (1, 1, 1), (0, 0, 0)]:
                raise spp_effects.Unsupported("anchor point option")
            return self.content(layer, bit)
        return self.keep(("fill", source["uid"], bit), lambda: shrunk(spp_effects.fill_source({**source, "action": action}, bit, size, self.spp)), False)

    def below(self, layer, bit):
        """The stack under a layer."""
        material = self.materials[layer["uid"]]
        return self.composite(material["stacks"][0]["stack"]["items"], bit, None, layer["uid"])

    def composite(self, layers, bit, state, until=None):
        """Blend `layers` (bottom to top) over `state`; values are linear. Stops under the layer `until`."""
        kind = kind_of(bit)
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
            else:
                drawn = self.content(layer, bit)
                drawn = drawn and (decoded(drawn[0], kind), drawn[1])
            if drawn is None:
                continue
            alpha = self.alpha(layer)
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


def islands(glb, material, size):
    """Where the UV triangles of a material (its index in the mesh) are, as a boolean image."""
    length = int.from_bytes(glb[12:16], "little")
    gltf, binary = json.loads(glb[20 : 20 + length]), memoryview(glb)[28 + length :]

    def accessor(index):
        found = gltf["accessors"][index]
        view = gltf["bufferViews"][found["bufferView"]]
        kind = np.dtype({5126: "<f4", 5125: "<u4", 5123: "<u2"}[found["componentType"]])
        width = {"SCALAR": 1, "VEC2": 2}[found["type"]]
        start = view.get("byteOffset", 0) + found.get("byteOffset", 0)
        return np.ndarray((found["count"], width), kind, binary, start, (view.get("byteStride") or kind.itemsize * width, kind.itemsize))

    height, width = size
    edges = np.zeros((height, width + 1), np.int32)  # +1 where a span starts, -1 after its end
    for primitive in (p for mesh in gltf["meshes"] for p in mesh["primitives"] if p["material"] == material):
        uv = accessor(primitive["attributes"]["TEXCOORD_0"]) * np.array([width, height], np.float32) - 0.5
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
        start, end = np.ceil(left).clip(0, width), (np.floor(right) + 1).clip(0, width)
        is_filled = end > start
        np.add.at(edges, (row[is_filled], start[is_filled].astype(int)), 1)
        np.add.at(edges, (row[is_filled], end[is_filled].astype(int)), -1)
    return edges.cumsum(1)[:, :-1] > 0


def padding_source(inside, size):
    """For each pixel the index of a near one among `inside`: paint has to go on around the UV islands, or seams show."""
    source = np.full(size, -1, np.int32)
    source.reshape(-1)[inside] = inside
    for _ in range(8):  # exact near the islands
        for axis in (0, 1):
            for step in (1, -1):
                source = np.where(source < 0, np.roll(source, step, axis), source)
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
        self.corrections = {}  # (uid of the added layer, channel) -> (values, alpha)
        self.lit = {}  # uid of a lighting layer -> (lit, unlit) base colors
        self.glb, self.mesh_materials = spp.mesh()

    def show(self, uid, visible):
        (self.renderer.hidden.discard if visible else self.renderer.hidden.add)(uid)

    def as_opengl(self, values, kind):
        return values  # SppFile and Renderer already give OpenGL normals

    def mesh(self):
        return self.glb, self.mesh_materials

    def has_paint(self, uid):
        first = self.renderer.layers[uid]["actions"]["items"][0]
        return first[""] != "DataActionGroup" or bool(first["subStack"]["items"])

    def export(self, uid, channel, kind, bits=None):
        bit = MASK if channel == MASK else bit_of(channel)
        if uid in self.lit and channel == "basecolor":
            is_lit = not self.renderer.hidden & {effect["uid"] for effect in self.details[str(uid)]["content_effects"]}
            found = self.lit[uid][0 if is_lit else 1]
        elif isinstance(uid, str):
            found = self.renderer.composite(self.stacks[uid], bit, None)
            found = found and (encoded(found[0], kind_of(bit)), found[1])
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
        if kind == "signed":
            values = values * 0.5 + 0.5
        return stretched((as_u16(values), as_u16(alpha)), self.renderer.size(self.material))

    def prepare(self, material):
        """Leave out what cannot be computed and add what makes up for it."""
        self.material = next(m for m in self.spp.materials if m["sceneMaterialName"] == material["name"])
        if self.material["useUVTiles"]:
            return
        stack, root = material["stacks"][0], self.material["stacks"][0]["stack"]["items"]
        self.stacks[material["name"]] = root
        self.renderer.hidden |= self.choices.skipped_layers
        missing = self.find_missing(root, stack)
        self.renderer.left_out |= missing.keys()
        added = self.correct(material, root, stack, missing)
        if missing and not any(self.spp.is_current(self.material, bit) for bit in stack["bits"]):
            self.warnings.append(f'"{material["name"]}": the file has no finished textures, save it again in Painter')
        names = dict(zip(stack["bits"], stack["channels"]))
        lost = {}
        for (uid, bit), reason in missing.items():
            mode = self.modes[str(uid)][names[bit]]
            if self.renderer.layers[uid]["enabled"] and mode["mode"] != "Disable":
                lost.setdefault(uid, reason)
            mode["mode"] = "Disable"
        if lost:
            described = "; ".join(f'{self.renderer.layers[uid]["label"]} ({reason})' for uid, reason in lost.items())
            self.warnings.append(f'"{material["name"]}": could not be computed without Painter and is only in "{RESULT_NAME}": {described}')
        gone = {uid for uid, _ in missing if all((uid, bit) in missing or self.modes[str(uid)][names[bit]]["mode"] == "Disable" for bit in names)}

        for uid in gone:
            for effect in self.details[str(uid)]["content_effects"] + self.details[str(uid)]["mask_effects"]:
                self.results[effect["uid"]] = None  # merged with their layer, there is nothing to say about them

        def without_gone(layers):
            kept = [layer for layer in layers if layer["uid"] not in gone]
            return [{**layer, "layers": without_gone(layer["layers"])} if "layers" in layer else layer for layer in kept]

        layers = []
        for position in range(len(root) + 1):
            if position in added:
                layers.append(self.result_layer(added[position], stack))
            if position < len(root):
                layers += without_gone([stack["layers"][position]])
        stack["layers"] = layers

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
        added = {}
        size = self.renderer.size(self.material)
        inside = islands(self.glb, self.mesh_materials.index(material["name"]), size)
        light = self.light_layer(root, stack)
        for bit in stack["bits"]:
            kind = kind_of(bit)
            blocked = [
                position
                for position, layer in enumerate(root)
                if any((found["uid"], bit) in missing and found["enabled"] for found in spp_project.walk([layer]))
                and spp_project.blending(bit, layer["perChannelBlending"])[0] != "Disable"
            ]
            if light and bit != 1 and root.index(light) in blocked:
                blocked.remove(root.index(light))
            if not self.spp.is_current(self.material, bit):
                continue
            try:
                final = resized(self.spp.cached(self.material, bits={bit})[bit], size)
            except (SppError, KeyError) as error:
                self.warnings.append(f'"{material["name"]}": the finished {spp_project.CHANNEL_NAMES.get(bit, bit)} cannot be read ({error})')
                continue
            if kind == "scalar":
                final = final[0][..., :1], final[1]  # like Painter's export of a user channel in color
            if light and bit == 1 and blocked == [root.index(light)] and self.unlight(light, root, final):
                missing.pop((light["uid"], 1))
                continue
            position = max(blocked) + 1 if blocked else len(root)
            while (target := self.unblended(final, root[position:], bit)) is None:
                position += 1
            below = self.renderer.composite(root[:position], bit, None) or (np.zeros((1, 1, target[0].shape[-1])), np.zeros((1, 1)))
            below = stretched(below, size)

            def gaps(step):
                every = np.s_[::step, ::step]
                values, alpha, is_covered = (image[every] for image in target)
                gap = np.abs(encoded(values, kind) - encoded(below[0][every], kind)).max(-1)
                found = ~is_covered & (alpha > 0) & ((gap > TOLERANCE) | (np.abs(alpha - below[1][every]) > TOLERANCE))
                return found if blocked else found & inside[every]

            if not blocked and gaps(4).sum() <= inside[::4, ::4].sum() * 0.0005:
                continue
            differs, (values, alpha, _) = gaps(1), target
            if differs.any():
                added.setdefault(position, {})[bit] = encoded(values, kind), np.where(differs, alpha, 0)
        return added

    def unblended(self, final, above, bit):
        """The stack under the layers `above`, whose blending gave `final`: linear values, alpha and where they hide it.

        None when a layer cannot be undone.
        """
        kind = kind_of(bit)
        values, alpha = decoded(final[0], kind), final[1]
        is_covered = np.zeros(alpha.shape, bool)
        for layer in reversed(above):
            mode, opacity = spp_project.blending(bit, layer["perChannelBlending"])
            if not self.renderer.is_shown(layer, bit):
                continue
            if mode == "Passthrough":
                if not spp_project.is_folder(layer) or self.renderer.composite(layer["subStack"]["items"], bit, None):
                    return None
                continue
            drawn = self.renderer.content(layer, bit)
            if drawn is None or not drawn[1].any():
                continue
            mask = self.renderer.alpha(layer)
            amount = (drawn[1] * opacity * (1 if mask is None else mask))[..., None]
            layer_values = decoded(drawn[0], kind)
            if mode in ("Normal", "Replace"):
                values = np.where(amount < 0.98, (values - amount * layer_values) / np.maximum(1 - amount, 0.02), 0)
                is_covered |= amount[..., 0] >= 0.98
            elif mode == "Linear dodge" and kind == "signed":
                values = values - amount * layer_values
            else:
                return None
        low = -1 if kind == "signed" else 0
        return np.clip(values, low, 1), alpha, is_covered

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
        """{(uid, channel bit): reason} of what cannot be computed."""
        missing = {}
        for layer in spp_project.walk(root):
            uid = layer["uid"]
            if uid in self.choices.skipped_layers:
                continue
            self.progress(f" {layer['label']}")
            modes = {bit: spp_project.blending(bit, layer["perChannelBlending"])[0] for bit in stack["bits"]}
            try:
                if layer["enabledMeshList"] or not layer["enabledMeshDefault"]:
                    raise spp_effects.Unsupported("geometry mask")
                if layer["maskActions"] is not None:
                    self.renderer.mask(layer)
            except Exception as error:  # a project can hold anything: what fails is made up for, and reported
                missing |= {(uid, bit): reason_of(error) for bit in modes}
                continue
            for bit, mode in modes.items():
                try:
                    if mode == "Passthrough":
                        if not spp_project.is_folder(layer) and any(channel == bit for _, channel in missing):
                            raise spp_effects.Unsupported("reads the layers below")
                    elif mode != "Disable" and not is_supported(blend_mode(mode), kind_of(bit)):
                        raise spp_effects.Unsupported(f"{mode} blending")
                    if mode != "Disable" and not spp_project.is_folder(layer):
                        self.renderer.content(layer, bit)
                except Exception as error:
                    missing[uid, bit] = reason_of(error)
        return missing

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
                values = encoded(decoded(values, kind) * alpha[..., None] + default * (1 - alpha[..., None]), kind)
            else:
                values = np.broadcast_to(encoded(default, kind), (size, size, len(default)))
            return as_u16(values * 0.5 + 0.5 if kind == "signed" else values)

        return read

    def mesh_map_ids(self, name):
        self.baked = self.spp.baked_maps(self.material)
        return [painter_id for painter_id in self.baked if painter_id in MESH_MAPS]

    def mesh_maps(self, name, index, width, height):
        if not self.choices.mesh_maps:
            return []
        found = []
        ids = self.mesh_map_ids(name)
        # TextureCraft wants a single size
        size = min(self.choices.mesh_map_size, max((max(self.baked[i].shape[:2]) for i in ids), default=0))
        for painter_id in ids:
            map_name, file_id, comps = MESH_MAPS[painter_id]
            image = self.baked[painter_id]
            image = averaged(image, max(1, max(image.shape[:2]) // size))
            if max(image.shape[:2]) < size:
                y, x = np.mgrid[0 : image.shape[0] * size // max(image.shape[:2]), 0 : image.shape[1] * size // max(image.shape[:2])] + 0.5
                image = spp_effects.bilinear(image, x / x.shape[1], y / y.shape[0], (False, False)).astype(np.uint16)
            self.write(f"baked/{index}_{file_id}.bin", encode_mesh_map, image, comps)
            found.append(map_name)
        return found


def as_u16(values):
    return (np.clip(values, 0, 1) * 65535 + 0.5).astype(np.uint16)


def averaged(image, step):
    height, width = (length // step * step for length in image.shape[:2])
    blocks = image[:height, :width].reshape(height // step, step, width // step, step, -1)
    return blocks.mean((1, 3)).astype(image.dtype) if step > 1 else image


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
        return spp_project.read_project(spp)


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
