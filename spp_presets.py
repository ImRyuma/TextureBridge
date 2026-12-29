"""Painter's brushes as brushes of TextureCraft, from a .sppr or from the strokes of a project, and its smart materials (.spsm) as .tcmat files.

A .tcbrush names the image of its alpha without holding it, and lists the channels it paints without their values. A Path effect holds the
whole brush with its values, so a hidden layer of paths brings both into a project: `path.edit` puts them on the Paint tool.
All of this was measured with texturecraft-cli 0.7.4.
"""

import copy
import json
import re
import tempfile
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import cached_property

import h5py
import imagecodecs
import numpy as np

import spp_brush
import spp_effects
import spp_offline
import spp_project
from sbsar2tc import save
from spp2tcraft import CHANNELS, FORMATS, UV_PROJECTION, Choices, ConversionError
from spp_file import MISSING_MAP, SceneReader, SppError, SppFile, read_document, reading

VARIANTS = 4  # brushes made of one with random numbers: enough to change by hand, few enough to choose from
USUAL_RADIUS = 1.2  # of the sphere around a mesh whose longest side goes from -1 to 1: 1 for a pole, 1.73 for a cube
FRAMED = 0.585  # size of a brush as high as the view, when the view shows the whole mesh
LARGEST = 0.25  # size of a brush, in diameters of the sphere around the mesh
FLOOR = 0.4  # opacity of the lowest places of a relief: with 0 the ground shows through the hairs of FurBrush, with more they lose their contrast
UNREPEATED = {"jitter_angle": 0.04, "jitter_position": 0.06, "jitter_size": 0.04}  # at least, for a brush that lost its variants
PATTERN = 0.02  # range of the heights of a material from which they are the shape of its brush
SHOWN_CHANNELS = ["BaseColor", "Metallic", "Roughness", "Normal", "Height"]
FALLOFF = np.linspace(0, 1, 201)
LAYER_NAME = "Painter brushes"
MOST = 8  # brushes of a texture set that are kept, those it uses most
SYMMETRY = {"enabled": True, "x": False, "y": False, "z": False, "radial": 0, "axis": 1, "offset": [0.0] * 3, "angle_span": 360.0}
CAMERA = {"target": [0.0] * 3, "yaw": 0.6, "pitch": 0.25, "distance": 4.5, "fov": 40.0, "scene_radius": 1.4, "ortho": False, "free": False, "orient": [0.0, 0.0, 0.0, 1.0]}


class PresetFile(SppFile):
    """A .sppr or .spsm: its substances and images are kept like those of a project."""

    def __init__(self, path):
        with reading("The preset"):
            self.file = h5py.File(path, "r")
            is_preset = isinstance(self.file.get("preset.bin"), h5py.Dataset)
        if not is_preset:
            self.file.close()
            raise SppError("this is not a Substance 3D Painter preset")

    @cached_property
    def preset(self):
        with reading("The preset"):
            return read_document(self.read("preset.bin"))

    document = {"materials": []}


# --- Brushes ----------------------------------------------------------------------------------


def seeded(source, seed):
    """A source with one of the random numbers that Painter gives it, and what else it gives left as it is in the file."""
    if source[""] != "DataSourceProcedural":
        return source
    # Older presets do not tell a material from an image
    source = {"mode": 1 if len(source["procedural"]["outputs"]) > 1 else 0, **copy.deepcopy(source)}
    source["strokeWires"] = source.get("strokeWires", 0) & spp_offline.PLAIN_WIRES
    for tweak in source["procedural"]["tweaks"]:
        if tweak["identifier"] == "$randomseed":
            tweak["value"] = seed
    return source


def is_random(source):
    return source[""] == "DataSourceProcedural" and bool(source.get("strokeWires", 0) & spp_offline.RANDOM_WIRE)


def drawn_alpha(renderer, source, seed):
    """(hardness of the round alpha of TextureCraft that is the same, or None, the image of the alpha)."""
    if source is None or source[""] == "DataSourceUniform":
        return None, np.full((8, 8), source["color"][0] if source else 1, np.float32)
    if source[""] == "DataSourceProcedural":
        name, tweaks = spp_project.substance_name(source["procedural"]), spp_project.tweaks(source["procedural"])
        if name in spp_brush.ALPHAS and tweaks.get("roundness", 1) == 1 and tuple(tweaks.get("size", (1, 1))) == (1, 1) and tweaks.get("shape", 5) == 5:
            y, x = (1 - (np.mgrid[:512, :512] + 0.5) / 256).astype(np.float32)
            falloff = spp_brush.ALPHAS[name](FALLOFF, tweaks["hardness"])
            gaps = [((spp_brush.ALPHAS["shape_v2"](FALLOFF, hardness) - falloff) ** 2 * FALLOFF).sum() for hardness in FALLOFF]
            return float(FALLOFF[np.argmin(gaps)]), spp_brush.ALPHAS[name](np.hypot(x, y), tweaks["hardness"])
    return None, renderer.brush_image(seeded(source, seed))


def resized(image, size):
    if image.shape == size:
        return image
    rows, columns = ((np.arange(length) + 0.5) / length for length in size)
    return spp_effects.bilinear(image[..., None].astype(np.float32), columns[None], rows[:, None], (False, False))[..., 0]


def streaks(image):
    """How much single hairs stand out along the stroke, where they repeat at each stamp."""
    middle = image[:, image.shape[1] // 4 : -(image.shape[1] // 4)]
    return float(np.std(middle.mean(0) - np.convolve(middle.mean(0), np.ones(31) / 31, "same"))) if image is not None else 0.0


def painted(renderer, sources, alpha, seed):
    """({channel: value}, the alpha with the shape that the material gives it, what is lost) for the colors of a brush. A material becomes one
    value for each channel. When it covers its whole square, its relief is what shows: that is then the shape of the brush."""
    values, lost, images, clear = {}, [], {}, None
    for source in sources:
        for bit, name in spp_project.CHANNEL_NAMES.items():
            known = CHANNELS.get(name.lower())
            if not known or not spp_brush.writes(source, bit):
                continue
            channel, _, kind = known
            if source[""] == "DataSourceUniform":
                values[channel] = [float(value) for value in (np.ones(3) * source["color"])]
            elif kind == "normal":
                lost.append(f"{channel}: the normals of an image")
            else:
                try:
                    images[channel], opacity = renderer.brush_color(seeded(source, seed), bit)
                    clear = clear if opacity is None else opacity
                except spp_offline.UNSUPPORTED as error:
                    lost.append(f"{channel}: {error}")
    if sources and not values and not images and alpha.min() == alpha.max():
        raise spp_brush.Unsupported(lost[0] if lost else "brush without shape")
    relief = None
    if clear is not None:
        size = tuple(np.maximum(alpha.shape, clear.shape))
        alpha = resized(alpha, size) * resized(clear, size)
    elif "Height" in images:
        lowest, highest = np.percentile(images["Height"], (1, 99))
        if highest - lowest > PATTERN:
            relief = np.clip((images["Height"][..., 0] - lowest) / (highest - lowest), 0, 1)
            size = tuple(np.maximum(alpha.shape, relief.shape))
            alpha = resized(alpha, size) * (FLOOR + (1 - FLOOR) * resized(relief, size))
    for channel, image in images.items():
        # The colors of what stands out most, as the ground lowers them where the brush is not opaque
        weights = resized(alpha if relief is None else relief > np.percentile(relief, 75), image.shape[:2])[..., None]
        values[channel] = [float(value) for value in np.ones(3) * ((image * weights).sum((0, 1)) / max(weights.sum(), 1e-9))]
    if relief is not None:
        values["Height"] = [float(highest - lowest) / (1 - FLOOR)] * 3  # the same relief, which starts from the surface and not from the deepest place of the material
    if images:
        lost.append("the changes of color inside a stamp: " + ", ".join(images))
    return values, alpha, relief is not None, lost


def settings(action, radius):
    """(the brush of TextureCraft with everything but its alpha, what is lost). radius: of the sphere around the mesh, whose longest side goes from -1 to 1."""
    brush, emitter, lost = action["brush"], action["brush"].get("stampsEmitter") or {}, []
    if brush[""] != "DataBrushStamp" or emitter.get("") not in ("DataEmitterStroke", "DataEmitterStroke3D"):
        raise spp_brush.Unsupported("particle or ribbon brush")
    # Older presets tell how much the pen changes, not what is left without it, and only what differs from the usual
    changed = {"Size": emitter.get("pressure2Size", 0), "Flow": emitter.get("pressure2Flow", emitter.get("pressure2Opacity", 0))}
    before = {f"pressure{name}Enabled": amount > 0 for name, amount in changed.items()} | {f"pressure{name}Minimum": 1 - amount for name, amount in changed.items()}
    emitter = {**before, "positionJitterBothAxes": 1, "positionJitterDistribution": 0, **emitter}
    brush = {"flow": brush.get("opacity"), "flowJitter": brush.get("opacityJitter"), **brush}
    share = {spp_brush.OBJECT: 1 / (4 * radius), spp_brush.TEXTURE: 1 / 4}.get(brush["brushSizeSpace"], FRAMED)
    shrink = 1 - brush["brushSizeJitter"] / 2  # TextureCraft makes stamps larger too
    size = brush["brushSize"] * share * shrink
    # Painter moves stamps in a circle, mostly close to its centre, by diameters of the brush; TextureCraft in a square, by radii: the same spread
    move = emitter["positionJitter"] * (6**0.5 if emitter["positionJitterDistribution"] == 1 else 2**0.5)
    limit = np.cos(np.pi * brush["cullingAngle"])
    for is_lost, text in (
        (size > LARGEST, f"its size, over the largest of TextureCraft by {size / LARGEST:.1f} times"),
        (emitter["pressureFlowEnabled"], "the pressure of the pen on the flow"),
        (emitter["positionJitter"] and not emitter["positionJitterBothAxes"], "stamps that only move across the stroke: they move both ways"),
        (move > 1, "stamps thrown further than the brush is wide"),
        (brush["alignment"] == spp_brush.UV, "stamps flat on the UV map: they follow the surface"),
        (brush["alignment"] == spp_brush.TANGENT_WRAP, "stamps that wrap around the surface: they are flat on it"),
        (action["sourceStencil"], "the stencil"),
    ):
        if is_lost:
            lost.append(text)
    return {
        "size": float(min(size, LARGEST)),
        "min_size": float(emitter["pressureSizeMinimum"]),
        "size_pressure": bool(emitter["pressureSizeEnabled"]),
        "flow": float(brush["flow"]),
        "opacity": float(action.get("opacity", 1)),
        "stamp_blending": "lighten" if action.get("stampBlendingMode") else "normal",
        "spacing": float(np.clip(emitter["spacing"], 0.01, 10)),
        "hardness": 1.0,
        "angle": float(-np.degrees(emitter["rotation"])),
        "follow_path": bool(emitter["followPath"]),
        "alignment": "Camera" if brush["alignment"] in (spp_brush.CAMERA, spp_brush.VIEW) else "Tangent",
        "angle_fade": [float(angle) for angle in np.degrees(np.arccos(np.clip([limit + 0.25, limit - 0.25], 0, 1)))],
        "lazy": 0.0,
        "jitter_size": float(brush["brushSizeJitter"] / (2 - brush["brushSizeJitter"])),
        "jitter_angle": float(min(emitter["rotationJitter"] / np.pi, 1)),
        "jitter_flow": float(brush["flowJitter"]),
        "jitter_position": float(min(move, 1)),
        "alpha": "Round",
        "alpha_image": None,
        "alpha_library": None,
        "alpha_params": {"size_x": 1.0, "size_y": 1.0, "rotation": 0.0, "roundness": 1.0, "contrast": 1.0, "invert": False},
        "backface_culling": bool(brush["cullingEnabled"]),
        "depth": 1.0,
        "symmetry": copy.deepcopy(SYMMETRY),
        "screen_space": brush["brushSizeSpace"] == spp_brush.VIEWPORT,
    }, lost


def brushes_of(action, renderer, name, radius=USUAL_RADIUS):
    """[{name, brush, values by channel, value in masks, image of the alpha or None}] for the brush of a stroke or of a preset, several when it
    has random numbers, and what is lost."""
    brush, lost = settings(action, radius)
    source = (action["sourceTransparent"] or [None])[0]
    sources = [found for found in action.get("sourceColor") or [] if found]
    random = any(is_random(found) for found in (source, *sources) if found)
    found = []
    for seed in range(VARIANTS if random else 1):
        hardness, alpha = drawn_alpha(renderer, source, seed)
        values, shape, is_relief, less = painted(renderer, sources, alpha, seed)
        one = {**brush, "hardness": 1.0 if hardness is None else hardness}
        if hardness is not None and shape is alpha:
            shape = None  # the round alpha of TextureCraft
        elif shape.shape[0] != shape.shape[1]:  # which TextureCraft does not stretch to the square of the stamp
            shape = resized(shape, (max(shape.shape),) * 2)
        if is_relief and one["flow"] == 1:
            one["stamp_blending"] = "lighten"  # as the last stamp hides the others in Painter, where a value over itself would fill the gaps
        mask = next((found["color"][0] for found in sources if found[""] == "DataSourceUniform" and spp_brush.writes(found, "mask")), 1.0)
        if found and (shape is None or np.array_equal(shape, found[0]["image"])):
            random = False
            break
        found.append({"brush": one, "values": values, "mask_value": float(mask), "image": shape})
        lost += [line for line in less if line not in lost]
    if random and len(found) > 1:
        for one in found:
            one["brush"] |= {name: max(one["brush"][name], least) for name, least in UNREPEATED.items()}
        found.sort(key=lambda one: streaks(one["image"]))
        lost.append(f"the change of variant at each stamp: {len(found)} brushes with one each")
    for number, one in enumerate(found, 1):
        one["name"] = f"{name} {number}" if len(found) > 1 else name
        if one["image"] is not None:
            one["brush"]["alpha_image"] = f"{safe(one['name'])}.png"
    return found, lost


def safe(name):
    """A name as TextureCraft gives it to an imported image."""
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name)


def png(image):
    return imagecodecs.png_encode(np.ascontiguousarray((np.clip(image, 0, 1) * 65535 + 0.5).astype(np.uint16)))


def images_of(brushes):
    return {f"resources/{one['brush']['alpha_image']}": png(one["image"]) for one in brushes if one["image"] is not None}


def brush_layer(brushes, new_id):
    """A hidden layer that holds brushes with their values, each as a Path effect."""
    layer_id, effects = new_id(), []
    for one in brushes:
        paint = {"brush": one["brush"], "camera": CAMERA, "enabled": list(one["values"]) or SHOWN_CHANNELS, "mask_value": one["mask_value"], "values": one["values"]}
        path = {"points": [[0.4, 0.5, 0.0], [0.6, 0.5, 0.0]], "uv": True, "closed": False, "fill": False, "viewport": [1280.0, 800.0], "paint": paint}
        effects.append({"id": new_id(), "name": one["name"], "visible": True, "kind": {"Path": [path]}, "blend": "Normal", "opacity": 1.0})
    return {"id": layer_id, "name": LAYER_NAME, "visible": False, "kind": "Paint", "channels": {}, "mask": None, "content_effects": effects}


def write_brushes(folder, brushes):
    """Write .tcbrush files and the images of their alphas in a folder, never over others: converted again, they are the same."""
    files = {}
    for one in brushes:
        preset = {"name": one["name"], "brush": one["brush"], "channels": list(one["values"]) or SHOWN_CHANNELS}
        files[f"{safe(one['name'])}.tcbrush"] = json.dumps(preset, indent=2, ensure_ascii=False).encode()
    files |= {name.split("/")[1]: data for name, data in images_of(brushes).items()}
    if taken := next((folder / name for name in files if (folder / name).exists() and (folder / name).read_bytes() != files[name]), None):
        raise ConversionError(f"{taken} already exists")
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (folder / name).write_bytes(data)


def convert_brushes(source, output, folder):
    """Write the brushes of a .sppr as a smart material, which brings them and the images of their alphas into a project at once, and as
    .tcbrush files in a folder. Returns the warnings."""
    if output.exists():
        raise ConversionError(f"{output} already exists")
    with PresetFile(source) as file:
        action = file.preset.get("preset")
        if not action or action[""] not in ("DataActionPaint", "DataActionEraser", "DataActionSmudge"):
            raise ConversionError("NOT_A_BRUSH")
        try:
            brushes, lost = brushes_of(action, spp_offline.Renderer(file), source.stem)
        except spp_offline.UNSUPPORTED as error:
            raise ConversionError(f"NOT_A_BRUSH: {error}") from error
    write_brushes(folder, brushes)
    kinds = {channel: kind for channel, _, kind in CHANNELS.values()}
    channels = [[channel, FORMATS[kinds[channel]]] for channel in dict.fromkeys(channel for one in brushes for channel in one["values"] or SHOWN_CHANNELS)]
    save(output, source.stem, 1024, channels, brush_layer(brushes, iter(range(1, 100)).__next__), images_of(brushes))
    return [f"the brushes lack: {'; '.join(lost)}"] if lost else []


# --- Brushes of a project ---------------------------------------------------------------------


def look_of(action):
    """What tells brushes apart in a project: their images and substances, not their settings, which change from stroke to stroke."""
    names = []
    for source in [*action["sourceTransparent"], *action.get("sourceColor", [])]:
        url = (source.get("bitmap") or {}).get("urlToBitmapRes") or (source.get("procedural") or {}).get("urlToSbsRes")
        name = url and url.partition("?")[0].split("/")[-1]
        if name and name not in spp_brush.ALPHAS:
            names.append(name)
    return tuple(dict.fromkeys(names))


def used_brushes(root):
    """{look: one stroke painted with it} for the layers of a texture set, those it uses most first."""
    counts, found = Counter(), {}
    for layer in spp_project.walk(root):
        for place in ("actions", "maskActions"):
            for group in (layer.get(place) or {"items": []})["items"]:
                for action in group["subStack"]["items"] if group[""] == "DataActionGroup" else ():
                    if action[""] == "DataActionPaint" and (look := look_of(action)):
                        counts[look] += 1
                        found[look] = action
    return {look: found[look] for look, _ in counts.most_common(MOST)}


class ProjectBrushes:
    """The brushes made of an image or a substance that a project was painted with, for its texture sets."""

    def __init__(self, converter):
        self.converter, self.made, self.names, self.written = converter, {}, set(), set()

    @cached_property
    def radius(self):
        try:
            corners = np.concatenate([mesh["positions"] for mesh in SceneReader(self.converter.spp.read("paint/scene.assbin")).meshes])
        except spp_offline.UNSUPPORTED:
            return USUAL_RADIUS
        return float(np.linalg.norm(np.ptp(corners, 0)) / 2)

    def make(self, look, action):
        name = first = look[-1]
        number = 2
        while name in self.names:
            name, number = f"{first} ({number})", number + 1
        self.names.add(name)
        try:
            return brushes_of(action, self.converter.renderer, name, self.radius)[0]
        except (*spp_offline.UNSUPPORTED, SppError, LookupError, ValueError):  # the layers are worth having without it
            return []

    def missing(self, root):
        names = [look[-1] for look in used_brushes(root) if not self.made[look]]
        return f" (without {', '.join(names)})" if names else ""

    def layer(self, used):
        """The hidden layer with the brushes of a texture set, or None."""
        found = []
        for look, action in used.items():
            if look not in self.made:
                self.converter.progress(f" {look[-1]}")
                self.made[look] = self.make(look, action)
            found += self.made[look]
        if not found:
            return None
        for name, data in images_of(found).items():
            if name not in self.written:
                self.written.add(name)
                self.converter.write(name, lambda data=data: data)
        return brush_layer(found, self.converter.new_id)


# --- Smart materials --------------------------------------------------------------------------


class MaterialFile(PresetFile):
    """A .spsm as a project of one texture set, without mesh nor finished textures."""

    def __init__(self, path, size):
        super().__init__(path)
        self.name, self.length = path.stem, size

    @cached_property
    def document(self):
        with reading("The preset"):
            root = self.preset["layerGroup"]
            self.used, self.strokes, bits = used_brushes([root]), 0, 0
            for layer in spp_project.walk([root]):
                for place in ("actions", "maskActions"):
                    for action in (layer.get(place) or {"items": []})["items"]:
                        if "uvScale" in action and action.get("addressing") == 1:  # presets of Painter before 2019
                            placed = {"scaleFactors": action["uvScale"], "rotation": action["uvRotation"], "translation": action["uvPosition"], "scaleMode": 0}
                            action |= {"uvTransformation": placed, "uvSamplingWrap": spp_effects.REPEAT}
                        if action[""] == "DataActionGroup":
                            self.strokes += len(action["subStack"]["items"])
                            action["subStack"]["items"] = action["subStack"]["items"] or [{"": "DataActionPaint", "enabled": 1}]  # what is empty is there to be painted
                        for source in action.get("sources") or () if place == "actions" else ():
                            bits |= source["channelTypes"] if source["channelTypes"] < 0xFFFFFFFF else 0
            shown = {name for name, (channel, _, _) in CHANNELS.items() if channel in SHOWN_CHANNELS}
            channels = [{"type": bit, "format": 1, "userName": ""} for bit, name in spp_project.CHANNEL_NAMES.items() if name.lower() in shown or bits & bit]
            material = {
                "uid": -1, "sceneMaterialName": self.name, "sceneMaterialUID": 0, "resolutionLog2": (int(np.log2(self.length)),) * 2, "useUVTiles": 0, "uvTiles": [],
                "normalMapBitmap": None, "additionalMaps": [], "stacks": [{"channels": channels, "stack": {"items": [root]}}],
            }  # fmt: skip
            return {"materials": [material], "normalMapSyscoord": 0}

    def read(self, name):
        if name == "paint/scene.assbin":
            raise spp_effects.Unsupported("depends on the model")
        return super().read(name)

    def mesh(self):
        return b"", [self.name]

    def image(self, url_or_sha, tile=None):
        if url_or_sha.startswith(MISSING_MAP):
            raise spp_effects.Unsupported("depends on the model")
        return super().image(url_or_sha, tile)


class MaterialRenderer(spp_offline.Renderer):
    """Gives noise for all paint, which was made for another model: what follows from it differs from one `trial` to the next."""

    trial = 0

    def strokes(self, group, below, bit, size, material):
        kind = "scalar" if bit == spp_offline.MASK else spp_effects.kind_of(bit, material)
        random = np.random.default_rng([self.trial, group["uid"], 0 if bit == spp_offline.MASK else bit])
        values, alpha = random.random((*size, 1), np.float32), random.random(size, np.float32)
        if kind in ("color", "normal"):
            values = np.repeat(values, 3, -1)  # gray: Painter and TextureCraft do not weigh colors alike in a mask
        return values if below is None else below[0] + (values - below[0]) * alpha[..., None], alpha if below is None else np.maximum(alpha, below[1])

    def mask(self, layer, end=None):
        """White where the model decides: the layer stays there, and its mask tells what it lacks."""
        try:
            return super().mask(layer, end)
        except (*spp_offline.UNSUPPORTED, LookupError, ValueError):
            return np.ones((1, 1), np.float32)

    def mesh_mask(self, material, size):
        return np.ones((*size, 1), np.float32)


class MaterialConverter(spp_offline.OfflineConverter):
    PLACE = "stays empty and hidden, in its place"

    def is_saved(self, bit):
        return True  # nothing to compare with, and nothing to say about it

    def recover(self, root, stack, missing):
        pass

    def correct(self, material, root, stack, missing):
        self.changed, self.colored = set(stack["bits"]), set()
        return {}

    def live_content(self, source, layer, channels, images, recolored):
        return [] if self.shows_anchor(source["uid"], layer, channels, images) else super().live_content(source, layer, channels, images, recolored)

    def shows_anchor(self, uid, layer, channels, images):
        """Make a layer that is only a fill with an anchor point live, whether or not something is painted there yet."""
        actions = (self.renderer.layers[uid].get("actions") or {"items": []})["items"]
        if len(actions) != 1 or actions[0][""] != "DataActionFill" or {source[""] for source in actions[0]["sources"]} != {"DataSourceReference"}:
            return False
        sources = {}
        for painter_id in images:
            bit = spp_offline.bit_of(painter_id)
            source = next(source for source in actions[0]["sources"] if source["channelTypes"] & bit)
            read, levels = CHANNELS.get(spp_project.CHANNEL_NAMES[spp_effects.anchored_channel(source, bit)].lower()), spp_project.levels_of(source["levels"])
            anchor = self.anchors.get(source["reference"]["source"])
            if not anchor or not read or read[2] != channels[painter_id][2] or levels != {"input_min": 0, "input_max": 1, "gamma": 1, "output_min": 0, "output_max": 1, "clamp": levels["clamp"]}:
                return False
            sources[channels[painter_id][0]] = {"Anchor": {"anchor": anchor, "channel": read[0]}}
        if not sources:
            return False
        if any(coverage.min() < 65535 for _, coverage in images.values()):  # shortcut: paint is told from nothing by its color, black paint does not show; use its opacity if anchors get one
            mask = layer["mask"] or {"enabled": True, "background": "White", "effects": []}
            shown = {"Fill": {"source": {"Anchor": {"anchor": anchor, "channel": "BaseColor"}}, "projection": UV_PROJECTION}}
            levels = {"Levels": {"in_low": 0.0, "in_high": 0.5, "gamma": 1.0, "out_low": 0.0, "out_high": 1.0}}
            layer["mask"] = {**mask, "effects": [self.effect("Where there is paint", shown), self.effect("Opacity of the paint", levels), *mask["effects"]]}
        layer["kind"] = {"Fill": {"sources": sources, "projection": UV_PROJECTION}}
        return True

    def detail_layer(self, *_):
        pass

    def brush_layer(self, name):
        pass  # it goes in the folder of the material

    def default_roughness(self):
        return None


def converted(source, size, trial, progress):
    """(what the converter has, the parts of the project it writes, the hidden layer with its brushes) for a .spsm."""
    with tempfile.TemporaryFile() as temporary, MaterialFile(source, size) as file:
        if "layerGroup" not in file.preset:
            raise ConversionError("NOT_A_MATERIAL")
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_STORED) as archive, ThreadPoolExecutor(1) as pool:
            renderer = MaterialRenderer(file)
            renderer.trial = trial
            converter = MaterialConverter(file, renderer, archive, pool, Choices(), progress)
            converter.convert(spp_project.read_project(file), source.stem)
            brushes = None if trial else ProjectBrushes(converter).layer(file.used)
            converter.finish_writes()
        with zipfile.ZipFile(temporary) as archive:
            return converter, {name: archive.read(name) for name in archive.namelist()}, brushes


def convert_material(source, output, size=2048, progress=print):
    """Write a .spsm as a .tcmat, whose paint layers are empty; returns the warnings.

    TextureCraft gives other numbers to the anchor points of a smart material that it loads, and leaves what reads them as it is, its own
    materials included. Only a project keeps them: then the material is also written as one, on a square, for a mesh to be imported in.
    """
    project_file = output.with_suffix(".tcraft")
    if taken := next((path for path in (output, project_file) if path.exists()), None):
        raise ConversionError(f"{taken} already exists")
    converter, entries, brushes = converted(source, size, 0, progress)
    others = converted(source, size, 1, lambda _: None)[1] if converter.spp.strokes else entries
    entries = {name: data for name, data in entries.items() if name.startswith("resources/") and brushes or others.get(name) == data or name == "project.json"}
    project = json.loads(entries.pop("project.json"))
    entries.pop("mesh.glb", None)
    layers = {int(key): layer for key, layer in project["layers"].items()}
    root = project["texture_sets"][0]["stack"][-1]
    masks = [layer["mask"]["effects"] for layer in layers.values() if layer.get("mask")]
    for effect in (effect for effects in masks for effect in effects if effect["name"].endswith("(TextureCraft)")):
        effect["visible"] = True  # there are no pixels of Painter to show instead, and it reads the mesh maps of any model
    if brushes and "Group" in layers[root]["kind"]:
        layers[brushes["id"]] = brushes
        layers[root]["kind"]["Group"]["children"].insert(0, brushes["id"])
    channels, warnings = project["texture_sets"][0]["channels"], [line.replace("masks without the actions that could not be computed", "masks stay without") for line in converter.warnings if "generators kept as pixels" not in line]
    if converter.twins:
        warnings.append(f"{converter.twins} mask generators became the nearest ones of TextureCraft, which read the mesh maps of your model")
    save(output, source.stem, size, channels, layers, entries, root)
    if converter.spp.strokes:
        warnings.append(f"{converter.spp.strokes} brush strokes left out: they were painted on another model, the paint layers are empty")
    if '"Anchor": {' in json.dumps(layers):
        save(project_file, source.stem, size, channels, layers, entries, root, "builtin:plane")
        warnings.append(f"anchor points only work in {project_file.name}: open it and reimport your mesh in it, or choose them again in the smart material")
    return warnings
