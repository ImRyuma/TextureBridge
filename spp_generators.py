"""Computes the masks of Painter's generators that only combine the mesh maps and a texture, in numpy.

The formulas are those of the graphs in the substances. The ones with noises of their own are not here, and small details
taken from a normal or height map raise Unsupported. Images are HxWxC from 0 to 1, top row first, see VERIFIED.
"""

import numpy as np

import spp_project
from spp_effects import NO_REPEAT, Unsupported, bilinear, blurred, box_reduced, contrast_luminosity, gray_of, nearness, placed, scan, settings_of, unit


def to_size(image, size):
    """A mesh map at the size of the texture set."""
    for axis, length in enumerate(size):
        if image.shape[axis] > length:
            image = box_reduced(image, axis, length)
    return placed(image, size, wrap=NO_REPEAT)[0]


def softened(x, intensity):
    if intensity and x.shape[0] != x.shape[1]:
        raise Unsupported("blur of a texture set that is not square")
    return blurred(x, intensity, True)


def inverted(x, is_inverted):
    return 1 - x if is_inverted else x


def balanced(x, middle):
    """Substance's levels with only the middle moved."""
    power = 1 + 16 * abs(middle - 0.5)
    return x ** (power if middle > 0.5 else 1 / power)


def overlaid(under, over):
    return np.where(under < 0.5, 2 * under * over, 1 - 2 * (1 - under) * (1 - over))


def soft_light(under, over):
    return np.where(over < 0.5, under - (1 - 2 * over) * under * (1 - under), under + (2 * over - 1) * (np.sqrt(under) - under))


# In the order of the lists of the generators
OVERLAY = 7
BLENDS = (
    lambda under, over: over,
    lambda under, over: under + over,
    lambda under, over: under - over,
    lambda under, over: under * over,
    lambda under, over: under + 2 * over - 1,
    np.maximum,
    np.minimum,
    overlaid,
    lambda under, over: under + over - under * over,
    soft_light,
    lambda under, over: over,
)


def blend(under, over, mode, opacity):
    if not 0 <= mode < len(BLENDS):
        raise Unsupported("generator blending mode")
    return unit(under + (BLENDS[mode](under, over) - under) * opacity)


def light(p, maps):
    """The normals and the positions seen from a direction."""
    across, up = np.pi * (2 * p["Horizontal_Angle"] + 0.5), np.pi * (2 * p["Vertical_Angle"] - 1)
    direction = np.float32([np.cos(up) * np.sin(across), -np.sin(up), np.cos(up) * np.cos(across)])

    def facing(image):
        return unit(image @ direction[:, None] + (1 - direction.sum()) / 2)

    fade, glossiness = p["light_attenuation"], p["Highlight_Glossiness"]
    low, high = unit(1 - min(fade + 0.475, 2 * fade)), unit(min(1.475 - fade, 2 - 2 * fade))
    attenuation = unit(low + facing(maps("position")) * (high - low))
    top = 1 + (glossiness - 1) * p["Highlight_Level"]
    lit = unit((facing(maps("world_space_normals")) - glossiness) / max(top - glossiness, 1e-5))
    return inverted(lit, p["invert"]) * attenuation


# Detail of the curvature -> blurs in a row, as (radius, low and high level after it)
DETAILS = {
    "sharp": (),
    "fine": ((0.37, 0.3),),
    "soft": ((0.82, 0.4),),
    "medium": ((1.2, None), (1.2, 0.452)),
    "big": ((2.5, None), (2.5, 0.479)),
    "large": ((5, 0.479), (5.1, 0.25)),
    "huge": ((5, 0.479), (5.1, 0.25), (9, None), (9, 0.27)),
}
EDGES, CAVITIES, DUAL, UNPROCESSED = range(1, 5)


def curvature(p, maps):
    source, mode = maps("curvature"), p["curvature_mode"]
    x = np.float32(128 / 255)
    for name in DETAILS:
        if not p[f"curvature_{name}"]:
            continue
        x = blend(x, maps.detail(source, name), OVERLAY, p[f"curvature_{name}"])
    if np.ndim(x) == 0:
        x = np.full_like(source, x)
    if mode not in (EDGES, CAVITIES, DUAL, UNPROCESSED):
        raise Unsupported("curvature mode")
    if mode != UNPROCESSED:
        x = {EDGES: unit(2 * x - 1), CAVITIES: unit(1 - 2 * x), DUAL: abs(2 * x - 1)}[mode]
    return inverted(brightened(x, p, "curvature"), p["curvature_invert"])


def brightened(x, p, name):
    return contrast_luminosity(x, {"Contrast": p[f"{name}_contrast"], "Luminosity": p[f"{name}_brightness"]})


def occlusion(p, maps):
    return inverted(scan(maps.softened(maps("ambient_occlusion"), p["ao_blur"]), p["ao_balance"], p["ao_contrast"]), p["ao_invert"])


def directions(p, maps, name, prefix):
    """The components of a position or of a direction blended together."""
    image = maps(name)
    x = np.zeros_like(image[..., :1])
    for component, direction in ((1, "topbottom"), (0, "rightleft"), (2, "frontback")):
        given = {what: p[f"{prefix}_direction_{direction}_{what}"] for what in ("invert", "blendmode", "opacity")}
        x = blend(x, inverted(image[..., component : component + 1], given["invert"]), given["blendmode"], given["opacity"])
    return balanced(x, p[f"{prefix}_balance"])


def position(p, maps):
    return inverted(brightened(directions(p, maps, "position", "position"), p, "position"), p["position_invert"])


def normals(p, maps):
    x = maps.softened(directions(p, maps, "world_space_normals", "ws"), p["ws_blur"])
    return inverted(brightened(x, p, "ws"), p["ws_invert"])


def thickness(p, maps):
    return inverted(brightened(maps.softened(maps("thickness"), p["thickness_blur"]), p, "thickness"), p["thickness_invert"])


def textured(x, p, maps, prefix, source):
    """A mask under the texture of a generator."""
    if not p[f"{prefix}_opacity"]:
        return x
    scale = p[f"{prefix}_scale"]
    image = maps(source)
    kind = p.get(f"{prefix}_grayscale_mode", 2)
    image = image[..., kind - 5 : kind - 4] if kind > 4 and image.shape[-1] == 3 else gray_of(image, min(kind, 4))
    size = image.shape
    if p[f"{prefix}_triplanar"]:
        place = maps("position") * scale
        weights = contrast_luminosity(abs(2 * maps("world_space_normals") - 1), {"Contrast": p[f"{prefix}_triplanar_contrast"], "Luminosity": 0})
        found = bilinear(image, place[..., 0], place[..., 1])
        for across, down, component in ((-place[..., 2], place[..., 1], 0), (place[..., 0], place[..., 2], 1)):
            found += (bilinear(image, across, down) - found) * weights[..., component : component + 1]
        image = found
    elif scale != 1:
        if size[0] != size[1]:
            raise Unsupported("scaled texture in a texture set that is not square")
        for _ in range(round(np.log2(scale))):
            image = box_reduced(box_reduced(image, 0, image.shape[0] // 2), 1, image.shape[1] // 2)
        across, down = (scale * ((np.arange(length) + 0.5) / length - 0.5) + 0.5 for length in (size[1], size[0]))
        image = bilinear(image, *np.meshgrid(across, down))
    image = inverted(brightened(image, p, prefix), p["texutre_invert" if prefix == "texture" else "texture2_invert"])
    return blend(x, image, p[f"{prefix}_blendmode"], p[f"{prefix}_opacity"])


NEUTRAL_LEVELS = {"global_invert": 0, "global_blur": 0.0, "global_balance": 0.5, "global_contrast": 0.0}


def finished(x, p, maps):
    """What the generators named mg_* end with."""
    return inverted(scan(maps.softened(x, p["global_blur"]), p["global_balance"], p["global_contrast"]), p["global_invert"])


def check_details(p, maps, is_shown=True):
    """The details of a normal or height map change nothing without such a map, in the default curvature."""
    is_used = is_shown and (p.get("microdetails_height") or p.get("microdetails_normal"))
    if is_used and not (p.get("microdetails_curvature_type", 1) == 1 and maps.is_plain("micro_normal") and maps.is_plain("micro_height")):
        raise Unsupported("generator with small details")


def single(compute):
    """A generator with a single mesh map."""

    def generate(p, maps):
        check_details(p, maps, p.get("visibleifMicro"))
        return finished(textured(compute(p, maps), p, maps, "texture", "texture"), p, maps)

    return generate


def mask_editor(p, maps):
    check_details(p, maps)
    x = np.float32([[[0]]])
    for prefix, compute in (("thickness", thickness), ("position", position), ("ws", normals), ("curvature", curvature), ("ao", occlusion)):
        if p[f"{prefix}_opacity"]:
            x = blend(x, compute(p, maps), p.get(f"{prefix}_blendmode", 0), p[f"{prefix}_opacity"])
    for prefix, source in (("texture", "texture"), ("texture2", "texture_sec")):
        x = textured(x, p, maps, prefix, source)
    return finished(x, p, maps)


def linear_gradient(p, maps):
    start, end = np.float32(p["point_1_world"]), np.float32(p["point_2_world"])
    way = end - start
    x = unit((maps("position") - start) @ way[:, None] / max(way @ way, 1e-9))
    return inverted(scan(x, p["Position"], p["contrast"]), p["invert"])


def uv_border(p, maps):
    is_empty = maps("mesh_uv_mask")[..., 0] < 0.5
    height, width = is_empty.shape
    if height != width:
        raise Unsupported("distance in a texture set that is not square")
    x = np.where(is_empty, 0, nearness(is_empty, max(p["distance"] * width / 2, 1e-3), True))[..., None]
    return inverted(scan(maps.softened(x, 10 * p["Intensity"]), p["position"], p["contrast"]), p["invert"])


# Settings, in the order of the older mask editor below that has other names for them
GLOBAL = "global_invert global_blur global_balance global_contrast"
TEXTURE = "{0}_blendmode {0}_scale {0}_contrast {0}_brightness {0}_triplanar {0}_triplanar_contrast"
CURVATURE = "curvature_mode " + " ".join(f"curvature_{name}" for name in ("sharp", "fine", "soft", "medium", "large", "big", "huge", "contrast", "brightness"))
DIRECTIONS = " ".join(f"{{0}}_direction_{name}_{what}" for name in ("rightleft", "topbottom", "frontback") for what in ("invert", "blendmode", "opacity"))
DETAILS_OF = {
    "ao": "microdetails_ao_radius microdetails_ao_depth",
    "curvature": "microdetails_curvature_type microdetails_curvature_intensity microdetails_height_details_intensity",
}
SINGLE_TEXTURE = f"visibleifTexture texture_opacity texutre_invert texture_grayscale_mode {TEXTURE.format('texture')}"
SMALL_DETAILS = "microdetails_height microdetails_normal"
EDITOR = (
    f"{GLOBAL} texutre_invert {TEXTURE.format('texture')} texture_nonsquare texture_opacity"
    f" texture2_invert {TEXTURE.format('texture2')} texture2_nonsquare texture2_opacity"
    " ao_invert ao_blendmode ao_blur ao_balance ao_contrast ao_opacity"
    f" curvature_invert curvature_blendmode {CURVATURE} curvature_opacity"
    f" ws_invert ws_blendmode ws_blur ws_balance ws_contrast ws_brightness {DIRECTIONS.format('ws')} ws_opacity"
    f" position_invert position_balance position_contrast position_brightness position_blendmode {DIRECTIONS.format('position')} position_opacity"
    " thickness_invert thickness_blur thickness_contrast thickness_brightness thickness_opacity"
    f" {SMALL_DETAILS} {DETAILS_OF['curvature']} {DETAILS_OF['ao']}"
).split()
OLD_DIRECTIONS = " ".join(f"{{0}}_{name}{what}" for name in ("Right_to_Left", "Top_To_Bottom", "Front_to_Back") for what in ("_Invert", "_Blending_Mode", ""))
OLD_EDITOR = (
    f"{GLOBAL} invert_tex tex_blend_mode scale_tex tex_contrast tex_lum tex1_trip tex1_trip_control t2_ratio tex"
    " invert_tex_sec tex2_blend_mode tex2_scale tex2_contrast tex2_lum tex2_trip tex2_trip_control t1_ratio tex2"
    " invert_ao ao_blend_mode ao_blur ao_balance ao_contrast ao"
    " invert_invert curv_blend_mode Curvature_Mode Curvature_Sharp Curvature_Fine Curvature_Soft Curvature_Medium Curvature_Large"
    " Curvature_Big Curvature_Huge curv_contrast curv_lum curv"
    f" ws_invert ws_blend ws_blur world_balance ws_contrast ws_lum {OLD_DIRECTIONS.format('Object_Space_Direction')} ws"
    f" grad_invert Gradient_Direction_Balance grad_contrast grad_lum grad_blend {OLD_DIRECTIONS.format('Gradient_Direction')} Position_Gradient"
    " thick_invert thick_blur Thickness_thick_Contrast Thickness_thick_Luminosity thick"
    " Micro_Details_Micro_Height Micro_Details_Micro_Normal Micro_Details_Curvature_Type Micro_Details_Curvature_Intensity"
    " Micro_Details_Height_Details_Intensity Micro_Details_AO_Radius Micro_Details_AO_Depth"
).split()
GENERATORS = {
    "light": (light, "invert Horizontal_Angle Vertical_Angle Highlight_Glossiness Highlight_Level light_attenuation"),
    "mg_curvature": (single(curvature), f"{GLOBAL} curvature_invert {CURVATURE} {SINGLE_TEXTURE} visibleifMicro {SMALL_DETAILS} {DETAILS_OF['curvature']}"),
    "mg_ambient_occlusion": (
        single(occlusion), f"{GLOBAL} ao_invert ao_blur ao_balance ao_contrast {SINGLE_TEXTURE} visibleifMicro {SMALL_DETAILS} {DETAILS_OF['ao']}"),
    "mg_position": (
        single(position), f"{GLOBAL} position_invert position_balance position_contrast position_brightness {DIRECTIONS.format('position')} {SINGLE_TEXTURE}"),
    "mg_mask_editor": (mask_editor, " ".join([*EDITOR, "texture_grayscale_mode texture2_grayscale_mode"])),
    "mg_uv_border_distance": (uv_border, "invert position contrast Intensity distance"),
    "3d_linear_gradient": (linear_gradient, "invert Position contrast point_1_world point_2_world"),
}


def is_known(procedural):
    return spp_project.substance_name(procedural) in GENERATORS


COLOR_MAPS = {"position", "world_space_normals"}


class Maps:
    """The images a generator reads, at the size of the texture set; `read` gives the pixels of a source."""

    def __init__(self, procedural, size, read, mesh_mask):
        self.sources = {given["input"]["identifier"]: given["source"] for given in procedural["sourcesInputs"]}
        self.size, self.read, self.mesh_mask, self.kept = size, read, mesh_mask, {}

    def __call__(self, name):
        if name not in self.kept:
            if name == "mesh_uv_mask":
                self.kept[name] = self.mesh_mask()
            elif name in self.sources:
                image = to_size(self.read(self.sources[name]), self.size)
                if name in COLOR_MAPS:
                    image = np.broadcast_to(image, (*self.size, 3))
                elif name not in ("texture", "texture_sec"):
                    image = image.mean(-1, keepdims=True)
                self.kept[name] = image
            else:
                raise Unsupported(f"generator without {name}")
        return self.kept[name]

    softened = staticmethod(softened)

    def detail(self, source, name):
        """The curvature at one of its scales."""
        for radius, low in DETAILS[name]:
            source = self.softened(source, radius)
            if low is not None:
                source = unit((source - low) / (1 - 2 * low))
        return source

    def is_plain(self, name):
        return self.sources.get(name, {}).get("") == "DataSourceUniform"


def known_settings(procedural):
    """(what computes a generator, its settings under the names of its latest version)."""
    name, p = spp_project.substance_name(procedural), settings_of(procedural)
    compute, expected = GENERATORS[name]
    if name == "mg_mask_editor" and p.keys() == set(OLD_EDITOR):
        p = {new: p[old] for old, new in zip(OLD_EDITOR, EDITOR)}
    elif p.keys() != set(expected.split()):
        raise Unsupported(f"generator {name}")
    return compute, p


def generated(procedural, size, read, mesh_mask=None):
    """The mask of a generator, HxWx1; `mesh_mask()` gives where the mesh is in the texture set, as 0 and 1."""
    compute, p = known_settings(procedural)
    return np.broadcast_to(compute(p, Maps(procedural, size, read, mesh_mask)), (*size, 1)).astype(np.float32)


# Largest error measured against Painter's own masks, in 1/255: mean / 99th percentile over the settings, versions and sizes tried
VERIFIED = {
    "light": "0.02 / 0.04",
    "mg_curvature": "0.08 / 0.49",
    "mg_ambient_occlusion": "0.01 / 0.04",
    "mg_position": "0.01 / 0.01",
    "mg_mask_editor": "0.01 / 0.19",
    "3d_linear_gradient": "0.01 / 0.01",
    "mg_uv_border_distance": "0.52 / 3.10",
    "texture of a generator": "0.02 / 0.05",
}
