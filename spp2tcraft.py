"""Convert Substance 3D Painter projects (.spp) to TextureCraft projects (.tcraft).

Painter renders every layer and mask of a temporary copy of the project (the original is never
opened), and the result is written in TextureCraft's own project format. Effects TextureCraft can
reproduce stay editable (Furbrush, anchor points, the light of Baked Lighting Stylized); the others
become pixels.

Usage: python spp2tcraft.py project.spp [more.spp ...] [-o output_folder]
"""

import base64
import json
import math
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import imagecodecs
import numpy as np

import spp_stack
from spp_file import SppError


def find_painter():
    """The Painter program where its installers put it, the Adobe one first."""
    if sys.platform == "win32":
        folders, name = [Path(r"C:\Program Files\Adobe"), Path(r"C:\Program Files (x86)\Steam\steamapps\common")], "Adobe Substance 3D Painter.exe"
    else:
        folders, name = [Path("/opt/Adobe"), Path("/opt"), Path.home() / ".steam/steam/steamapps/common"], "Adobe Substance 3D Painter"
    found = [path for folder in folders for path in sorted(folder.glob(f"*Substance*Painter*/{name}"), reverse=True) if path.is_file()]
    return found[0] if found else folders[0] / "Adobe Substance 3D Painter" / name


def is_painter_running():
    if sys.platform == "win32":
        # The CSV format, because the default one cuts long names
        command = ["tasklist", "/FO", "CSV", "/FI", "IMAGENAME eq Adobe Substance 3D Painter.exe"]
        listed = subprocess.run(command, capture_output=True, text=True, errors="replace", creationflags=subprocess.CREATE_NO_WINDOW)
        return "Painter" in listed.stdout
    return subprocess.run(["pgrep", "-f", "Adobe Substance 3D Painter"], capture_output=True).returncode == 0


PAINTER = find_painter()
URL = "http://localhost:60041/run.json"
TILE = 64
MAX_FOLDER_DEPTH = 16
UV_PROJECTION = {"Uv": {"scale": [1.0, 1.0], "rotation": 0.0, "offset": [0.0, 0.0]}}

# Painter channel id -> (TextureCraft channel, its file id, kind)
CHANNELS = {
    "basecolor": ("BaseColor", "baseColor", "color"),
    "height": ("Height", "height", "signed"),
    "roughness": ("Roughness", "roughness", "scalar"),
    "metallic": ("Metallic", "metallic", "scalar"),
    "normal": ("Normal", "normal", "normal"),
    "emissive": ("Emissive", "emissive", "color"),
    "opacity": ("Opacity", "opacity", "scalar"),
    "ambientocclusion": ("AmbientOcclusion", "ambientOcclusion", "scalar"),
    "specularlevel": ("SpecularLevel", "specularLevel", "scalar"),
    "specular": ("Specular", "specular", "color"),
    "glossiness": ("Glossiness", "glossiness", "scalar"),
    "anisotropylevel": ("AnisotropyLevel", "anisotropyLevel", "scalar"),
    "anisotropyangle": ("AnisotropyAngle", "anisotropyAngle", "scalar"),
    "scattering": ("ScatterWeight", "scatterWeight", "scalar"),
    "scatteringcolor": ("SubsurfaceColor", "subsurfaceColor", "color"),
    "translucency": ("Transmission", "transmission", "scalar"),
    "transmissive": ("Transmissive", "transmissive", "color"),
    "absorptioncolor": ("TransmissionColor", "transmissionColor", "color"),
    "coatopacity": ("CoatWeight", "coatWeight", "scalar"),
    "coatcolor": ("CoatColor", "coatColor", "color"),
    "coatroughness": ("CoatRoughness", "coatRoughness", "scalar"),
    "coatspecularlevel": ("CoatSpecularLevel", "coatSpecularLevel", "scalar"),
    "coatnormal": ("CoatNormal", "coatNormal", "normal"),
    "sheenopacity": ("SheenWeight", "sheenWeight", "scalar"),
    "sheencolor": ("SheenColor", "sheenColor", "color"),
    "sheenroughness": ("SheenRoughness", "sheenRoughness", "scalar"),
    "specularedgecolor": ("SpecularColor", "specularColor", "color"),
    "blendingmask": ("BlendingMask", "blendingMask", "scalar"),
    "diffuse": ("Diffuse", "diffuse", "color"),
    "displacement": ("Displacement", "displacement", "signed"),
    "ior": ("Ior", "ior", "scalar"),
    "reflection": ("Reflection", "reflection", "scalar"),
}
# Painter mesh map id -> (TextureCraft map, its file id, components)
MESH_MAPS = {
    "normal_base": ("Normal", "normal", 3),
    "world_space_normals": ("WorldNormal", "worldNormal", 3),
    "id": ("Id", "id", 3),
    "ambient_occlusion": ("AmbientOcclusion", "ambientOcclusion", 1),
    "curvature": ("Curvature", "curvature", 1),
    "position": ("Position", "position", 3),
    "thickness": ("Thickness", "thickness", 1),
    "height": ("Height", "height", 1),
    "bent_normals": ("BentNormal", "bentNormal", 3),
}
# shortcut: mesh maps are stored as floats, 200 MB each at 4K; raise this if 2K masks look coarse
MAX_MESH_MAP_SIZE = 2048
# TextureCraft refuses larger projects until its limit is raised in the settings
OPEN_LIMIT = 8 << 30
# Painter's lib-normal.glsl divides the height slope by 100, TextureCraft by 16
HEIGHT_STRENGTH = 16 / 100
DETAIL_NAME = "Painter height detail"
FORMATS = {"color": "Srgb8", "scalar": "L8", "signed": "L16F", "normal": "Rgb16F"}

# Painter filters and generators TextureCraft has its own version of, by file name
TWINS = {
    "3d_distance": "3D Distance",
    "3d_linear_gradient": "3D Linear Gradient",
    "anisotropic_kuwahara": "Anisotropic Kuwahara",
    "baked_lighting_environment": "Baked Lighting Environment",
    "baked_lighting_stylized": "Baked Lighting Stylized",
    "bevel": "Bevel",
    "bevel_smooth": "Bevel Smooth",
    "blur": "Blur",
    "blur_directional": "Blur Directional",
    "blur_slope": "Blur Slope",
    "clamp": "Clamp",
    "color_balance": "Color Balance",
    "color_correct": "Color Correct",
    "color_match": "Color Match",
    "contrast_luminosity": "Contrast Luminosity",
    "directional_distance": "Directional Distance",
    "drop_shadow": "Drop Shadow",
    "fxaa": "FXAA (Anti-aliasing)",
    "glow": "Glow",
    "gradient": "Gradient",
    "gradient_curve": "Gradient Curve",
    "gradient_dynamic": "Gradient Dynamic",
    "grayscale_conversion": "Grayscale Conversion",
    "height_adjust": "Height Adjust",
    "height_to_normal": "Height To Normal",
    "highpass": "Highpass",
    "histogram_scan": "Histogram Scan",
    "histogram_shift": "Histogram Shift",
    "hsl_perceptive": "HSL Perceptive",
    "invert": "Invert",
    "light": "Light",
    "mask_outline": "Mask Outline",
    "mg_ambient_occlusion": "Ambient Occlusion",
    "mg_curvature": "Curvature",
    "mg_dirt": "Dirt",
    "mg_dripping_rust": "Rust Runoff",
    "mg_fiber_glass_edge_wear": "Exposed Glass Fibers",
    "mg_metal_edge_wear": "Worn Metal Edges",
    "mg_position": "Position",
    "mg_uv_border_distance": "UV Border Distance",
    "mg_world_space_normals": "World Space Normals",
    "mirror": "Mirror",
    "pbr_validate": "PBR Validate",
    "pixelate": "Pixelate",
    "posterize": "Posterize",
    "sharpen": "Sharpen",
    "smoothstep": "Smoothstep",
    "threshold": "Threshold",
    "transform": "Transform",
    "uv_checker": "UV Checker",
    "uv_random_color": "UV Random Color",
    "warp": "Warp",
}

# Modes that give the same result whether a folder is composited apart or through
ADDITIVE_MODES = {"LinearDodge", "NormalMapDetail", "NormalMapCombine"}

# What Painter shows where nothing is painted (0 for the others); TextureCraft differs for roughness only
DEFAULTS = {
    "BaseColor": (0.5, 0.5, 0.5),
    "Roughness": (0.3,),
    "Normal": (0.5, 0.5, 1.0),
    "CoatNormal": (0.5, 0.5, 1.0),
    "Opacity": (1.0,),
    "AmbientOcclusion": (1.0,),
    "SpecularLevel": (0.5,),
}

STRUCTURE_JS = """(function () {
  var modes = {}
  function walk(layers) {
    layers.forEach(function (l) { modes[l.uid] = alg.mapexport.layerBlendingModes(l.uid); walk(l.layers || []) })
  }
  var doc = alg.mapexport.documentStructure()
  doc.materials.forEach(function (m) {
    m.resolution = alg.mapexport.textureSetResolution(m.name)
    m.stacks.forEach(function (s) { walk(s.layers) })
  })
  doc.modes = modes
  return JSON.stringify(doc)
})()"""

DETAILS_PY = """
import json
import substance_painter.export as export, substance_painter.layerstack as ls, substance_painter.textureset as ts
result = {"uv_tiles": {}, "layers": {}, "materials": {}}
def plain(value):
    return list(value.sRGB) if hasattr(value, "sRGB") else value
def source_of(source):
    kind = type(source).__name__
    if kind == "SourceReference":
        return {"anchor": source.anchor.uid(), "channel": source.referenced_channel.name}
    return {"color": plain(source.get_color())} if kind == "SourceUniformColor" else None
def effects(nodes):
    found = []
    for node in reversed(nodes):  # bottom to top
        if not node.is_visible():
            continue
        effect = {"uid": node.uid(), "type": node.get_type().name, "name": node.get_name()}
        if isinstance(node, ls.FilterEffectNode) and node.get_source():
            source = node.get_source()
            effect["filter"] = source.resource_id.name.split("/")[-1]
            effect["parameters"] = {name: plain(value) for name, value in source.get_parameters().items()}
            if effect["filter"] == "Furbrush_Filter":
                effect["pattern"] = source_of(source.get_source("Fur-Height"))
                effect["is_plain"] = node.get_blending_mode().name in ("Normal", "Replace") and node.get_opacity() == 1
        elif isinstance(node, ls.LevelsEffectNode) and hasattr(node.get_parameters(), "input_min"):
            effect["levels"] = vars(node.get_parameters())
        found.append(effect)
    return found
def fill_kind(node):
    if not isinstance(node, ls.FillLayerNode) or not node.source_mode:
        return None
    if node.source_mode.name == "Material":
        return type(node.get_material_source()).__name__
    kinds = {type(node.get_source(channel)).__name__ for channel in node.active_channels}
    return kinds.pop() if len(kinds) == 1 else "mixed"
def is_plain_image(node):
    if not isinstance(node, ls.FillLayerNode) or not node.source_mode or node.source_mode.name != "Split" or node.get_projection_mode().name != "UV":
        return False
    placed = node.get_projection_parameters().uv_transformation
    is_whole = list(placed.scale) == [1, 1] and placed.rotation == 0 and list(placed.offset) == [0, 0]
    return is_whole and all(type(node.get_source(channel)).__name__ == "SourceBitmap" for channel in node.active_channels)
def walk(node, all_meshes):
    meshes = node.get_geometry_mask_enabled_meshes()
    result["layers"][node.uid()] = {
        "mask_enabled": node.has_mask() and node.is_mask_enabled(),
        "meshes": None if set(meshes) == all_meshes else meshes,
        "content_effects": effects(node.content_effects()),
        "mask_effects": effects(node.mask_effects()) if node.has_mask() else [],
        "is_plain_image": is_plain_image(node),
        "node": type(node).__name__,
        "fill": fill_kind(node),
    }
    if isinstance(node, ls.GroupLayerNode):
        for child in node.sub_layers():
            walk(child, all_meshes)
for texture_set in ts.all_texture_sets():
    result["materials"][texture_set.name()] = texture_set.original_name
    if texture_set.has_uv_tiles():
        result["uv_tiles"][texture_set.name()] = {
            "tiles": sorted((tile.u, tile.v) for tile in texture_set.all_uv_tiles()),
            "size": max(tile.get_resolution().width for tile in texture_set.all_uv_tiles()),
        }
    for stack in texture_set.all_stacks():
        for node in ls.get_root_layer_nodes(stack):
            walk(node, set(texture_set.all_mesh_names()))
mesh = export.export_mesh(FOLDER + "/mesh.gltf", export.MeshExportOption.BaseMesh)
result["mesh_error"] = "" if mesh.status == export.ExportStatus.Success else mesh.message
with open(FOLDER + "/details.json", "w", encoding="utf-8") as f:
    json.dump(result, f)
"""


# Run on one node, with `node` and `ls` defined
# Painter does not tell the normal map format of a project: a known OpenGL normal comes out flipped in DirectX
NORMAL_FORMAT_PY = """
import json
import substance_painter.colormanagement as colors, substance_painter.export as export
import substance_painter.layerstack as ls, substance_painter.textureset as ts
stacks = [stack for texture_set in ts.all_texture_sets() for stack in texture_set.all_stacks()]
stack = min(stacks, key=lambda s: len(ls.get_root_layer_nodes(s)))
is_new = ts.ChannelType.Normal not in stack.all_channels()
if is_new:
    stack.add_channel(ts.ChannelType.Normal, ts.ChannelFormat.RGB16F)
layer = ls.insert_fill(ls.InsertPosition.from_textureset_stack(stack))
layer.active_channels = {ts.ChannelType.Normal}
layer.set_source(ts.ChannelType.Normal, colors.Color(0.5, 0.9, 0.8))
layer.set_blending_mode(ls.BlendingMode.Replace, ts.ChannelType.Normal)
parts = [{"destChannel": c, "srcChannel": c, "srcMapType": "documentMap", "srcMapName": "normal"} for c in "RGB"]
done = export.export_project_textures({
    "exportPath": FOLDER + "/normal", "exportShaderParams": False,
    "exportPresets": [{"name": "normal", "maps": [{"fileName": "normal(.$udim)", "channels": parts, "parameters": {"bitDepth": "8"}}]}],
    "exportList": [{"rootPath": str(stack), "exportPreset": "normal"}],
    "exportParameters": [{"parameters": {"fileFormat": "png", "dithering": False, "sizeLog2": 7, "paddingAlgorithm": "infinite"}}],
})
ls.delete_node(layer)
if is_new:
    stack.remove_channel(ts.ChannelType.Normal)
assert done.status == export.ExportStatus.Success, done.message
"""

SHOW_ALONE_PY = """
modes = {c: node.get_blending_mode(c) for c in node.get_stack().all_channels()}
for c in modes: node.set_blending_mode(ls.BlendingMode.Normal, c)
"""
SHOW_AGAIN_PY = "for c in node.get_stack().all_channels(): node.set_blending_mode(ls.BlendingMode.Passthrough, c)"


class ConversionError(Exception):
    pass


# What a damaged or unexpected texture set can raise
DAMAGES = SppError, ArithmeticError, LookupError, TypeError, ValueError, struct.error


# --- Painter ---------------------------------------------------------------------------------


def painter(kind, code, timeout=1800):
    body = json.dumps({kind: base64.b64encode(code.encode()).decode()}).encode()
    request = urllib.request.Request(URL, body, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            reply = json.loads(response.read().decode("utf-8") or "null")
    except urllib.error.HTTPError as error:
        raise ConversionError(f"Painter: {error.read().decode('utf-8', 'replace')}") from error
    if isinstance(reply, dict) and "error" in reply:
        raise ConversionError(f"Painter: {reply['error'].get('description', reply)}")
    return reply


def run_python(code):
    # Painter evaluates the code in a function-like scope where helpers cannot see each other
    painter("python", f"exec(compile({code!r}, 'spp2tcraft', 'exec'), {{}})")


def edit_node(uid, code):
    """Change a node of the temporary copy, to export what an effect hides."""
    run_python(f"import substance_painter.layerstack as ls\nnode = ls.get_node_by_uid({uid})\n{code}")


def painter_answers():
    try:
        painter("js", "1", timeout=10)
        return True
    except (urllib.error.URLError, TimeoutError):
        return False


def start_painter(exe):
    """Return the process when this script started Painter, None when it was already listening."""
    if painter_answers():
        if painter("js", "alg.project.isOpen()") in (True, "true"):
            raise ConversionError("a project is open in Painter: save it, close it and try again")
        return None
    if is_painter_running():
        raise ConversionError("Painter is already running: close it and try again")
    if not exe.exists():
        raise ConversionError(f"Painter was not found at {exe} (use --painter)")
    process = subprocess.Popen([str(exe), "--enable-remote-scripting"])
    wait_until(painter_answers, 300, "Painter did not start")
    return process


def wait_until(ready, seconds, message):
    end = time.monotonic() + seconds
    while not ready():
        if time.monotonic() > end:
            raise ConversionError(message)
        time.sleep(1)


def project_ready():
    try:
        run_python("import substance_painter.project as p\nassert p.is_in_edition_state() and not p.is_busy()")
        return True
    except ConversionError:
        return False


# --- Pixels ----------------------------------------------------------------------------------


def srgb_to_linear(v):
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def read_image(path, kind):
    """Decode an exported PNG to (values, coverage), both u16, values straight and still encoded."""
    image = imagecodecs.png_decode(path.read_bytes())
    if image.ndim == 2:
        image = image[..., None]
    if image.dtype == np.uint8:
        image = image.astype(np.uint16) * 257
    has_alpha = image.shape[2] in (2, 4)
    coverage = image[..., -1] if has_alpha else np.full(image.shape[:2], 65535, np.uint16)
    values = image[..., :-1] if has_alpha else image
    if kind in ("color", "normal"):
        values = np.broadcast_to(values, (*values.shape[:2], 3)) if values.shape[2] == 1 else values
    else:
        values = values[..., :1]
    return values, coverage


def decode_table(kind):
    """The TextureCraft value of each of the 65536 encoded values."""
    v = np.arange(65536, dtype=np.float32) / 65535
    if kind == "color":
        return srgb_to_linear(v).astype(np.float32)
    if kind == "signed":
        return v * 2 - 1
    if kind == "normal":
        # Painter stores a flat normal as 127/255, TextureCraft as 0.5
        return np.where(np.abs(v - 0.5) < 0.003, np.float32(0.5), v)
    return v


TABLES = {kind: decode_table(kind) for kind in FORMATS}


def encode_tiles(values, coverage, kind, backdrop=None):
    """TextureCraft's sparse image: premultiplied u16 values and coverage in 64x64 tiles.

    With a `backdrop` value the image is laid over it, so it covers everything.
    """
    height, width = coverage.shape
    comps = values.shape[2] + 1
    chunks = []
    for ty in range(height // TILE):
        rows = slice(ty * TILE, (ty + 1) * TILE)
        cov = coverage[rows]
        if backdrop is None and not cov.any():
            continue
        premultiplied = TABLES[kind][values[rows]] * (cov[..., None].astype(np.float32) / 65535)
        if backdrop is not None:
            premultiplied += np.float32(backdrop) * (1 - cov[..., None].astype(np.float32) / 65535)
            cov = np.full_like(cov, 65535)
        if kind == "signed":
            premultiplied = premultiplied * 0.5 + 0.5
        row = np.empty((TILE, width, comps), "<u2")
        row[..., :-1] = premultiplied.clip(0, 1) * 65535 + 0.5
        row[..., -1] = cov
        tiles = row.reshape(TILE, width // TILE, TILE, comps).swapaxes(0, 1)
        for tx in np.flatnonzero(tiles[..., -1].any(axis=(1, 2))):
            chunks.append(struct.pack("<2I", tx, ty) + tiles[tx].tobytes())
    return struct.pack("<4s5I", b"TCTX", 1, width, height, comps, len(chunks)) + b"".join(chunks)


def encode_mesh_map(image, comps):
    """TextureCraft's dense mesh map: a header without tiles, then floats."""
    if image.ndim == 2:
        image = image[..., None]
    image = image[..., :comps] if image.shape[2] >= comps else np.broadcast_to(image[..., :1], (*image.shape[:2], comps))
    height, width = image.shape[:2]
    values = image.astype("<f4") / np.iinfo(image.dtype).max
    return struct.pack("<4s5I", b"TCTX", 1, width, height, comps, 0) + values.tobytes()


def encode_png(values, coverage):
    pixels = np.dstack([values, coverage]) // 257
    return imagecodecs.png_encode(pixels.astype(np.uint8, order="C"))  # it takes no other order


def uniform_value(values, coverage, kind):
    """The one value of a fully covered constant image, or None."""
    if coverage[0, 0] != 65535 or not spp_stack.is_uniform(coverage) or not spp_stack.is_uniform(values):
        return None
    value = TABLES[kind][values[0, 0]].tolist()
    return value * 3 if len(value) == 1 else value


# --- Effects ---------------------------------------------------------------------------------


def furbrush_curve(hardness, peak, strength, invert):
    """What Furbrush subtracts from the mask for a pattern value, as (in_low, in_high, out_low, out_high).

    Measured in Painter: mask - strength * scan(pattern), a straight ramp clamped to 0..1.
    """
    slope = 1 / math.exp(3.5 - 13.5 * hardness**2)
    start = 0.5 - 0.5 * slope + (slope + 1) * (peak - 0.5)

    def subtracted(pattern):
        scan = min(1.0, max(0.0, start + slope * pattern))
        return strength * (1 - scan if invert else scan)

    low, high = max(0.0, -start / slope), min(1.0, (1 - start) / slope)
    if low >= high:
        low, high = 0.0, 1.0
    return low, high, subtracted(low), subtracted(high)


def levels_curve(before, after, levels):
    """Painter's levels as TextureCraft's, or None when they do not turn `before` into `after`."""
    low, high = levels["input_min"], max(levels["input_max"], levels["input_min"] + 1e-4)
    at_low, at_high = levels["output_min"], levels["output_max"]
    grays = np.clip((np.arange(65536) / 65535 - low) / (high - low), 0, 1)  # of each u16 value
    for gamma in (levels["gamma"], 1 / levels["gamma"]):
        curve = at_low + grays ** (1 / gamma) * (at_high - at_low)
        if np.abs(np.take(curve, before) - after / 65535).mean() < 0.002:
            return {"Levels": {"in_low": low, "in_high": high, "gamma": gamma, "out_low": at_low, "out_high": at_high}}
    return None


def tone_curve(before, after):
    """The effect that turns the values `before` into `after` one by one, or None when no curve does.

    Both are u16. Nothing is known about the filter: whatever reads neighbors, other maps or noise fails the
    check against every pixel, as does a mask with too few grays to tell the curve.
    """
    x, y = before.ravel() / 65535, after.ravel() / 65535
    bins = (x * 511 + 0.5).astype(int)
    counts = np.bincount(bins, minlength=512)
    known = np.flatnonzero(counts)
    if len(known) < 32 or known[0] > 25 or known[-1] < 486 or np.diff(known).max() > 50:
        return None
    knots_x, knots_y = np.bincount(bins, x, 512)[known] / counts[known], np.bincount(bins, y, 512)[known] / counts[known]
    # The ends are exact values, not the mean of their bin
    knots_x[[0, -1]], knots_y[[0, -1]] = (x.min(), x.max()), (np.median(y[x == x.min()]), np.median(y[x == x.max()]))

    chosen = [0, len(known) - 1]
    while True:
        error = np.abs(np.interp(knots_x, knots_x[chosen], knots_y[chosen]) - knots_y)
        if error.max() < 0.002 or len(chosen) == 10:
            break
        chosen = sorted({*chosen, int(error.argmax())})
    positions, values = knots_x[chosen], knots_y[chosen]
    error = np.abs(np.interp(x, positions, values) - y)
    if error.mean() > 0.002 or np.percentile(error, 99.5) > 0.01:
        return None
    if len(chosen) == 2:
        # Extended to 0..1, in case the mask does not reach the ends
        return {"Levels": {"in_low": positions[0], "in_high": positions[1], "gamma": 1.0, "out_low": values[0], "out_high": values[1]}}
    return {"Filter": {"GradientMap": {"colors": [[value] * 3 for value in values.tolist()], "positions": positions.tolist()}}}


# Blend modes whose result can leave 0..1, which Painter clamps and TextureCraft does not
CLAMPED_MODES = {
    "Divide": lambda below, layer: below / np.maximum(layer, 1e-6),
    "InverseDivide": lambda below, layer: layer / np.maximum(below, 1e-6),
    "Subtract": lambda below, layer: below - layer,
    "InverseSubtract": lambda below, layer: layer - below,
    "LinearBurn": lambda below, layer: below + layer - 1,
    "LinearDodge": lambda below, layer: below + layer,
    "LinearLight": lambda below, layer: below + 2 * layer - 1,
    "SignedAddition": lambda below, layer: below + 2 * layer - 1,
}


def soft_light(below, layer):
    """TextureCraft's, which lightens the darkest colors much less than Painter's."""
    below, layer = np.clip(below, 0, 1), np.clip(layer, 0, 1)
    top = np.where(below <= 0.25, ((16 * below - 12) * below + 4) * below, np.sqrt(below))
    return np.where(layer <= 0.5, below - (1 - 2 * layer) * below * (1 - below), below + (2 * layer - 1) * (top - below))


# Blend modes the two apps compute differently
OTHER_MODES = {
    "color": {"Color", "Saturation", "Value", "Tint", "NormalMapCombine", "NormalMapDetail", "NormalMapInverseDetail"},
    "scalar": {"Color", "Saturation", "Tint"},
    "signed": {"Color", "Saturation", "Tint", "Divide", "InverseDivide", "LinearLight", "ColorBurn", "VividLight", "SoftLight"},
    "normal": {"Tint"},
}


def can_blend_differ(mode, kind):
    # Heights and normals are not clamped to 0..1
    return mode in OTHER_MODES[kind] or (kind in ("color", "scalar") and (mode in CLAMPED_MODES or mode == "SoftLight"))


def blends_alike(mode, kind, below, layer, alpha, result):
    """Whether TextureCraft's `mode` gives Painter's `result`. All are in TextureCraft's values."""
    if mode in OTHER_MODES[kind]:
        return False
    if not can_blend_differ(mode, kind):
        return True
    if mode == "SoftLight":
        given = below + alpha * (soft_light(below, layer) - below)
        gamma = 1 / 2.2 if kind == "color" else 1  # as the eye sees them
        return (np.abs(given.clip(0, 1) ** gamma - result.clip(0, 1) ** gamma) > 0.02).mean() <= 0.005
    blended = CLAMPED_MODES[mode](below, layer)
    return not ((np.abs(blended - blended.clip(0, 1)) * alpha).max() > 0.01 and np.abs(below + alpha * (blended - below) - result).max() > 0.01)


def encode_values(values, kind):
    """The u16 image that `TABLES` decodes to `values`."""
    return np.searchsorted(TABLES[kind], values).clip(0, 65535).astype(np.uint16)


def height_detail(height, normal=None, tile_size=None):
    """What to blend over the Normal channel (values, coverage) for the height to look as in Painter.

    By default Painter takes the slope between a texel and one neighbor (lib-normal.glsl), TextureCraft between both
    neighbors, which halves the finest details. `height` is signed, `normal` the finished channel, packed, and
    `tile_size` the pixels of a UV tile when the image holds several.
    """
    rows, columns = height.shape
    across, along = tile_size or columns, tile_size or rows
    values, coverage = np.empty((rows, columns, 3), np.uint16), np.empty((rows, columns), np.uint16)
    inverse = np.array([-1, -1, 1], np.float32)

    def slopes(x, y):
        return spp_stack.pack(np.dstack([x * across / 100, y * along / 100, np.ones_like(x)]))

    def draw(top):
        bottom = min(top + 256, rows)
        h = height.take(range(top - 1, bottom + 1), 0, mode="wrap")
        up, middle, down = h[:-2], h[1:-1], h[2:]
        left, right = np.roll(middle, 1, 1), np.roll(middle, -1, 1)
        found = slopes(left - middle, middle - up)
        turned_back = [slopes((left - right) / 2, (down - up) / 2)]
        if normal is not None:
            channel = spp_stack.pack(spp_stack.unpack(normal[top:bottom]))
            found = spp_stack.oriented(found, channel)
            turned_back.append(channel)
        for other in turned_back:
            found = spp_stack.oriented(spp_stack.pack(spp_stack.unpack(other) * inverse), found)
        values[top:bottom] = found.clip(0, 1) * 65535 + 0.5
        coverage[top:bottom] = (np.abs(found[..., :2] - 0.5).max(-1) > 1 / 255) * 65535

    with ThreadPoolExecutor(spp_stack.THREADS) as pool:  # in bands, for the memory
        list(pool.map(draw, range(0, rows, 256)))
    return values, coverage


def furbrush_effects(settings, pattern, paint, new_effect):
    """Furbrush as mask effects over `paint`, which has to subtract what is below from itself."""
    curve = furbrush_curve(settings["Pattern_Hardness"], settings["Pattern_Peak"], settings["Fur_Strengh"], settings["invert"])
    low = settings["cutoff_low"]
    high = max(low + (1 - low) * settings["cutoff_high"], low + 1e-4)
    return [
        new_effect("Fur pattern", {"Fill": {"source": pattern, "projection": UV_PROJECTION}}),
        new_effect("Fur strength and contrast", {"Levels": dict(zip(("in_low", "in_high", "out_low", "out_high"), curve), gamma=1.0)}),
        paint,
        new_effect("Fur color cutoff", {"Levels": {"in_low": low, "in_high": high, "gamma": 1.0, "out_low": 0.0, "out_high": 1.0}}),
    ]


def light_map(lit, unlit):
    """The light a filter adds as two images, one to multiply by and one to divide by."""
    darkest = 1e-3  # below it the ratio is mostly rounding noise, which would show as bright dots
    ratio = np.maximum(TABLES["color"][lit], darkest) / np.maximum(TABLES["color"][unlit], darkest)
    return [(factor.clip(0, 1) * 65535 + 0.5).astype(np.uint16) for factor in (ratio, 1 / ratio)]


def baked_lighting(parameters):
    """Painter's Baked Lighting Stylized as TextureCraft's filter of the same name."""

    def linear(name):
        return srgb_to_linear(np.array(parameters[name])).tolist()

    def light(number):
        name = f"light_{number}_"
        return {
            "azimuth": parameters[name + "horizontal_angle"] * 360,
            "elevation": parameters[name + "vertical_angle"] * 360,
            "intensity": parameters[name + "intensity"],
            "color": linear(name + "color"),
        }

    # Painter fades the ground into the sky with a thin horizon, TextureCraft goes through the horizon color
    sky, ground = np.array(linear("sky_color")), np.array(linear("ground_Color"))
    horizon = (sky + ground) / 2 * 0.9 + np.array(linear("horizon_color")) * 0.1
    stylized = {
        "sunColor": linear("sun_color"),
        "skyColor": sky.tolist(),
        "horizonColor": horizon.tolist(),
        "groundColor": ground.tolist(),
        "lights": [light(1), light(2)],
        "diffuseCavity": parameters["diffuse_cavity"],
        "specularCavity": parameters["specular_cavity"],
        "specularAo": parameters["specular_ao"],
        "cavitySmoothness": parameters["cavity_smoothness"],
        "edgesIntensity": parameters["edges_intensity"],
        "edgesSmoothness": parameters["edges_smoothness"],
        "specularGlossiness": parameters["input"] == 1,
        "output": ("diffuseSpecular", "diffuse", "specular")[parameters["output"]],
        "dielectricReflectance": parameters["dielectric_reflectance"],
        "meshOnly": parameters["normal_type"] == 0,
        "heightToNormal": parameters["height_intensity"],
    }
    return {
        "azimuth": parameters["sun_horizontal_angle"] * 360,
        "elevation": parameters["sun_vertical_angle"] * 360,
        "light": parameters["sun_intensity"],
        "ambient": parameters["sky_intensity"],
        "occlusion": parameters["diffuse_ao"],
        "stylized": stylized,
    }


# --- Project ---------------------------------------------------------------------------------


def blend_mode(label):
    """Painter's "Linear dodge (Add)" -> TextureCraft's "LinearDodge"."""
    return re.sub(r"\(.*\)", "", label).title().replace(" ", "")


def pack_glb(gltf_path):
    """One .glb from Painter's .gltf + .bin, and its materials in the order TextureCraft finds them."""
    gltf = json.loads(gltf_path.read_text("utf-8"))
    binary = (gltf_path.parent / gltf["buffers"][0].pop("uri")).read_bytes()
    text = json.dumps(gltf).encode()
    text += b" " * (-len(text) % 4)
    binary += b"\0" * (-len(binary) % 4)
    glb = struct.pack("<4s2I", b"glTF", 2, 28 + len(text) + len(binary))
    glb += struct.pack("<I4s", len(text), b"JSON") + text + struct.pack("<I4s", len(binary), b"BIN\0") + binary

    materials = []

    def visit(index):
        node = gltf["nodes"][index]
        if "mesh" in node:
            for primitive in gltf["meshes"][node["mesh"]]["primitives"]:
                name = gltf["materials"][primitive["material"]]["name"]
                if name not in materials:
                    materials.append(name)
        for child in node.get("children", []):
            visit(child)

    for root in gltf["scenes"][gltf.get("scene", 0)]["nodes"]:
        visit(root)
    return glb, materials


@dataclass
class Choices:
    """What to convert: everything by default. Layers and effects are given by their Painter uid."""

    texture_sets: set | None = None
    skipped_layers: set = field(default_factory=set)
    frozen: set = field(default_factory=set)  # effects to keep as pixels even when they could stay editable
    mesh_maps: bool = True
    mesh_map_size: int = MAX_MESH_MAP_SIZE


class Converter:
    def __init__(self, folder, archive, pool, choices, progress=print):
        self.folder, self.archive, self.pool, self.choices, self.progress = folder, archive, pool, choices, progress
        self.above = []  # for each open folder, the visible layers over the one being converted
        self.mixed = set()  # channels the open folders change: masked, translucent or blended apart
        self.unsafe = set()  # channels with a blend mode that could not be matched
        self.results = {}  # uid of a layer or effect -> "editable" or "pixels"
        self.layers, self.next_id, self.images, self.writes = {}, 1, 0, []
        self.warnings = []
        self.beside = {}  # layer -> the hidden one above it that is nearly the same, live
        self.anchors = {}  # Painter anchor -> TextureCraft anchor
        self.anchor_channels = {}  # Painter anchor -> the channels where it is right, when not all

    def new_id(self):
        self.next_id += 1
        return self.next_id - 1

    def effect(self, name, kind, blend="Normal"):
        return {"id": self.new_id(), "name": name, "visible": True, "kind": kind, "blend": blend, "opacity": 1.0}

    def add_layer(self, name, kind, channels, **more):
        layer_id = self.new_id()
        self.layers[layer_id] = {"id": layer_id, "name": name, "visible": True, "kind": kind, "channels": channels, "mask": None, **more}
        return layer_id

    def export(self, uid, channel, kind, bits=None):
        self.images += 1
        path = self.folder / f"{uid}_{self.images}.png"
        options = {"padding": "Infinite", "dilation": 0, "keepAlpha": True, "bitDepth": bits or (8 if kind == "color" else 16)}
        painter("js", f"alg.mapexport.save({json.dumps([uid, channel])}, {json.dumps(path.as_posix())}, {json.dumps(options)})")
        image = read_image(path, kind)
        path.unlink()
        return self.as_opengl(image[0], kind), image[1]

    def show(self, uid, visible):
        edit_node(uid, f"node.set_visible({visible})")

    def mesh(self):
        return pack_glb(self.folder / "mesh.gltf")

    def as_opengl(self, values, kind):
        """TextureCraft keeps normals in OpenGL whatever the format of the project."""
        if kind == "normal" and self.is_directx:
            values = np.dstack([values[..., 0], 65535 - values[..., 1], values[..., 2]])
        return values

    def write(self, name, encode, *args):
        self.writes.append(self.pool.submit(lambda: self.archive.writestr(name, encode(*args))))
        # Keep at most a few decoded images in memory, and stop at the first write error
        while len(self.writes) > 3:
            self.writes.pop(0).result()

    def finish_writes(self):
        for write in self.writes:
            write.result()

    def link_instances(self):
        """Called once every texture set is converted: an instance can come before the layer it shows."""

    def finished(self, name, channel, kind):
        """A channel of a texture set as Painter shows it."""
        return self.export(name, channel, kind, 16)

    def detail_layer(self, texture_set, channels, read, tile_size=None):
        """Add the layer of `height_detail` where it shows; `read` gives a finished channel by its Painter id."""
        ids = {channel: painter_id for painter_id, (channel, _, _) in channels.items()}
        if "Height" not in ids or texture_set["height_to_normal"] != "Sharp":
            return
        values, coverage = read(ids["Height"], "signed")
        height = (values[..., 0] / np.float32(32767.5) - 1) * (coverage / np.float32(65535))
        if (height == height[0, 0]).all():
            return
        normal = None
        if "Normal" in ids:
            values, coverage = read(ids["Normal"], "normal")
            if coverage.any() and (values[..., :2].min() < 32500 or values[..., :2].max() > 33000):  # not flat
                part = coverage[..., None] / np.float32(65535)
                normal = values / np.float32(65535) * part + np.float32([0.5, 0.5, 1]) * (1 - part)
        values, coverage = height_detail(height, normal, tile_size)
        if not coverage.any():
            return
        if "Normal" not in ids:
            texture_set["channels"].append(["Normal", FORMATS["normal"]])
        layer = self.add_layer(DETAIL_NAME, "Paint", {"Normal": {"mode": "NormalMapDetail", "opacity": 1.0}})
        self.write(f"pixels/layer_{layer}_normal.bin", encode_tiles, values, coverage, "normal")
        texture_set["stack"].append(layer)

    def mask(self, uid):
        """(the mask, whether it is white everywhere), with the effects on its top rebuilt as long as TextureCraft can give the same pixels."""
        effects, above, hidden, base = [*self.details[str(uid)]["mask_effects"]], [], [], None
        values, coverage = self.export(uid, "mask", "scalar")
        while effects and effects[-1]["type"] in ("FilterEffect", "LevelsEffect") and effects[-1]["uid"] not in self.choices.frozen:
            top = effects.pop()
            self.show(top["uid"], False)
            hidden.append(top["uid"])
            below, below_coverage = self.export(uid, "mask", "scalar")
            if top.get("filter") == "Furbrush_Filter" and top["is_plain"]:
                base = self.furbrush(top, below, below_coverage)
            curve = None
            if not base:
                curve = (levels_curve(below, values, top["levels"]) if top.get("levels") else None) or tone_curve(below, values)
            if curve:
                above.insert(0, self.effect(top["name"], curve))
                values, coverage = below, below_coverage
            if curve or base:
                self.results[top["uid"]] = "editable"
            if not curve:
                break
        for node in hidden:
            self.show(node, True)

        mask = {"enabled": self.details[str(uid)]["mask_enabled"], "background": "Black", "effects": []}
        level = uniform_value(values, coverage, "scalar")
        if not above and not base and level and level[0] in (0.0, 1.0):
            mask["background"] = "White" if level[0] else "Black"
            return mask, bool(level[0])
        if not base:
            base = [self.effect("Paint", "Paint")]
            self.write(f"pixels/mask_{base[0]['id']}.bin", encode_tiles, values, coverage, "scalar")
        mask["effects"] = base + above
        return mask, False

    def furbrush(self, furbrush, values, coverage):
        """The Furbrush filter over a painted mask rebuilt from TextureCraft's effects, or None."""
        pattern = furbrush["pattern"] or {"color": [0.0] * 3}
        if "anchor" in pattern:
            anchor = self.anchors.get(pattern["anchor"])
            channel = CHANNELS.get(pattern["channel"].lower())
            if not anchor or not channel:
                return None
            source = {"Anchor": {"anchor": anchor, "channel": channel[0]}}
        else:
            source = {"Uniform": pattern["color"]}
        paint = self.effect("Paint", "Paint", "InverseSubtract")
        self.write(f"pixels/mask_{paint['id']}.bin", encode_tiles, values, coverage, "scalar", (0.0,))
        return furbrush_effects(furbrush["parameters"], source, paint, self.effect)

    def blended(self, uid, painter_id, kind, mode, values, coverage, has_mask, opacity):
        """The color a layer gives once blended, to show in Normal mode, or None when its own mode does the same."""
        name = self.set_name
        hidden = [over for level in self.above for over in level]
        for over in hidden:
            self.show(over, False)
        result = self.export(name, painter_id, kind, 16)[0]
        self.show(uid, False)
        below = self.export(name, painter_id, kind, 16)[0]
        for shown in [uid, *hidden]:
            self.show(shown, True)
        alpha = coverage[..., None] / 65535 * opacity
        if has_mask and self.details[str(uid)]["mask_enabled"]:
            alpha = alpha * self.export(uid, "mask", "scalar")[0] / 65535
        table = TABLES[kind]
        result, below = table[result], table[below]
        if blends_alike(mode, kind, below, table[values], alpha, result):
            return None
        color = np.where(alpha > 1e-4, (result - (1 - alpha) * below) / np.maximum(alpha, 1e-4), result)
        return encode_values(color.clip(table[0], table[-1]).astype(np.float32), kind)

    def blended_apart(self, uid, painter_id, kind, mode, values, coverage):
        """The color a layer inside a folder that Painter composites apart shows in Normal mode, True when its own mode does the same,
        or None when that is not known."""
        return None

    def anchor_source(self, uid, layer, content):
        """Put a layer that only feeds an anchor in a folder that shows nothing: TextureCraft's anchors read the
        stack, not the layer, and record nothing of a layer whose channels are disabled."""
        layer["channels"] = {channel: {"mode": "Normal", "opacity": 1.0} for channel in content}
        anchor = self.effect(layer["name"], "Anchor")
        black = {channel: {"Uniform": [0.0] * 3} for channel in content}
        children = [
            self.add_layer("Empty", {"Fill": {"sources": black, "projection": UV_PROJECTION}}, layer["channels"]),
            layer["id"],
            self.add_layer("Anchor", "Paint", layer["channels"], content_effects=[anchor]),
        ]
        self.anchors[uid] = anchor["id"]
        channels = {channel: {"mode": "Passthrough", "opacity": 1.0} for channel in content}
        hidden = {"enabled": True, "background": "Black", "effects": []}
        return self.add_layer(f"{layer['name']} (anchor source)", {"Group": {"children": children, "collapsed": False}}, channels, mask=hidden)

    def has_paint(self, uid):
        """Whether a Passthrough layer shows something of its own, its effects being hidden."""
        edit_node(uid, SHOW_ALONE_PY)
        found = any(self.export(uid, channel, "scalar")[1].any() for channel in self.modes[str(uid)])
        edit_node(uid, SHOW_AGAIN_PY)
        return found

    def lighting(self, uid, layer, lighting):
        """The Baked Lighting Stylized filter over the stack as a folder, or None when the layer has paint of its own.

        TextureCraft's filter shades differently, so Painter's light is kept as a light map, which leaves the
        layers below editable, and the filter itself is in the folder too, hidden.
        """
        lit, _ = self.export(uid, "basecolor", "color", 16)
        self.show(lighting["uid"], False)
        unlit, _ = self.export(uid, "basecolor", "color", 16)
        has_paint = self.has_paint(uid)
        self.show(lighting["uid"], True)
        if has_paint:
            return None

        def base_color(mode):
            return {"BaseColor": {"mode": mode, "opacity": 1.0}}

        anchor = self.effect("Stack below", "Anchor")
        below = {"BaseColor": {"Anchor": {"anchor": anchor["id"], "channel": "BaseColor"}}}
        light = self.effect(lighting["filter"], {"Filter": {"BakedLighting": baked_lighting(lighting["parameters"])}})
        children = [
            self.add_layer("Stack below", "Paint", base_color("Normal"), content_effects=[anchor]),
            self.add_layer(
                "Live lighting (TextureCraft's look)",
                {"Fill": {"sources": below, "projection": UV_PROJECTION}},
                base_color("Normal"),
                visible=False,
                content_effects=[light],
            ),
        ]
        full = np.full(lit.shape[:2], 65535, np.uint16)
        for name, mode, image in zip(("Light map: darker", "Light map: brighter"), ("Multiply", "Divide"), light_map(lit, unlit)):
            children.append(self.add_layer(name, "Paint", base_color(mode)))
            self.write(f"pixels/layer_{children[-1]}_baseColor.bin", encode_tiles, image, full, "scalar")
        opacity = layer["channels"]["BaseColor"]["opacity"]
        layer["channels"] = {"BaseColor": {"mode": "Passthrough", "opacity": opacity}}
        layer["kind"] = {"Group": {"children": children, "collapsed": False}}
        self.layers[layer["id"]] = layer
        return layer["id"]

    def convert_folder(self, sources, channels, depth, folder_modes):
        """Convert the layers of a folder: (ids, visible content, channels only a merge can reproduce).

        Painter composites a folder apart, then blends it. TextureCraft folders are always
        see-through, so the first layer with content takes the folder's mode and the others stay
        right as long as they do not look through that content.
        """
        ids, content, unfaithful = [], {}, set()
        outer, self.unsafe = self.unsafe, set()
        for position, source in enumerate(sources):
            if source["uid"] in self.choices.skipped_layers:
                continue
            self.above.append([over["uid"] for over in sources[position + 1 :] if over["enabled"] and over["uid"] not in self.choices.skipped_layers])
            inherited = {channel: mode for channel, mode in folder_modes.items() if channel not in content}
            child_ids, child_content = self.convert_layer(source, channels, depth, inherited)
            self.above.pop()
            ids += child_ids
            for channel, (mode, is_full) in child_content.items():
                if channel in content and channel in folder_modes:
                    folder_mode = folder_modes[channel]
                    is_same = mode == folder_mode and mode in ADDITIVE_MODES | {"Normal"}
                    if not is_same and not (folder_mode == "Normal" and content[channel][1]):
                        unfaithful.add(channel)
                is_alone = channel not in content or content[channel][0] == mode
                content[channel] = (mode if is_alone else "Mixed", is_full or (channel in content and content[channel][1]))
        unfaithful |= self.unsafe & folder_modes.keys()
        self.unsafe = outer | (self.unsafe - folder_modes.keys())
        return ids, content, unfaithful

    def convert_layer(self, source, channels, depth, inherited):
        """Convert one layer or folder: the ids to put in its place (bottom to top) and its visible
        content, channel -> (blend mode, whether it covers everything)."""
        uid, name = source["uid"], source["name"]
        self.progress(f"  {'  ' * depth}{name}")
        blends = {
            channel: {"mode": blend_mode(self.modes[str(uid)][painter_id]["mode"]), "opacity": self.modes[str(uid)][painter_id]["opacity"] / 100}
            for painter_id, (channel, _, _) in channels.items()
            if painter_id in self.modes[str(uid)]
        }
        layer_id = self.new_id()
        layer = {"id": layer_id, "name": name, "visible": source["enabled"], "channels": blends}
        layer["mask"], is_white = self.mask(uid) if source["hasMask"] else (None, True)
        layer["geometry_mask"] = self.details[str(uid)]["meshes"]
        covers_all = not layer["geometry_mask"] and (is_white or not layer["mask"]["enabled"])

        def visible(content):
            if not source["enabled"]:
                return {}
            return {
                channel: (inherited.get(channel, blends[channel]["mode"]), is_full and covers_all and blends[channel]["opacity"] == 1)
                for channel, is_full in content.items()
                if blends[channel]["mode"] != "Disable" and blends[channel]["opacity"] > 0
            }

        placed = []
        if source.get("layers") and depth < MAX_FOLDER_DEPTH:
            folder_modes = {}
            for channel, blend in blends.items():
                mode = inherited.get(channel) if source["enabled"] else None
                mode = mode or (blend["mode"] if blend["mode"] != "Passthrough" else None)
                if mode and mode != "Disable":
                    folder_modes[channel] = mode
            apart = self.apart(uid, channels, folder_modes) if source["enabled"] else {}
            folder_modes |= dict.fromkeys(apart, "Normal")
            anchors = dict(self.anchors)
            outer = self.mixed
            self.mixed = outer | {c for c, b in blends.items() if not covers_all or b != {"mode": "Passthrough", "opacity": 1}}
            children, content, unfaithful = self.convert_folder(source["layers"], channels, depth + 1, folder_modes)
            self.mixed = outer
            if source["enabled"]:
                unfaithful = self.end_folder(uid, channels, children, blends, apart, unfaithful)
                layer["channels"] = blends = {
                    channel: {**blend, "mode": "Passthrough"} if channel in apart and unfaithful is not True and channel not in unfaithful else blend
                    for channel, blend in blends.items()
                }
            if unfaithful or not source["enabled"]:
                self.anchors = anchors  # a hidden folder records nothing for the layers outside it
            folder = {**layer, "kind": {"Group": {"children": children, "collapsed": source.get("collapsed", False)}}}
            if not unfaithful:
                self.layers[layer_id] = folder
                shown = visible({channel: is_full for channel, (_, is_full) in content.items() if channel in blends})
                for channel, (mode, is_full) in shown.items():
                    if mode == "Passthrough" and content[channel][0] == "Normal":
                        shown[channel] = "Normal", is_full
                return [layer_id], shown
            if unfaithful is not True and source["enabled"] and not self.reads_anchors(children, unfaithful):
                # Only these channels are merged, the folder goes on showing the others
                folder["channels"] = {channel: blend for channel, blend in blends.items() if channel not in unfaithful}
                self.layers[layer_id] = folder
                shown = {channel: is_full for channel, (_, is_full) in content.items() if channel in folder["channels"]}
                kept_ids, kept = [layer_id], visible(shown)
                blends = {channel: dict(blends[channel]) for channel in blends if channel in unfaithful}
                layer_id = self.new_id()
                layer = {**layer, "id": layer_id, "name": f"{name} ({', '.join(blends)})", "channels": blends}
                if source["hasMask"]:
                    layer["mask"] = self.mask(uid)[0]
                self.warnings.append(f'folder "{name}": {", ".join(blends)} merged into one layer to keep its look, the other channels stay in the folder')
                merged_ids, merged = self.convert_content(source, layer, blends, channels, depth, inherited, visible)
                return kept_ids + merged_ids, kept | merged
            # The merged layer gives the right look; its source layers stay available in a hidden folder
            folder |= {"id": self.new_id(), "name": f"{name} (source layers)", "visible": False}
            if source["hasMask"]:
                layer["mask"] = self.mask(uid)[0]  # its own copy, whose anchor points are those of the layers outside
            folder["channels"] = {channel: {"mode": "Passthrough", "opacity": 1.0} for channel in blends}
            self.layers[folder["id"]] = folder
            placed.append(folder["id"])
            self.warnings.append(f'folder "{name}": merged into one layer to keep its look, its own layers are in the hidden folder beside it')

        ids, content = self.convert_content(source, layer, blends, channels, depth, inherited, visible)
        return [*placed, *ids], content

    def live_fill(self, uid, layer, channels, images):
        """Whether a layer could be made a fill with its images and their projection, which takes the file itself."""
        return False

    def apart(self, uid, channels, folder_modes):
        """{channel: mode} of a folder that its last layer will give, see `end_folder`; its layers are then those of a Normal folder."""
        return {}

    def end_folder(self, uid, channels, children, blends, apart, unfaithful):
        """Add to the layers of a folder what its effects and its modes `apart` do: the channels that only a merge can reproduce, or True for all."""
        return True if self.details[str(uid)].get("is_merged") else unfaithful

    def exports_below(self, source):
        """Whether the export of a Passthrough layer holds what is below it."""
        return True

    def reads_anchors(self, ids, channels):
        """Whether something in these layers reads an anchor point in one of the channels."""
        for layer in (self.layers[layer_id] for layer_id in ids):
            children = layer["kind"]["Group"]["children"] if "Group" in layer["kind"] else []
            if any(f'"channel": "{channel}"' in json.dumps(layer) for channel in channels) or self.reads_anchors(children, channels):
                return True
        return False

    def has_hidden(self, uid):
        """Whether the content of a layer has something switched off, in any channel."""
        return False

    def live_content(self, source, layer, channels, images, recolored):
        """Rebuild the content of a layer as effects, in `layer`: the ids of the layers it needs just under it, or None when it stays one image.

        `recolored` are the channels with other colors than the content, see `blended`.
        """
        return None

    def convert_content(self, source, layer, blends, channels, depth, inherited, visible):
        """Finish a layer with what it shows by itself; the same result as `convert_layer`."""
        uid, layer_id = source["uid"], layer["id"]
        details = self.details[str(uid)]
        effects = details["content_effects"]
        modes = {blend["mode"] for blend in blends.values()}
        is_lighting = is_light_map(effects, depth, modes) and "BaseColor" in blends and effects[0]["uid"] not in self.choices.frozen
        if is_lighting and self.lighting(uid, layer, effects[0]):
            self.results[uid] = self.results[effects[0]["uid"]] = "editable"
            return [layer_id], visible({"BaseColor": True})

        images, uniform, recolored = {}, {}, set()
        for painter_id, (channel, _, kind) in channels.items():
            if channel not in blends:
                continue
            values, coverage = self.export(uid, painter_id, kind)
            if not coverage.any():
                if not self.has_hidden(uid):
                    del blends[channel]
                elif blends[channel]["mode"] == "Passthrough":
                    blends[channel]["mode"] = "Normal"
                continue
            images[painter_id] = (values, coverage)
            uniform[channel] = uniform_value(values, coverage, kind)
        # A Passthrough layer exports the finished stack, which replaces everything below it.
        # shortcut: inside folders it is laid over the stack instead, slightly off where the stack is translucent
        replaced = {channel for channel in uniform if blends[channel]["mode"] == "Passthrough" and depth == 0 and self.exports_below(source)}
        content = visible({channels[painter_id][0]: bool((coverage == 65535).all()) for painter_id, (_, coverage) in images.items()})
        for channel, (mode, _) in content.items():
            content[channel] = ("Normal" if mode == "Passthrough" else mode, content[channel][1])
            blends[channel]["mode"] = content[channel][0]

        if source["enabled"]:
            for painter_id, (values, coverage) in images.items():
                channel, _, kind = channels[painter_id]
                mode = inherited.get(channel, blends[channel]["mode"])
                apart = self.blended_apart(uid, painter_id, kind, mode, values, coverage) if channel not in inherited else None
                if apart is not None:
                    if apart is not True:
                        images[painter_id], uniform[channel] = (apart, coverage), None
                        recolored.add(channel)
                        blends[channel]["mode"] = "Normal"
                    if channel in content:
                        content[channel] = ("Normal", content[channel][1])  # as far as the folder is concerned
                    continue
                if not can_blend_differ(mode, kind):
                    continue
                if channel in self.mixed:
                    # shortcut: the soft light of a folder with a mask or an opacity stays as it is, merge it too if it shows
                    if mode != "SoftLight" or kind == "signed":
                        self.unsafe.add(channel)
                    continue
                blended = self.blended(uid, painter_id, kind, mode, values, coverage, source["hasMask"], blends[channel]["opacity"])
                if blended is not None:
                    images[painter_id], uniform[channel] = (blended, coverage), None
                    recolored.add(channel)
                    blends[channel]["mode"] = "Normal"
                    if channel in content:
                        content[channel] = ("Normal", content[channel][1])

        is_opaque = all((coverage == 65535).all() for _, coverage in images.values())  # TextureCraft ignores the transparency of an image
        below = self.live_content(source, layer, channels, images, recolored)
        if below is not None:
            layer_id = layer["id"]
        elif uniform and None not in uniform.values():
            sources = {channel: {"Uniform": value} for channel, value in uniform.items()}
            layer["kind"] = {"Fill": {"sources": sources, "projection": UV_PROJECTION}}
        elif not (effects or replaced or recolored or uid in self.choices.frozen) and self.live_fill(uid, layer, channels, images):
            pass
        elif details["is_plain_image"] and self.set_name not in self.details_of_tiles and uid not in self.choices.frozen and not effects and not replaced and {channels[painter_id][2] for painter_id in images} == {"color"} and is_opaque:
            sources = {}
            for painter_id, (values, coverage) in images.items():
                channel, file_id, _ = channels[painter_id]
                sources[channel] = {"Image": {"name": f"{layer_id}_{file_id}.png"}}
                self.write(f"resources/{layer_id}_{file_id}.png", encode_png, values, coverage)
            layer["kind"] = {"Fill": {"sources": sources, "projection": UV_PROJECTION}}
        else:
            layer["kind"] = "Paint"
            for painter_id, (values, coverage) in images.items():
                channel, file_id, kind = channels[painter_id]
                backdrop = DEFAULTS.get(channel, (0.0,)) if channel in replaced else None
                self.write(f"pixels/layer_{layer_id}_{file_id}.bin", encode_tiles, values, coverage, kind, backdrop)
        self.layers[layer_id] = layer
        if layer["kind"] != "Paint":
            self.results[uid] = "editable"
        if effects and effects[-1]["type"] == "AnchorPointEffect" and source["enabled"] and modes == {"Disable"} and not layer["mask"]:
            self.results[effects[-1]["uid"]] = "editable"
            return [self.anchor_source(effects[-1]["uid"], layer, list(uniform))], {}
        return [*(below or []), layer_id, *([self.beside[layer_id]] if layer_id in self.beside else [])], content

    def mesh_map_ids(self, name):
        return json.loads(painter("js", f"JSON.stringify(alg.mapexport.meshMapIdentifiers({json.dumps(name)}))"))

    def mesh_maps(self, name, index, width, height):
        """Copy the baked mesh maps of a texture set; returns TextureCraft's names of them."""
        if not self.choices.mesh_maps:
            return []
        shrink = max(1, max(width, height) // self.choices.mesh_map_size)
        options = {"padding": "Infinite", "dilation": 0, "bitDepth": 16, "resolution": [width // shrink, height // shrink]}
        found = []
        for painter_id in self.mesh_map_ids(name):
            if painter_id in MESH_MAPS:
                map_name, file_id, comps = MESH_MAPS[painter_id]
                path = self.folder / "mesh_map.png"
                painter("js", f"alg.mapexport.saveMeshMap({json.dumps(name)}, {json.dumps(painter_id)}, {json.dumps(path.as_posix())}, {json.dumps(options)})")
                image = imagecodecs.png_decode(path.read_bytes())
                self.write(f"baked/{index}_{file_id}.bin", encode_mesh_map, self.as_opengl(image, "normal" if painter_id == "normal_base" else "color"), comps)
                path.unlink()
                found.append(map_name)
        return found

    def tile_images(self, name, maps, size):
        """Export `maps` of every UV tile; returns what reads one of them."""

        def export_map(source, map_name, file, kind):
            parts = "RGB" if kind in ("color", "normal") else "L"
            return {
                "fileName": f"{file}.$udim",
                "channels": [{"destChannel": p, "srcChannel": p, "srcMapType": source, "srcMapName": map_name} for p in parts],
                "parameters": {"bitDepth": "8" if source == "documentMap" and kind == "color" else "16"},
            }

        folder = self.folder / f"tiles_{name}"
        config = {
            "exportPath": folder.as_posix(),
            "exportShaderParams": False,
            "exportPresets": [{"name": "all", "maps": [export_map(*m) for m in maps]}],
            "exportList": [{"rootPath": name, "exportPreset": "all"}],
            "exportParameters": [{"parameters": {"fileFormat": "png", "dithering": False, "paddingAlgorithm": "infinite", "sizeLog2": size.bit_length() - 1}}],
        }
        run_python(
            "import json, substance_painter.export as export\n"
            f"done = export.export_project_textures(json.loads({json.dumps(config)!r}))\n"
            "assert done.status == export.ExportStatus.Success, done.message"
        )
        return lambda file, kind, u, v: read_image(folder / f"{file}.{1001 + u + 10 * v}.png", kind)[0]

    def merged_tiles(self, name, index, channels, texture_set):
        """Fill `texture_set`, which has UV tiles (UDIM), with one layer that holds the finished channels.

        Painter exports no single layer of such a set, only its result. TextureCraft wants the tiles side by
        side in one image, the highest row on top.
        """
        tiles, size = self.details_of_tiles[name]["tiles"], self.details_of_tiles[name]["size"]
        left, top = min(u for u, _ in tiles), max(v for _, v in tiles)
        columns, rows = max(u for u, _ in tiles) - left + 1, top - min(v for _, v in tiles) + 1
        maps = [("documentMap", painter_id, f"c{i}", kind) for i, (painter_id, (_, _, kind)) in enumerate(channels.items())]
        if self.choices.mesh_maps:
            present = self.mesh_map_ids(name)
            maps += [("meshMap", i, f"m{list(MESH_MAPS).index(i)}", "color" if MESH_MAPS[i][2] == 3 else "scalar") for i in present if i in MESH_MAPS]

        tile = self.tile_images(name, maps, size)

        def atlas(file, kind):
            image = None
            for u, v in tiles:
                values = tile(file, kind, u, v)
                if image is None:
                    image = np.zeros((rows * size, columns * size, values.shape[2]), np.uint16)
                x, y = (u - left) * size, (top - v) * size
                image[y : y + size, x : x + size] = values
            return image

        layer = self.add_layer("Painter layers (merged)", "Paint", {channel: {"mode": "Normal", "opacity": 1.0} for channel, _, _ in channels.values()})
        full = np.full((rows * size, columns * size), 65535, np.uint16)
        finished = {}
        for source, map_name, file, kind in maps:
            image = self.as_opengl(atlas(file, kind), "normal" if map_name in ("normal", "normal_base") else kind)
            if source == "documentMap":
                if channels[map_name][0] in ("Height", "Normal"):
                    finished[map_name] = image, full
                self.write(f"pixels/layer_{layer}_{channels[map_name][1]}.bin", encode_tiles, image, full, kind)
            else:
                baked, file_id, comps = MESH_MAPS[map_name]
                self.write(f"baked/{index}_{file_id}.bin", encode_mesh_map, image if comps == 3 else image[..., 0], comps)
                texture_set["baked"].append(baked)
        texture_set |= {"resolution": size, "uv_tiles": udims(tiles), "stack": [layer]}
        self.detail_layer(texture_set, channels, lambda channel, kind: finished[channel], size)

    def default_roughness(self):
        layer_id = self.new_id()
        self.layers[layer_id] = {
            "id": layer_id,
            "name": "Painter default roughness",
            "visible": True,
            "kind": {"Fill": {"sources": {"Roughness": {"Uniform": [*DEFAULTS["Roughness"]] * 3}}, "projection": UV_PROJECTION}},
            "channels": {"Roughness": {"mode": "Normal", "opacity": 1.0}},
        }
        return layer_id

    def channel_map(self, names, labels):
        """Known channels by id; user channels (which may be renamed) take the free user slots."""
        user = iter(range(32))
        channels = {}
        for name in names:
            known = CHANNELS.get(name.lower().replace(" ", ""))
            if not known:
                slot = next(user)
                known = (f"User{slot}", f"user{slot}", "scalar")
                own, *part = name.split(" ")
                label = " ".join([labels.get(own, own), *part])
                if (became := f'channel "{label}" became User {slot}') not in self.warnings:
                    self.warnings.append(became)
            channels[name] = known
        return channels

    def keeps_tiled_layers(self, name):
        """Whether the layers of a texture set with UV tiles are converted: Painter exports no single one."""
        return False

    def prepare(self, material):
        """Called before a texture set is converted."""

    def convert_set(self, material, index, number):
        """A texture set of the project file, from what `prepare` leaves of its layers."""
        self.progress(f" {material['name']}")
        self.set_name = material["name"]
        if len(material["stacks"]) > 1:
            self.warnings.append(f'"{material["name"]}": only the first of {len(material["stacks"])} layered stacks was converted')
        self.prepare(material)
        stack = material["stacks"][0]
        channels = self.channel_map(stack["channels"], stack.get("labels", {}))
        width, height = material["resolution"]
        tiles = self.details_of_tiles.get(material["name"])
        has_tiles = bool(tiles) and not self.keeps_tiled_layers(material["name"])
        layers = [self.default_roughness()] if "roughness" in stack["channels"] and not has_tiles else []
        if not has_tiles:
            layers += self.convert_folder(stack["layers"], channels, 0, {})[0]
        texture_set = {
            "name": material["name"],
            "material": index,
            "resolution": width,
            "channels": [[channel, FORMATS[kind]] for channel, _, kind in channels.values()],
            "stack": layers,
            "height_to_normal": "Sharp" if material.get("is_sharp", True) else "Smooth",
            "height_strength": HEIGHT_STRENGTH,
            "baked": [] if has_tiles else self.mesh_maps(material["name"], number, width, height),
        }
        if has_tiles:
            self.merged_tiles(material["name"], number, channels, texture_set)
        else:
            if height != width and not tiles:
                texture_set["resolution_height"] = height
            if tiles:
                texture_set |= {"resolution": tiles["size"], "uv_tiles": udims(tiles["tiles"])}
            self.detail_layer(texture_set, channels, lambda channel, kind: self.finished(material["name"], channel, kind), tiles and tiles["size"])
        return texture_set

    def convert(self, project, name):
        details, document = project
        self.details, self.modes, self.details_of_tiles = details["layers"], document["modes"], details["uv_tiles"]
        self.is_directx = details["is_directx"]
        for uid in self.choices.skipped_layers:
            self.show(uid, False)
        glb, materials = self.mesh()

        # Texture sets can be renamed in Painter, the mesh keeps the original material names
        indexes = {name: materials.index(original) for name, original in details["materials"].items() if original in materials}
        for unused in details["materials"].keys() - indexes.keys():
            self.warnings.append(f'texture set "{unused}" was left out: the mesh does not use it')

        wanted = indexes.keys() if self.choices.texture_sets is None else indexes.keys() & self.choices.texture_sets
        texture_sets = []
        for material in sorted((m for m in document["materials"] if m["name"] in wanted), key=lambda m: indexes[m["name"]]):
            known, warned = set(self.layers), len(self.warnings)
            try:
                texture_sets.append(self.convert_set(material, indexes[material["name"]], len(texture_sets)))
            except DAMAGES as error:  # the others are worth having
                self.finish_writes()
                self.layers = {layer_id: layer for layer_id, layer in self.layers.items() if layer_id in known}
                self.above, self.mixed = [], set()
                self.warnings[warned:] = [f'texture set "{material["name"]}" could not be converted: {error}']
        if not texture_sets and wanted:
            raise ConversionError(self.warnings[-1])

        for channel in sorted(self.unsafe):
            self.warnings.append(f'channel "{channel}": a blend mode inside a masked folder may look slightly different')
        self.finish_writes()
        self.link_instances()
        size = sum(entry.file_size for entry in self.archive.infolist())
        if size > OPEN_LIMIT:
            self.warnings.append(f"the project takes {size / 2**30:.0f} GiB in memory: raise TextureCraft's open limit in its settings first")
        project = {
            "format_version": 3,
            "name": name,
            "mesh": "mesh.glb",
            "mesh_file": f"{name}.glb",
            "normal_format": "DirectX" if self.is_directx else "OpenGl",
            "texture_sets": texture_sets,
            "layers": self.layers,
            "next_id": self.next_id,
            "display": {},
        }
        self.archive.writestr("mesh.glb", glb)
        self.archive.writestr("project.json", json.dumps(project, ensure_ascii=False, indent=1))
        for effect in (e for layer in self.details.values() for e in layer["content_effects"] + layer["mask_effects"]):
            self.results.setdefault(effect["uid"], "pixels")


def udims(tiles):
    return sorted(1001 + u + 10 * v for u, v in tiles)


def is_light_map(effects, depth, modes):
    return depth == 0 and modes == {"Passthrough"} and len(effects) == 1 and effects[0].get("filter") == "baked_lighting_stylized"


@contextmanager
def opened_copy(spp):
    """Open a temporary copy of a project in Painter, which autosaves beside the project it opens."""
    with tempfile.TemporaryDirectory(prefix="spp2tcraft_", ignore_cleanup_errors=True) as temporary:
        folder = Path(temporary)
        copy = shutil.copyfile(spp, folder / "project.spp")
        run_python(f"import substance_painter.project as p\np.open({copy.as_posix()!r})")
        try:
            wait_until(project_ready, 900, "Painter did not finish opening the project")
            yield folder
        finally:
            run_python("import substance_painter.project as p\np.is_open() and p.close()")


def read_project(folder):
    """The layers, effects and mesh of the project open in Painter, as (details, document)."""
    run_python(f"FOLDER = {folder.as_posix()!r}\n{DETAILS_PY}")
    details = json.loads((folder / "details.json").read_text("utf-8"))
    if details["mesh_error"]:
        raise ConversionError(f"mesh export failed: {details['mesh_error']}")
    document = json.loads(painter("js", STRUCTURE_JS))
    run_python(f"FOLDER = {folder.as_posix()!r}\n{NORMAL_FORMAT_PY}")
    normal = read_image(next((folder / "normal").glob("*.png")), "normal")[0]
    shutil.rmtree(folder / "normal")
    details["is_directx"] = bool(np.median(normal[..., 1]) < 32768)
    return details, document


def forecast(project):
    """What becomes of each layer and effect, by texture set, top to bottom as Painter shows them.

    `fate` is "editable", "test" (editable if TextureCraft gives the same pixels) or "pixels", and `painterFate` the same
    when Painter does the conversion. Without Painter, `spp_offline.read_file` tells it for the effects of masks.
    """
    details, document = project
    is_split = details.get("keeps_tiles", False)  # whether the layers over UV tiles stay apart; Painter always merges them

    def effect(found, place, is_top, is_light):
        fate = "pixels"
        is_furbrush = found.get("filter") == "Furbrush_Filter"
        if found["type"] == "AnchorPointEffect" or is_light or (is_top and is_furbrush and found["is_plain"]):
            fate = "editable"
        elif is_top and not is_furbrush and found["type"] in ("FilterEffect", "LevelsEffect"):
            fate = "test"
        return {**{key: found.get(key) for key in ("uid", "name", "type", "filter")}, "place": place, "fate": found.get("fate", fate), "painterFate": fate, "twin": TWINS.get(found.get("filter"))}

    def layer(source, depth, has_tiles):
        merged = has_tiles and not is_split
        info = details["layers"][str(source["uid"])]
        modes = {blend_mode(blend["mode"]) for blend in document["modes"][str(source["uid"])].values()}
        is_light = is_light_map(info["content_effects"], depth, modes)
        effects = [effect(e, "content", False, is_light) for e in info["content_effects"]]
        # Mask effects are rebuilt from the top down to the first one that cannot be
        is_top = True
        for found in reversed(info["mask_effects"]):
            effects.append(effect(found, "mask", is_top, False))
            is_top = is_top and effects[-1]["painterFate"] == "test"
        if info["node"] == "GroupLayerNode":
            kind = "folder"
        elif is_light:
            kind = "light"
        elif info["node"] == "FillLayerNode" and info["fill"] == "SourceUniformColor" and not info["content_effects"]:
            kind = "color"
        elif info["is_plain_image"] and not info["content_effects"]:
            kind = "image"
        else:
            kind = "paint" if info["node"] == "PaintLayerNode" else "texture"
        if model := details["layers"].get(str(info.get("model"))):
            kind = "color" if model["fill"] == "SourceUniformColor" else "image" if model["is_plain_image"] else "folder" if model["node"] == "GroupLayerNode" else kind
        fates = {}
        if "fate" in info and not merged:  # told by `spp_offline.read_file`
            kind = {"SourceUniformColor": "color", "SourceBitmap": "image"}.get(info["fill"], kind)
            fates = {"fate": info["fate"], "painterFate": "editable" if kind in ("folder", "light") else "pixels"}
        if merged:
            kind = "merged"
        if has_tiles:
            effects = [{**e, "fate": "pixels" if merged else e["fate"], "painterFate": "pixels"} for e in effects]
            fates = fates and {**fates, "painterFate": "pixels"}
        layers = [layer(child, depth + 1, has_tiles) for child in reversed(source.get("layers") or [])]
        return {"uid": source["uid"], "name": source["name"], "visible": source["enabled"], "kind": kind, **fates, "has_mask": source["hasMask"], "effects": effects, "layers": layers}

    return [
        {"name": m["name"], "resolution": m["resolution"], "layers": [layer(child, 0, m["name"] in details["uv_tiles"]) for child in reversed(m["stacks"][0]["layers"])]}
        for m in document["materials"]
    ]


def convert_opened(folder, project, name, output, choices=None, progress=print):
    """Convert the project open in Painter; returns the converter, for its warnings and results."""
    if output.exists():
        raise ConversionError(f"{output} already exists")
    partial = output.with_name(output.name + ".part")
    try:
        with zipfile.ZipFile(partial, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive, ThreadPoolExecutor(1) as pool:
            converter = Converter(folder, archive, pool, choices or Choices(), progress)
            converter.convert(project, name)
        partial.rename(output)
    finally:
        partial.unlink(missing_ok=True)
    return converter
