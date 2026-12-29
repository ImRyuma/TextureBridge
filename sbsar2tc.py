"""Convert Substance archives (.sbsar) to TextureCraft library files.

TextureCraft cannot run a .sbsar, so Painter runs it on a plain square and the result is saved as
- a smart material (.tcmat) for materials and textures: its channels as images, at the settings chosen;
- a smart mask (.tcmask) for filters that change each gray on its own, and for Furbrush: editable effects.
Everything else depends on the mesh or on the pixels around, and no file can hold that.
"""

import json
import tempfile
import zipfile
from contextlib import contextmanager
from pathlib import Path

import imagecodecs
import numpy as np

from spp2tcraft import (
    CHANNELS,
    FORMATS,
    TWINS,
    UV_PROJECTION,
    ConversionError,
    encode_tiles,
    furbrush_effects,
    painter,
    project_ready,
    read_image,
    run_python,
    tone_curve,
    uniform_value,
    wait_until,
)

PLANE = """o plane
v -1 0 1
v 1 0 1
v 1 0 -1
v -1 0 -1
vt 0 0
vt 1 0
vt 1 1
vt 0 1
vn 0 1 0
usemtl plane
f 1/1/1 2/2/1 3/3/1 4/4/1
"""

# Kept between calls in Painter's own Python
SETUP_PY = """
import json, sys, types
import substance_painter.layerstack as ls, substance_painter.resource as resource, substance_painter.textureset as ts
import substance_painter.colormanagement as colors
tool = sys.modules["sbsar2tc"] = types.ModuleType("sbsar2tc")
stack = ts.all_texture_sets()[0].all_stacks()[0]
state = {"graphs": {}, "layer": None}

MESH_INPUTS = {"ambient_occlusion", "curvature", "normal_base", "world_space_normals", "position", "thickness", "id", "height"}

def plain(value):
    return {"color": list(value.sRGB)} if hasattr(value, "sRGB") else list(value) if isinstance(value, tuple) else value

def parameters(source):
    found = []
    for name, prop in source.get_properties().items():
        settings = prop.properties()
        if name in ("$pixelsize", "$outputsize", "$time") or not settings.get("visible", True):
            continue
        found.append({
            "name": name, "label": prop.label() if name != "$randomseed" else "Random seed", "widget": prop.widget_type(),
            "value": plain(prop.value()), "choices": prop.enum_values(), "description": settings.get("description") or "",
            "min": settings.get("min"), "max": settings.get("max"), "step": settings.get("step"),
        })
    return found

def new_layer():
    if state["layer"]:
        ls.delete_node(ls.get_node_by_uid(state["layer"]))
    layer = ls.insert_fill(ls.InsertPosition.from_textureset_stack(stack))
    state["layer"] = layer.uid()
    return layer

def as_filter(layer, graph):
    return ls.insert_filter_effect(ls.InsertPosition.inside_node(layer, ls.NodeStack.Mask), graph)

def place(layer, graph):
    # As what it can be: (source, kind)
    try:
        return as_filter(layer, graph).get_source(), "filter"
    except ValueError:
        pass
    try:
        layer.set_material_source(graph)
        source = layer.get_material_source()
    except ValueError:
        layer.set_source(ts.ChannelType.BaseColor, graph)
        source = layer.get_source(ts.ChannelType.BaseColor)
    return source, "mesh" if MESH_INPUTS & set(source.image_inputs) else "material"

def preset_parameters(graph, preset):
    layer = new_layer()
    layer.add_mask(ls.MaskBackground.White)
    source, _ = place(layer, state["graphs"][graph])
    source.apply_preset(preset)
    return parameters(source)

def inspect(path):
    package = None
    for usage in ("FILTER", "BASE_MATERIAL", "GENERATOR", "PROCEDURAL", "TEXTURE", "ALPHA"):
        try:
            package = resource.import_session_resource(path, getattr(resource.Usage, usage))
            break
        except ValueError:
            pass
    if package is None:
        raise ValueError("Painter cannot read this file")
    found = []
    for graph in package.children() or [package]:
        identifier = graph.identifier()
        layer = new_layer()
        layer.add_mask(ls.MaskBackground.White)
        source, kind = place(layer, identifier)
        state["graphs"][identifier.name] = identifier
        found.append({
            "id": identifier.name, "name": identifier.name.split("/")[-1], "kind": kind, "inputs": source.image_inputs,
            "outputs": source.image_outputs, "parameters": parameters(source), "presets": source.get_preset_list(),
        })
    return found

def configure(source, values, preset):
    if preset:
        source.apply_preset(preset)
    current = source.get_parameters()
    changed = {}
    for name, value in values.items():
        if isinstance(value, dict):
            value = colors.Color(*value["color"])
        elif isinstance(current[name], (int, float, bool)):
            value = type(current[name])(value)
        else:
            value = tuple(colors.Color(*v["color"]) if isinstance(v, dict) else v for v in value)
        changed[name] = value
    if changed:
        source.set_parameters(changed)

def place_material(graph, values, preset, size):
    layer = new_layer()
    ts.all_texture_sets()[0].set_resolution(ts.Resolution(size, size))
    layer.set_material_source(state["graphs"][graph])
    source = layer.get_material_source()
    configure(source, values, preset)
    present = {channel.name for channel in stack.all_channels()}
    names = {channel.name.lower(): channel for channel in ts.ChannelType.__members__.values()}
    aliases = {"ambient_occlusion": "ao", "ambientocclusion": "ao", "specularlevel": "specularlevel", "specular_level": "specularlevel"}
    keys = [aliases.get(output.lower(), output.lower()) for output in source.image_outputs]
    if "basecolor" in keys:  # the older specular workflow says the same thing again
        keys = [key for key in keys if key not in ("diffuse", "specular", "glossiness")]
    # A texture with a single unnamed output goes to the base color
    wanted = {names[key].name: names[key] for key in keys if key in names} or {"BaseColor": ts.ChannelType.BaseColor}
    for channel in wanted.values():
        if channel.name not in present:
            color = channel.name in ("Emissive", "Specular", "Diffuse", "ScatteringColor", "SheenColor", "CoatColor", "SpecularEdgeColor", "AbsorptionColor")
            stack.add_channel(channel, ts.ChannelFormat.sRGB8 if color else ts.ChannelFormat.L16)
    layer.active_channels = set(wanted.values())
    return layer.uid()

def place_filter(graph, values, preset, image, size):
    layer = new_layer()
    ts.all_texture_sets()[0].set_resolution(ts.Resolution(size, size))
    layer.add_mask(ls.MaskBackground.Black)
    fill = ls.insert_fill(ls.InsertPosition.inside_node(layer, ls.NodeStack.Mask))
    fill.set_source(None, resource.import_session_resource(image, resource.Usage.TEXTURE).identifier())
    node = as_filter(layer, state["graphs"][graph])
    configure(node.get_source(), values, preset)
    return layer.uid(), node.uid(), node.get_source().get_parameters()

tool.__dict__.update(inspect=inspect, preset_parameters=preset_parameters, place_material=place_material, place_filter=place_filter, plain=plain)
"""

SIZE = 1024  # of the image filters are measured with


@contextmanager
def opened_plane():
    """A project with a plain square open in Painter, for `inspect` and `convert`."""
    with tempfile.TemporaryDirectory(prefix="sbsar2tc_", ignore_cleanup_errors=True) as temporary:
        folder = Path(temporary)
        (folder / "plane.obj").write_text(PLANE)
        run_python(f"import substance_painter.project as p\np.create({(folder / 'plane.obj').as_posix()!r})")
        try:
            wait_until(project_ready, 300, "Painter did not create its test project")
            run_python(SETUP_PY)
            yield folder
        finally:
            run_python("import substance_painter.project as p\np.is_open() and p.close()")


def call(folder, expression):
    """The value of `expression`, which can use the functions of SETUP_PY as `tool`."""
    answer = folder / "answer.json"
    run_python(
        f"import json, sys\ntool = sys.modules['sbsar2tc']\nresult = {expression}\n"
        f"open({answer.as_posix()!r}, 'w', encoding='utf-8').write(json.dumps(result, default=tool.plain))"
    )
    return json.loads(answer.read_text("utf-8"))


def target(graph):
    """What a graph becomes: ("tcmat" | "tcmask" | "maybe" | None, the TextureCraft effect to use instead)."""
    twin = TWINS.get(graph["name"].lower())
    if graph["kind"] == "material":
        return "tcmat", twin
    if graph["kind"] == "filter":
        return "tcmask" if graph["name"] == "Furbrush_Filter" else "maybe", twin
    return None, twin


def inspect(folder, path):
    """The graphs of an archive, with their parameters and what each becomes."""
    graphs = call(folder, f"tool.inspect({Path(path).as_posix()!r})")
    for graph in graphs:
        graph["target"], graph["twin"] = target(graph)
    return graphs


def export(folder, uid, channel, kind):
    path = folder / "export.png"
    options = {"padding": "Infinite", "dilation": 0, "keepAlpha": True, "bitDepth": 8 if kind == "color" else 16}
    painter("js", f"alg.mapexport.save({json.dumps([uid, channel])}, {json.dumps(path.as_posix())}, {json.dumps(options)})")
    image = read_image(path, kind)
    path.unlink()
    return image


def save(output, name, size, channels, layer, entries, root=None, mesh="builtin:none"):
    """Write a smart material or smart mask: a project without mesh that holds one layer, or all those of the folder `root`, by id."""
    if output.exists():
        raise ConversionError(f"{output} already exists")
    if root is None:
        layer = {1: {"id": 1, "name": name, "visible": True, "mask": None, **layer, "channels": {c: {"mode": "Normal", "opacity": 1.0} for c, _ in channels}}}
    texture_set = {"name": name, "material": 0, "resolution": size, "channels": channels, "stack": [root or 1]}
    project = {
        "format_version": 3,
        "name": name,
        "mesh": mesh,
        "normal_format": "OpenGl",
        "texture_sets": [texture_set],
        "layers": layer,
        "next_id": max(100, *(layer_id + 100 for layer_id in layer)),
        "display": {},
    }
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        archive.writestr("project.json", json.dumps(project, ensure_ascii=False))
        for entry, data in entries.items():
            archive.writestr(entry, data)


def convert_material(folder, graph, values, preset, size, output):
    uid = call(folder, f"tool.place_material({graph['id']!r}, {values!r}, {preset!r}, {size})")
    channels, sources, entries = [], {}, {}
    for painter_id in json.loads(painter("js", "JSON.stringify(alg.mapexport.documentStructure().materials[0].stacks[0].channels)")):
        known = CHANNELS.get(painter_id.lower().replace(" ", ""))
        if not known:
            continue
        channel, file_id, kind = known
        pixels, coverage = export(folder, uid, painter_id, kind)
        if not coverage.any():
            continue
        channels.append([channel, FORMATS[kind]])
        value = uniform_value(pixels, coverage, kind)
        if value:
            sources[channel] = {"Uniform": value}
            continue
        if (coverage != 65535).any():
            pixels = np.dstack([np.broadcast_to(pixels, (*pixels.shape[:2], 3)), coverage])
        image = f"{file_id}.png"
        entries[f"resources/{graph['name']}_{image}".replace(" ", "_")] = imagecodecs.png_encode(
            (pixels // 257).astype(np.uint8) if kind == "color" else pixels.squeeze()
        )
        sources[channel] = {"Image": {"name": f"{graph['name']}_{image}".replace(" ", "_")}}
    if not sources:
        raise ConversionError("this graph gives no channel TextureCraft knows")
    save(output, output.stem, size, channels, {"kind": {"Fill": {"sources": sources, "projection": UV_PROJECTION}}}, entries)


def test_image():
    """Every gray in a random place, so that a filter that reads neighbors cannot pass for a curve."""
    grays = np.linspace(0, 65535, SIZE * SIZE).round().astype(np.uint16)
    return np.random.default_rng(1).permutation(grays).reshape(SIZE, SIZE)


def convert_filter(folder, graph, values, preset, output):
    ids = iter(range(2, 100))

    def new_effect(name, kind, blend="Normal"):
        return {"id": next(ids), "name": name, "visible": True, "kind": kind, "blend": blend, "opacity": 1.0}

    (folder / "test.png").write_bytes(imagecodecs.png_encode(test_image()))
    uid, node, settings = call(
        folder, f"tool.place_filter({graph['id']!r}, {values!r}, {preset!r}, {(folder / 'test.png').as_posix()!r}, {SIZE})"
    )
    entries = {}
    if graph["name"] == "Furbrush_Filter":
        paint = new_effect("Paint", "Paint", "InverseSubtract")
        black, full = np.zeros((SIZE, SIZE, 1), np.uint16), np.full((SIZE, SIZE), 65535, np.uint16)
        entries[f"pixels/mask_{paint['id']}.bin"] = encode_tiles(black, full, "scalar")
        effects = furbrush_effects(settings, {"Uniform": [0.0] * 3}, paint, new_effect)
    else:
        after, _ = export(folder, uid, "mask", "scalar")
        run_python(f"import substance_painter.layerstack as ls\nls.get_node_by_uid({node}).set_visible(False)")
        before, _ = export(folder, uid, "mask", "scalar")
        curve = tone_curve(before, after)
        if not curve:
            raise ConversionError("NOT_A_CURVE")
        effects = [new_effect("Paint", "Paint"), new_effect(graph["name"], curve)]
    mask = {"enabled": True, "background": "Black", "effects": effects}
    save(output, output.stem, SIZE, [["BaseColor", "Srgb8"]], {"kind": "Paint", "mask": mask}, entries)


def convert(folder, graph, values, preset, size, output):
    """Write the TextureCraft file of a graph from `inspect` at the settings `values` (name -> value)."""
    if graph["target"] == "tcmat":
        convert_material(folder, graph, values, preset, size, output)
    elif graph["target"]:
        convert_filter(folder, graph, values, preset, output)
    else:
        raise ConversionError("NEEDS_THE_MESH")
