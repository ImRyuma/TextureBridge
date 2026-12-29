"""The layers of an .spp in the form Painter describes them, see `read_project` in spp2tcraft."""

import re

# Channel bit -> Painter's name of it
CHANNEL_NAMES = {
    1 << 0: "basecolor",
    1 << 1: "height",
    1 << 2: "specular",
    1 << 3: "opacity",
    1 << 4: "emissive",
    1 << 5: "displacement",
    1 << 6: "glossiness",
    1 << 7: "roughness",
    1 << 8: "anisotropylevel",
    1 << 9: "anisotropyangle",
    1 << 10: "transmissive",
    1 << 11: "reflection",
    1 << 12: "ior",
    1 << 13: "metallic",
    1 << 22: "normal",
    1 << 23: "ambientOcclusion",
    1 << 24: "diffuse",
    1 << 25: "specularlevel",
    1 << 26: "blendingmask",
    1 << 27: "scattering",
    1 << 28: "sheenopacity",
    1 << 29: "sheenroughness",
    1 << 30: "sheencolor",
    1 << 40: "coatopacity",
    1 << 41: "coatcolor",
    1 << 42: "coatroughness",
    1 << 43: "coatspecularlevel",
    1 << 44: "coatnormal",
    1 << 45: "scatteringcolor",
    1 << 46: "translucency",
    1 << 47: "specularedgecolor",
    1 << 48: "absorptioncolor",
} | {1 << (14 + i): f"user{i}" for i in range(8)}
MODES = """Disable|Replace|Normal|Darken|Multiply|Color burn|Linear burn|Lighten|Screen|Color dodge|Linear dodge|Overlay|Soft light|Hard light
Vivid light|Linear light|Pin light|Difference|Exclusion|Tint|Saturation|Color|Value|Divide|Inverse divide|Passthrough|Normal map combine
Normal map detail|Normal map inverse detail|Subtract|Inverse subtract|Signed addition""".replace("\n", "|").split("|")
DEFAULT_MODES = {"height": "Linear dodge", "normal": "Normal map detail", "ambientOcclusion": "Multiply"}
EFFECT_TYPES = {
    "DataActionAnchor": "AnchorPointEffect",
    "DataActionFilterLevels": "LevelsEffect",
    "DataActionFilterCompareOp": "CompareMaskEffect",
    "DataActionFilterProcedural": "FilterEffect",
    "DataActionFilterColorSelection": "ColorSelectionEffect",
    "DataActionGroup": "PaintEffect",
    "DataActionFill": "FillEffect",
}


COLOR_FORMATS = (0, 2, 4, 6, 8)  # of a channel in the document


def blending(bit, blends):
    """(mode, opacity) of a channel in a list of DataBlending."""
    for blend in blends:
        if blend["channelTypes"] & bit:
            return MODES[blend["blendingMode"]], blend["opacity"]
    return DEFAULT_MODES.get(CHANNEL_NAMES.get(bit), "Normal"), 1.0


def substance_name(procedural):
    """ "resource://shelf/file/graph?version=..." -> "graph"."""
    return re.sub(r"\?.*", "", procedural["urlToSbsRes"]).split("/")[-1]


def tweaks(procedural):
    return {tweak["identifier"]: plain(tweak["value"]) for tweak in procedural["tweaks"]}


def plain(value):
    return list(value) if isinstance(value, tuple) else value


def is_generator(action):
    return action[""] == "DataActionFill" and bool(action["tags"] & 4)


def grid_of(material):
    """(first column, highest row, columns, rows) of the UV tiles of a texture set, which its images hold side by side."""
    if not material.get("useUVTiles"):
        return 0, 0, 1, 1
    across, up = zip(*(tile["indices"] for tile in material["uvTiles"]))
    return min(across), max(up), max(across) - min(across) + 1, max(up) - min(up) + 1


def tile_size(material):
    """(width, height) of a UV tile, or of the texture set without. TextureCraft gets every tile at the size of the largest."""
    sizes = [tile["resolutionLog2"] if tile["resolutionOverridden"] else material["resolutionLog2"] for tile in material["uvTiles"]] if material.get("useUVTiles") else []
    return tuple(1 << max(lengths) for lengths in zip(*(sizes or [material["resolutionLog2"]])))


def levels_of(levels):
    names = {"inputMinimum": "input_min", "inputMaximum": "input_max", "gamma": "gamma", "outputMinimum": "output_min", "outputMaximum": "output_max"}
    values = {name: levels[key][0] for key, name in names.items()}
    return {**values, "clamp": bool(levels["clamp"])}


def furbrush_pattern(action):
    for given in action["procedural"]["sourcesInputs"]:
        if given["input"]["identifier"] == "Fur-Height":
            source = given["source"]
            if source[""] == "DataSourceUniform":
                return {"color": list(source["color"])}
            if source[""] == "DataSourceReference":
                return {"anchor": source["reference"]["source"], "channel": "BaseColor", "source": source}
    return None


def default_name(action, kind):
    """What Painter calls an effect that was not renamed, in English."""
    for source in (action, *action.get("sources", ())):
        if source.get("procedural"):
            return substance_name(source["procedural"])
    return {
        "AnchorPointEffect": "Anchor",
        "LevelsEffect": "Levels",
        "CompareMaskEffect": "Compare mask",
        "PaintEffect": "Paint",
        "FilterEffect": "Filter",
        "GeneratorEffect": "Generator",
        "ColorSelectionEffect": "Color selection",
    }.get(kind, "Fill")


def effects(actions):
    """The visible effects over the first item, which is the layer's or mask's own content, bottom to top."""
    found = []
    for action in (actions or {"items": []})["items"][1:]:
        if not action.get("enabled", True):
            continue
        kind = "GeneratorEffect" if is_generator(action) else EFFECT_TYPES[action[""]]
        effect = {"uid": action["uid"], "type": kind, "name": action.get("label") or default_name(action, kind)}
        if kind == "FilterEffect" and action["procedural"]:  # none while no filter is chosen
            effect["filter"] = substance_name(action["procedural"])
            effect["parameters"] = tweaks(action["procedural"])
            if effect["filter"] == "Furbrush_Filter":
                effect["pattern"] = furbrush_pattern(action)
                effect["is_plain"] = blending(0xFFFFFFFF, action["perChannelBlending"]) in (("Normal", 1), ("Replace", 1))
        elif kind == "LevelsEffect" and all(len(set(value)) == 1 for value in action["levels"].values() if isinstance(value, tuple)):
            effect["levels"] = levels_of(action["levels"])
        found.append(effect)
    return found


def fill_kind(layer):
    first = layer["actions"]["items"][0]
    if first[""] != "DataActionFill":
        return None
    kinds = {source[""] for source in first["sources"]}
    names = {"DataSourceUniform": "SourceUniformColor", "DataSourceBitmap": "SourceBitmap", "DataSourceReference": "SourceReference"}
    return names.get(kinds.pop(), "SourceSubstance") if len(kinds) == 1 else "mixed" if kinds else None


def is_plain_image(layer):
    first = layer["actions"]["items"][0]
    if fill_kind(layer) != "SourceBitmap" or first["projection"] != 0:
        return False
    placed = first["uvTransformation"]
    return placed["scaleFactors"] == (1, 1) and placed["rotation"] == 0 and placed["translation"] == (0, 0) and placed["scaleMode"] == 0


def is_folder(layer):
    return layer[""] == "DataLayerGroup"


def walk(layers):
    for layer in layers:
        yield layer
        if is_folder(layer):
            yield from walk(layer["subStack"]["items"])


def layer_details(layer):
    actions = layer.get("actions")
    is_own = layer[""] == "DataLayerColor"
    return {
        "mask_enabled": layer["maskActions"] is not None and bool(layer["maskEnabled"]),
        "meshes": ["?"] if layer["enabledMeshList"] or not layer["enabledMeshDefault"] else None,
        "content_effects": effects(actions),
        "mask_effects": effects(layer["maskActions"]),
        "is_plain_image": is_own and is_plain_image(layer),
        "node": {"DataLayerGroup": "GroupLayerNode", "DataLayerInstance": "InstanceLayerNode"}.get(
            layer[""], "FillLayerNode" if is_own and actions["items"][0][""] == "DataActionFill" else "PaintLayerNode"
        ),
        "fill": fill_kind(layer) if is_own else None,
        "model": layer.get("model"),  # of an instance
    }


def read_project(spp):
    """The same (details, document) as spp2tcraft.read_project."""
    details = {"uv_tiles": {}, "layers": {}, "materials": {}, "is_directx": spp.is_directx, "versions": spp.versions}
    document = {"materials": [], "modes": {}}
    for material in spp.materials:
        name = material["sceneMaterialName"]
        details["materials"][name] = name
        if material["useUVTiles"]:
            details["uv_tiles"][name] = {"tiles": sorted(tile["indices"] for tile in material["uvTiles"]), "size": max(tile_size(material))}
        stacks = []
        for stack in material["stacks"]:
            bits = [channel["type"] for channel in stack["channels"]]
            names = {bit: CHANNEL_NAMES.get(bit, f"channel{bit}") for bit in bits}

            def entry(layer):
                uid = str(layer["uid"])
                details["layers"][uid] = layer_details(layer)
                document["modes"][uid] = {}
                for bit in bits:
                    mode, opacity = blending(bit, layer["perChannelBlending"])
                    document["modes"][uid][names[bit]] = {"mode": mode, "opacity": opacity * 100}
                found = {"uid": layer["uid"], "name": layer["label"], "enabled": bool(layer["enabled"]), "hasMask": layer["maskActions"] is not None}
                if is_folder(layer):
                    found["layers"] = [entry(child) for child in layer["subStack"]["items"]]
                    found["collapsed"] = bool(layer.get("GUIcollapsedState"))
                return found

            labels = {names[channel["type"]]: channel["userName"] for channel in stack["channels"] if channel.get("userName")}
            stacks.append({"channels": [names[bit] for bit in sorted(bits)], "bits": sorted(bits), "labels": labels, "layers": [entry(layer) for layer in stack["stack"]["items"]]})
        # Without the setting, a file is older than the sharp method
        is_sharp = material.get("height2NormalMethod") == 1
        document["materials"].append({"name": name, "resolution": [1 << size for size in material["resolutionLog2"]], "stacks": stacks, "is_sharp": is_sharp})
    return details, document
