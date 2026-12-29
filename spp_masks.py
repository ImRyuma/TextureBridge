"""Rebuilds a mask of Painter as TextureCraft effects, one for each action, that compose to the same pixels.

TextureCraft goes through the effects of a mask from bottom to top with a single gray value and no alpha, which it only
clamps at the end: value += (blend(value, effect) - value) * coverage * opacity. Its anchor points can be read by the
effects above them in the same mask. All of this was measured with texturecraft-cli 0.7.4.
"""

import numpy as np

import spp_effects
import spp_fills
import spp_filters
import spp_generators
import spp_offline
import spp_project
import spp_twins
from spp2tcraft import CHANNELS, MESH_MAPS, UV_PROJECTION, blend_mode, encode_tiles, furbrush_curve, levels_curve, soft_light, tone_curve
from spp_file import BAKED_USAGES
from spp_fills import alike
from spp_stack import BLENDS
from spp_twins import box_blurred

MASK = spp_effects.MASK
GRAY = np.float32([0.3, 0.59, 0.11])  # of a color, for TextureCraft
CHANGED = 1 / 1024  # a pixel that changes less is left out of the pixels of an effect
NOTHING = {"uid": None, "enabled": 0}
# An effect that reads neither the neighbors of a pixel nor another image is found as a curve of all the grays
CURVES = {"levels", "invert", "clamp", "contrast_luminosity", "histogram_scan", "gradient", "grayscale_conversion", spp_effects.FURBRUSH}
THRESHOLDS = ("greater", "greaterOrEqual", "lower", "lowerOrEqual")
TWINS = {*CURVES, "threshold", "smoothstep", "blur", "color selection"}
GENERATORS = {"light", "mg_ambient_occlusion", "mg_curvature", "mg_position", "mg_mask_editor", "mg_uv_border_distance", "3d_linear_gradient"}
NEUTRAL = {"level": 0.5, "softness": 0.25, "noise_amount": 0.0, "noise_scale": 8.0, "seed": 7, "direction": [0.0, 1.0, 0.0], "invert": False}


def u16(values):
    return (np.clip(values, 0, 1) * 65535 + 0.5).astype(np.uint16)


# The modes that Painter computes another way
TC_BLENDS = {
    **BLENDS,
    "SoftLight": soft_light,
    "LinearLight": BLENDS["SignedAddition"],
    "Divide": lambda b, s: b / np.maximum(s, 1e-6),
    "InverseDivide": lambda b, s: s / np.maximum(b, 1e-6),
}


def blended(below, layer, mode):
    result = TC_BLENDS[mode](below, layer)
    return np.clip(result, 0, 1) if mode in ("ColorBurn", "ColorDodge", "VividLight") else result


def composed(below, drawn, mode, opacity):
    """What TextureCraft's masks give; `drawn` is (values, alpha)."""
    return below + (blended(below, drawn[0], mode) - below) * drawn[1][..., None] * opacity




def fate(action):
    """What can become of an action before anything is computed, see spp2tcraft.forecast."""
    name = action[""]
    if name in ("DataActionGroup", "DataActionAnchor") or "procedural" in action and not action["procedural"]:
        return "editable"
    if name != "DataActionFill":
        return "test" if spp_effects.filter_name(action) in TWINS else "pixels"
    source = action["sources"][0] if action["sources"] else {"": "DataSourceUniform"}
    return "editable" if source[""] == "DataSourceUniform" else "test"


class MaskBuilder:
    """The effects of one mask, from bottom to top; `missing` tells the actions that could not be computed."""

    def __init__(self, converter, layer):
        self.converter, self.renderer, self.layer = converter, converter.renderer, layer
        self.material = self.renderer.materials[layer["uid"]]
        self.size = self.renderer.size(self.material)
        self.grid, self.tile_size = spp_project.grid_of(self.material), spp_project.tile_size(self.material)[::-1]
        self.effects, self.missing = [], []
        self.image = np.full((1, 1, 1), layer["maskInitial"], np.float32), np.ones((1, 1), np.float32)
        self.overflows = False  # what the effects give so far leaves 0..1
        self.close = None  # a live fill that is nearly the one being converted
        self.items = layer["maskActions"]["items"]
        if layer["maskInitial"] not in (0, 1):
            self.add("Fill", self.fill({"Uniform": [layer["maskInitial"]] * 3}))

    @property
    def value(self):
        return np.clip(self.image[0] * self.image[1][..., None], 0, 1)

    def build(self):
        for position, action in enumerate(self.items):
            self.convert(action, position)
        is_enabled = bool(self.layer["maskEnabled"])
        if (self.layer["uid"], MASK) in self.renderer.recovered:
            before, target = self.value, self.renderer.mask(self.layer)[..., None]
            self.pixels(spp_offline.RESULT_NAME, before, target)
            self.image = target, np.ones((1, 1), np.float32)
        covers_all = float(self.value.min()) > 1 - CHANGED
        if self.converter.on_some_tiles(self.layer):  # TextureCraft has no such setting
            if not is_enabled:
                is_enabled, self.effects = True, [{**effect, "visible": False} for effect in self.effects]
                if self.layer["maskInitial"] != 1:
                    self.add("White", self.fill({"Uniform": [1.0] * 3}))
            self.paint("UV tile mask", np.zeros((1, 1, 1), np.float32), 1 - self.renderer.tile_mask(self.layer))
            covers_all = False
        return {"enabled": is_enabled, "background": "White" if self.layer["maskInitial"] == 1 else "Black", "effects": self.effects}, covers_all

    def fill(self, source, projection=UV_PROJECTION, **more):
        return {"Fill": {"source": source, "projection": projection, **more}}

    def add(self, name, kind, blend="Normal", opacity=1.0, visible=True):
        self.effects.append({**self.converter.effect(name, kind, blend), "opacity": opacity, "visible": visible})
        return self.effects[-1]["id"]

    def paint(self, name, values, alpha, *blending):
        found = self.add(name, "Paint", *blending)
        if alpha.any():
            values, alpha = np.broadcast_to(values, (*self.size, 1)), np.broadcast_to(alpha, self.size)
            self.converter.write(f"pixels/mask_{found}.bin", encode_tiles, u16(values), u16(alpha), "scalar")

    def after(self, action, position):
        """The mask after an action, as the renderer computes it."""
        return self.renderer.actions(self.layer, [action] if position == 0 else [NOTHING, action], MASK, self.image)

    def convert(self, action, position):
        kind, is_shown = action[""], bool(action.get("enabled", True))
        name = action.get("label") or spp_project.default_name(action, spp_project.EFFECT_TYPES.get(kind))
        if kind == "DataActionAnchor":
            return self.anchor(name, action["uid"], is_shown)
        is_drawn = kind in ("DataActionGroup", "DataActionFill")
        if kind == "DataActionGroup" and not action["subStack"]["items"]:
            if position:
                self.add(name, "Paint", visible=is_shown)
                self.converter.results[action["uid"]] = "editable"
            return None
        action = {**action, "enabled": True}
        try:
            image = self.after(action, position)
            drawn = self.renderer.actions(self.layer, [{**action, "perChannelBlending": []}], MASK, None) if is_drawn else None
        except Exception as error:  # reported with the texture set, like the layers that cannot be computed
            mode, opacity = spp_offline.effect_blending(action, MASK) if position else ("Normal", 1.0)
            if not self.hidden_twin(name, action, "Normal" if mode == "Passthrough" else blend_mode(mode), opacity, not position):
                self.add(f"{name} (not computed)", "Paint", visible=False)
            self.converter.results[action["uid"]] = "pixels"
            if is_shown:
                self.missing.append(f"{name} ({spp_offline.reason_of(error)})")
            return None
        if self.overflows and is_shown:
            self.add("Clamp", {"Filter": {"Clamp": {"min": 0.0, "max": 1.0}}})
            self.overflows = False
        before, target = self.value, np.clip(image[0] * image[1][..., None], 0, 1)
        blending = spp_offline.effect_blending(action, MASK) if position else ("Normal", 1.0)
        first = len(self.effects)
        if is_drawn:
            is_live = self.draw(name, action, drawn, before, target, is_shown, *blending)
        else:
            is_live = action["uid"] not in self.converter.choices.frozen and self.filter(name, action, position, before, target, *blending)
            if not is_live:
                self.pixels(name, before, target)
                if close := self.close_filter(action):
                    self.add(f"{name} (live, close)", close, visible=False)
        for effect in self.effects[first:]:
            effect["visible"] &= is_shown
        self.converter.results[action["uid"]] = "editable" if is_live else "pixels"
        if is_shown:
            self.image = image
        return None

    def pixels(self, name, before, target):
        """The pixels an effect changes, as they come out."""
        is_changed = (np.abs(target - before) > CHANGED)[..., 0]
        self.paint(name, target, is_changed.astype(np.float32))

    # Paint and fills

    def draw(self, name, action, drawn, before, target, is_shown, mode, opacity):
        if drawn is None:  # a fill without its anchor point
            self.add(name, "Paint")
            return True
        mode = "Normal" if mode == "Passthrough" else blend_mode(mode)
        result = composed(before, drawn, mode, opacity)
        if not alike(np.clip(result, 0, 1), target):
            weight = drawn[1] * opacity
            values = np.clip(before + (target - before) / np.maximum(weight, 1e-4)[..., None], 0, 1)
            if alike(composed(before, (values, drawn[1]), "Normal", opacity), target):
                self.paint(name, values, drawn[1], "Normal", opacity)
            else:
                self.pixels(name, before, target)
            return False
        self.overflows |= is_shown and bool(result.min() < -CHANGED or result.max() > 1 + CHANGED)
        if action[""] == "DataActionFill":
            covers_all = mode in ("Normal", "Replace") and opacity == 1 and drawn[1].min() == 1
            if action["uid"] not in self.converter.choices.frozen and self.live_fill(name, action, drawn, mode, opacity, covers_all):
                return True
            self.paint(name, *drawn, mode, opacity)
            if self.close:
                self.add(f"{name} (live, close)", self.close, mode, opacity, visible=False)
                self.close = None
            self.hidden_twin(name, action, mode, opacity, covers_all)
            return False
        self.paint(name, *drawn, mode, opacity)
        return True

    def hidden_twin(self, name, action, mode, opacity, covers_all):
        """Beside the pixels of a generator, the one of TextureCraft with the nearest settings, to work on the mask again."""
        source = action["sources"][0] if action[""] == "DataActionFill" and action["sources"] else {"": None}
        if source[""] != "DataSourceProcedural":
            return False
        effects, _ = self.twin(source["procedural"], covers_all)
        if effects:
            self.converter.twins += 1
            self.add_twin(name, effects, mode, opacity, False)
        return bool(effects)

    def live_fill(self, name, action, drawn, mode, opacity, covers_all):
        source = action["sources"][0]
        if source[""] == "DataSourceReference":
            found, curve = self.live_anchor(source, drawn[0], covers_all)
            if found:
                self.add(name, self.fill(found), mode, opacity)
                if curve:
                    self.add(f"{name} (levels)", curve)
            return bool(found)
        if source[""] == "DataSourceProcedural" and spp_generators.is_known(source["procedural"]):
            return self.live_generator(name, source["procedural"], drawn[0], mode, opacity, covers_all)
        if drawn[0].size == 1 and drawn[1].min() == 1:
            return bool(self.add(name, self.fill({"Uniform": [float(drawn[0].flat[0])] * 3}), mode, opacity))
        if source[""] == "DataSourceUniform":
            live = spp_fills.live_color(self.converter, action, np.broadcast_to(drawn[1], self.size))
            found = live and self.fill({"Uniform": [float(drawn[0].flat[0])] * 3}, live["projection"], sampling=live["sampling"])
        else:
            found = self.live_image(action, source, drawn)
        return bool(found and self.add(name, found, mode, opacity))

    def live_anchor(self, source, values, has_levels=False):
        """(an anchor point as a source, the levels it needs above it or None) when TextureCraft reads the same grays, or (None, None)."""
        uid = source["reference"]["source"]
        anchor = self.converter.anchors.get(uid)
        layer, place, end = self.renderer.anchors.get(uid, (None, None, None))
        if not anchor or self.renderer.materials[layer["uid"]] is not self.material:
            return None, None
        if place == "maskActions":  # any channel gives the gray of a mask
            channel, gray = "BaseColor", self.renderer.mask(layer, end)[..., None]
        else:
            bit = spp_effects.anchored_channel(source, MASK)
            known, content = CHANNELS.get(spp_project.CHANNEL_NAMES.get(bit, "").lower()), self.renderer.content(layer, bit)
            if not known or content is None or known[0] not in self.converter.anchor_channels.get(uid, (known[0],)):
                return None, None
            channel, gray = known[0], spp_offline.decoded(content[0], known[2])
            gray = (gray if gray.shape[-1] == 1 else (gray @ GRAY)[..., None]) * content[1][..., None]
        found = {"Anchor": {"anchor": anchor, "channel": channel}}
        if alike(gray, values):
            return found, None
        if not has_levels:
            return None, None
        gray, values = (u16(np.broadcast_to(image, (*self.size, 1))) for image in (gray, values))
        chosen = source["levels"]
        is_gray = all(len(set(value)) == 1 for value in chosen.values() if isinstance(value, tuple))
        curve = is_gray and levels_curve(gray, values, spp_project.levels_of(chosen)) or tone_curve(gray, values)
        return (found, curve) if curve else (None, None)

    def live_image(self, action, source, drawn):
        found = spp_fills.live_image(self.converter, action, source, "scalar", (drawn[0], np.broadcast_to(drawn[1], self.size)))
        if not found or found["alpha"]:  # which image fills of masks ignore
            return None
        fill = self.fill(found["source"], found["projection"], sampling=found["sampling"])
        if not found["is_exact"]:
            self.close = fill
            return None
        return fill

    def live_generator(self, name, procedural, values, mode, opacity, covers_all):
        """The generators that give the same with the mesh maps of the converted project."""
        kind, sources = spp_project.substance_name(procedural), {given["input"]["identifier"]: given["source"] for given in procedural["sourcesInputs"]}
        stored = self.converter.stored_map
        if kind == "light":
            p = spp_effects.settings_of(procedural)
            has_position = p["light_attenuation"] > 0
            maps = {id(sources.get(given)): self.mesh_map(given) for given in ("world_space_normals", "position")[: 1 + has_position]}
            if any(image is None for image in maps.values()):
                return False
            read = lambda source: maps.get(id(source), np.zeros((1, 1, 3), np.float32))  # noqa: E731
            if not alike(spp_generators.generated(procedural, self.size, read), values):
                return False
            light = {
                "horizontal": p["Horizontal_Angle"] * 360 % 360,
                "vertical": p["Vertical_Angle"] * 360 % 360,
                "glossiness": p["Highlight_Glossiness"],
                "highlightLevel": p["Highlight_Level"],
                "attenuation": p["light_attenuation"],
            }
            inputs = {}
            if has_position:  # TextureCraft would take the bounds of the mesh, not those of the baked map
                image = self.converter.mask_image(("position", self.material["uid"]), stored("position"))
                if not image:
                    return False
                inputs = {"inputs": {"Position": {"Image": {"name": image}}}}
            return bool(self.add(name, {"Generator": {"kind": "Direction", **NEUTRAL, "invert": bool(p["invert"]), "light": light, **inputs}}, mode, opacity))
        effects, shown = self.twin(procedural, covers_all)
        if shown is None or not alike(shown, values, 4 / 255):
            return False
        self.add_twin(name, effects, mode, opacity)
        return True

    def mesh_map(self, painter_id):
        """One as TextureCraft reads it, or None."""
        found = self.converter.stored_map(painter_id)
        return None if found is None else spp_twins.sampled(found, self.size)

    def twin(self, procedural, covers_all):
        """The effects of TextureCraft that stand for a generator, see spp_twins."""
        sources = {given["input"]["identifier"]: given["source"] for given in procedural["sourcesInputs"]}

        def read(source):
            def compute(part, _):
                found = self.renderer.generator_source(self.tile_size, part)(source)
                found = found, np.ones(found.shape[:2], np.float32)
                return found if part is None or found[1].shape == (1, 1) else spp_offline.resized(found, self.tile_size)

            return self.renderer.by_tile(self.material, compute)[0]

        own = {id(source): key for key, source in sources.items() if key in MESH_MAPS}

        def pixels(source):
            found = self.mesh_map(own[id(source)]) if id(source) in own else read(source)
            if found is None:
                raise spp_effects.Unsupported("generator without its mesh map")
            return found

        def anchor(key):
            source = sources.get(key)
            if not source or source[""] != "DataSourceReference" or not self.converter.anchors.get(source["reference"]["source"]):
                return None
            channel = CHANNELS.get(spp_project.CHANNEL_NAMES.get(spp_effects.anchored_channel(source, MASK), "").lower(), ("Height",))[0]
            return {"Anchor": {"anchor": self.converter.anchors[source["reference"]["source"]], "channel": channel}}

        def image(key, found):
            uid = self.material["uid"] if key in MESH_MAPS else id(procedural)
            return self.converter.mask_image((key, uid, found.shape), found)

        maps = spp_twins.Shown(procedural, self.size, pixels, lambda: self.renderer.mesh_mask(self.material, self.size))
        try:
            return spp_twins.Twins(maps, image, anchor).of(procedural, covers_all)
        except spp_effects.Unsupported:  # settings of an unknown version, or no mesh map
            return None, None

    def add_twin(self, name, effects, mode, opacity, visible=True):
        for position, (label, kind, blend, amount) in enumerate(effects):
            label = name if len(effects) == 1 else label
            blending = (mode, opacity) if len(effects) == 1 else (blend, amount)
            self.add(label if visible else f"{label} (TextureCraft)", kind, *blending, visible)

    # Filters

    def filter(self, name, action, position, before, target, mode, opacity):
        kind = spp_effects.filter_name(action)
        if "procedural" in action and not action["procedural"]:
            return bool(self.add(name, {"Filter": "Empty"}))
        if mode not in ("Normal", "Replace") or self.image[1].min() < 1:
            return False
        if kind == "color selection":
            return self.live_selection(name, action, before, target)
        p = spp_effects.settings_of(action["procedural"]) if action.get("procedural") else {}
        found = spp_filters.exact(kind, p)
        if found:
            pass
        elif kind == "threshold":
            found = {"Filter": {"Threshold": {"level": p["threshold"], "mode": THRESHOLDS[p["mode"]]}}}
        elif kind == "smoothstep":
            found = {"Filter": {"Smoothstep": {"min": p["min"], "max": p["max"]}}}
        elif kind == "blur":
            found = self.live_blur(p, before, target, opacity, position)
        elif kind in CURVES:
            found = self.live_curve(action)
        if found:
            return bool(self.add(name, found, "Normal", opacity))
        return kind == spp_effects.FURBRUSH and opacity == 1 and self.live_fur(name, action, p)

    def live_selection(self, name, action, before, target):
        """A selection on the baked ID map, whose tolerance is one of each component for TextureCraft."""
        baked = [extra["urlToBitmapRes"] for extra in self.material["additionalMaps"] if BAKED_USAGES.get(extra["usage"]) == "id"]
        source, chosen = action["sourceBitmap"], [color["value"] for color in action["selectedColors"]]
        stored = self.converter.stored_map("id") if chosen and source and source["urlToBitmapRes"] in baked else None
        if stored is None:
            return False
        found = {"ColorSelection": {"colors": [list(color) for color in chosen], "tolerance": action["tolerance"]}}
        colors = spp_effects.placed(stored, self.size, filtering=spp_effects.NEAREST)[0]
        shown = np.zeros((*self.size, 1), np.float32)
        for color in chosen:
            shown[(np.abs(colors - np.float32(color)) <= found["ColorSelection"]["tolerance"]).all(-1)] = 1
        for blend, result in (("Normal", shown), ("Lighten", np.maximum(before, shown)), ("Subtract", np.maximum(before - shown, 0))):
            if alike(result, target):
                return bool(self.add(name, found, blend))
        return False

    def close_filter(self, action):
        """The filter of TextureCraft with the nearest settings, or None."""
        if not action.get("procedural") or any(given["source"] for given in action["procedural"]["sourcesInputs"]):  # an image of its own
            return None
        return spp_filters.close(spp_effects.filter_name(action), spp_effects.settings_of(action["procedural"]))

    def live_curve(self, action):
        """What a filter makes of every gray, as a curve."""
        ramp = np.linspace(0, 1, 65536, dtype=np.float32).reshape(256, 256, 1)
        try:
            after, _ = spp_effects.apply_filter({**action, "perChannelBlending": []}, (ramp, np.ones(ramp.shape[:2], np.float32)), MASK, self.renderer.spp, self.material)
        except spp_effects.Unsupported:  # it reads another image
            return None
        ramp, after = u16(ramp), u16(after)
        levels = action.get("levels") if all(len(set(value)) == 1 for value in action.get("levels", {}).values() if isinstance(value, tuple)) else None
        return (levels_curve(ramp, after, spp_project.levels_of(levels)) if levels else None) or tone_curve(ramp, after)

    def live_blur(self, p, before, target, opacity, position):
        if self.size[0] != self.size[1] or self.grid[2:] != (1, 1):  # TextureCraft blurs across the UV tiles, Painter does not
            return None
        before = np.broadcast_to(before, (*self.size, 1))
        length = 2.64 * p["intensity"] * self.size[1] / 512  # of the four boxes of Painter's blur
        radius = round((np.sqrt(1 + 2 * length * length / 3) - 1) / 2)
        # The two blurs differ a little, which a contrast above would make visible
        most = 0.01 if any(action[""].startswith("DataActionFilter") for action in self.items[position + 1 :]) else 0.02
        if radius < 1 or not alike(before + (box_blurred(before, radius, p["blur_tilling"]) - before) * opacity, target, most):
            return None
        return {"Filter": {"Blur": {"radius": radius * 2048 / self.size[1], "wrap": bool(p["blur_tilling"])}}}

    def live_fur(self, name, action, p):
        """Furbrush over an anchored pattern. The curve of the pattern is made under the rest of the mask, which reads it."""
        given = next((one["source"] for one in action["procedural"]["sourcesInputs"] if one["input"]["identifier"] == "Fur-Height"), None)
        if not given or given[""] != "DataSourceReference":
            return False
        pattern = self.live_anchor(given, spp_effects.fur_pattern(action["procedural"], lambda what, which: self.renderer.read(self.layer, what, which)))[0]
        if not pattern:
            return False
        curve = furbrush_curve(p["Pattern_Hardness"], p["Pattern_Peak"], p["Fur_Strengh"], p["invert"])
        effects, self.effects = self.effects, []
        self.add("Fur pattern", self.fill(pattern))
        self.add("Fur strength and contrast", {"Levels": dict(zip(("in_low", "in_high", "out_low", "out_high"), curve), gamma=1.0)})
        fur = self.add("Fur", "Anchor")
        self.add("Mask", self.fill({"Uniform": [float(self.layer["maskInitial"])] * 3}))
        self.effects += effects
        self.add(name, self.fill({"Anchor": {"anchor": fur, "channel": "BaseColor"}}), "Subtract")
        low = p["cutoff_low"]
        high = max(low + (1 - low) * p["cutoff_high"], low + 1e-4)
        self.add("Fur color cutoff", {"Levels": {"in_low": low, "in_high": high, "gamma": 1.0, "out_low": 0.0, "out_high": 1.0}})
        return True

    def anchor(self, name, uid, is_shown):
        if self.overflows and is_shown:  # Painter limits what is read
            self.add("Clamp", {"Filter": {"Clamp": {"min": 0.0, "max": 1.0}}})
            self.overflows = False
        found = self.add(name, "Anchor", visible=is_shown)
        self.converter.results[uid] = "editable"
        if is_shown and not self.missing and self.converter.records(self.layer):
            self.converter.anchors[uid] = found
