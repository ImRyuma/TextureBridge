"""Rebuilds the content of a layer of Painter as TextureCraft effects, one for each action, that compose to the same pixels.

Measured with texturecraft-cli 0.7.4, in each channel of a layer:
- colors are in linear light, heights from 0 to 1 for the filters and from -1 to 1 for the blend modes. Painter's filters mostly
  see colors in sRGB: two levels around a filter take the colors there and back.
- a paint or a fill goes over what is below as usual in Normal mode. The other modes blend with all of what is below as soon as
  that has any alpha, where Painter does it in proportion: only edges can tell.
- filters keep the alpha, except the blur, which weighs colors by it. Their opacity counts, their blend mode does not.
- nothing is limited to 0..1 between two effects.
- an effect can leave channels out, so what differs in one channel does not cost the others their settings.
- a Passthrough layer does not give its effects what is below it. A fill that reads an anchor point put just under it does.
- generators only work in masks. A fill that reads an anchor point in the mask of a layer without channels, just under it, gets their gray.
"""

import json

import numpy as np

import spp_effects
import spp_fills
import spp_filters
import spp_generators
import spp_masks
import spp_offline
import spp_project
import spp_twins
from spp2tcraft import CHANNELS, OTHER_MODES, TABLES, UV_PROJECTION, baked_lighting, blend_mode, encode_tiles, levels_curve, light_map, tone_curve
from spp_effects import kind_of

CONTENT_MEMORY = 2 << 30  # of the pixels that separate effects add, as TextureCraft holds them
TWINS = {"levels", "invert", "clamp", "contrast_luminosity", "histogram_scan", "gradient", "grayscale_conversion", "threshold", "smoothstep", "blur", "hsl_perceptive"}
GRAYS = ("desaturation", "channelsWeights", "average", "max", "min")
# The curve of sRGB as levels, exact but near black, where it stays within 3/255; black itself does not move
TOE = 0.055
DARKEST = (TOE / (1 + TOE)) ** 2.4
SAMPLING = {"filtering": "BilinearHq", "wrap": "Repeat", "scale": "Tiling"}


def fate(action):
    """What can become of an action before anything is computed, see spp2tcraft.forecast."""
    kind = spp_masks.fate(action)
    if action[""] in ("DataActionGroup", "DataActionAnchor", "DataActionFill"):
        return kind
    return "test" if spp_effects.filter_name(action) in TWINS else kind if kind == "editable" else "pixels"


def alike(a, b):
    """Whether two images (values, alpha) differ by 1/255 at most on average, and by 4/255 nearly everywhere."""
    gaps = [np.abs(a[0] * a[1][..., None] - b[0] * b[1][..., None]).max(-1), np.abs(a[1] - b[1])]
    return all(gap.mean() <= 1 / 255 and (gap > 4 / 255).mean() <= 0.01 for gap in gaps)


def is_opaque(material, alpha):
    """Whether nearly nothing is transparent, but for the UV tiles that a texture set does not have."""
    exists = np.True_
    if material.get("useUVTiles") and alpha.shape != (1, 1):
        (left, top, columns, rows), tiles = spp_project.grid_of(material), {tuple(tile["indices"]) for tile in material["uvTiles"]}
        exists = np.array([[(left + x, top - y) in tiles for x in range(columns)] for y in range(rows)])
        exists = exists[np.arange(alpha.shape[0])[:, None] * rows // alpha.shape[0], np.arange(alpha.shape[1]) * columns // alpha.shape[1]]
    return ((alpha < 0.996) & exists).mean() <= 0.005


def has_several(layer):
    """Whether the content of a layer is more than one paint or one color, which stay as they are."""
    items = layer["actions"]["items"]
    if spp_project.is_folder(layer) or not items:
        return False
    first = items[0]
    if not first.get("enabled", True):
        return True
    is_empty = first[""] == "DataActionGroup" and not first["subStack"]["items"]
    if len(items) > 1:
        return len(items) > 2 or not is_empty or items[1][""] != "DataActionAnchor"
    if first[""] == "DataActionFill":
        return any(source[""] != "DataSourceUniform" for source in first["sources"])
    return first[""] != "DataActionGroup"


def weight(coverage, components):
    """The bytes TextureCraft takes for an image, which leaves the empty parts out."""
    return int(np.count_nonzero(coverage[::8, ::8])) * 64 * 2 * (components + 1)


def sparse(image, size):
    """About a million pixels of an image, enough to compare what works pixel by pixel."""
    step = max(max(size) // 1024, 1)
    return tuple(part if part.shape[:2] == (1, 1) else part[::step, ::step] for part in image)


def composed(below, drawn, mode, opacity, kind):
    """What TextureCraft's effects give, as Painter exports it, and whether that leaves 0..1; heights can."""
    (values, coverage), (layer, alpha) = ((spp_offline.decoded(image[0], kind), image[1]) for image in (below, drawn))
    a, b = (alpha * np.float32(opacity))[..., None], coverage[..., None]
    result = np.where(b > 0, spp_masks.blended(values, layer, mode), layer) if mode not in ("Normal", "Replace") else None
    drawn = b * layer + (1 - b) * layer if result is None else result
    out = a + b * (1 - a)
    values = ((1 - a) * b * values + a * drawn) / np.maximum(out, 1e-9)
    if kind == "signed":
        return (values, out[..., 0]), False
    overflows = kind != "normal" and bool((np.abs(values - 0.5) * (out > 0)).max() > 0.5 + spp_masks.CHANGED)
    return (shown(values, kind), out[..., 0]), overflows


def shown(values, kind):
    low = -1 if kind == "signed" else 0
    return spp_offline.encoded(spp_offline.normalized(np.clip(values, low, 1), kind), kind)


def levels(low, high, gamma, at_low, at_high, clamp=False):
    return {"Levels": {"in_low": low, "in_high": high, "gamma": gamma, "out_low": at_low, "out_high": at_high, "clamp": clamp}}


def filter_of(name, **settings):
    return {"Filter": {name: settings}}


INTO_SRGB = [levels(0.0, 1.0, 2.4, -TOE, 1.0), filter_of("Clamp", min=0.0, max=1.0)]
FROM_SRGB = [levels(-TOE, 1.0, 1 / 2.4, -DARKEST, 1.0)]


def changed_hsl(x, p):
    """TextureCraft's HSL when it is not perceptive."""
    hue, saturation, light = spp_effects.to_hsl(x)
    saturation, light = (v + ((1 - v) if p[key] > 0 else v) * p[key] for v, key in ((saturation, "saturation"), (light, "lightness")))
    return spp_effects.from_hsl(hue + p["hue"], saturation, light)


def solved_hsl(before, after, hue):
    """The settings of TextureCraft's HSL that turn one color into another (both in linear light), or None."""
    (from_hue, *old), (to_hue, *new) = (tuple(float(v) for v in spp_effects.to_hsl(np.float32(color))) for color in (before, after))
    saturation, lightness = ((b - a) / max(1 - a if b > a else a, 1e-6) for a, b in zip(old, new))
    if old[0] < 1e-4 < new[0]:  # a gray gets no color
        return None
    turn = (to_hue - from_hue + 0.5) % 1 - 0.5 if new[0] > 1e-4 else hue
    return {"hue": turn, "saturation": max(saturation, -1.0), "lightness": max(lightness, -1.0), "perceptive": False}


class ContentBuilder:
    """The effects of the content of one layer. Channels are computed one after the other, for the memory, then joined.

    `parts` holds for each action what its effects are: {(what they are, as text): {TextureCraft channel: (mode, opacity)}}.
    """

    def __init__(self, converter, layer, blends):
        self.converter, self.renderer, self.layer, self.blends = converter, converter.renderer, layer, blends
        self.material = self.renderer.materials[layer["uid"]]
        self.size = self.renderer.size(self.material)
        self.items = layer["actions"]["items"]
        self.parts = [{} for _ in range(len(self.items) + 1)]  # the last for `recolor`
        self.covered = {}  # TextureCraft channel -> the position under which nothing shows any more
        self.ids, self.through, self.lost, self.opaque = {}, [], {}, {}
        self.pixels_of = set()  # positions of the actions with pixels instead of settings
        self.last_label = "Color as Painter blends it"
        self.added = 0  # bytes of pixels
        self.helpers = {}  # position of a generator -> (its name, the mask of the layer that holds it, its anchor point, whether it is live)

    # One channel

    def channel(self, painter_id, known, is_through, state=None):
        """Compute one channel over `state`, by default what is below a Passthrough layer; False when it cannot be read from there."""
        channel, file_id, kind = known
        bit = spp_offline.bit_of(painter_id)
        self.at = channel, file_id, kind_of(bit, self.material), bit
        if is_through and (state is not None or self.needs_below(bit)):
            state = self.renderer.start(self.layer, bit) if state is None else state
            if state is not None:
                if not is_opaque(self.material, sparse(state, self.size)[1]):
                    return False  # the fill that reads it would hide the transparency
                self.through.append(channel)
        is_blind = False  # once something shown could not be computed: the settings of what follows are not compared any more
        for position, action in enumerate(self.items):
            if action[""] == "DataActionAnchor":
                self.opaque.setdefault(position, {})[channel] = state is not None and state[1].min() == 1
                continue
            if action[""] == "DataActionGroup" and not action["subStack"]["items"]:
                continue
            is_shown = bool(action.get("enabled", True))
            try:
                after = self.after(position, bit, state)
                drawn = self.after(position, bit, None, plain=True) if action[""] in ("DataActionGroup", "DataActionFill") else None
            except Exception as error:  # what is shown was computed before, or is known to be lost, see `prepare`
                if is_shown and (self.layer["uid"], bit) not in self.converter.empty and (self.layer["uid"], bit) not in self.renderer.recovered:
                    raise
                self.lost[position] = spp_offline.reason_of(error)
                state, is_blind = (None, True) if is_shown else (state, is_blind)
                continue
            if is_blind:
                if drawn is not None:
                    mode, opacity = spp_offline.effect_blending(action, bit)
                    self.draw_live(position, action, drawn, "Normal" if mode == "Passthrough" else blend_mode(mode), opacity)
                elif action[""] not in ("DataActionGroup", "DataActionFill"):
                    self.guess(position, action)
                continue
            if after is None:
                continue
            if action[""] in ("DataActionGroup", "DataActionFill"):
                if drawn is not None:
                    self.draw(position, action, state, drawn, after)
            else:
                self.filter(position, action, state, after)
            if is_shown:
                state = after
        self.state, self.is_blind = state, is_blind
        return True

    def complete(self):
        """Add what only the finished textures told of the channel just computed, see spp_recover."""
        bit, last = self.at[3], len(self.items)
        if (self.layer["uid"], bit) not in self.renderer.recovered:
            return
        self.last_label = spp_offline.RESULT_NAME
        found = self.renderer.content(self.layer, bit)
        if self.is_blind:
            self.covered[self.at[0]] = last
            self.paint(last, *found)
        else:
            self.cover(last, self.state, found)

    def recolor(self, painter_id, known, image):
        """Effects of a channel under the only colors that look right once the layer is blended; they are kept, without showing."""
        self.channel(painter_id, known, False)
        last, (values, alpha) = len(self.items), (part / np.float32(65535) for part in image)
        self.covered[known[0]] = last
        self.paint(last, values * 2 - 1 if self.at[2] == "signed" else values, alpha)

    def needs_below(self, bit):
        for action in self.items:
            if action.get("enabled", True) and action[""] != "DataActionAnchor":
                mode = spp_offline.effect_blending(action, bit)[0]
                # Strokes of a Passthrough paint are drawn over the colors below, and smudges read them
                is_over = action[""] == "DataActionGroup" and mode == "Passthrough" and action["subStack"]["items"]
                is_drawn = action[""] == "DataActionFill" or action[""] == "DataActionGroup"
                if is_over or not is_drawn or mode not in ("Normal", "Replace", "Passthrough"):
                    return True
        return False

    def after(self, position, bit, state, plain=False):
        """The content after an action, as the renderer computes it, or what a paint or a fill holds by itself."""
        action = {**self.items[position], "enabled": True, **({"perChannelBlending": []} if plain else {})}
        if plain:
            return spp_offline.shrunk(self.renderer.actions(self.layer, [action], bit, None))
        return spp_offline.shrunk(self.renderer.actions(self.layer, [*self.items[:position], action], bit, state, position))

    def add(self, position, what, mode="Normal", opacity=1.0):
        """Give the channel an effect; `what` lists the kinds of effects to add, or is ("paint", number of the effect)."""
        self.parts[position].setdefault(json.dumps(what), {})[self.at[0]] = mode, opacity

    def paint(self, position, values, alpha, mode="Normal", opacity=1.0, which=0, kind=None):
        """A Paint effect; a plain color takes a fill, which weighs nothing."""
        channel, file_id, channel_kind, _ = self.at
        if values.shape[:2] == alpha.shape == (1, 1) and alpha[0, 0] == 1 and kind is None:
            return self.fill(position, {"Uniform": self.uniform(values)}, None, mode, opacity)
        key = position, which
        if key not in self.ids:
            self.ids[key] = self.converter.new_id()
        self.add(position, ["paint", which], mode, opacity)
        kind = kind or channel_kind
        coverage = np.broadcast_to(alpha, self.size)
        values = np.broadcast_to(values * 0.5 + 0.5 if kind == "signed" else values, (*self.size, values.shape[-1]))
        self.added += weight(coverage, values.shape[-1])
        self.converter.write(f"pixels/layer_{self.ids[key]}_{file_id}.bin", encode_tiles, spp_offline.as_u16(values), spp_offline.as_u16(coverage), "scalar" if kind == "data" else kind)
        return None

    def uniform(self, values):
        value = TABLES[self.at[2] if self.at[2] != "data" else "scalar"][spp_offline.as_u16(values * 0.5 + 0.5 if self.at[2] == "signed" else values)[0, 0]].tolist()
        return value * 3 if len(value) == 1 else value

    def fill(self, position, source, placed, mode, opacity):
        projection, sampling = placed or (UV_PROJECTION, SAMPLING)
        self.add(position, [{"source": source, "projection": projection, "sampling": sampling}], mode, opacity)

    # Paint and fills

    def draw(self, position, action, state, drawn, after):
        kind = self.at[2]
        mode, opacity = ("Normal", 1.0) if state is None else spp_offline.effect_blending(action, self.at[3])
        mode = "Normal" if mode == "Passthrough" else blend_mode(mode)
        overflows = False
        if state is not None:
            is_known = mode in ("Normal", "Replace") or mode in spp_masks.TC_BLENDS and mode not in OTHER_MODES[kind]
            result, overflows = composed(*(sparse(image, self.size) for image in (state, drawn)), mode if is_known else "Normal", opacity, kind)
            if not is_known or not alike(result, sparse(after, self.size)):
                return self.bake(position, state, drawn, opacity, after)
        self.draw_live(position, action, drawn, mode, opacity)
        if overflows:  # Painter limits every step
            self.add(position, ["clamp"])
        return None

    def draw_live(self, position, action, drawn, mode, opacity):
        if action[""] == "DataActionFill" and action["uid"] not in self.converter.choices.frozen:
            source, placed = self.live_source(position, action, drawn)
            if source:
                self.fill(position, source, placed, mode, opacity)
                if self.at[2] == "signed" and "Image" in source:
                    self.add(position, [levels(0.0, 1.0, 1.0, -1.0, 1.0)])
                return None
        if action[""] == "DataActionFill":
            self.pixels_of.add(position)
        return self.paint(position, *drawn, mode, opacity)

    def bake(self, position, state, drawn, opacity, after):
        """A paint with the colors that give in Normal mode what Painter's mode gives."""
        kind = self.at[2]
        a, b = (drawn[1] * np.float32(opacity))[..., None], state[1][..., None]
        below, result = (spp_offline.decoded(image[0], kind) for image in (state, after))
        values = np.where(a > 1e-3, (result * after[1][..., None] - (1 - a) * b * below) / np.maximum(a, 1e-3), result)
        baked = shown(values, kind).astype(np.float32), drawn[1]
        self.pixels_of.add(position)
        if alike(composed(*(sparse(image, self.size) for image in (state, baked)), "Normal", opacity, kind)[0], sparse(after, self.size)):
            return self.paint(position, *baked, "Normal", opacity)
        return self.cover(position, state, after)

    def live_source(self, position, action, drawn):
        """(a source of a fill of TextureCraft, its projection and sampling) that gives the same image, or (None, None)."""
        found = next((source for source in action["sources"] if source["channelTypes"] & self.at[3]), None)
        if drawn[0].shape[:2] == drawn[1].shape == (1, 1) and drawn[1][0, 0] == 1:
            return {"Uniform": self.uniform(drawn[0])}, None
        if found[""] == "DataSourceReference":
            return self.live_anchor(found, drawn), None
        if found[""] == "DataSourceProcedural" and spp_twins.is_known(found["procedural"]):
            return self.live_generator(position, action, drawn), None
        channel, _, kind, _ = self.at
        alpha = np.broadcast_to(drawn[1], self.size)
        if found[""] == "DataSourceUniform":
            live = spp_fills.live_color(self.converter, action, alpha)
            return ({"Uniform": self.uniform(drawn[0])}, (live["projection"], live["sampling"])) if live and drawn[0].shape[:2] == (1, 1) else (None, None)
        is_first = not any(channel in blends for part in self.parts[:position] for blends in part.values())
        if kind == "signed" and not is_first:  # the levels that bring its image back to -1..1 would change what is below
            return None, None
        live = spp_fills.live_image(self.converter, action, found, kind, (drawn[0] * 0.5 + 0.5 if kind == "signed" else drawn[0], alpha))
        if not live or live["alpha"]:  # image fills ignore the transparency of an image
            return None, None
        if not live["is_exact"]:
            material = {"sources": {channel: live["source"]}, "projection": live["projection"], "sampling": live["sampling"]}
            self.add(position, ["twin", {"Material": material}])
            return None, None
        return live["source"], (live["projection"], live["sampling"])

    def live_anchor(self, source, drawn):
        """An anchor point as a source when TextureCraft reads the same there, or None."""
        uid, kind = source["reference"]["source"], self.at[2]
        anchor = self.converter.anchors.get(uid)
        layer, place, end = self.renderer.anchors.get(uid, (None, None, None))
        if not anchor or self.renderer.materials[layer["uid"]] is not self.material:
            return None
        if place == "maskActions":
            channel, held = "BaseColor", (self.renderer.mask(layer, end)[..., None], np.ones((1, 1), np.float32))
            if kind == "color":
                held = spp_offline.encoded(np.repeat(held[0], 3, -1), kind), held[1]
        else:
            bit = spp_effects.anchored_channel(source, self.at[3])
            known = CHANNELS.get(spp_project.CHANNEL_NAMES.get(bit, "").lower())
            if not known or known[2] != kind or known[0] not in self.converter.anchor_channels.get(uid, (known[0],)):
                return None
            channel, held = known[0], self.renderer.content(layer, bit, end)
        # The stack holds no transparency there, see Converter.anchor_source
        if kind in ("normal", "signed") and place == "maskActions" or held is None or held[1].min() < 1 or not alike(sparse(held, self.size), sparse(drawn, self.size)):
            return None
        return {"Anchor": {"anchor": anchor, "channel": channel}}

    def live_generator(self, position, action, drawn):
        """The gray of a generator as a source, or None, with the nearest one of TextureCraft kept hidden beside the pixels."""
        kind = self.at[2]
        if kind not in ("color", "scalar"):  # shortcut: heights need levels from 0..1 to -1..1, when a project has one
            return None
        if position not in self.helpers:
            builder = spp_masks.MaskBuilder(self.converter, {**self.layer, "maskInitial": 0, "maskActions": {"items": []}})
            name = action.get("label") or spp_project.default_name(action, "GeneratorEffect")
            is_live = spp_generators.is_known(action["sources"][0]["procedural"]) and builder.live_fill(name, action, (drawn[0][..., :1], drawn[1]), "Normal", 1.0, True)
            if not is_live and builder.hidden_twin(name, action, "Normal", 1.0, True):
                builder.effects = [{**effect, "visible": True} for effect in builder.effects]
            anchors = {}
            if builder.effects:
                anchors["scalar"] = builder.add(f"{name} (gray)", "Anchor")
                builder.add(f"{name} (from sRGB)", FROM_SRGB[0])
                anchors["color"] = builder.add(f"{name} (color)", "Anchor")
            self.helpers[position] = name, {"enabled": True, "background": "Black", "effects": builder.effects}, anchors, is_live
        *_, anchors, is_live = self.helpers[position]
        source = {"Anchor": {"anchor": anchors[kind], "channel": "BaseColor"}} if anchors else None
        if source and not is_live:
            self.add(position, ["twin", {"Material": {"sources": {self.at[0]: source}, "projection": UV_PROJECTION, "sampling": SAMPLING}}])
        return source if is_live else None

    # Filters

    def filter(self, position, action, state, after):
        if state is None:
            return
        frozen = action["uid"] in self.converter.choices.frozen
        found = None if frozen else self.live_filter(action, state, after)
        if found:
            kinds, opacity = found
            self.add(position, kinds, "Normal", opacity)
            return
        if after[0].shape == state[0].shape and np.array_equal(after[0], state[0]) and np.array_equal(after[1], state[1]):
            return
        self.cover(position, state, after)
        if twin := None if frozen else self.twin(action):
            self.add(position, ["twin", twin])

    def live_filter(self, action, state, after):
        """(kinds of the effects, opacity) that do in the channel what a filter does, or None."""
        name, (channel, _, kind, bit) = spp_effects.filter_name(action), self.at
        if "procedural" in action and not action["procedural"]:
            return ["empty"], 1.0
        mode, opacity = spp_project.blending(bit, action["perChannelBlending"]) if "perChannelBlending" in action else ("Normal", 1.0)
        if mode not in ("Normal", "Replace") or name not in TWINS or kind in ("normal", "data"):
            return None
        if name == "levels":
            return self.live_levels(action, state, after)
        p = spp_effects.settings_of(action["procedural"])
        if name == "blur":
            return self.live_blur(p, state, after, opacity)
        if not np.array_equal(np.broadcast_to(state[1], self.size)[::8, ::8], np.broadcast_to(after[1], self.size)[::8, ::8]):
            return None
        if name in spp_effects.COLOR_FILTERS and kind != "color":
            return None
        if kind != "color":
            curve = self.live_curve(action, bit, kind)
            return curve and ([curve], opacity)
        if name == "hsl_perceptive" and all(abs(p[key] - 0.5) < 1e-4 for key in ("hue", "saturation", "luminosity")):
            return [filter_of("Hsl", hue=0.0, saturation=0.0, lightness=0.0, perceptive=False)], opacity
        if name == "hsl_perceptive" and state[0].shape[:2] == after[0].shape[:2] == (1, 1):
            before, target = (spp_offline.decoded(image[0], kind)[0, 0].tolist() for image in (state, after))
            solved = solved_hsl(before, target, 2 * p["hue"] - 1)
            if solved and alike(after, (shown(changed_hsl(np.float32([[before]]), solved), kind), after[1])):
                return [filter_of("Hsl", **solved)], 1.0
        found = self.in_srgb(name, p) if opacity == 1 else None
        return found and ([*INTO_SRGB, *found, *FROM_SRGB], 1.0)

    def in_srgb(self, name, p):
        """The same filter in TextureCraft on colors kept in sRGB, as a list of effects."""
        if name == "hsl_perceptive":
            hue, saturation, lightness = (2 * p[key] - 1 for key in ("hue", "saturation", "luminosity"))
            # Painter's other mode adds to the saturation and the light, and its perceptive one saturates in another way
            if saturation > 1e-4 or not p["mode"] and (abs(saturation) > 1e-4 or abs(lightness) > 1e-4):
                return None
            # Painter goes towards white or black, TextureCraft only changes the light
            light = [levels(0.0, 1.0, 1.0, max(lightness, 0.0), 1 + min(lightness, 0.0), True)] if abs(lightness) > 1e-4 else []
            return [filter_of("Hsl", hue=hue, saturation=saturation, lightness=0.0, perceptive=False), *light]
        if name == "invert":
            return [{"Filter": "Invert"}] if p["invert"] else [{"Filter": "Empty"}]
        if name == "clamp":
            return [filter_of("Clamp", min=p["min"], max=p["max"])]
        if name == "smoothstep":
            return [filter_of("Smoothstep", min=p["min"], max=p["max"])]
        if name == "threshold":
            return [filter_of("Threshold", level=p["threshold"], mode=spp_masks.THRESHOLDS[p["mode"]])]
        if name == "contrast_luminosity":
            fade, half = max(0, -p["Contrast"] / 2), (1 - max(p["Contrast"], 0)) / 2
            low, high = (min(max(v + p["Luminosity"], 0), 1) for v in (fade, 1 - fade))
            return [levels(0.5 - max(half, 1e-4), 0.5 + max(half, 1e-4), 1.0, low, high, True)]
        if name == "histogram_scan":
            position = 1 - p["Position"] if p["Invert_Position"] else p["Position"]
            return [scan_levels(position, p["Contrast"])]
        if name == "grayscale_conversion":
            weights = [p[key] for key in ("Red", "Green", "Blue")]
            settings = {"mode": GRAYS[p["grayscale_type"]], "weights": [*weights, 0.0], "balance": 0.5, "contrast": 0.0, "invert": False, "customInput": False}
            return [filter_of("GrayscaleConversion", **settings), scan_levels(p["balance"], p["contrast"], p["invert"])]
        if name == "gradient":
            gray, weights = (("desaturation", None), ("channelsWeights", [0.299, 0.587, 0.114]), ("average", None), ("max", None), ("min", None))[p["grayscale_type"]]
            if p["blend_linear_srgb"]:
                return None
            settings = {"mode": gray, "weights": [*(weights or [0.33] * 3), 0.0], "balance": 0.5, "contrast": 0.0, "invert": False, "customInput": False}
            stops = sorted((p[f"color{i}_position"], i) for i in range(1, p["color_quantity"] + 1))
            colors, positions = [list(p[f"color{i}"][:3]) for _, i in stops], [position for position, _ in stops]
            return [filter_of("GrayscaleConversion", **settings), scan_levels(p["Position"], p["Contrast"], p["invert"]), filter_of("GradientMap", colors=colors, positions=positions)]
        return None

    def live_levels(self, action, state, after):
        channel, _, kind, bit = self.at
        if not action["channelTypes"] & bit:
            return None
        if any(len(set(value[: state[0].shape[-1]])) > 1 for value in action["levels"].values() if isinstance(value, tuple)):
            return None
        p = spp_project.levels_of(action["levels"])
        if kind == "signed":
            p |= {key: p[key] / 2 + 0.5 for key in ("input_min", "input_max", "output_min", "output_max")}
        low, high = p["input_min"], p["input_max"]
        if abs(high - low) < 1e-5 or p["gamma"] <= 0:
            return None
        before = spp_offline.decoded(sparse(state, self.size)[0], kind)
        before = before / 2 + 0.5 if kind == "signed" else before
        t = np.clip((before - low) / (high - low), 0, 1) ** np.float32(p["gamma"])
        values = p["output_min"] + t * (p["output_max"] - p["output_min"])
        if not alike((shown(values * 2 - 1 if kind == "signed" else values, kind), state[1] if state[1].shape == (1, 1) else sparse(state, self.size)[1]), sparse(after, self.size)):
            return None
        return [levels(low, high, 1 / p["gamma"], p["output_min"], p["output_max"], True)], 1.0

    def live_curve(self, action, bit, kind):
        """What a filter makes of every gray of a channel, as a curve."""
        ramp = np.linspace(0, 1, 65536, dtype=np.float32).reshape(256, 256, 1)
        image = ramp * 2 - 1 if kind == "signed" else ramp, np.ones(ramp.shape[:2], np.float32)
        after, _ = spp_effects.apply_filter({**action, "perChannelBlending": [{"channelTypes": bit, "blendingMode": 2, "opacity": 1.0}]}, image, bit, self.renderer.spp, self.material)
        curve = tone_curve(spp_offline.as_u16(ramp), spp_offline.as_u16(after * 0.5 + 0.5 if kind == "signed" else after))
        if curve and "Levels" in curve:
            curve["Levels"]["clamp"] = True
        return curve

    def live_blur(self, p, state, after, opacity):
        if self.size[0] != self.size[1] or spp_project.grid_of(self.material)[2:] != (1, 1):  # see MaskBuilder.live_blur
            return None
        kind, size = self.at[2], self.size[1]
        length = 2.64 * p["intensity"] * size / 512  # see MaskBuilder.live_blur
        radius = round((np.sqrt(1 + 2 * length * length / 3) - 1) / 2)
        if state[0].shape[:2] != (1, 1) or state[1].shape != (1, 1):  # nothing happens to a plain color
            if radius < 1:
                return None
            values, alpha = spp_offline.stretched((spp_offline.decoded(state[0], kind), state[1]), self.size)
            mixed = spp_masks.box_blurred(np.concatenate([values * alpha[..., None], alpha[..., None]], -1), radius, p["blur_tilling"])
            changed = mixed[..., :-1] / np.maximum(mixed[..., -1:], 1e-6)
            result = shown(values + (changed - values) * np.float32(opacity), kind), alpha + (mixed[..., -1] - alpha) * np.float32(opacity)
            if not alike(sparse(result, self.size), sparse(after, self.size)):
                return None
        return [filter_of("Blur", radius=max(radius, 0) * 2048 / size, wrap=bool(p["blur_tilling"]))], opacity

    def guess(self, position, action):
        """The settings of a filter over something that could not be computed."""
        name, kind = spp_effects.filter_name(action), self.at[2]
        if name in TWINS and kind == "color" and action.get("procedural"):
            if found := self.in_srgb(name, spp_effects.settings_of(action["procedural"])):
                return self.add(position, [*INTO_SRGB, *found, *FROM_SRGB])
        if twin := self.twin(action):
            self.add(position, ["twin", twin])
        return None

    def twin(self, action):
        """TextureCraft's filter with the closest settings, to keep hidden beside the pixels that Painter's gave, or None."""
        name = spp_effects.filter_name(action)
        if self.at[2] != "color" or not action.get("procedural"):
            return None
        p = spp_effects.settings_of(action["procedural"])
        if name == "hsl_perceptive":
            return filter_of("Hsl", hue=2 * p["hue"] - 1, saturation=2 * p["saturation"] - 1, lightness=2 * p["luminosity"] - 1, perceptive=False)
        if name == "baked_lighting_stylized" and self.at[0] == "BaseColor":
            try:
                return {"Filter": {"BakedLighting": baked_lighting(p)}}
            except KeyError:  # an older version of the filter
                return None
        if name == "sharpen":
            return filter_of("Sharpen", amount=p["intensity"] * 2 / 2.6)  # as much on smooth colors; it reads further than Painter's
        return spp_filters.close(name, p)

    def cover(self, position, state, after):
        """The pixels an action changes, as they come out, over the effects before it."""
        action, (channel, _, kind, _) = self.items[position] if position < len(self.items) else {}, self.at  # the last is for `complete`
        self.pixels_of.add(position)
        is_shown = bool(action.get("enabled", True))
        before = state or (np.zeros((1, 1, after[0].shape[-1]), np.float32), np.zeros((1, 1), np.float32))
        is_changed = (np.abs(after[0] - before[0]).max(-1) > spp_masks.CHANGED) | (np.abs(after[1] - before[1]) > spp_masks.CHANGED)
        is_changed = is_changed & ((after[1] > 0) | (before[1] > 0))
        if all(np.where(is_changed, image[1], 1).min() > 0.996 for image in (before, after)):
            if channel == "BaseColor" and action and is_shown and spp_effects.filter_name(action).startswith("baked_lighting") and self.light(position, before, after):
                return
            if is_changed.all() and after[0].shape[:2] == (1, 1):
                return self.paint(position, *after)
            return self.paint(position, after[0], is_changed.astype(np.float32))
        a = np.where(is_changed, (after[1] - before[1]) / np.maximum(1 - before[1], 1e-6), 0).clip(0, 1).astype(np.float32)
        colors, below = (spp_offline.decoded(image[0], kind) * image[1][..., None] for image in (after, before))
        colors = shown((colors - (1 - a[..., None]) * below) / np.maximum(a, 1e-3)[..., None], kind).astype(np.float32)
        if alike(composed(*(sparse(image, self.size) for image in (before, (colors, a))), "Normal", 1.0, kind)[0], sparse(after, self.size)):
            return self.paint(position, colors, a)
        # Nothing laid over takes transparency away: what is below is left out of this channel instead
        if is_shown:
            self.covered[channel] = position
            return self.paint(position, *after)
        return self.paint(position, after[0], np.where(is_changed, after[1], 0).astype(np.float32))

    def light(self, position, before, after):
        """What a lighting filter did as a light map, which leaves what is below editable."""
        lit, unlit = (spp_offline.as_u16(np.broadcast_to(image[0], (*self.size, 3))) for image in (after, before))
        darker, brighter = (factor / np.float32(65535) for factor in light_map(lit, unlit))
        one = np.ones((1, 1), np.float32)
        result = spp_offline.decoded(sparse(before, self.size)[0], "color") * sparse((darker, one), self.size)[0] / np.maximum(sparse((brighter, one), self.size)[0], 1e-6)
        if not alike((shown(result, "color"), one), (sparse(after, self.size)[0], one)):
            return False
        self.paint(position, darker, one, "Multiply", which="darker", kind="scalar")
        self.paint(position, brighter, one, "Divide", which="brighter", kind="scalar")
        return True

    # All the channels

    def join(self):
        """(kind of the layer, its id if it has to change, its effects, the anchor point it needs just under it or None)."""
        every = list(self.blends)
        effects, layer_kind, layer_id, below = [], "Paint", None, None
        if self.through:
            below = self.converter.effect("Stack below", "Anchor")
            sources = {channel: {"Anchor": {"anchor": below["id"], "channel": channel}} for channel in self.through}
            if len(sources) == len(every):
                layer_kind = {"Fill": {"sources": sources, "projection": UV_PROJECTION}}
            else:  # a fill layer covers the channels it has no source for as well
                stack = self.converter.effect("Stack below", {"Material": {"sources": sources, "projection": UV_PROJECTION, "sampling": SAMPLING}})
                effects.append(finished(stack, dict.fromkeys(sources, ("Normal", 1.0)), every))
        for position, action in enumerate(self.items):
            label = action.get("label") or spp_project.default_name(action, spp_project.EFFECT_TYPES.get(action[""]))
            is_shown = bool(action.get("enabled", True))
            if action[""] == "DataActionAnchor":
                effects.append(self.anchor(label, action["uid"], position, is_shown))
                continue
            built = self.effects_of(position, label, is_shown)
            if position == 0 and not self.through and len(built) >= 1:
                first, blends = built[0]
                can_be_layer = first["visible"] and not first.get("off") and all(blend == ("Normal", 1.0) for blend in blends.values())
                if can_be_layer and "Material" in first["kind"] and len(blends) == len(every):
                    layer_kind, built = {"Fill": first["kind"]["Material"]}, built[1:]
                elif can_be_layer and first["kind"] == "Paint":
                    layer_id, built = first["id"], built[1:]
            if not self.parts[position] and (position or not is_shown):
                is_paint = action[""] == "DataActionGroup" and not action["subStack"]["items"]
                nothing = label if is_paint else f"{label} (not computed)" if position in self.lost else label
                kind = "Paint" if action[""] in ("DataActionGroup", "DataActionFill") or position in self.lost else {"Filter": "Empty"}
                if position or not is_paint:
                    effects.append({**self.converter.effect(nothing, kind), "visible": is_shown and position not in self.lost})
            effects += [finished(effect, blends, every) for effect, blends in built]
            if action["uid"] not in self.converter.results or position in self.pixels_of:
                self.converter.results[action["uid"]] = "pixels" if position in self.pixels_of or position in self.lost else "editable"
        effects += [finished(effect, blends, every) for effect, blends in self.effects_of(len(self.items), self.last_label, True)]
        for at in range(len(effects) - 3, -1, -1):  # from sRGB and at once back into it
            around = effects[at : at + 3]
            if [effect["name"].rpartition(" (")[2] for effect in around] == ["from sRGB)", "into sRGB)", "into sRGB)"]:
                if len({json.dumps([effect["visible"], effect["off_channels"] if "off_channels" in effect else []]) for effect in around}) == 1:
                    del effects[at : at + 3]
        return layer_kind, layer_id, effects, below

    def effects_of(self, position, label, is_shown):
        """[(effect, {channel: (mode, opacity)})] of an action."""
        found, fills = [], {}
        for what, blends in self.parts[position].items():
            what = json.loads(what)
            if what[0] == "paint":
                effect = {**self.converter.effect(label, "Paint"), "id": self.ids[position, what[1]]}
                if what[1]:
                    effect["name"] = f"{label} ({what[1]})"
                found.append((effect, blends))
            elif isinstance(what[0], dict) and "source" in what[0]:
                place = json.dumps([what[0]["projection"], what[0]["sampling"]])
                if place not in fills:
                    fills[place] = {**self.converter.effect(label, {"Material": {"sources": {}, "projection": what[0]["projection"], "sampling": what[0]["sampling"]}})}, {}
                    found.append(fills[place])
                effect, known = fills[place]
                effect["kind"]["Material"]["sources"] |= dict.fromkeys(blends, what[0]["source"])
                known |= blends
            elif what[0] == "clamp":
                found.append((self.converter.effect("Clamp", filter_of("Clamp", min=0.0, max=1.0)), blends))
            elif what[0] == "twin":
                found.append(({**self.converter.effect(f"{label} (TextureCraft's look)", what[1]), "visible": False}, blends))
            else:
                kinds = [{"Filter": "Empty"}] if what == ["empty"] else what
                # The curves to sRGB and back tell what they are for, and stay on when the filter is hidden
                around = len(INTO_SRGB) if kinds[: len(INTO_SRGB)] == INTO_SRGB else 0
                for channel in blends if any("Levels" in kind for kind in kinds) else [None]:
                    chosen = blends if channel is None else {channel: blends[channel]}
                    for number, kind in enumerate(kinds):
                        is_around = around and not around <= number < len(kinds) - len(FROM_SRGB)
                        kind = {"Levels": {**kind["Levels"], "affects": channel}} if "Levels" in kind else kind
                        effect = self.converter.effect(f"{label} ({'into' if number < around else 'from'} sRGB)" if is_around else label, kind)
                        found.append(({**effect, "visible": is_shown or bool(is_around)}, {key: ("Normal", 1.0) for key in chosen} if is_around else chosen))
        plain = json.dumps([UV_PROJECTION, SAMPLING])
        if len(fills) > 1 and plain in fills and all("Uniform" in source for source in fills[plain][0]["kind"]["Material"]["sources"].values()):
            effect, blends = fills[plain]
            if other := next((fill for place, fill in fills.items() if place != plain and fill[0]["kind"]["Material"]["sampling"]["wrap"] == "Repeat"), None):
                other[0]["kind"]["Material"]["sources"] |= effect["kind"]["Material"]["sources"]
                other[1].update(blends)
                found = [one for one in found if one[0] is not effect]
        # The fills first, for one of them to be the layer
        for effect, blends in found:
            effect["visible"] &= is_shown or effect["name"].endswith(" sRGB)")
            effect["off"] = [channel for channel in blends if position < self.covered.get(channel, 0)]
        return sorted(found, key=lambda one: not (one[0]["visible"] and isinstance(one[0]["kind"], dict) and "Material" in one[0]["kind"]))

    def anchor(self, label, uid, position, is_shown):
        found = {**self.converter.effect(label, "Anchor"), "visible": is_shown}
        self.converter.results[uid] = "editable"
        # TextureCraft reads the stack there, which is the layer itself only where it hides the rest
        mode_of = lambda channel: self.blends[channel]  # noqa: E731
        is_whole = not spp_project.is_folder(self.layer) and self.layer["enabled"] and self.layer["maskActions"] is None and self.renderer.parts(self.layer) is None
        channels = {
            channel for channel, is_opaque in self.opaque.get(position, {}).items()
            if is_opaque and is_whole and channel not in self.converter.mixed and mode_of(channel) == {"mode": "Normal", "opacity": 1}
        }
        if is_shown and channels and not any(later.get("enabled", True) for later in self.items[position + 1 :]):
            self.converter.anchors[uid], self.converter.anchor_channels[uid] = found["id"], channels
        return found


def scan_levels(position, contrast, invert=False):
    """Substance's histogram scan, see spp_effects.scan."""
    half = max((1 - contrast) * min(position, 1 - position), 1e-4)
    return levels(1 - position - half, 1 - position + half, 1.0, *((1.0, 0.0) if invert else (0.0, 1.0)), True)


def finished(effect, blends, every):
    """An effect as TextureCraft writes it, with what it does in each channel."""
    left_out = effect.pop("off", [])
    if left_out and len(left_out) == len(blends):
        effect["visible"], left_out = False, []
    if off := [channel for channel in every if channel not in blends or channel in left_out]:
        effect["off_channels"] = off
    if len(set(blends.values())) == 1:
        effect["blend"], effect["opacity"] = next(iter(blends.values()))
    elif blends:
        effect["channel_blends"] = {channel: {"mode": mode, "opacity": opacity} for channel, (mode, opacity) in blends.items()}
    return effect
