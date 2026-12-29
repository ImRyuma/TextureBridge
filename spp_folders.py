"""Keeps the layers of a folder where Painter composites it apart and TextureCraft, whose folders are see-through, does not.

The layers of the folder show in Normal mode. A last layer in the folder then gives the stack what the mode or the effects of the
folder make of it, from two anchor points: the stack under the folder and the stack with it. Its mask is where the folder shows.
Where the folder is translucent this is close and not equal, so the result is compared with Painter's first.
"""

import numpy as np

import spp_contents
import spp_masks
import spp_offline
import spp_project
from spp2tcraft import ADDITIVE_MODES, OTHER_MODES, UV_PROJECTION, blend_mode, encode_tiles
from spp_effects import kind_of
from spp_stack import is_supported, over


def channels_apart(folder, channels, modes):
    """The channels whose mode the last layer of the folder has to give; `modes` are those of the folder in TextureCraft."""
    found = set()
    for painter_id, (channel, _, kind) in channels.items():
        mode, bit = modes.get(channel), spp_offline.bit_of(painter_id.partition(" ")[0])
        inner = [blend_mode(spp_project.blending(bit, layer["perChannelBlending"])[0]) for layer in folder["subStack"]["items"] if layer["enabled"]]
        inner = [one for one in inner if one != "Disable"]
        if mode in (None, "Normal", "Replace", "Passthrough") or mode not in spp_masks.TC_BLENDS or mode in OTHER_MODES[kind] or len(inner) < 2:
            continue
        if not (mode in ADDITIVE_MODES and set(inner) == {mode}):
            found.add(channel)
    return found


class FolderEnd:
    def __init__(self, converter, folder, channels, children):
        self.converter, self.renderer, self.folder, self.channels, self.children = converter, converter.renderer, folder, channels, children
        self.material = self.renderer.materials[folder["uid"]]
        self.size = self.renderer.size(self.material)

    def states(self, painter_id, content):
        """(kind, the stack under the folder, its own content with colors in linear light), or None where one of them is empty."""
        bit = spp_offline.bit_of(painter_id)
        kind, below = kind_of(bit, self.material), self.renderer.below(self.folder, bit)
        if below is None or content is None or kind == "data" or not content[1].any():
            return None
        below, content = (spp_contents.sparse(image, self.size) for image in (below, content))
        return kind, below, (spp_offline.decoded(content[0], kind), content[1])

    def is_right(self, kind, result, below, content, mode):
        """Whether `result` is what Painter gives, `content` being blended over `below`."""
        if not spp_contents.is_opaque(self.material, np.where(content[1] > 0, below[1], 1)) or not is_supported(mode, kind):
            return False
        one = np.ones((1, 1), np.float32)
        expected = over(below, *content, mode, kind)[0]
        return spp_contents.alike((spp_contents.shown(result, kind), one), (spp_contents.shown(expected, kind), one))

    def layer(self, name, kind, channels, coverage, **more):
        mask = None
        if coverage.min() < 1:
            paint = self.converter.effect("Where the folder shows", "Paint")
            image = np.broadcast_to(spp_offline.as_u16(coverage)[..., None], (*self.size, 1))
            self.converter.write(f"pixels/mask_{paint['id']}.bin", encode_tiles, image, np.full(self.size, 65535, np.uint16), "scalar")
            mask = {"enabled": True, "background": "Black", "effects": [paint]}
        return self.converter.add_layer(name, kind, {channel: {"mode": "Normal", "opacity": 1.0} for channel in channels}, mask=mask, **more)

    def anchored(self, channels):
        """(a layer that only holds an anchor point, that anchor point)."""
        anchor = self.converter.effect("Stack", "Anchor")
        blends = {channel: {"mode": "Normal", "opacity": 1.0} for channel in channels}
        return self.converter.add_layer("Stack here", "Paint", blends, content_effects=[anchor]), anchor["id"]

    def blend(self, modes):
        """Add the last layer for the channels of `modes`; the channels where it would not look the same."""
        groups, failed = [], set()  # [coverage, {channel: mode}]
        for painter_id, (channel, _, _) in self.channels.items():
            if channel not in modes:
                continue
            mode, content = modes[channel], self.renderer.content(self.folder, spp_offline.bit_of(painter_id))
            states = self.states(painter_id, content)
            if states is None:
                continue
            kind, below, own = states
            stack = over(below, *own, "Normal", kind)[0]
            result = stack + (spp_masks.blended(below[0], stack, mode) - stack) * own[1][..., None]
            if not self.is_right(kind, result, below, own, mode):
                failed.add(channel)
                continue
            for coverage, known in groups:
                if np.array_equal(coverage, content[1]):
                    known[channel] = mode
                    break
            else:
                groups.append((content[1], {channel: mode}))
        if groups:
            wanted = [channel for _, known in groups for channel in known]
            (under, before), (above, after) = self.anchored(wanted), self.anchored(wanted)
            self.children[:] = [under, *self.children, above]
            for coverage, known in groups:
                first, second = ({channel: {"Anchor": {"anchor": anchor, "channel": channel}} for channel in known} for anchor in (before, after))
                material = {"Material": {"sources": second, "projection": UV_PROJECTION, "sampling": spp_contents.SAMPLING}}
                effect = spp_contents.finished(self.converter.effect("Layers of the folder", material), {channel: (mode, 1.0) for channel, mode in known.items()}, list(known))
                kind = {"Fill": {"sources": first, "projection": UV_PROJECTION}}
                self.children.append(self.layer(f"Blending of the folder ({', '.join(dict.fromkeys(known.values()))})", kind, known, coverage, content_effects=[effect]))
        return failed

    def change(self, blends):
        """Add the layer that does what the effects of the folder do; whether it looks the same."""
        builder, coverage = spp_contents.ContentBuilder(self.converter, self.folder, blends), None
        for painter_id, known in self.channels.items():
            bit = spp_offline.bit_of(painter_id.partition(" ")[0])
            if known[0] not in blends or blends[known[0]]["mode"] == "Disable":
                continue
            before = self.renderer.start(self.folder, bit)
            if before is None:
                continue
            kind, is_through = kind_of(bit, self.material), blends[known[0]]["mode"] == "Passthrough"
            after = self.renderer.actions(self.folder, self.folder["actions"]["items"], bit, before)
            if np.array_equal(before[0], after[0]) and np.array_equal(before[1], after[1]):
                continue
            if kind == "data" or " " in painter_id:
                return False
            below, shows = None, np.ones((1, 1), np.float32)
            if not is_through:
                below, shows = self.renderer.below(self.folder, bit), before[1]
                if below is not None:
                    stack = over(below, spp_offline.decoded(before[0], kind), before[1], "Normal", kind)
                    before = spp_offline.encoded(stack[0], kind), stack[1]
            if coverage is not None and not np.array_equal(coverage, shows) or not builder.channel(painter_id, known, True, before):
                return False
            coverage = shows
            if below is not None:
                changed = spp_offline.decoded(builder.state[0], kind)
                states = self.states(painter_id, after)
                (under, shown), (over_it, _) = (spp_contents.sparse((image, shows), self.size) for image in (stack[0], changed))
                result = under + (over_it - under) * shown[..., None]
                if states is None or not self.is_right(kind, result, *states[1:], "Normal"):
                    return False
        if coverage is None:
            return True
        kind, layer_id, effects, anchor = builder.join()
        used = {channel: blend for channel, blend in blends.items() if channel in builder.through}
        self.children.append(self.converter.add_layer("Stack here", "Paint", {channel: {"mode": "Normal", "opacity": 1.0} for channel in used}, content_effects=[anchor]))
        self.children.append(self.layer("Effects of the folder", kind, used, coverage, content_effects=effects))
        return True
