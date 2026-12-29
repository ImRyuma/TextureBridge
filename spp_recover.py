"""Gives a layer back what its recipe alone could not: brush strokes that cannot be computed, or a whole content.

The finished textures hold it. Over all the layers, a finished channel is T = G0 + m D, where G0 is the stack without the
mask of a layer, D what the layer adds with a full mask and m that mask: known where the layer shows. The same goes for a content.
Each pixel is given to one layer only, and only when that explains it; the others stay for "Painter result".
"""

import copy

import numpy as np

import spp_effects
import spp_project

SHOWN = 6 / 255  # what a layer must change, in linear light, for its mask to be read from a finished texture
COLORS = 4  # tried for the strokes of a layer
FULL = 0.98  # what hides everything below
PART = 1 << 20  # pixels worked out at once


class Unknown:
    """What is not known of a layer: its "mask", or its content in a channel (bit)."""

    def __init__(self, layer, what, reach, colors=()):
        self.layer, self.what = layer, what
        self.reach = reach  # the pixels it can show on, as a flat boolean image, None: anywhere
        self.colors = colors  # of the strokes, in linear light; without any, every color is possible

    @property
    def key(self):
        return self.layer["uid"], self.what


def picked(image, pixels):
    """Some pixels of an image (values, alpha), or of an alpha alone, as an image one pixel wide."""
    if isinstance(image, tuple):
        return tuple(picked(part, pixels) for part in image)
    if image is None or image.shape[:2] == (1, 1):
        return image
    return image.reshape(-1, *image.shape[2:])[pixels][:, None]


def picker(renderer, pixels, forced):
    """The renderer for some pixels, with other values for some masks and contents: {(uid, "mask" or channel bit): image}."""

    class Picker(type(renderer)):
        def holds(self, layer):
            return spp_project.is_folder(layer) and any((inner["uid"], what) in forced for inner in spp_project.walk([layer]) for _, what in forced)

        def alpha(self, layer):
            given = forced.get((layer["uid"], "mask"))
            if given is None:
                return picked(renderer.alpha(layer), pixels)
            shown = picked(renderer.alpha({**layer, "maskActions": None}), pixels)
            return given if shown is None else shown * given

        def is_shown(self, layer, bit):
            return super().is_shown(layer, bit) or self.is_visible(layer) and (layer["uid"], bit) in forced

        def content(self, layer, bit, end=None):
            if (layer["uid"], bit) in forced:
                return forced[layer["uid"], bit]
            if self.holds(layer):
                return self.compute_content(layer, bit, end)
            return picked(renderer.content(layer, bit, end), pixels)

        def actions(self, layer, items, bit, state):
            if any(self.is_visible(action) and action[""] != "DataActionAnchor" for action in items):
                raise spp_effects.Unsupported("effects of a folder")
            return state

    view = copy.copy(renderer)
    view.__class__ = Picker
    return view


def solve(target, low, high):
    """(m from 0 to 1, whether it can be read) of target = low + m (high - low), over all their channels."""
    change = high - low
    weight = (change * change).sum(-1)
    amount = np.clip(((target - low) * change).sum(-1) / np.maximum(weight, 1e-12), 0, 1)
    return amount, weight > SHOWN * SHOWN


def recover(renderer, root, pixels, targets, unknowns, encoded, tolerances):
    """{key of an unknown: (pixels, values from 0 to 1 of a mask, or (values, alpha) of a content)}

    targets: {channel bit: (finished values in linear light, alpha)} of `pixels`, which number those of the texture.
    encoded(values, bit) gives values as Painter exports them, where `tolerances` {bit: gap} apply.
    """
    found, bits = {}, list(targets)
    # An image as rows of its values times its alpha, then its alpha: a mask changes each of them in proportion
    targets = {bit: np.column_stack([values * alpha[:, None], alpha]) for bit, (values, alpha) in targets.items()}

    def stack(at, forced, bit):
        state = picker(renderer, pixels[at], forced).composite(root, bit, None)
        rows = np.zeros((len(at), targets[bit].shape[-1]), np.float32)
        if state is not None:
            rows[:, :-1], rows[:, -1] = (state[0] * state[1][..., None])[:, 0], state[1][:, 0]
        return rows

    def error(rows, at, bit):
        ours, theirs = (encoded(image[:, :-1] / np.maximum(image[:, -1:], 1e-6), bit) for image in (rows, targets[bit][at]))
        gap = np.abs(ours - theirs).max(-1) * (targets[bit][at][:, -1] > 0) / tolerances[bit]
        return np.maximum(gap, np.abs(rows[:, -1] - targets[bit][at][:, -1]) * 255 / 3)

    order = {layer["uid"]: number for number, layer in enumerate(spp_project.walk(root))}
    unknowns = sorted(unknowns, key=lambda unknown: -order[unknown.layer["uid"]])  # the upper ones first
    for start in range(0, len(pixels), PART):
        part = np.arange(start, min(start + PART, len(pixels)))
        gap = {bit: error(stack(part, {}, bit), part, bit) for bit in bits}
        taken = {bit: np.zeros(len(part), bool) for bit in bits}
        for bit in bits:  # where two layers can have any color, neither is known unless the upper one hides the other
            free = [unknown for unknown in unknowns if unknown.what == bit and not unknown.colors]
            here = np.flatnonzero(gap[bit] > 1) if len(free) > 1 else []
            if len(here):
                seen = np.zeros(len(here), np.int32)
                for unknown in reversed(free):
                    amount = shown_by(unknown, part[here], bit, stack, targets) * (1 if unknown.reach is None else unknown.reach[pixels[part[here]]])
                    seen = np.where(amount > FULL, 1, seen + (amount > SHOWN))
                taken[bit][here] = seen > 1
        for unknown in unknowns:
            what = unknown.what
            concerned = bits if what == "mask" else [what] if what in bits else []
            wrong = np.zeros(len(part), bool)
            for bit in concerned:
                wrong |= (gap[bit] > 1) & ~taken[bit]
            if unknown.reach is not None:
                wrong &= unknown.reach[pixels[part]]
            here = np.flatnonzero(wrong)
            if not len(here):
                continue
            at = part[here]
            try:
                known = {bit: gap[bit][here] for bit in concerned}
                chosen, *values = (mask_of if what == "mask" else content_of)(unknown, at, concerned, stack, error, targets, known)
            except spp_effects.Unsupported:  # it is in a folder with effects
                continue
            if not len(chosen):
                continue
            for bit in concerned:
                taken[bit][here[chosen]] = True
            found.setdefault(unknown.key, []).append((pixels[at[chosen]], *values))
    return {key: tuple(np.concatenate(values) for values in zip(*parts)) for key, parts in found.items()}


def is_better(gap, before):
    """Whether what is found explains a pixel: like the finished texture, or nearly so where it was far from it."""
    return gap < np.maximum(1, before / 4)


def mask_of(unknown, at, bits, stack, error, targets, before):
    low, high = ({bit: stack(at, {unknown.key: np.full((1, 1), end, np.float32)}, bit) for bit in bits} for end in (0, 1))
    amount, is_known = solve(*(np.concatenate([side[bit] for bit in bits], -1) for side in ({bit: targets[bit][at] for bit in bits}, low, high)))
    gap = np.max([error(low[bit] + amount[:, None] * (high[bit] - low[bit]), at, bit) for bit in bits], 0)
    chosen = np.flatnonzero(is_known & is_better(gap, np.max(list(before.values()), 0)))
    return chosen, amount[chosen].astype(np.float32)


def shown_by(unknown, at, bit, stack, targets):
    """How much of a layer without transparency is seen through its mask and the layers above."""
    width = targets[bit].shape[-1] - 1
    low, high = (stack(at, {unknown.key: (np.full((1, 1, width), value, np.float32), np.ones((1, 1), np.float32))}, bit) for value in (0, 1))
    return (high - low)[:, :-1].min(-1)


def content_of(unknown, at, bits, stack, error, targets, before):
    """An alpha where the color of the strokes is known; else a color, without transparency."""
    (bit,), target = bits, targets[bits[0]][at]
    width = target.shape[-1] - 1
    lowest = -1 if spp_effects.kind_of(bit) == "signed" else 0

    def end(value, alpha):
        return stack(at, {unknown.key: (np.broadcast_to(np.float32(value), (1, 1, width)), np.full((1, 1), alpha, np.float32))}, bit)

    values, alpha, least = np.zeros((len(at), width), np.float32), np.ones(len(at), np.float32), np.full(len(at), np.inf)
    if unknown.colors:
        low = end(0, 0)
        for color in unknown.colors[:COLORS]:
            high = end(np.float32(color)[:width], 1)
            amount, is_known = solve(target, low, high)
            gap = np.where(is_known, error(low + amount[:, None] * (high - low), at, bit), np.inf)
            better = gap < least - 1e-3
            values[better], alpha[better], least[better] = np.float32(color)[:width], amount[better], gap[better]
    else:
        low, high = end(0, 1), end(1, 1)
        reach = (high - low)[:, :-1]
        values = np.clip((target - low)[:, :-1] / np.maximum(reach, 1e-6), lowest, 1).astype(np.float32)
        low[:, :-1] += values * reach
        least = np.where(reach.min(-1) > SHOWN, error(low, at, bit), np.inf)
    chosen = np.flatnonzero(is_better(least, before[bit]))
    return chosen, values[chosen], alpha[chosen]
