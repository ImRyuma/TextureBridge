"""The FX-Maps of Substance: patterns scattered by a tree of settings, computed in numpy.

The tree is made of quadrants (each one splits its place in four), iterations, switches and the patterns themselves.
Every pattern has a seed that comes from the one above it, and every setting takes its random numbers from that seed.
All of it was measured on images that Painter made of small trees.
"""

import ctypes
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import spp_effects
import spp_strokes
from spp_stack import THREADS

FULL = 1 << 24
# The generators of the engine: x -> multiplier * x + increment, over 24 bits; what it gives is x / 2**24
NEXT_PATTERN = 0x8232B9, 0x0038C5  # from the seed of an iteration to the next one
COUNT_RANDOM = 0x90FB9D, 0x00C59F  # the numbers of the count of an iteration, from its seed
SWITCH_RANDOM = 0xDCB7DC, 0x00C3BE  # the same for the condition of a switch
# The same for the settings of a pattern
VALUE_RANDOM = 0x37573B, 0x00C7C1
BRANCH_RANDOM = 0xD7FCD1, 0x00C72D  # the place of the pattern and of what is under it
PLACE_RANDOM = 0x1BD4C1, 0x00C613  # the place of the pattern alone
SIZE_RANDOM = 0x58B04D, 0x00C4EB
TURN_RANDOM = 0x34F3F5, 0x00C3D3
PARAMETER_RANDOM = 0xBCF1A6, 0x00C5D7
INDEX_RANDOM = 0x19660D, 0x6EF35F  # which image, its numbers have 23 bits
# From the seed of a node that is split in quadrants to another one [0], then from quadrant to quadrant at each depth
QUADRANT = [
    (0x3E94F1, 0x6B7206),
    (0x19CF16, 0x9B4EE5),
    (0x54A406, 0x563493),
    (0x13AC69, 0x090807),
    (0xA1EBE2, 0xA99B15),
    (0x27BAB1, 0x947CB7),
    (0xC690C5, 0xE0D133),
    (0xDCFAA7, 0x9ECBA5),
    (0x49D83B, 0x50F7D5),
    (0x3B9CA8, 0x717167),
    (0x3FFD4B, 0x5B562F),
]
LEAVE_QUADRANT = 0x69DC11, 0x6A459A  # the inverse of the first: from a quadrant to the seed of the node in it
STEPS = np.float64([(-1, -1), (1, -1), (-1, 1), (1, 1)])  # to the four quadrants
# The settings of a pattern in order: the bits that give each one as numbers or as a function, how many numbers
PLACES = (8, 0x10, 1), (0x20, 0x40, 2), (0x80, 0x100, 2), (0x200, 0x400, 2), (0x800, 0x1000, 1), (0x2000, 0x4000, 1)
MOST_OVER = 1 << 22  # pixels of patterns put over each other at once
MOST_PATTERNS, MOST_NUMBERS = 1 << 24, 1 << 28  # the places a map goes through, and the numbers its functions hold at once
CELLS, LEVELS = 64, 32  # like in patterns.c
MOST = 1 << 17  # pixels of patterns drawn at once, by each thread: they fit in the cache of a processor


def unsupported(what):
    return spp_effects.Unsupported(f"substance pattern map ({what})")


def step(state, generator):
    return (generator[0] * state + generator[1]) % FULL


class Numbers:
    """The random numbers of one setting, for many patterns at once."""

    def __init__(self, seeds, generator):
        self.state, self.generator, self.order, self.drawn = seeds, generator, None, {}

    def __call__(self, is_drawn=True):
        self.state = np.where(is_drawn, step(self.state, self.generator), self.state)
        return np.float32((self.state & -2 if self.generator is INDEX_RANDOM else self.state) / FULL)[:, None]

    def ahead(self, index, is_drawn):
        """The number of an instruction, after those that come before it in `order`."""
        while index not in self.drawn:
            following = self.order[len(self.drawn)]
            self.drawn[following] = self(is_drawn(following))
        return self.drawn[index]


# From the square of the distance to the middle, 1 at the edge
ROUND = {
    1: lambda r: (r <= 1).astype(np.float32),
    2: lambda r: np.maximum(1 - r, 0),
    3: lambda r: np.maximum(1 - r, 0) ** 4,
    4: lambda r: np.exp(-11.1033 * r),
    5: lambda r: np.maximum(1 - np.sqrt(r), 0) ** 4,
    14: lambda r: np.maximum(1 - np.sqrt(r), 0),
}


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def bell(u, v):
    return ROUND[3](u * u + v * v)


def brick(u, v, p):
    p = np.maximum(p, 1e-9)
    return smooth((1 - np.abs(u)) / p) * smooth((1 - np.abs(v)) / p)


def crescent(u, v, p):
    r = u * u + v * v
    return 6.75 * r * np.maximum(1 - r, 0) ** 2 * smooth((1 - 2 * p - u) / np.maximum(2 - 2 * p, 1e-9))


def capsule(u, v, p):
    beyond = np.maximum(np.abs(u) - p * 0.77, 0)
    return np.maximum(1 - 20 * (beyond * beyond + v * v), 0)


# (u, v, the parameter of the pattern) -> its value
FLAT = {
    6: lambda u, v, p: 1 - np.maximum(np.abs(u), np.abs(v)),
    7: brick,
    8: lambda u, v, p: (u + 1) / 2 * (1 - p),
    9: lambda u, v, p: np.maximum(1 - u * u - v * v, 0) * (1 + np.cos(np.pi * (3 + 12 * p) * u)) / 2,
    10: lambda u, v, p: bell(u, v) * np.where(u < 0, 1, smooth(1 - u / np.maximum(1 - p, 1e-9))),
    11: lambda u, v, p: bell(u, v) * (1 - np.abs(u)) ** 2,
    12: crescent,
    13: capsule,
    15: lambda u, v, p: np.minimum((u + 1) / 2 + p, 1),
}


def shape(kind, u, v, parameter, channel=0):
    """The value of a pattern at (u, v), from -1 to 1 inside it; `kind` is an image when it is not a number."""
    if not isinstance(kind, int):
        return spp_effects.bilinear(kind, (u + 1) / 2, (v + 1) / 2)[..., channel]
    if kind == 0:
        return np.ones_like(u)
    if kind in ROUND:
        return ROUND[kind](u * u + v * v)
    if kind in FLAT:
        return FLAT[kind](u, v, parameter)
    raise unsupported(f"pattern {kind}")


def copies(places, halves, turns, repeats, corner, frame):
    """(which pattern, place) of all that a frame shows of patterns that repeat like the frame, at 1 at least."""
    order, c, s = np.arange(len(places)), np.abs(np.cos(2 * np.pi * turns[:, 0])), np.abs(np.sin(2 * np.pi * turns[:, 0]))
    wide, tall = np.abs(halves).T
    if not all(np.isfinite(part).all() for part in (places, halves, turns)):
        raise unsupported("pattern without a place")
    for axis, reach in enumerate((wide * c + tall * s, wide * s + tall * c)):
        if repeats[axis]:
            period = max(frame[axis], 1)
            first = np.ceil((corner[axis] - places[:, axis] - reach[order]) / period)
            last = np.floor((corner[axis] + frame[axis] - places[:, axis] + reach[order]) / period)
            many = np.maximum(last - first + 1, 0)
            if not many.sum() <= MOST or np.abs(first).max(initial=0) > 1e9:  # before they become integers
                raise unsupported("pattern larger than its image")
            first, many = first.astype(np.int64), many.astype(np.int64)
            which = np.repeat(np.arange(len(order)), many)
            order, places = order[which], places[which]
            places[:, axis] += (first[which] + np.arange(len(which)) - np.repeat(np.cumsum(many) - many, many)) * period
    return order, places


def boxes_of(size, kind, values, places, halves, turns, repeats, corner, frame):
    """(the middles of patterns on an image, their halves, cosines and sines, their boxes in pixels, whether they are drawn)."""
    height, width = size
    angles = 2 * np.pi * turns[:, 0]
    cosine, sine = np.cos(angles), np.sin(angles)
    halves = np.abs(halves)
    is_round = isinstance(kind, int) and kind in ROUND
    wide = np.hypot(halves[:, 0] * cosine, halves[:, 1] * sine) if is_round else abs(halves[:, 0] * cosine) + abs(halves[:, 1] * sine)
    tall = np.hypot(halves[:, 0] * sine, halves[:, 1] * cosine) if is_round else abs(halves[:, 0] * sine) + abs(halves[:, 1] * cosine)
    middles = (places - corner) / frame
    wide, tall = wide / frame[0], tall / frame[1]
    is_drawn = (halves > 0).all(1) & values.any(1) & np.isfinite(middles).all(1) & np.isfinite(wide) & np.isfinite(tall)
    if not repeats[0]:
        is_drawn &= (middles[:, 0] + wide > 0) & (middles[:, 0] - wide < 1)
    if not repeats[1]:
        is_drawn &= (middles[:, 1] + tall > 0) & (middles[:, 1] - tall < 1)
    left, top, right, bottom = (np.floor(np.clip(np.where(is_drawn, at, 0), -1e9, 1e9)).astype(np.int64) for at in (
        (middles[:, 0] - wide) * width, (middles[:, 1] - tall) * height, (middles[:, 0] + wide) * width + 2, (middles[:, 1] + tall) * height + 2))
    if not repeats[0]:
        left, right = np.maximum(left, 0), np.minimum(right, width)
    if not repeats[1]:
        top, bottom = np.maximum(top, 0), np.minimum(bottom, height)
    if (np.maximum(right - left, 1.0) * np.maximum(bottom - top, 1.0))[is_drawn].sum() > MOST << (16 if library else 13):  # only the time in C, which lists no pixels
        raise unsupported("too large patterns")
    return middles, halves, cosine, sine, (left, top, right, bottom), is_drawn


def reached(size, kind, values, places, halves, turns, parameters, repeats, corner=(0, 0), frame=(1, 1), channel=0):
    """Goes through the pixels that patterns reach on an image that shows a frame of their plane: (pixels, the pattern at each, its value).

    `turns` are in turns.
    """
    height, width = size
    middles, halves, cosine, sine, (left, top, right, bottom), is_drawn = boxes_of(size, kind, values, places, halves, turns, repeats, corner, frame)
    across, down = np.maximum(right - left, 1), np.maximum(bottom - top, 1)
    order = np.flatnonzero(is_drawn)
    order = order[np.argsort(across[order] * down[order], kind="stable")]
    groups, start = [], 0
    while start < len(order):
        end = start + 1
        largest = across[order[start]], down[order[start]]
        while end < len(order):  # patterns of about the same size together
            grown = max(largest[0], across[order[end]]), max(largest[1], down[order[end]])
            if grown[0] * grown[1] * (end + 1 - start) > MOST or grown[0] * grown[1] > 2 * across[order[start]] * down[order[start]] + 64:
                break
            largest, end = grown, end + 1
        rows = max(MOST // (largest[0] * (end - start)), 1)
        groups += [(order[start:end], largest[0], first, min(first + rows, largest[1])) for first in range(0, largest[1], rows)]
        start = end

    def drawn(group):
        """(the pixels that the patterns of a group reach, the pattern at each, its value)."""
        chosen, columns, first, last = group
        column = left[chosen, None, None] + np.arange(columns)[None, None]
        row = top[chosen, None, None] + np.arange(first, last)[None, :, None]
        x = (((column + 0.5) / width - middles[chosen, 0, None, None]) * frame[0]).astype(np.float32)
        y = (((row + 0.5) / height - middles[chosen, 1, None, None]) * frame[1]).astype(np.float32)
        c, s = cosine[chosen, None, None].astype(np.float32), sine[chosen, None, None].astype(np.float32)
        u = (x * c + y * s) / np.float32(halves[chosen, 0, None, None])
        v = (y * c - x * s) / np.float32(halves[chosen, 1, None, None])
        is_inside = (u > -1) & (u <= 1) & (v > -1) & (v <= 1)  # patterns side by side do not share a pixel
        is_inside &= np.broadcast_to(repeats[0] or (column >= 0) & (column < width), is_inside.shape)
        is_inside &= np.broadcast_to(repeats[1] or (row >= 0) & (row < height), is_inside.shape)
        at = np.broadcast_to(row % height * width + column % width, is_inside.shape)[is_inside]
        which = np.broadcast_to(np.arange(len(chosen))[:, None, None], is_inside.shape)[is_inside]
        return at, chosen[which], shape(kind, u[is_inside], v[is_inside], parameters[chosen, 0][which], channel)

    with ThreadPoolExecutor(THREADS) as pool:
        for start in range(0, len(groups), 16):
            yield from pool.map(drawn, groups[start : start + 16])


def draw_patterns(image, kind, is_highest, values, *places):
    """Puts patterns on an image, see `reached`."""
    height, width = image.shape[:2]
    for at, which, found in reached((height, width), kind, values, *places):
        for channel in range(image.shape[2]):
            value = found * values[which, min(channel, values.shape[1] - 1)]
            flat = image[..., channel].reshape(-1)
            if is_highest:
                np.maximum.at(flat, at, value)
            elif len(at):
                among = np.s_[at.min() : at.max() + 1]
                flat[among] += np.bincount(at - among.start, value).astype(np.float32)
            image[..., channel] = flat.reshape(height, width)


def draw_over(image, stamps, chosen, values, places, halves, *more):
    """Puts patterns with colors on an image, each over those before it. `chosen` tells which of `stamps` each one is."""
    size, flat = image.shape[:2], image.reshape(-1, 4)
    repeats, corner, frame = more[2:]
    areas = np.minimum(np.prod(np.abs(halves) * 2 / frame * size[::-1] + 2, 1), size[0] * size[1]).cumsum()
    parts = np.unique((areas // MOST_OVER).astype(np.int64), return_index=True)[1]
    for start, end in zip(parts, [*parts[1:], len(values)]):  # so many at a time that their pixels fit in memory
        found = []
        for index in np.unique(chosen[start:end]):
            which = start + np.flatnonzero(chosen[start:end] == index)
            stamp = stamps[index]
            has_colors = not isinstance(stamp, int) and stamp.shape[-1] == 4
            placed = (part[which] for part in (values, places, halves, *more[:2]))
            for at, number, value in reached(size, stamp, *placed, repeats, corner, frame, np.s_[:] if has_colors else 0):
                if not has_colors:
                    value = np.stack([*[np.ones_like(value)] * 3, value], -1)
                found.append((at, which[number], value * values[which[number]]))
        if not found:
            continue
        at, which, value = (np.concatenate(part) for part in zip(*found))
        order = np.lexsort((which, at))
        at, value = at[order], value[order]
        first = np.flatnonzero(np.diff(at, prepend=-1))
        rank = np.arange(len(at)) - np.repeat(first, np.diff(first, append=len(at)))
        by_rank = np.argsort(rank, kind="stable")
        for layer in np.split(by_rank, np.cumsum(np.bincount(rank))[:-1]) if len(at) else ():
            here, alpha = at[layer], value[layer, 3:]
            flat[here] = flat[here] * (1 - alpha) + np.concatenate([value[layer, :3] * alpha, alpha], 1)
    image[:] = flat.reshape(image.shape)


class Tree:
    """Goes through the tree of a map, and keeps the patterns it finds in `found`."""

    def __init__(self, run, images=()):
        self.run, self.graph, self.found, self.free, self.images = run, run.graph, [], {}, images
        self.count = 0  # of the places visited

    def word(self, position):
        return self.graph.word(position + 0x34)

    def parts(self, node):
        """(the functions of a node in order, the nodes below it)."""
        head, functions = self.word(node), []
        node += 4 + 4 * bool(head & 0x10 and head & 15 != 8)
        if head & 15 in (9, 11):
            if head & 0x80:
                functions.append(self.graph.function(self.word(node) + 0x34))
                node += 4
            return functions, [self.word(node)] + ([self.word(node + 4)] if head & 15 == 9 or head & 0x40 else [])
        if head & 15 != 8:
            return [], []
        bits, settings, children = head >> 16, 0, []
        has_index = bits & 0x8000 and self.word(node) & 2
        node += 4 * bool(bits & 0x8000)
        if head & 0xD0 or bits & 0x60:
            settings = self.word(node) + 4 * bool(head & 0x10)
            node += 4
        if bits & 3:
            children = [self.word(node + 4 * i) for i in range(4 if bits & 1 else 1)]
        for constant, function, length in PLACES:
            if bits & constant:
                settings += 4 * length
            elif bits & function:
                functions.append(self.graph.function(self.word(settings) + 0x34))
                settings += 4
        if has_index:
            functions.append(self.graph.function(self.word(settings) + 0x34))
        return functions, children

    def variables(self, node, known=frozenset()):
        """(the variables that a node and those below it read before they set them, those that they set)."""
        functions, children = self.parts(node)
        read, own = set(), set(known)
        for function in functions:
            for operation, _, _, operands in function:
                if operation == 4 and operands[0] not in own:
                    read.add(operands[0])
                elif operation == 7:
                    own.add(operands[1])
        written = own - known
        for child in filter(None, children):  # what one of them sets does not count for the next one: it may not be drawn
            before, after = self.variables(child, own)
            read, written = read | before, written | after
        return read, written

    def is_free(self, node):
        """Whether the iterations of a node do not depend on each other: no variable is read before it is set."""
        if node not in self.free:
            read, written = self.variables(node)
            self.free[node] = not read & written
        return self.free[node]

    def among(self, is_taken, *values):
        """Goes on with some of the patterns only, variables included. Gives back what puts the variables together again."""
        slots, count = self.run.slots, len(is_taken)
        if is_taken.all():
            return values, lambda: None
        whole = {name: value for name, value in slots.items() if value.ndim == 2 and len(value) == count > 1}
        slots.update({name: value[is_taken] for name, value in whole.items()})

        def restore():
            for name, value in whole.items():
                value = value.copy()
                value[is_taken] = slots[name]
                slots[name] = value

        return tuple(value[is_taken] for value in values), restore

    def compute(self, position, count, random, place, number):
        """The value of a function for `count` patterns."""
        random.order = self.graph.order_of_numbers(position + 0x34) if random.generator is VALUE_RANDOM else None
        function = self.graph.function(position + 0x34)
        if function.most_held() * count > MOST_NUMBERS:
            raise unsupported("too many patterns")
        result = self.run.compute(function, inputs=self.images, system={8: np.float32(place), 10: np.float32(number)}, random=random)
        return np.broadcast_to(result, (count, result.shape[-1]))

    def visit(self, node, seeds, places, numbers, depth):
        """A node for all the places it is at."""
        self.count += len(seeds)
        if self.count > MOST_PATTERNS:
            raise unsupported("too many patterns")
        head = self.word(node)
        node += 4
        if head & 0x10 and head & 15 != 8:
            seeds, node = (seeds + self.word(node)) % FULL, node + 4
        {8: self.pattern, 9: self.switch, 11: self.iterate}.get(head & 15, self.unknown)(head, node, seeds, places, numbers, depth)

    def unknown(self, head, *_):
        raise unsupported(f"node {head:x}")

    def switch(self, head, node, seeds, places, numbers, depth):
        if head & 0x80:
            chosen = self.compute(self.word(node), len(seeds), Numbers(seeds, SWITCH_RANDOM), places, numbers)[:, 0]
            node += 4
        else:
            chosen = np.full(len(seeds), bool(head & 0x40))
        for branch, is_taken in ((self.word(node), chosen == 0), (self.word(node + 4), chosen != 0)):
            if branch and is_taken.any():
                taken, restore = self.among(is_taken, seeds, places, numbers)
                self.visit(branch, *taken, depth)
                restore()

    def iterate(self, head, node, seeds, places, numbers, depth):
        if head & 0x80:
            counts = self.compute(self.word(node), len(seeds), Numbers(seeds, COUNT_RANDOM), places, numbers)[:, 0]
            node += 4
        else:
            counts = np.full(len(seeds), head >> 8)
        inner = self.word(node)
        if not np.maximum(counts, 0).sum(dtype=np.float64) <= MOST_PATTERNS:
            raise unsupported("too many patterns")
        most = int(counts.max(initial=0))
        if inner and most > 1 and len(seeds) == 1 and self.is_free(inner):
            states = [step(int(seeds[0]), NEXT_PATTERN)]
            while len(states) < most:
                states.append(step(states[-1], NEXT_PATTERN))
            self.visit(inner, np.array(states), np.repeat(places, most, 0), np.arange(most)[:, None], depth)
        elif inner:
            state = seeds
            for index in range(most):
                state = step(state, NEXT_PATTERN)
                taken, restore = self.among(index < counts, state, places)
                self.visit(inner, *taken, np.full((len(taken[0]), 1), index), depth)
                restore()
        if head & 0x40 and self.word(node + 4):
            self.visit(self.word(node + 4), seeds, places, numbers, depth)

    def pattern(self, head, node, seeds, places, numbers, depth):
        bits, kind, count, option = head >> 16, head >> 8 & 255, len(seeds), 0
        has_pattern = bool(head & 0xC0)
        if bits & 0x8000:
            option = self.word(node)
            node += 4
        settings, children = 0, ()
        if head & 0x10 or has_pattern or bits & 0x60:
            settings = self.word(node)
            node += 4
        if head & 0x10:
            seeds, settings = (seeds + self.word(settings)) % FULL, settings + 4
        if bits & 1:  # one for each quadrant
            children = [self.word(node + 4 * i) for i in range(4)]
        elif bits & 2:
            children = [self.word(node)] * 4

        def setting(constant, function, default, generator):
            nonlocal settings
            default = np.float32(default)
            if bits & constant:
                value = np.frombuffer(self.graph.code, "<f4", len(default), settings + 0x34)
                settings += 4 * len(default)
            elif bits & function:
                value = self.compute(self.word(settings), count, generator, places, numbers)
                settings += 4
            else:
                value = default
            return np.broadcast_to(value, (count, value.shape[-1]))

        value = setting(8, 0x10, [1], Numbers(seeds, VALUE_RANDOM))
        moved = setting(0x20, 0x40, [0, 0], Numbers(seeds, BRANCH_RANDOM))
        offset = setting(0x80, 0x100, [0, 0], Numbers(seeds, PLACE_RANDOM))
        size = setting(0x200, 0x400, [1, 1], Numbers(seeds, SIZE_RANDOM))
        if head & 0x80:
            if not self.images:
                raise unsupported("image")
            kind = -1 - min(kind, len(self.images) - 1)
        if kind in ROUND and (size[:, 0] == size[:, -1]).all():
            turn, parameter = np.zeros((count, 1)), np.zeros((count, 1))
        else:
            turn = setting(0x800, 0x1000, [0], Numbers(seeds, TURN_RANDOM))
            parameter = setting(0x2000, 0x4000, [0], Numbers(seeds, PARAMETER_RANDOM))
        if has_pattern:
            halves = np.broadcast_to(size, (count, 2)) / 2 ** (depth + 1)
            kinds = np.full(count, kind)
            if option & 2:  # each pattern chooses its image
                if not self.images:
                    raise unsupported("image")
                kinds = -1 - self.compute(self.word(settings), count, Numbers(seeds, INDEX_RANDOM), places, numbers)[:, 0].clip(0, len(self.images) - 1)
            for kind in np.unique(kinds):
                parts = (part[kinds == kind] for part in (value, places + moved + offset, halves, turn, parameter))
                self.found.append(((int(kind), bool(bits & 4), depth, not option & 12), *parts))
        if any(children):
            if depth + 1 >= len(QUADRANT):
                raise unsupported("depth")
            quadrants, seeds = [], step(seeds, QUADRANT[0])
            for _ in range(4):
                seeds = step(seeds, QUADRANT[depth + 1])
                quadrants.append(step(seeds, LEAVE_QUADRANT))
            quadrants = np.stack(quadrants, 1)
            places = (places + moved)[:, None] + STEPS / 2 ** (depth + 2)
            for child in dict.fromkeys(child for child in children if child):
                chosen = [i for i in range(4) if children[i] == child]
                self.visit(child, quadrants[:, chosen].ravel(), places[:, chosen].reshape(-1, 2), np.repeat(numbers, len(chosen), 0), depth + 1)


class Patterns(spp_strokes.Struct):
    """As in patterns.c."""

    _fields_ = [*spp_strokes.fields("height width channels mode count kind repeats_x repeats_y", doubles="frame_x frame_y"),
                *spp_strokes.fields("", "middles boxes halves turns parameters values chosen"), *spp_strokes.fields("depth", "rows columns starts pixels bounds peaks")]  # fmt: skip


def load():
    library = spp_strokes.library
    try:
        library.patterns_version.restype = library.draw_patterns.restype = ctypes.c_int64
        library.draw_patterns.argtypes = ctypes.POINTER(Patterns), ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64
        return library if library.patterns_version() == 4 else None
    except AttributeError:  # not built, or an older one
        return None


library = load()


def bounds_of(stamp):
    """The least and the most u, then v, from -1 to 1, between which an image that repeats is not only 0 when it is read between its pixels, then
    where it is above 1 / LEVELS, 2 / LEVELS..."""
    lines = [(np.where(stamp > 0, stamp, stamp != 0)).max((axis, 2)) for axis in (0, 1)]
    lines = [np.maximum(np.maximum(line, np.roll(line, 1)), np.roll(line, -1)) for line in lines]
    found = np.ones((LEVELS, 4))
    for step in range(LEVELS):
        for axis, line in enumerate(lines):
            used = np.flatnonzero(line > step / LEVELS)
            if len(used):
                found[step, 2 * axis : 2 * axis + 2] = 2 * used[0] / len(line) - 1, 2 * (used[-1] + 1) / len(line) - 1
    return found


def peaks_of(stamp):
    """The highest value that is read between the pixels of an image that repeats, in CELLS * CELLS parts of it."""
    for axis in (0, 1):
        side = stamp.shape[axis]
        stamp = np.maximum(np.maximum(stamp, np.roll(stamp, 1, axis)), np.roll(stamp, -1, axis))
        first, last = np.arange(CELLS) * side // CELLS, -(-np.arange(1, CELLS + 1) * side // CELLS)
        stamp = np.stack([stamp.take(range(a, b), axis).max(axis) for a, b in zip(first, last)], axis)
    return stamp


def draw_in_c(image, is_highest, is_over, stamps, chosen, values, places, halves, turns, parameters, repeats, corner, frame):
    """What draw_patterns and draw_over do. `chosen` tells which of `stamps`, all numbers or all images, each pattern is."""
    (height, width, channels), kind = image.shape, stamps[0]
    if isinstance(kind, int) and kind != 0 and kind not in ROUND and kind not in FLAT:
        raise unsupported(f"pattern {kind}")
    middles, halves, cosine, sine, boxes, is_drawn = boxes_of((height, width), kind, values, places, halves, turns, repeats, corner, frame)
    count, images = int(is_drawn.sum()), [] if isinstance(kind, int) else stamps
    if image.dtype != np.float32 or not image.flags.c_contiguous or not image.size or is_over and channels != 4:
        raise ValueError("not an image that patterns.c can draw on")
    if images and (not 0 <= chosen.min(initial=0) <= chosen.max(initial=0) < len(images) or len({stamp.shape[2] for stamp in images}) != 1 or not all(stamp.size for stamp in images)):
        raise ValueError("not images that patterns.c can read")
    sizes = np.array([stamp.shape[:2] for stamp in images] or [(0, 0)], np.int64)

    # Where an image is 0, it changes nothing when it is added or when only the highest stays
    is_cropped = channels == 1 and not is_over and values.min(initial=0) >= 0 and image.min() >= 0
    bounds = np.array([bounds_of(stamp) if is_cropped else [(-1, 1, -1, 1)] * LEVELS for stamp in images] or [(-1, 1, -1, 1)], np.float32)

    # When only the highest stays, those that can hide the others come first
    order = np.flatnonzero(is_drawn)
    order = order[np.argsort(-values[order, 0], kind="stable")] if is_highest and is_cropped else order

    def only(kind, *parts):
        return np.ascontiguousarray(np.stack(parts, 1)[order], kind)

    all_of_them = Patterns(
        height=height, width=width, channels=channels, mode=2 if is_over else int(is_highest), count=count, kind=-1 if images else kind, repeats_x=repeats[0], repeats_y=repeats[1], frame_x=frame[0], frame_y=frame[1],
        middles=only(np.float64, *middles.T), boxes=only(np.int64, *boxes), halves=only(np.float32, *halves.T), turns=only(np.float32, cosine, sine), parameters=only(np.float32, parameters[:, 0]),
        values=only(np.float32, *(values[:, min(channel, values.shape[1] - 1)] for channel in range(channels))), chosen=only(np.int32, chosen),
        depth=images[0].shape[2] if images else 0, rows=sizes[:, 0].copy(), columns=sizes[:, 1].copy(), starts=np.cumsum([0, *(stamp.size for stamp in images[:-1])]).astype(np.int64),
        pixels=np.concatenate([stamp.reshape(-1) for stamp in images]).astype(np.float32) if images else np.zeros(1, np.float32), bounds=bounds,
        peaks=np.concatenate([peaks_of(stamp[..., 0]).reshape(-1) for stamp in images]).astype(np.float32) if is_cropped and is_highest and images else None)  # fmt: skip
    rows = max(height // (4 * THREADS), 8)
    with ThreadPoolExecutor(THREADS) as pool:
        if not all(pool.map(lambda first: library.draw_patterns(all_of_them, image.ctypes.data, first, min(first + rows, height)), range(0, height, rows))):
            raise MemoryError


def halvings(stamp, halves, size, frame, is_halved):
    """How often the image of each pattern is halved first: as often as the pattern is smaller than it."""
    shrunk = (np.array(stamp.shape[1::-1]) * frame / np.maximum(2 * np.abs(halves) * size[::-1], 1e-9)).max(1) if is_halved else np.ones(len(halves))
    return np.floor(np.log2(shrunk.clip(1, max(stamp.shape[:2]))) + 0.5).astype(np.int64)


def fx_map(run, settings, flags, size, channels=1):
    how, tree = settings.word(), settings.word()
    images = [run.image(settings.word()) for _ in range(how >> 10)]
    size = run.sized(settings, flags, size)
    behind = run.fitted(run.image(settings.word()), size) if how & 3 == 3 else None  # an image is the background
    background, roughness, opacity = (settings.value(how >> i & 3, default, count) for i, default, count in ((0, 0, channels), (2, 1, 1), (4, 1, channels)))
    left, right, top, bottom = (float(v) for v in np.broadcast_to(settings.value(how >> 6 & 3, (0, 1, 0, 1), 4), 4))
    reader = Tree(run, images)
    root, seeds = np.float64([[0.5, 0.5]]), np.array([run.seed], np.int64) % FULL
    reader.visit(tree, seeds, root, np.zeros((1, 1)), 0)
    image = np.empty((*size, channels), np.float32)
    image[:] = background if behind is None else behind
    roughness = float(np.ravel(roughness)[0])
    deepest = max((pattern[0][2] for pattern in reader.found), default=0)
    total = sum(roughness**i for i in range(deepest + 1))
    repeats = bool(flags & 0x100), bool(flags & 0x200)
    frame, corner = np.float64([right - left, bottom - top]), np.float64([left, top])
    together = []  # the patterns of a kind that follow each other
    for how, *values in reader.found:
        if together and together[-1][0] == how:
            together[-1][1].append(values)
        else:
            together.append([how, [values]])
    for (kind, is_highest, depth, is_halved), parts in together:
        value, places, halves, turns, parameters = (np.concatenate(part) for part in zip(*parts))
        value = np.float32(value * opacity * (roughness**depth / total if roughness else 1))
        shown = repeats
        if (frame < 1).any() or (halves > 4 * frame).any():
            shown = False, False
            order, places = copies(places, halves, turns, repeats, corner, frame)
            value, halves, turns, parameters = (part[order] for part in (value, halves, turns, parameters))
        is_over, stamps, chosen = channels == 4 and is_highest, [kind], np.zeros(len(halves), np.int64)
        if kind < 0:
            stamps = [images[-1 - kind]]
            chosen = halvings(stamps[0], halves, size, frame, is_halved)
            while len(stamps) <= chosen.max(initial=0):
                stamps.append(spp_effects.halved(stamps[-1]))
        placed = halves, turns, parameters
        if library:
            draw_in_c(image, is_highest, is_over, stamps, chosen, value, places, *placed, shown, corner, frame)
        elif is_over:
            draw_over(image, stamps, chosen, np.broadcast_to(value, (len(value), 4)), places, *placed, shown, corner, frame)
        else:
            for level, stamp in enumerate(stamps):
                at = chosen == level
                draw_patterns(image, stamp, is_highest, *(part[at] for part in (value, places, *placed)), shown, corner, frame)
    return image
