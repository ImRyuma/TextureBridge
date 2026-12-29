"""Computes the graph of a .sbsar in numpy, node by node.

A .sbsasm is a list of nodes: a header, the nodes it reads, its settings. A setting is a number or a function, which is
a list of instructions that each read the results of earlier ones. Only the nodes the output needs are computed, so an
unknown node elsewhere in the graph does no harm. An unknown one that is needed raises Unsupported.
Images are HxWx1 or HxWx4 from 0 to 1, top row first; 1x1 when they are the same everywhere.
"""

import lzma
import re
import struct
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from hashlib import sha1
from threading import Lock

import imagecodecs
import numpy as np

import spp_effects
import spp_fxmap
import spp_pixels
import spp_project
import spp_shapes
from spp_apart import apart
from spp_stack import THREADS

BASE = 0x34  # what positions in the file count from
BAND = 1 << 15  # pixels computed at once
CONSTANT, FUNCTION, IMAGE = 1, 2, 3  # how a setting is given
LOOP, MOST_LOOPS = 11, 4096
MOST_HELD, MOST_VALUES = 3 << 30, 1 << 30  # bytes of the images of a graph, and of the numbers of a pixel processor in numpy
# operation of a node -> which of its words are the nodes it reads; Graph.sources has those that depend on its options
SOURCES = {
    **dict.fromkeys((0x00, 0x01, 0x06, 0x14, 0x15, 0x1A, 0x1B, 0x1D, 0x2C), (1,)),
    **dict.fromkeys((0x04, 0x05, 0x16, 0x17, 0x1E, 0x1F, 0x25, 0x2A), (2,)),
    **dict.fromkeys((0x0E, 0x0F, 0x26, 0x27), (1, 2)),
    **dict.fromkeys((0x02, 0x03, 0x10, 0x18, 0x19), (2, 3)),
    0x07: (1, 2, 3),
}  # fmt: skip
TYPES = np.bool_, np.float32, np.int32
# What Substance makes of 8 white rows reduced to a third of the height, as measured
BAND_OF_THIRD = np.float32([0, 0.05, 0.62, 0.62, 0.62, 0.62, 0.05, 0])[:, None, None]
RAW = {1: (1, np.uint8), 2: (3, np.uint8), 3: (4, np.uint8), 5: (1, np.uint16), 7: (4, np.uint16)}  # channels of the pictures in a file
BLENDS = {
    0: lambda below, above: above,
    1: lambda below, above: below + above,
    2: lambda below, above: below - above,
    3: lambda below, above: below * above,
    4: lambda below, above: below + 2 * above - 1,
    5: np.maximum,
    6: np.minimum,
    7: lambda below, above: above,
    8: lambda below, above: np.where(above > 0, below / np.maximum(above, 1e-6), 1),
    9: lambda below, above: np.where(below < 0.5, 2 * below * above, 1 - 2 * (1 - below) * (1 - above)),
    10: lambda below, above: below + above - below * above,
    11: lambda below, above: np.where(above < 0.5, below - (1 - 2 * above) * below * (1 - below), below + (2 * above - 1) * (np.sqrt(np.maximum(below, 0)) - below)),
}


def unsupported(what):
    return spp_effects.Unsupported(f"substance node ({what})")


def toward_zero(x):
    """A float64 as the float32 next to it on the side of 0."""
    near = x.astype(np.float32)
    return np.where(np.abs(near.astype(np.float64)) > np.abs(x), np.nextafter(near, np.float32(0)), near)


def turned(function):
    """A cosine or sine as Painter's graphics card takes it: in turns, cut to 24 bits. The noises magnify that rounding."""

    def result(x):
        turns = toward_zero(x.astype(np.float64) * np.float32(1 / (2 * np.pi)))
        return function(2 * np.pi * (turns % 1).astype(np.float64)).astype(np.float32)

    return result


def divided(a, b):
    """Whole numbers lose their remainder."""
    if a.dtype.kind == "f":
        return a / np.where(b == 0, np.float32(1e-20), b)
    return np.trunc(a / np.where(b == 0, 1, b))


def remainder(a, b):
    """Rounded like in Painter, which graphs make random numbers from."""
    return np.mod(a, b) if a.dtype != np.float32 else a - b * np.floor(a / np.where(b == 0, 1, b).astype(np.float32))


NOT_CONNECTED = 0xFFFFFFFF  # an input that nothing feeds, black


UNARY = {
    0x11: lambda a: np.floor(a) if a.dtype == np.float32 else a.astype(np.float32),
    0x17: np.negative,
    0x1C: np.logical_not,
    0x23: np.abs,
    0x24: np.floor,
    0x25: np.ceil,
    0x26: turned(np.cos),
    0x27: turned(np.sin),
    0x28: lambda a: np.sqrt(np.maximum(a, 0)),
    0x29: lambda a: np.log(np.maximum(a, 1e-38)),
    0x2A: np.exp,
    0x2B: np.exp2,
    0x2D: lambda a: np.arctan2(a[..., 1:2], a[..., :1]),
    0x35: lambda a: np.log2(np.maximum(a, 1e-38)),
}
BINARY = {
    0x12: np.add,
    0x13: np.subtract,
    0x14: np.multiply,
    0x15: divided,
    0x16: remainder,
    0x18: lambda a, b: sum(a[..., [i]] * b[..., [i]] for i in range(min(a.shape[-1], b.shape[-1]))),
    0x1A: np.logical_and,
    0x1B: np.logical_or,
    0x1D: np.equal,
    0x1E: np.not_equal,
    0x1F: np.greater,
    0x20: np.greater_equal,
    0x21: np.less,
    0x22: np.less_equal,
    0x30: np.minimum,
    0x31: np.maximum,
    0x36: lambda a, b: np.where(a > 0, np.power(np.maximum(a, 1e-38), b), 0),
}


class Graph:
    def __init__(self, code, about):
        """The content of the .sbsasm and of the .xml of an archive."""
        self.code, self.functions, self.orders = code, {}, {}
        about = about.decode("utf-8", "replace")
        given = [dict(re.findall(r'([\w:-]+)="([^"]*)"', tag)) for tag in re.findall(r"<input\s([^>]*)>", about)]
        given = [tag for tag in given if "uid" in tag and "identifier" in tag]
        self.names = {int(tag["uid"]): tag["identifier"] for tag in given}
        self.defaults = {}  # but those of the images and texts
        for tag in given:
            kind = int(tag.get("type", 5))
            if kind not in (5, 6) and (value := tag.get("default", "0")):
                self.defaults[tag["identifier"]] = np.array([float(part) for part in value.split(",")], np.float32 if kind < 4 else np.int32)
        count, start = struct.unpack_from("<2I", code, len(code) - 16)
        self.nodes = [at + BASE for at in struct.unpack_from(f"<{count}I", code, start + BASE)]
        # The outputs: their identifiers with the inputs, their nodes behind the nodes
        names = {int(uid): name for uid, name in re.findall(r'<output\s+uid="(\d+)"\s+identifier="([^"]+)"', about)}
        listed, table = self.word(0x2C) + BASE, self.word(len(code) - 8) + BASE
        outputs = struct.unpack_from(f"<{self.word(listed) & 0xFFFF}I", code, listed + 4)
        self.spaces = {}  # the color space of the outputs that have one
        for block in re.findall(r"<output\s.*?</output>", about, re.S):
            if space := re.search(r'\scolorspace="([^"]+)"', block):
                self.spaces[re.search(r'identifier="([^"]+)"', block)[1].lower()] = space[1]
        self.outputs = {names.get(uid, "").lower(): self.word(table + 8 * i + 4) for i, uid in enumerate(outputs)}

    def word(self, at):
        return struct.unpack_from("<I", self.code, at)[0]

    def function(self, at):
        """[(operation, width, type, operands)], where the operation is None for what is not used"""
        if at not in self.functions:
            self.functions[at] = without_unused(self.instructions(at))
        return self.functions[at]

    def order_of_numbers(self, at):
        """The random numbers of a function in the order they are drawn, when it is not that of the instructions, or None.

        Painter draws all that the first component of the result needs, then what the second one still needs... Of a vector that
        is put together, only the components that are read are computed, when they are.
        """
        if at not in self.orders:
            function, order, seen = self.function(at), [], Counter()
            if any(operation == LOOP for operation, *_ in function):
                self.orders[at] = None
                return None
            # What to compute, the last one first: the components of the variables that are set, then those of the result
            results = [index for index in range(len(function)) if function[index][0] in (6, 7)] + [len(function) - 1]
            waiting = [(index, 1 << component) for index in reversed(results) for component in reversed(range(function[index][1]))]
            while waiting:
                index, wanted = waiting.pop()
                if index < 0:  # what it needs is computed
                    order.append(~index)
                    continue
                operation, width, kind, operands = function[index]
                wanted &= ((1 << width) - 1) & ~seen[index]
                if not wanted or operation is None:
                    continue
                if operation == 0x32 and not seen[index]:
                    waiting.append((~index, 0))
                seen[index] |= wanted
                waiting += reversed(needs(function, index, wanted))
            # Those drawn ahead of their turn, in a branch: whether Painter takes it has to be known by then
            is_known = all(test < index for place, index in enumerate(order) for ahead in order[:place] for test, _ in function[ahead][3][1])
            drawn = [index for index, (operation, *_) in enumerate(function) if operation == 0x32]
            self.orders[at] = order if is_known and order != drawn and len(order) == len(drawn) else None
        return self.orders[at]

    def instructions(self, at):
        count = struct.unpack_from("<H", self.code, at)[0]
        at, found = at + 2, []
        for _ in range(count):
            head = struct.unpack_from("<H", self.code, at)[0]
            operation, width, kind, end = head & 63, (head >> 6 & 3) + 1, head >> 8 & 3, at + 2 + 2 * (head >> 10)
            if operation == 0 and kind == 0:  # a single word
                operands = np.array([struct.unpack_from("<H", self.code, end - 2)[0] != 0])
            elif operation == 0:
                operands = np.frombuffer(self.code, "<f4" if kind == 1 else "<i4", width, end - 4 * width)
            elif operation == 2:
                operands = self.word(end - 4)
            else:
                operands = struct.unpack_from(f"<{head >> 10}H", self.code, at + 2)
            found.append((operation, width, kind, operands))
            at = end
        return found

    def shared_by(self, at):
        """The slots a node that computes a value fills."""
        count = self.word(at + 4)
        if not self.word(at) & 0x3F in (0x28, 0x29) or not count >> 16:
            return []
        seed, sized = (self.word(at) >> 23 & 1) + (self.word(at) >> 22 & 1), self.word(at) >> 16 & 1
        function = self.function(self.word(at + 8 + 4 * ((count & 0xFFFF) + seed + sized)) + BASE)
        return [operands[1] for operation, _, _, operands in function if operation == 6]


    def sources(self, index):
        """The nodes whose images a node reads."""
        at = self.nodes[index]
        head, first, second = (self.word(at + 4 * i) for i in range(3))
        operation, places = head & 63, SOURCES.get(head & 63, ())
        if operation in (8, 9):
            places = range(3, 3 + (first >> 10))
        elif operation in (0x28, 0x29):
            places = range(2, 2 + (first & 0xFFFF))
        elif operation in (2, 3) and first >> 4 & 3 == IMAGE:  # after the functions of the seed and of the size
            places = *places, 4 + (head >> 23 & 1) + (head >> 22 & 1) + (head >> 16 & 1)
        elif operation == 0x2A and first & 3 == 1:
            places = 2, 3
        elif operation in (14, 15) and self.word(4) >> 16 >= 9:
            places = 2, 3
        found = [self.word(at + 4 * place) for place in places]
        return [source for source in found if source < index]

    def uses(self, names):
        """How often each node is read when these outputs are drawn."""
        uses = Counter(self.outputs[name] for name in names)
        left, seen = list(uses), set(uses)
        while left:
            index = left.pop()
            if not hasattr(Run, f"node_{self.word(self.nodes[index]) & 63:02x}"):
                raise unsupported(f"{self.word(self.nodes[index]) & 63:x}")
            for source in self.sources(index):
                uses[source] += 1
                if source not in seen:
                    seen.add(source)
                    left.append(source)
        return uses


class Function(list):
    """Instructions, with in `ends` the results that are not used after each one."""

    def __init__(self, instructions):
        super().__init__(instructions)
        last = list(range(len(self)))
        for index in range(len(self)):
            for operand in self.read_by(index):
                last[operand] = index
        for index, (operation, _, _, operands) in enumerate(self):  # what comes from before a loop is needed until it ends
            if operation == LOOP:
                last[: operands[0] + 1] = [index if operands[0] < end < index else end for end in last[: operands[0] + 1]]
        self.ends = [[] for _ in self]
        for index, end in enumerate(last[:-1]):
            self.ends[end].append(index)

    def most_held(self):
        """How many numbers are there at once for a pixel, at most."""
        held = most = 0
        for (operation, width, _, _), ends in zip(self, self.ends):
            held += width if operation else 0
            most = max(most, held)
            held -= sum(self[index][1] for index in ends if self[index][0])
        return most

    def read_by(self, index):
        """The indexes of the results that an instruction reads."""
        operation, _, _, operands = self[index]
        if operation in (None, 0, 1, 2, 3, 4):
            return ()
        count = 1 if operation in (6, 7, 0x10, 0x32, 0x33, 0x34) else 3 if operation == LOOP else len(operands)
        return operands[:count] + (tuple(test for test, _ in operands[1]) if operation == 0x32 and len(operands) > 1 else ())


def needs(function, index, wanted):
    """[(operand, its components)] that the components `wanted` of an instruction need."""
    operation, width, kind, operands = function[index]
    if operation in (0, 1, 2, 3, 4):
        return []
    if operation in (6, 7):
        return [(operands[0], wanted)]
    if operation == 12:
        return [(operands[1], wanted)]
    if operation in (13, 14, 15):
        found = []
        for operand in operands:
            size = function[operand][1]
            if part := wanted & (1 << size) - 1:
                found.append((operand, part))
            wanted >>= size
        return found
    if operation == 16:
        return [(operands[0], sum({1 << (operands[1] >> 2 * i & 3) for i in range(width) if wanted >> i & 1}))]
    by_component = operation == 9 or kind and (operation == 0x2F or operation in UNARY and operation != 0x2D or operation in BINARY and operation != 0x18)
    return [
        (operand, wanted if by_component and function[operand][1] == width and (operation != 9 or position) else -1)
        for position, operand in enumerate(operands[: 1 if operation in (0x32, 0x33, 0x34) else None])
    ]


def without_unused(function):
    """A function whose instructions that the result does not need have no operation: they take no random number in Painter.

    That goes by component: of a vector whose first number alone is read, the others are not computed.
    """
    whole = [(1 << width) - 1 for _, width, _, _ in function]
    needed = [0] * len(function)
    needed[-1] = whole[-1]
    # The choices that lead to an instruction: {(index of the test, its result)}. Painter only draws numbers in the branch it takes.
    choices = [None] * len(function)
    choices[-1] = frozenset()

    def use(operand, mask, chosen):
        needed[operand] |= mask
        choices[operand] = chosen if choices[operand] is None else choices[operand] & chosen

    for index in range(len(function) - 1, -1, -1):
        operation, width, kind, operands = function[index]
        if operation in (6, 7, LOOP):  # sets a variable
            needed[index], choices[index] = whole[index], frozenset()
            use(operands[0], whole[operands[0]], frozenset())
        wanted, chosen = needed[index], choices[index]
        if not wanted or operation in (0, 1, 2, 3, 4, 6, 7):
            continue
        if operation == 12:
            use(operands[1], wanted, chosen)
        elif operation in (13, 14, 15):
            for operand in operands:
                if wanted & whole[operand]:
                    use(operand, wanted & whole[operand], chosen)
                wanted >>= function[operand][1]
        elif operation == 16:
            use(operands[0], sum({1 << (operands[1] >> 2 * i & 3) for i in range(width) if wanted >> i & 1}), chosen)
        else:
            by_component = operation == 9 or kind and (operation == 0x2F or operation in UNARY and operation != 0x2D or operation in BINARY and operation != 0x18)
            for position, operand in enumerate(operands[: 1 if operation in (0x33, 0x34) else None]):
                is_same = by_component and function[operand][1] == width and (operation != 9 or position)
                branch = chosen | {(operands[0], position == 1)} if operation == 9 and position else chosen
                use(operand, wanted if is_same else whole[operand], branch)
        if operation == 0x32:
            function[index] = operation, width, kind, (*operands, frozenset(choice for choice in chosen if choice[0] < index))
    return Function(instruction if need else (None, *instruction[1:3], ()) for instruction, need in zip(function, needed))


def steps(function, found):
    """The indexes of the instructions to run one after the other, with the pixels that the loops around them still run for.

    A loop has the index before it, that of the condition that ends it and that of its end.
    """
    loops = {operands[0] + 1: operands for operation, _, _, operands in function if operation == LOOP}

    def between(start, stop, active, is_inside=False):
        while start < stop:
            if start in loops and not is_inside:
                _, test, end = loops[start][:3]
                running = active
                for _ in range(MOST_LOOPS):
                    yield from between(start, test + 1, running, True)
                    running = running & (found[test] == 0)[..., 0]
                    if not np.any(running):
                        break
                    yield from between(test + 1, end + 1, running)
                else:
                    raise unsupported("endless loop")
                start = end + 1
            else:
                yield start, active
                start += 1
            is_inside = False

    return between(0, len(function), True)


class Settings:
    """Reads the words of a node in order."""

    def __init__(self, run, at):
        self.run, self.at = run, at

    def word(self):
        self.at += 4
        return self.run.graph.word(self.at - 4)

    def number(self, count):
        self.at += 4 * count
        return np.frombuffer(self.run.graph.code, "<f4", count, self.at - 4 * count)

    def value(self, how, default, count=1):
        if how == CONSTANT:
            return self.number(count)
        return self.run.value(self.word()) if how == FUNCTION else np.float32(default)


def by_rows(draw, size):
    """An image drawn a few rows at a time: `draw(x, y, rows)` gets the middles of its pixels, from 0 to 1."""
    height, width = size
    step = max(BAND // width, 1)
    x = (np.arange(width, dtype=np.float32) + 0.5)[None] / width

    def part(start):
        rows = np.s_[start : min(start + step, height)]
        return draw(x, (np.arange(rows.start, rows.stop, dtype=np.float32) + 0.5)[:, None] / height, rows)

    with np.errstate(all="ignore"), ThreadPoolExecutor(THREADS) as pool:
        return np.concatenate(list(pool.map(part, range(0, height, step)))).astype(np.float32)


def read_at(image, x, y, repeats=(True, True), is_smooth=True):
    """The pixels of an image at (x, y), 0 outside when it does not repeat."""
    if is_smooth:
        result = spp_effects.bilinear(image, x, y, repeats)
    else:
        row, column = (np.clip(np.floor(at * length).astype(int), *limits) if limits else np.floor(at * length).astype(int) % length for at, length, limits in (
            (y, image.shape[0], not repeats[1] and (0, image.shape[0] - 1)), (x, image.shape[1], not repeats[0] and (0, image.shape[1] - 1))))
        result = image[row, column]
    for at, is_repeated in zip((x, y), repeats):
        if not is_repeated:
            result = result * ((at >= 0) & (at < 1))[..., None]
    return result


def through_keys(x, at, values):
    """A gradient the way Painter draws it: from a table of 256 values."""
    steps = np.arange(256) / 255
    return np.interp(x, steps, np.interp(steps, at / 65535, values)).astype(np.float32)


def doubled(image, size):
    """An image made larger the way Painter does, twice as large again and again, as long as it is under half of `size`."""
    while any(2 * length <= full for length, full in zip(image.shape, size)) and image.shape[:2] != (1, 1):
        rows, columns = (length * (1 + (2 * length <= full)) for length, full in zip(image.shape, size))
        image = by_rows(lambda x, y, _: spp_effects.bilinear(image, x, y), (rows, columns))
    return image


def transformed(image, size, matrix, offset, level, is_smooth, repeats):
    """An image moved by a matrix; `level` is how often it is halved first, 31 for as often as it shrinks."""
    (a, b, c, d), (right, down) = (float(v) for v in matrix), (float(v) for v in offset)
    if level == 31:
        texels = np.hypot(np.array([a, c]) * image.shape[1], np.array([b, d]) * image.shape[0]) / (size[1], size[0])
        level = np.clip(np.floor(np.round(np.log2(max(texels.max(), 1)), 2) + 0.5), 0, 12)  # a graphics card rounds it too: 0.4999999 is a half
    for _ in range(int(level)):
        image = spp_effects.halved(image)

    def draw(x, y, rows):
        x, y = x - 0.5, y - 0.5
        u, v = a * x + c * y if c else a * x, b * x + d * y if b else d * y
        return read_at(image, u + right + 0.5, v + down + 0.5, repeats, is_smooth)

    return by_rows(draw, size)


def nearest(is_known, image, reach, wrap):
    """An image whose pixels out of a mask take the value of the nearest one in it, as far as `reach` pixels."""
    height, width = is_known.shape
    margin = min(int(np.ceil(reach)), (height + width) // (2 if wrap else 1))
    rows = np.arange(-margin, height + margin)
    known = is_known[rows % height] & (wrap | ((rows >= 0) & (rows < height)))[:, None]
    row, far = np.arange(len(rows))[:, None], 1 << 20
    before = np.maximum.accumulate(np.where(known, row, -far))
    after = np.minimum.accumulate(np.where(known, row, far)[::-1])[::-1]
    closest = np.where(row - before <= after - row, before, after)[margin : margin + height]  # on the same column
    column = np.arange(width)
    best = np.full((height, width), float(far) ** 2)
    found = np.zeros((height, width, 2), np.int64)
    for step in range(margin + 1):
        if best.max() <= step * step:
            break
        for side in {-step, step}:
            at = column + side
            y = closest[:, at % width]
            distance = (y - row[margin : margin + height]).astype(np.float64) ** 2 + step * step
            is_better = (distance < best) & (wrap | ((at >= 0) & (at < width)))
            best = np.where(is_better, distance, best)
            found[is_better] = np.stack([(y - margin) % height, np.broadcast_to(at % width, y.shape)], -1)[is_better]
    return np.where((best <= reach * reach)[..., None], image[found[..., 0], found[..., 1]], image).astype(np.float32)


class Random:
    """The random numbers in the settings of a node."""

    def __init__(self, seed):
        self.state = seed

    def __call__(self, is_drawn=True):
        if np.all(is_drawn):
            self.state = (0xF8A3ED * self.state + 0xA01D31) % 2**24
        return np.float32(self.state / 2**24)


class PixelRandom:
    """The random numbers of a pixel processor: those of a pixel start from its place and the seed of the node."""

    def __init__(self, seed, position):
        state = np.uint32(0)
        with np.errstate(over="ignore"):
            for part in (np.uint32(seed & 0xFFFFFFFF), *(np.ascontiguousarray(position[..., i], np.float32).view(np.uint32) for i in (0, 1))):
                state = state + part
                state = state + (state << np.uint32(10))
                state = state ^ state >> np.uint32(6)
            state = state + (state << np.uint32(3))
            state = state ^ state >> np.uint32(11)
            self.state = state + (state << np.uint32(15))

    def __call__(self, is_drawn=True):
        following = (np.uint32(0x37573B) * self.state + np.uint32(0xC7C1)) & np.uint32(0xFFFFFF)
        self.state = following if is_drawn is True else np.where(is_drawn, following, self.state)
        return (self.state >> np.uint32(1)).astype(np.float32)[..., None] / np.float32(1 << 23)


class Memory:
    """The images of the nodes that take long, from one rendering of a graph to the next: a brush is drawn up to 64 times, and with a few settings."""

    MOST, LONG = 3 << 29, 0.025 / (1 << 20)  # bytes, seconds for each byte

    def __init__(self):
        self.images, self.names, self.size, self.lock = {}, {}, 0, Lock()
        self.ranks, self.lowest = {}, 0  # what took the least time leaves first, unless what stays was not read for long

    def find(self, index, settings):
        """(image, names of the settings it was made with) of a node, or None."""
        for names in list(self.names.get(index, ())):
            key = index, names, tuple(np.ravel(settings[name]).tobytes() for name in names)
            with self.lock:
                image = self.images.get(key)
                if image is not None:
                    seconds, _ = self.ranks[key]
                    self.ranks[key] = seconds, self.lowest + seconds
            if image is not None:
                image = image / np.float32(255) if image.dtype == np.uint8 else image
                return image if image.ndim == 3 else np.stack([image, image, image, np.ones_like(image)], 2), set(names)

    def keep(self, index, settings, names, image, seconds):
        names = tuple(sorted(names))
        if image.shape[2] == 4 and (image[..., 3] == 1).all() and (image[..., :1] == image[..., 1:3]).all():
            image = np.ascontiguousarray(image[..., 0])  # gray, without the axis of the channels
        small = np.round(image * 255).astype(np.uint8) if image.min() >= 0 and image.max() <= 1 else image
        image = small if small is not image and (small / np.float32(255) == image).all() else image
        key = index, names, tuple(np.ravel(settings[name]).tobytes() for name in names)
        with self.lock:
            if key in self.images:
                return
            self.names.setdefault(index, {})[names] = True
            self.images[key], self.ranks[key] = image, (seconds, self.lowest + seconds)
            self.size += image.nbytes
            while self.size > self.MOST:
                last = min(self.ranks, key=lambda key: self.ranks[key][1])
                self.lowest = self.ranks.pop(last)[1]
                self.size -= self.images.pop(last).nbytes


class Run:
    """One rendering. `images` maps the names of the image inputs to images."""

    def __init__(self, graph, settings, images, size, memory=None):
        self.memory, self.reads, self.known = memory, [set()], {}  # the settings that the nodes being drawn read, and those drawn: (settings, seconds)
        self.inner = [[]]  # the images that they read
        self.origins = {}  # a shared value -> the settings it was made with
        self.graph, self.settings, self.images, self.size = graph, {**graph.defaults, **settings}, images, size
        self.done, self.values = {}, {}
        self.asked, self.uses = Counter(), None
        self.trial = None  # random numbers in place of all others, for a caller that makes sure that they change nothing
        self.node_size, self.seed, self.random, self.slots = size, 0, None, {}  # of the node being drawn

    def value(self, position):
        self.random = Random(self.seed)  # every setting of a node starts again
        return self.compute(self.graph.function(position + BASE))

    def compute(self, function, position=None, inputs=(), rows=None, system=None, random=None, slots=None):
        """The result of a function. In a pixel processor, at the pixels `position` that are `rows` of the node.

        Every value is an array whose last axis is its width. `system` gives the variables of a pattern map.
        """
        found, slots = [None] * len(function), self.slots if slots is None else slots
        for index, active in steps(function, found):
            operation, width, kind, operands = function[index]
            if operation is None:
                result = np.zeros(width)
            elif operation == 0:
                result = operands
            elif operation == 1:
                if operands and operands[0] == 8 and position is not None:
                    result = position
                elif operands and operands[0] in (1, 3):
                    result = np.float32(self.node_size[::-1])
                    result = result if operands[0] == 1 else np.log2(result)
                elif operands and system and operands[0] in system:
                    result = system[operands[0]]
                else:
                    raise unsupported("system value")
            elif operation == 2:
                name = self.graph.names.get(operands)
                if name == "$outputsize":  # a Memory is for one size
                    result = np.log2(self.size[::-1])
                elif name in self.settings:
                    self.reads[-1].add(name)
                    result = np.atleast_1d(self.settings[name])
                else:
                    raise unsupported("setting")
            elif operation == 3:
                result = self.shared(operands[0])
            elif operation == 4:
                result = slots.get(operands[0], np.zeros((1, width), np.float32 if kind == 1 else np.int32))  # 0 before it is set
            elif operation == 6:
                if active is not True:
                    raise unsupported("shared value of a loop")
                result = self.values[operands[1]] = found[operands[0]]
                self.origins[operands[1]] = self.reads[-1]
            elif operation == 7:
                result = found[operands[0]]
                if active is not True:
                    result = np.where(np.asarray(active)[..., None], result, slots.get(operands[1], np.zeros_like(result)))
                slots[operands[1]] = result
            elif operation == LOOP:
                result = np.zeros(width)
            elif operation == 9:
                test, yes, no = (found[i] for i in operands)
                result = np.where(test, yes, no)
            elif operation == 12:
                result = found[operands[1]]
            elif operation in (13, 14, 15):
                parts = [found[i] for i in operands]
                shape = np.broadcast_shapes(*(part.shape[:-1] for part in parts))
                result = np.concatenate([np.broadcast_to(part, (*shape, part.shape[-1])) for part in parts], -1)
            elif operation == 16:
                chosen = [operands[1] >> 2 * i & 3 for i in range(width)]
                values = found[operands[0]]
                if max(chosen) >= values.shape[-1]:  # one that it does not have is 0
                    values = np.concatenate([values, np.zeros((*values.shape[:-1], 4 - values.shape[-1]), values.dtype)], -1)
                result = values[..., chosen]
            elif operation == 0x2E:
                length, angle = (found[i] for i in operands)
                result = np.concatenate(np.broadcast_arrays(length * np.cos(angle), length * np.sin(angle)), -1)
            elif operation == 0x2F:
                first, second, amount = (found[i] for i in operands)
                result = first + (second - first) * amount
            elif operation == 0x32:
                if self.trial is None and position is not None:
                    random = random or PixelRandom(self.seed, position)
                elif self.trial is None and random is None and self.random is None:
                    raise unsupported("random number")

                def is_drawn(number):
                    taken = [(found[test] != 0)[..., 0] == is_yes for test, is_yes in function[number][3][1]]
                    taken += [active] if taken and active is not True else []
                    return np.logical_and.reduce(taken) if taken else active

                source = self.trial or random or self.random
                result = (source.ahead(index, is_drawn) if getattr(source, "order", None) else source(is_drawn(index))) * found[operands[0]]
            elif operation in (0x33, 0x34):
                image, at = inputs[operands[1]], found[operands[0]]
                if operation == 0x34 and image.shape[-1] == 1:  # gray read as a color
                    image = np.concatenate([image, image, image, np.ones_like(image)], -1)
                if image.shape[:2] == (1, 1):
                    result = image[0, :, :width]
                elif at is position and image.shape[:2] == self.node_size:
                    result = image[rows]
                elif len(operands) > 2 and operands[2]:
                    result = spp_effects.bilinear(image, at[..., 0], at[..., 1])
                else:
                    y, x = (np.floor(at[..., i] * image.shape[1 - i]).astype(int) % image.shape[1 - i] for i in (1, 0))
                    result = image[y, x]
            elif operation in UNARY:
                result = UNARY[operation](found[operands[0]])
            elif operation in BINARY:
                result = BINARY[operation](*(found[i] for i in operands[:2]))
            else:
                raise unsupported(f"operation {operation:x}")
            found[index] = np.asarray(result).astype(TYPES[kind], copy=False)
            for unused in function.ends[index]:
                found[unused] = None
        return found[-1]

    def shared(self, slot):
        """A value that some nodes compute for others."""
        if slot not in self.values:
            for index, at in enumerate(self.graph.nodes):
                if slot in self.graph.shared_by(at):
                    self.image(index)
        if slot not in self.values:
            raise unsupported("shared value")
        self.reads[-1] |= self.origins[slot]
        return self.values[slot]

    def image(self, index):
        self.asked[index] += 1
        if index not in self.done:
            self.done[index] = self.draw(index) if self.memory is None else self.remembered(index)
            if sum(image.nbytes for image in self.done.values()) > MOST_HELD:
                raise unsupported("too much memory")
        if self.memory is not None:
            self.inner[-1].append((index, self.done[index]))
            self.reads[-1] |= self.known[index][0]
        if self.uses and self.asked[index] == self.uses[index]:
            return self.done.pop(index)
        return self.done[index]

    def remembered(self, index):
        """What `draw` gives, from the memory when it has it."""
        if found := self.memory.find(index, self.settings):
            image, names = found
            self.known[index] = names, 0
            return image
        self.reads.append(set())
        self.inner.append([])
        start = time.perf_counter()
        image = self.draw(index)
        names, inner = self.reads.pop(), self.inner.pop()
        self.known[index] = names, time.perf_counter() - start
        for other, below in inner:  # what may be read again when this node changes
            read, seconds = self.known[other]
            if seconds > self.memory.LONG * below.nbytes and read != names and not self.graph.shared_by(self.graph.nodes[other]):
                self.memory.keep(other, self.settings, read, below, seconds)
        return image

    def output(self, name):
        return self.several([name])[name]

    def several(self, names):
        """{name: image} of outputs, each node drawn once. What cannot be drawn is left out, but for the first one."""
        if names[0] not in self.graph.outputs:
            raise unsupported(f"output {names[0]}")
        self.asked, self.uses, found = Counter(), self.graph.uses(names), {}  # to forget each image after its last use: they are large
        for name in names:
            try:
                found[name] = self.image(self.graph.outputs[name])
            except (spp_effects.Unsupported, LookupError, ValueError, TypeError, struct.error):
                if name == names[0]:
                    raise
        return found

    def draw(self, index):
        settings = Settings(self, self.graph.nodes[index])
        head = settings.word()
        operation, flags = head & 63, head >> 16
        draw = getattr(self, f"node_{operation:02x}", None)
        if draw is None:
            raise unsupported(f"{operation:x}")
        around = self.node_size, self.seed, self.random, self.slots
        self.slots = {}
        image = draw(settings, flags, (1 << (head >> 12 & 15), 1 << (head >> 8 & 15)))
        self.node_size, self.seed, self.random, self.slots = around
        if not flags & 0x20:  # floats go below 0 and above 1
            image = spp_effects.unit(image)
        return image if flags & 0x10 else np.floor(image * 255 + 0.49) / np.float32(255)  # stored with 8 bits: 127.5 becomes 127

    def sized(self, settings, flags, size):
        """The size of a node: its own, or given by a function. The seed of its random numbers comes before."""
        if flags & 0x40:
            settings.word()  # unknown, changes nothing in what was measured
        self.seed = int(self.value(settings.word()).ravel()[0]) if flags & 0x80 else 0
        self.random = Random(self.seed)
        if flags & 1:
            width, height = 1 << np.clip(self.value(settings.word()).astype(int), 0, 13)
            size = int(height), int(width)
        self.node_size = size
        return size

    def fitted(self, image, size):
        """An image read by a node of another size."""
        if image.shape[:2] in ((1, 1), size):
            return image
        for axis in (0, 1):
            if image.shape[axis] > size[axis]:
                image = spp_effects.box_reduced(image, axis, size[axis])
        if image.shape[:2] != size:
            y, x = np.meshgrid(*((np.arange(length) + 0.5) / length for length in size), indexing="ij")
            image = spp_effects.bilinear(image, x, y)
        return image

    def aspect(self, settings, flags):
        """How far a node looks along x and y, for textures that are not square."""
        return np.broadcast_to(settings.value(flags >> 10 & 3, 1, 2), 2).astype(np.float32)

    def check_square(self, settings, flags, size):
        if (self.aspect(settings, flags) != 1).any():
            raise unsupported("not square")

    def blend(self, settings, flags, size):
        how, below, above = settings.word(), settings.word(), settings.word()
        size = self.sized(settings, flags, size)
        amount = spp_effects.unit(settings.value(how >> 4 & 3, 1)) if how >> 4 & 3 != IMAGE else self.fitted(self.image(settings.word()), size)
        if how >> 4 & 3 == IMAGE:
            amount = amount * settings.value(how >> 9 & 3, 1)
        if how & 15 not in BLENDS:
            raise unsupported(f"blend mode {how & 15}")
        if how & 0x40:  # only inside a rectangle
            left, top, right, bottom = struct.unpack("<4H", struct.pack("<2I", settings.word(), settings.word()))
            y, x = (((np.arange(length) + 0.5) / length) for length in size)
            is_inside = ((x >= left / 0x8000) & (x < right / 0x8000)) & ((y >= top / 0x8000) & (y < bottom / 0x8000))[:, None]
            amount = is_inside[..., None] * np.float32(amount)
        if np.ndim(amount) == 1 and how & 15 in (0, 7) and amount[0] in (0, 1):  # a switch: only one side is needed
            return self.fitted(self.image(above if amount[0] else below), size)
        below, above = (self.fitted(self.image(i), size) for i in (below, above))
        image = below + (BLENDS[how & 15](below, above) - below) * amount
        return image.astype(np.float32)

    node_02 = node_03 = blend

    def levels(self, settings, flags, size, count=1):
        how, source = settings.word(), settings.word()
        size = self.sized(settings, flags, size)
        low, high, middle, bottom, top = (spp_effects.unit(settings.value(how >> 2 * i & 3, default, count)) for i, default in enumerate((0, 1, 0.5, 0, 1)))
        image = self.fitted(self.image(source), size)
        x = np.where(high == low, image > low, spp_effects.unit((image - low) / np.where(high == low, 1, high - low)))
        if how >> 4 & 3:
            x = x ** np.where(middle > 0.5, 16 * middle - 7, 1 / (9 - 16 * np.minimum(middle, 0.5)))
        return (bottom + x * (top - bottom)).astype(np.float32)

    node_1e = levels

    def node_0a(self, settings, flags, size):
        """Shapes and lines, white or black, and the function of its size behind them."""
        start, end = settings.word() + BASE, settings.word()
        if flags & 1:
            width, height = 1 << np.clip(self.value(end).astype(int), 0, 13)
            size = int(height), int(width)
        image, white = np.zeros(size, np.float32), None
        while start < end + BASE:
            word = self.graph.word(start)
            kind, count, start = word & 7, word >> 3, start + 4
            if kind == 0:
                break
            if kind == 3 and count in (0, 0xFFFFFF):
                white = count > 0
                continue
            if kind not in (1, 2) or white is None:
                raise unsupported("shape")
            points = np.frombuffer(self.graph.code, "<u2", 2 * count, start).reshape(-1, 2) / 65535 * size[::-1]
            start += 4 * count
            if kind == 1:  # a strip of triangles, that must all turn the same way to add up
                corners = np.stack([points[:-2], points[1:-1], points[2:]], 1)
                (ax, ay), (bx, by) = (corners[:, 1] - corners[:, 0]).T, (corners[:, 2] - corners[:, 0]).T
                area = ax * by - ay * bx
                is_drawn = spp_shapes.filled([*corners[area > 0], *corners[area < 0][:, ::-1]], size, np.array([0.5])) > 0
            else:
                is_drawn = spp_shapes.traced(points, size)
            image[is_drawn] = white
        return image[..., None]

    def node_22(self, settings, flags, size):
        how, unknown, text, font = (settings.word() for _ in range(4))
        text = self.graph.names.get(text)
        if text in self.settings:
            self.reads[-1].add(text)
        text = self.settings.get(text)
        if how != 0x3282 or unknown or not isinstance(text, str):
            raise unsupported("text option")
        size = self.sized(settings, flags, size)
        position, height, alignment = (self.value(settings.word()).ravel() for _ in range(3))
        font += BASE + 8
        font = spp_shapes.Font(self.graph.code[font : font + self.graph.word(font - 4)])
        return spp_shapes.substance_text(font, text, float(height[0]), int(alignment[0]), position, size)[..., None]

    def node_1f(self, settings, flags, size):
        return self.levels(settings, flags, size, 4)

    def node_04(self, settings, flags, size):
        """A transformation: a matrix and an offset from the middle, both from the result to the source."""
        how, source = settings.word(), settings.word()
        size = self.sized(settings, flags, size)
        matrix = settings.value(how >> 6 & 3, (1, 0, 0, 1), 4)
        offset = settings.value(how >> 25 & 3, (0, 0), 2)
        image = self.image(source)
        repeats = bool(flags & 0x100), bool(flags & 0x200)
        if image.shape[:2] == (1, 1) and all(repeats):
            return image
        if how & 32 and not how & (3 << 6 | 3 << 25):  # only another size
            image = doubled(image, size)
        matte = settings.value(how >> 28 & 3, 0, image.shape[-1])
        return transformed(image - matte, size, matrix, offset, how & 31, how & 32, repeats) + matte

    node_05 = node_04

    def node_06(self, settings, flags, size):
        source = settings.word()
        size = self.sized(settings, flags, size)
        weights = settings.number(4) if flags & 0x100 else np.float32([1 / 3, 1 / 3, 1 / 3, 0])
        return self.fitted(self.image(source), size) @ weights[:, None]

    def uniform(self, settings, flags, size, count=1):
        self.sized(settings, flags, size)
        return settings.value(flags >> 8 & 3, 0, count).reshape(1, 1, -1).astype(np.float32)

    node_0c = uniform

    def node_0d(self, settings, flags, size):
        return self.uniform(settings, flags, size, 4)

    def stored(self, start, kind, size):
        """A picture inside the file."""
        start += BASE
        if kind in (8, 9):
            length = self.graph.word(start)
            pixels = imagecodecs.jpeg_decode(self.graph.code[start + 4 : start + 4 + length])
        elif kind in RAW:
            channels, dtype = RAW[kind]
            pixels = np.frombuffer(self.graph.code, dtype, size[0] * size[1] * channels, start)
        else:
            raise unsupported(f"picture {kind}")
        return (pixels.reshape(*size, -1) / np.float32(np.iinfo(pixels.dtype).max)).astype(np.float32)

    def input(self, settings, flags, size):
        word = settings.word()
        if flags >> 8:
            return self.stored(word, flags >> 8, size)
        name = self.graph.names.get(word)
        if name not in self.images:
            raise unsupported(f"input {name}")
        if callable(self.images[name]):  # read when it is needed
            self.images = {**self.images, name: self.images[name]()}
        return self.fitted(self.images[name], self.sized(settings, flags, size))

    def node_20(self, settings, flags, size):
        image = self.input(settings, flags, size)
        return image if image.shape[-1] == 1 else image[..., :3].mean(-1, keepdims=True)

    def node_21(self, settings, flags, size):
        image = self.input(settings, flags, size)
        if image.shape[-1] == 4:
            return image
        colors = np.broadcast_to(image, (*image.shape[:2], 3))
        return np.concatenate([colors, np.ones_like(colors[..., :1])], -1)

    def pixels(self, settings, flags, size):
        count = settings.word()
        sources = [settings.word() for _ in range(count & 0xFFFF)]
        size = self.sized(settings, flags, size)
        inputs, function = [np.zeros((1, 1, 4), np.float32) if source == NOT_CONNECTED else self.image(source) for source in sources], self.graph.function(settings.word() + BASE)
        if count >> 16:  # a single value
            return self.compute(function, np.zeros((1, 1, 2), np.float32), inputs)

        if spp_pixels.library:
            image = spp_pixels.drawn(function, lambda instruction: self.compute(Function([instruction])), self.slots, inputs, size, self.seed)
            if image is not None:
                return image

        if function.most_held() * 4 * max(BAND, size[1]) * THREADS > MOST_VALUES:
            raise unsupported("too much memory")

        def draw(x, y, rows):
            position = np.stack(np.broadcast_arrays(x, y), -1)
            result = self.compute(function, position, inputs, rows, slots=dict(self.slots))
            return np.broadcast_to(result, (*position.shape[:2], result.shape[-1]))

        return by_rows(draw, size)

    node_28 = node_29 = pixels

    def node_16(self, settings, flags, size):
        how, source = settings.word(), settings.word()
        size = self.sized(settings, flags, size)
        aspect, wrap = self.aspect(settings, flags), flags & 0x300 == 0x300
        intensity, angle = (float(settings.value(how >> i & 3, default).ravel()[0]) for i, default in ((0, 10), (2, 0)))
        x = self.fitted(self.image(source), size)
        intensity, width = intensity * aspect[0], x.shape[1]
        if (aspect != aspect[0]).any() or not 4 * intensity / 512 <= 16:
            raise unsupported("blur option")
        if x.shape[:2] == (1, 1):
            return x
        if not wrap and flags & 0x300:  # repeated along one axis: its copies are put around it, as far as the blur reaches
            axis = 1 if flags & 0x100 else 0
            count, around = x.shape[axis], int(2 * intensity * width / 512) + 2
            x = np.take(x, range(-around, count + around), axis, mode="wrap")
            x = spp_effects.blur_directional(x, {"intensity": intensity * width / x.shape[1], "mblurangle": angle}, False)
            return x[:, around : around + count] if axis else x[around : around + count]
        return spp_effects.blur_directional(x, {"intensity": intensity, "mblurangle": angle}, wrap)

    node_17 = node_16

    def keys(self, flags, value, count, at):
        """The keys of a gradient, that may each have the middle of the way to the next one."""
        found = np.frombuffer(self.graph.code, np.dtype([("at", "<u2"), value] + [("middle", "<u2")] * (flags >> 8 & 1)), count, at)
        if flags & 0x100 and (found["middle"] != 0x8000).any():
            raise unsupported("curved gradient")
        return found

    def node_00(self, settings, flags, size):
        source, count, keys = settings.word(), settings.word(), settings.word() + BASE
        size = self.sized(settings, flags, size)
        keys = self.keys(flags, ("gray", "<u2"), count, keys)
        order = np.argsort(keys["at"], kind="stable")
        return through_keys(self.fitted(self.image(source), size), keys["at"][order], keys["gray"][order] / 65535)

    def node_01(self, settings, flags, size):
        source, count, keys = settings.word(), settings.word(), settings.word() + BASE
        size = self.sized(settings, flags, size)
        keys = self.keys(flags, ("color", "u1", 4), count, keys)
        x = self.fitted(self.image(source), size)[..., 0]
        return np.stack([through_keys(x, keys["at"], color / 255) for color in keys["color"].T], -1)

    def node_07(self, settings, flags, size):
        chosen, first, second = settings.word(), settings.word(), settings.word()
        size = self.sized(settings, flags, size)
        images = [self.fitted(self.image(index), size) for index in (first, second)]
        chosen = [chosen >> 8 * i & 255 for i in range(4)]
        parts = [images[i >> 2][..., [min(i & 3, images[i >> 2].shape[-1] - 1)]] for i in chosen]
        return np.concatenate(np.broadcast_arrays(*parts), -1)

    def node_1d(self, settings, flags, size):
        source = settings.word()
        size = self.sized(settings, flags, size)
        turn, saturation, light = (2 * float(settings.value(flags >> i & 3, 0.5).ravel()[0]) - 1 for i in (8, 10, 12))
        x = self.fitted(self.image(source), size)
        h, s, l = spp_effects.to_hsl(x[..., :3])
        rgb = spp_effects.from_hsl(h + turn, spp_effects.unit(s + saturation), spp_effects.unit(l + light))
        return np.concatenate([rgb, x[..., 3:]], -1).astype(np.float32)

    def node_25(self, settings, flags, size):
        how, source = settings.word(), settings.word()
        size = self.sized(settings, flags, size)
        aspect = self.aspect(settings, flags)
        intensity = float(settings.value(how & 3, 1).ravel()[0])
        x = self.fitted(self.image(source), size)
        if x.shape[:2] == (1, 1):
            return np.float32([[[0.5, 0.5, 1, 1]]])
        left, up = (x - spp_effects.shifted(x, *step, True) for step in ((0, -1), (-1, 0)))
        slope = np.concatenate([-left, up if how & 4 else -up], -1) * aspect * intensity * size[1] / 256
        z = 1 / np.sqrt(1 + (slope**2).sum(-1, keepdims=True))
        return np.concatenate([slope * z / 2 + 0.5, z / 2 + 0.5, np.ones_like(z)], -1).astype(np.float32)

    def node_15(self, settings, flags, size, times=2):
        source = settings.word()
        size = self.sized(settings, flags, size)
        lengths = self.aspect(settings, flags) * float(settings.value(flags >> 12 & 3, 10).ravel()[0]) * size[1] / 128
        x = self.fitted(self.image(source), size)
        for length, rows, columns, repeats in ((lengths[0], 0, 1, flags & 0x100), (lengths[1], 1, 0, flags & 0x200)):
            for _ in range(times if length > 1 else 0):
                x = spp_effects.averaged(x, length, rows, columns, repeats)
        return x

    def node_14(self, settings, flags, size):
        return self.node_15(settings, flags, size, 1)

    def node_1a(self, settings, flags, size):
        """Sharpen: what sets a pixel apart from its four neighbors."""
        source = settings.word()
        size = self.sized(settings, flags, size)
        intensity = float(settings.value(flags >> 12 & 3, 1).ravel()[0])
        x = self.fitted(self.image(source), size)
        if x.shape[:2] == (1, 1):
            return x
        around = sum(spp_effects.shifted(x, *step, bool(flags & (0x200 if step[0] else 0x100))) for step in ((0, 1), (0, -1), (1, 0), (-1, 0)))
        return (x + intensity * (4 * x - around)).astype(np.float32)

    node_1b = node_1a

    def node_2a(self, settings, flags, size):
        """How near the white of a mask is, or another image spread from this white."""
        how, mask = settings.word(), settings.word()
        spread = settings.word() if how & 3 == 1 else None
        if how not in (2, 4, 5, 6, 9, 10):
            raise unsupported("distance option")  # shortcut: a mask that is not cut at a half, in 2 of 470 substances
        size = self.sized(settings, flags, size)
        self.check_square(settings, flags, size)
        reach = float(settings.value(how >> 2 & 3, 10).ravel()[0]) * size[1] / 256
        is_near = np.broadcast_to(self.fitted(self.image(mask), size)[..., 0] >= 0.5, size)
        wrap = flags & 0x300 == 0x300
        if not wrap and flags & 0x300:
            raise unsupported("distance option")
        if spread is None:
            return spp_effects.nearness(is_near, max(reach, 1e-3), wrap)[..., None]
        image = self.fitted(self.image(spread), size)
        if reach <= 0:
            return image
        if image.shape[:2] == (1, 1):
            image = np.broadcast_to(image, (*size, image.shape[-1]))
        return nearest(is_near, image, reach, wrap)

    def node_10(self, settings, flags, size):
        """Emboss: an image made lighter and darker by the slopes of another one, along a direction."""
        how, source, by = settings.word(), settings.word(), settings.word()
        if how & ~0x1FE:
            raise unsupported("emboss option")
        size = self.sized(settings, flags, size)
        aspect = self.aspect(settings, flags)
        intensity, turn, light, shadow = (float(settings.value(how >> i & 3, default).ravel()[0]) for i, default in ((1, 5), (3, 0), (5, 1), (7, 0)))
        image, by = self.fitted(self.image(source), size), self.fitted(self.image(by), size)
        if by.shape[:2] == (1, 1):
            return image
        right, down = intensity * aspect * (np.cos(2 * np.pi * turn), np.sin(2 * np.pi * turn))
        slopes = [by - spp_effects.shifted(by, *step, bool(flags & bit)) for step, bit in (((0, -1), 0x100), ((-1, 0), 0x200))]
        slope = right * slopes[0] + down * slopes[1]
        return (image + np.where(slope > 0, light, 1 - shadow) * slope).astype(np.float32)

    def node_18(self, settings, flags, size):
        """An image moved along a direction, as far as another one is light."""
        how, source, by = settings.word(), settings.word(), settings.word()
        size = self.sized(settings, flags, size)
        aspect = self.aspect(settings, flags)
        intensity, turn = (float(settings.value(how >> i & 3, default).ravel()[0]) for i, default in ((1, 10), (3, 0)))
        image, by = self.fitted(self.image(source), size), self.fitted(self.image(by), size)
        if image.shape[:2] == (1, 1):
            return image
        right, down = np.float32([np.cos(2 * np.pi * turn), np.sin(2 * np.pi * turn)]) * np.float32(intensity / 256) * aspect

        def draw(x, y, rows):
            far = by[rows][..., 0] if by.shape[0] > 1 else by[..., 0]
            return read_at(image, x + right * far, y + down * far, (flags & 0x100, flags & 0x200))

        return by_rows(draw, size)

    node_19 = node_18

    def node_0e(self, settings, flags, size):
        """An image moved down the slopes of another one."""
        if self.graph.word(4) >> 16 >= 9 and settings.word():
            raise unsupported("warp option")
        source, by = settings.word(), settings.word()
        size = self.sized(settings, flags, size)
        aspect = self.aspect(settings, flags)
        intensity = float(settings.value(flags >> 13 & 3, 1).ravel()[0])
        image, by = self.fitted(self.image(source), size), self.fitted(self.image(by), size)
        if image.shape[:2] == (1, 1) or by.shape[:2] == (1, 1):
            return image
        by_x, by_y = (np.float32(intensity * length / 256 * stretch) for stretch, length in zip(aspect, size[::-1]))
        repeats = flags & 0x100, flags & 0x200
        if spp_pixels.library:
            return spp_pixels.warped(image, by, by_x, by_y, repeats)
        right, down = ((by - spp_effects.shifted(by, *step, True))[..., 0] * scale for step, scale in (((0, -1), by_x), ((-1, 0), by_y)))

        def draw(x, y, rows):
            return read_at(image, x + right[rows], y + down[rows], repeats)

        return by_rows(draw, size)

    node_0f = node_0e

    def node_08(self, settings, flags, size):
        return spp_fxmap.fx_map(self, settings, flags, size)

    def node_09(self, settings, flags, size):
        return spp_fxmap.fx_map(self, settings, flags, size, 4)

    def node_26(self, settings, flags, size):
        """A gradient that is the row of an image, read at the gray of another one."""
        source, gradient = settings.word(), settings.word()
        size = self.sized(settings, flags, size)
        row = float(settings.value(flags >> 9 & 3, 0).ravel()[0])
        x, gradient = self.fitted(self.image(source), size), self.image(gradient)
        if x.shape[:2] == (1, 1) or gradient.shape[:2] == (1, 1):
            return gradient if gradient.shape[:2] == (1, 1) else spp_effects.bilinear(gradient, x[..., 0], np.full_like(x[..., 0], row), (False, False))

        def draw(_, y, rows):
            gray = (x[rows][..., 0] * (gradient.shape[1] - 1) + 0.5) / gradient.shape[1]  # from the center of the first texel to that of the last
            return spp_effects.bilinear(gradient, gray, np.full_like(gray, row), (False, False))

        return by_rows(draw, size)

    node_27 = node_26

    def node_2c(self, settings, flags, size):
        """A curve of Bezier segments. A key: its place, and those of its handles on the left and on the right."""
        source, _, keys = settings.word(), settings.word(), settings.word() + BASE
        if flags >> 8:
            raise unsupported("curve option")
        size, count = self.sized(settings, flags, size), self.graph.word(keys)
        keys = np.frombuffer(self.graph.code, "<f4", 6 * count, keys + 4).reshape(count, 3, 2).astype(np.float64)
        t = np.linspace(0, 1, 257)[:, None]
        parts = [(1 - t) ** 3 * a[0] + 3 * t * (1 - t) ** 2 * a[2] + 3 * t * t * (1 - t) * b[1] + t**3 * b[0] for a, b in zip(keys, keys[1:])]
        x, y = np.concatenate(parts).T
        return np.interp(self.fitted(self.image(source), size), x, y).astype(np.float32)


# --- What was measured against Painter ---------------------------------------------------------

# material -> its channels that match Painter, at most about 3/255 away on average, None for all of them
# shortcut: measured one by one, trust every material when the random numbers of the pixels and the fur match too
MATERIALS = {
    **dict.fromkeys(("fabric_baseball_hat", "fabric_cotton_jersey", "fabric_nylon", "human_skin_back", "human_skin_cheek", "leather_interior", "zombie_skin_bubbles", "Fur_Material_2048", "FurBrush_Material")),
    "Fur_Effect_Brushable": {"basecolor", "height", "metallic", "roughness"},
    "Leopard": {"basecolor", "height", "normal", "roughness"},
    "New_Graph": {"basecolor", "height", "metallic", "normal", "roughness"},
    "Shoelaces_Mat": {"height", "metallic", "normal", "roughness"},
    "Untitled_material__1_": {"basecolor", "metallic", "normal"},
    "VMOD_fabric_template": {"height", "metallic", "roughness"},
    "animal_skin_calf": {"basecolor", "height", "metallic", "normal", "roughness"},
    "cap": {"basecolor", "height", "metallic", "roughness"},
    "cotton_pinpoint_shirt": {"basecolor", "height", "metallic", "normal", "roughness"},
    "cotton_polyester_polar_fleece": {"basecolor", "metallic", "normal", "roughness"},
    "fabric_denim": {"basecolor", "height", "metallic", "normal", "roughness"},
    "fabric_knitted_sweater": {"basecolor", "height", "metallic", "normal", "roughness"},
    "fabric_lace": {"basecolor", "height", "metallic", "normal", "roughness"},
    "fabric_silk": {"basecolor", "metallic", "normal", "roughness"},
    "fabric_soft_denim": {"basecolor", "height", "metallic", "normal", "roughness"},
    "fabric_spacer_mesh": {"basecolor", "height", "metallic", "roughness"},
    "fabric_suit_vintage": {"basecolor", "height", "metallic", "normal", "roughness"},
    "footprints": {"basecolor", "height", "metallic", "normal", "roughness"},
    "Glitter_Metal": {"basecolor", "height", "metallic", "roughness"},
    "gold_clean": {"basecolor", "metallic", "normal", "roughness"},
    "gouache_paint": {"basecolor", "height", "metallic", "normal", "roughness"},
    "iron_diamond_armor": {"basecolor", "height", "metallic", "normal", "roughness"},
    "iron_shiny": {"basecolor", "height", "metallic", "normal", "roughness"},
    "leather_big_grain": {"basecolor", "height", "metallic", "normal", "roughness"},
    "leather_grain": {"height", "metallic"},
    "leather_skin": {"basecolor", "height", "metallic", "normal", "roughness"},
    "lizard_scales": {"height", "metallic", "normal"},
    "organic_flesh": {"basecolor", "height", "metallic", "normal", "roughness"},
    "plastic_grip": {"basecolor", "height", "metallic"},
    "scar_plain_straight": {"basecolor", "height", "metallic", "normal", "roughness"},
    "skin_human_flat": {"basecolor", "height", "metallic", "normal", "roughness"},
    "steel_002_bitmap": {"basecolor", "height", "metallic", "normal", "roughness"},
    "stitches_straight": {"basecolor", "height", "metallic", "normal", "roughness"},
    "stone_travertine": {"basecolor", "height", "metallic", "normal", "roughness"},
    "uv_checker": {"height", "metallic", "normal", "roughness"},
    "wood_base": {"basecolor", "height", "metallic", "normal", "roughness"},
    "zipper_advanced_slider": {"basecolor", "opacity"},
}  # fmt: skip
WHOLE, MOST_RENDERED = ("basecolor", "height", "metallic", "normal", "roughness"), 1 << 30  # the outputs drawn together, and how many bytes of them are kept
rendered, memories, keeping = {}, {}, Lock()  # a material -> its outputs, the last one asked at the end; a file and a size -> its Memory
# filter -> (the channels it changes, the settings that were only measured with one value)
FILTERS = {
    "baked_lighting_stylized": (("basecolor",), {"Micro_Details_Micro_Normal": 0, "Micro_Details_Micro_Height": 0, "normal_type": 1, "input": 0, "output": 0}),
    "color_correct": (("basecolor",), {}),
    "finish_brushed_linear": (("height", "normal", "roughness"), {}),
    "finish_galvanized": (("normal", "roughness"), {"switch": 0}),
    "finish_rough": (("normal", "roughness"), {"switch": 0, "triplanar": 0}),
    "height_to_normal": (("normal",), {"switch_world_unit": 1, "overwrite_existing_normal": 1}),
}


def graph_of(procedural, spp):
    return opened(spp.resource(procedural["urlToSbsRes"]) or b"")


def opened(data):
    try:
        files = spp_effects.read_7z(data)
        return Graph(*(next(content for path, content in files.items() if path.endswith(end)) for end in (".sbsasm", ".xml")))
    except (ValueError, LookupError, StopIteration, struct.error, lzma.LZMAError) as error:
        raise unsupported("unreadable") from error


def given_to(procedural):
    return tuple((key, value if isinstance(value, str) else tuple(np.atleast_1d(value).tolist())) for key, value in spp_project.tweaks(procedural).items() if key != "$outputsize")


def image(procedural, size, spp, images=None, is_opaque=True):
    """The image of a substance that has a single output. `images` gives what its inputs show, or functions that read it. Without `is_opaque`, the
    fourth number of each pixel is its opacity when some show through."""
    try:
        data = spp.resource(procedural["urlToSbsRes"]) or b""
        given = given_to(procedural)
        found = drawn(data, given, size, images) if images else kept(data, given, size)
        if is_opaque and found.shape[-1] == 4:
            raise unsupported("transparent")
        return found
    except spp_effects.Unsupported as error:
        if not str(error).startswith(("substance node", "substance pattern")):  # one of the images
            raise
        raise spp_effects.Unsupported(f"substance {spp_project.substance_name(procedural)}") from error


def drawn(data, settings, size, images):
    if size[0] != size[1] or size[0] & size[0] - 1:
        raise unsupported("not square")  # shortcut: measure how graphs fill a rectangle to lift this
    graph = opened(data)
    if len(set(graph.outputs.values())) != 1:
        raise unsupported("several outputs")
    try:
        run = Run(graph, dict(settings), images, size)
        found = run.fitted(run.output(next(iter(graph.outputs))), size)
    except (LookupError, ValueError, TypeError, struct.error, MemoryError) as error:
        raise unsupported("unreadable") from error
    if found.shape[-1] == 4 and found[..., 3].min() < 1:
        return np.broadcast_to(found, (*size, 4))
    return np.broadcast_to(found[..., :3], (*size, min(found.shape[-1], 3)))


@lru_cache(maxsize=4)  # projects show the same noise in layer after layer
def kept(data, settings, size):
    return drawn(data, settings, size, {})


def outputs_of(data, settings, size, names):
    """{name: pixels} of outputs of a material, in 16 bits when they can be, like in Painter."""
    file, found = sha1(data).digest(), {}
    with keeping:
        if (file, size) not in memories:
            while len(memories) > 1:
                del memories[next(iter(memories))]
            memories[file, size] = Memory()
        memory = memories[file, size]
    for name, image in Run(opened(data), dict(settings), {}, size, memory).several(names).items():
        if image.shape[-1] == 4 and (image[..., 3] == 1).all() and (image[..., :1] == image[..., 1:3]).all():
            image = image[..., :1]  # gray, a fourth of the memory
        found[name] = np.round(image * 65535).astype(np.uint16) if image.min() >= 0 and image.max() <= 1 else image
    return found


def output_of(data, settings, size, name, trusted):
    """An output of a material. The others are drawn with it, and kept as long as they fit: layers ask for one channel after the other."""
    key = sha1(data).digest(), settings, size
    with keeping:
        image = rendered.get(key, {}).get(name)
    if image is None:
        others = [] if key in rendered else [other for other in opened(data).outputs if other in WHOLE and other in (trusted or WHOLE) and other != name]
        seed = dict(settings).get("$randomseed", 0)
        found = apart.run(int(np.ravel(seed)[0]), outputs_of, data, settings, size, [name, *others])
        with keeping:
            image = rendered.setdefault(key, {}).setdefault(name, found[name])
            rendered[key].update(found)
            for oldest in list(rendered)[:-1]:
                if sum(image.nbytes for images in rendered.values() for image in images.values()) <= MOST_RENDERED:
                    break
                rendered[oldest] = {}  # what is asked again is then drawn alone
    with keeping:
        rendered[key] = rendered.pop(key, {})
    return image / np.float32(65535) if image.dtype == np.uint16 else image


def material(procedural, bit, size, spp, name=None):
    """The values of a channel of a whole material and their alpha, from its output of this name or of that of the channel, see spp_effects.as_channel."""
    channel = (name or spp_project.CHANNEL_NAMES.get(bit, "")).lower()
    try:
        trusted = MATERIALS[spp_project.substance_name(procedural)]
        if channel not in (trusted or {channel}):
            raise unsupported("channel")
        graph = graph_of(procedural, spp)
        space = graph.spaces.get(channel)
        if space not in (None, "sRGB"):
            raise unsupported("color space")
        pixels = output_of(spp.resource(procedural["urlToSbsRes"]), given_to(procedural), size, channel, trusted)
        pixels, alpha = pixels[..., :3], pixels[..., 3:] if pixels.shape[-1] == 4 else np.ones_like(pixels[..., :1])
    except (spp_effects.Unsupported, LookupError, ValueError, TypeError, struct.error, MemoryError) as error:
        raise spp_effects.Unsupported(f"substance {spp_project.substance_name(procedural)}") from error
    kind = spp_effects.kind_of(bit)
    if space and kind != "color":  # Painter takes it at its word
        return pixels if kind == "normal" else spp_effects.to_linear(pixels), alpha
    return spp_effects.as_channel(pixels, kind, (0, 0)), alpha


def filtered(action, content, bit, spp, read):
    """`content` after one of FILTERS. `read("before", bit)` gives another channel of the layer, `read("mesh", name)` its mesh."""
    procedural = action["procedural"]
    name, p = spp_project.substance_name(procedural), spp_effects.settings_of(procedural)
    changed, measured = FILTERS[name]
    kind, channel = spp_effects.kind_of(bit), spp_project.CHANNEL_NAMES.get(bit, "").lower()
    if bit == spp_effects.MASK or any(p.get(key, value) != value for key, value in measured.items()):
        raise unsupported(f"setting of {name}")
    if channel not in changed:
        if not channel or kind == "color" and (channel in (outputs := graph_of(procedural, spp).outputs) or not set(changed) <= outputs.keys()):
            raise unsupported(f"channel of {name}")
        return content
    if np.min(content[1]) < 1:
        raise unsupported("transparent layer")
    size, graph = content[1].shape, graph_of(procedural, spp)
    images = {"input": content[0]}
    for given in procedural["sourcesInputs"]:
        source, key = given["source"], given["input"]["identifier"]
        if source and source[""] == "DataSourceUniform":
            images[key] = np.float32(source["color"])[None, None]
        elif source and source[""] == "DataSourceBitmap" and source["bitmap"]:
            images[key] = spp_effects.read_image(source["bitmap"], spp)[0]
            if key == "normal_base" and spp.is_directx:
                images[key] = images[key] * np.float32([1, -1, 1]) + np.float32([0, 1, 0])
    for key in set(graph.names.values()) - images.keys():
        if key.startswith("mesh_world_space_"):
            images[key] = read("mesh", key.removeprefix("mesh_world_space_") + "s")
        other = next((bit for bit, name in spp_project.CHANNEL_NAMES.items() if name.lower() == key.lower().removesuffix("_alpha")), None)
        if other:
            nothing = np.zeros((1, 1, 1 if spp_effects.kind_of(other) in ("scalar", "signed") else 3), np.float32), np.zeros((1, 1), np.float32)
            values, alpha = (content if other == bit else read("before", other)) or nothing
            if key.lower().endswith("_alpha"):
                images[key] = alpha[..., None]
            elif values.shape[-1] == 3:
                images[key] = np.concatenate([values, alpha[..., None]], -1)
            elif key != "height" and 0 == np.min(alpha) < np.max(alpha):  # elsewhere Painter gives its values whatever their alpha
                raise unsupported("transparent layer")
            else:
                images[key] = values
    result = spp_effects.unit(Run(graph, p, images, size).output(channel if channel in graph.outputs else "output"))[..., :3]
    if kind == "normal":
        result = result * np.float32([1, -1, 1]) + np.float32([0, 1, 0])
    elif kind != "color":
        result = spp_effects.as_channel(result, kind, (0, 0))
    after = np.broadcast_to(result, (*size, 3 if kind in ("color", "normal") else 1)).astype(np.float32), content[1]
    return spp_effects.blended(action, content, after, bit)
