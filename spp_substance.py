"""Runs the compiled graph of a small .sbsar in numpy: the stock noises and grays that hold no picture.

A graph is a list of nodes, each one an image made from those before it, with settings that are small functions.
What is not known raises Unsupported.
"""

import re
import struct
from functools import lru_cache

import numpy as np

import spp_effects

BASE = 0x34  # offsets in the file count from here
FUNCTION, CONSTANT = 2, 1
TYPES = {0: np.bool_, 1: np.float32, 2: np.int32}


def read_function(code, at):
    """[(operation, type, width, operands or constant)] of the function at `at`."""
    (count,), at, found = struct.unpack_from("<H", code, at), at + 2, []
    for _ in range(count):
        operation, layout = code[at], code[at + 1]
        words, kind, width = layout >> 2, layout & 3, (operation >> 6) + 1
        data = code[at + 2 : at + 2 + 2 * words]
        operation &= 63
        if len(data) < 2 * words or kind not in TYPES:
            raise spp_effects.Unsupported("substance function")
        if operation == 0:  # a constant, behind padding when it had to be aligned
            operands = np.frombuffer(data[-4 * width :], "<f4" if kind == 1 else "<i4").astype(TYPES[kind])
        elif operation == 2:
            operands = struct.unpack("<I", data[-4:])[0]
        else:
            operands = struct.unpack(f"<{words}H", data)
        found.append((operation, kind, width, operands))
        at += 2 + 2 * words
    return found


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


OPERATIONS = {
    0x12: np.add,
    0x13: np.subtract,
    0x14: np.multiply,
    0x15: np.divide,
    0x16: np.mod,
    0x17: np.negative,
    0x1A: np.logical_and,
    0x1B: np.logical_or,
    0x1D: np.equal,
    0x1E: np.not_equal,
    0x1F: np.greater,
    0x20: np.greater_equal,
    0x21: np.less,
    0x22: np.less_equal,
    0x23: np.abs,
    0x24: np.floor,
    0x2B: np.exp2,
    0x26: turned(np.cos),
    0x27: turned(np.sin),
    0x28: np.sqrt,
    0x30: np.minimum,
    0x31: np.maximum,
}


def evaluate(function, inputs, slots, system, random):
    """The value of a function; every value is an array whose last axis is its width."""
    values = []
    for operation, kind, width, operands in function:
        if operation == 0:
            value = operands
        elif operation == 2:
            if operands not in inputs:
                raise spp_effects.Unsupported("substance setting")
            value = np.atleast_1d(inputs[operands])
        elif operation == 0x01:
            if operands[0] not in system:
                raise spp_effects.Unsupported("substance variable")
            value = system[operands[0]]
        elif operation == 0x04:
            if operands[0] not in slots:
                raise spp_effects.Unsupported("substance variable")
            value = slots[operands[0]]
        elif operation == 0x07:
            value = slots[operands[1]] = values[operands[0]]
        elif operation == 0x0C:
            value = values[operands[1]]
        elif operation == 0x09:
            value = np.where(*(values[i] for i in operands))
        elif operation == 0x0D:
            parts = [values[i] for i in operands]
            shape = np.broadcast_shapes(*(part.shape[:-1] for part in parts))
            value = np.concatenate([np.broadcast_to(part, (*shape, part.shape[-1])) for part in parts], -1)
        elif operation == 0x10:
            value = values[operands[0]][..., [operands[1] >> 2 * i & 3 for i in range(width)]]
        elif operation == 0x11:
            value = values[operands[0]]
        elif operation == 0x18:
            value = (values[operands[0]] * values[operands[1]]).sum(-1, keepdims=True)
        elif operation == 0x2E:
            length, angle = (values[i] for i in operands)
            value = np.concatenate([length * np.cos(angle), length * np.sin(angle)], -1)
        elif operation == 0x2F:
            low, high, share = (values[i] for i in operands)
            value = low + (high - low) * share
        elif operation == 0x32:
            value = random() * values[operands[0]]
        elif operation in OPERATIONS:
            value = OPERATIONS[operation](*(values[i] for i in operands))
        else:
            raise spp_effects.Unsupported(f"substance operation {operation:x}")
        values.append(np.asarray(value).astype(TYPES[kind]))
    return values[-1]


# The generators of the engine: x -> multiplier * x + increment, over 24 bits; what it gives is x / 2**24
NODE_RANDOM = 0xF8A3ED, 0xA01D31  # in the settings of a node, from the seed
PATTERN_RANDOM = 0xD7FCD1, 0x00C72D  # in the settings of a pattern, from the seed of this pattern
NEXT_PATTERN = 0x8232B9, 0x0038C5  # from the seed of a pattern to the next one, in an iterate node
# In a tree of quadrants: from a seed to the one of the root [0], then from quadrant to quadrant at each depth
QUADRANT = [
    (0x3E94F1, 0x6B7206),
    (0x19CF16, 0x9B4EE5),
    (0x54A406, 0x563493),
    (0x13AC69, 0x090807),
    (0xA1EBE2, 0xA99B15),
    (0x27BAB1, 0x947CB7),
    (0xC690C5, 0xE0D133),
    (0xDCFAA7, 0x9ECBA5),
]
SIZE_RANDOM = 0xFAE11D, 0xC1792A  # the first number a size takes in such a tree; the increments are measured to 1e-4
TURN_RANDOM = 0xA7BF45, 0x0E960C  # the same for a rotation
INNER_RANDOM = 0x90FB9D, 0x00C59E  # the first number of the count of an iterate node inside another one
PATTERNS = {  # the round ones, from the square of the distance to the center; 1 at the edge
    2: lambda r: np.maximum(1 - r, 0),
    3: lambda r: np.maximum(1 - r, 0) ** 4,
    4: lambda r: np.exp(-11.1033 * r),
}


def step(state, generator):
    return (generator[0] * state + generator[1]) % 2**24


class Random:
    def __init__(self, seed, generator):
        self.state, self.generator = seed, generator

    def __call__(self):
        self.state = step(self.state, self.generator)
        return np.float32(self.state / 2**24)


class TreeRandom:
    """The random numbers of one setting of a pattern, for all the patterns of a tree of quadrants at once."""

    def __init__(self, seeds, generator, between=None):
        self.state, self.generator, self.between = seeds, generator, between

    def __call__(self):
        if self.generator is None:
            raise spp_effects.Unsupported("substance random number")
        self.state = step(self.state, self.generator)
        value = np.float32(self.state / 2**24)[:, None]
        if self.between is None:  # shortcut: only the first number of sizes and turns is known, more when a graph needs it
            self.generator = None
        elif self.between:
            self.state = step(self.state, self.between)
        return value


class Graph:
    """The nodes of a .sbsasm: (type, options, words that follow)."""

    def __init__(self, code):
        first = struct.unpack_from("<I", code, 0x38)[0]
        starts = struct.unpack_from(f"<{(first - 12) // 4}I", code, 0x38)
        self.code = code
        self.nodes = [(code[BASE + at], code[BASE + at + 2], BASE + at + 4) for at in starts]

    def words(self, at, count):
        return struct.unpack_from(f"<{count}I", self.code, at)


class Run:
    def __init__(self, code, inputs, size):
        self.graph, self.inputs, self.size = Graph(code), inputs, size
        self.images = {}

    def setting(self, word, mode, slots, random):
        if mode == 1:
            return np.float32([struct.unpack("<f", struct.pack("<I", word))[0]])
        return evaluate(read_function(self.graph.code, BASE + word), self.inputs, slots, {}, random)

    def image(self, index):
        """The image of a node, made when another one asks for it: graphs hold a second version for images not square."""
        if index not in self.images:
            kind, options, at = self.graph.nodes[index]
            if kind not in NODES:
                raise spp_effects.Unsupported(f"substance node {kind:x}")
            self.images[index] = NODES[kind](self, options, at)
        return self.images[index]

    def result(self):
        return self.image(len(self.graph.nodes) - 1)

    def common(self, options, at):
        """The random generator of a node and the variables its size function sets: (random, slots, where its settings start)."""
        seed, slots = 0, {}
        if options & 0x80:
            seed = int(evaluate(read_function(self.graph.code, BASE + self.graph.words(at, 1)[0]), self.inputs, {}, {}, None)[0])
            at += 4
        random = Random(seed, NODE_RANDOM)
        if options & 1:
            evaluate(read_function(self.graph.code, BASE + self.graph.words(at, 1)[0]), self.inputs, slots, {}, random)
            at += 4
        return random, slots, at


def pixel_processor(run, options, at):
    if run.graph.words(at, 1)[0]:
        raise spp_effects.Unsupported("substance pixel processor")
    random, slots, at = run.common(options, at + 4)
    height, width = run.size
    function = read_function(run.graph.code, BASE + run.graph.words(at, 1)[0])
    bands = []
    for top in range(0, height, 64):  # each step of the function is an image: a few rows at a time
        x, y = np.meshgrid((np.arange(width) + 0.5) / width, (np.arange(top, min(top + 64, height)) + 0.5) / height)
        system = {1: np.float32([width, height]), 8: np.stack([x, y], -1).astype(np.float32)}
        band = evaluate(function, run.inputs, dict(slots), system, None)
        bands.append(np.broadcast_to(band, (*x.shape, band.shape[-1])))
    return np.concatenate(bands)


def directional_blur(run, options, at):
    flags, source = run.graph.words(at, 2)
    random, slots, at = run.common(options, at + 8)
    if flags != 0xA:
        raise spp_effects.Unsupported("substance blur")
    length, angle = (float(run.setting(word, 2, slots, random)[0]) for word in run.graph.words(at, 2))
    return spp_effects.blur_directional(run.image(source), {"intensity": length, "mblurangle": angle})


def blend(run, options, at):
    flags, front, back = run.graph.words(at, 3)
    random, slots, at = run.common(options, at + 12)
    if flags & ~0x10 == 0x102:  # subtract
        opacity = struct.unpack_from("<f", run.graph.code, at)[0] if flags & 0x10 else 1
        return np.clip(run.image(front) - opacity * run.image(back), 0, 1)
    if flags != 0x27:
        raise spp_effects.Unsupported("substance blend")
    opacity = float(run.setting(run.graph.words(at, 1)[0], 2, slots, random)[0])
    if opacity not in (0, 1):
        raise spp_effects.Unsupported("substance blend")
    return run.image(front if opacity else back)


def levels(run, options, at):
    flags, source = run.graph.words(at, 2)
    random, slots, at = run.common(options, at + 8)
    values = {0: 0.0, 1: 1.0, 3: 0.0, 4: 1.0}
    for index in range(5):
        if mode := flags >> 2 * index & 3:
            values[index] = float(run.setting(run.graph.words(at, 1)[0], mode, slots, random)[0])
            at += 4
    if flags >> 10 or 2 in values:
        raise spp_effects.Unsupported("substance levels")
    low, high, bottom, top = (values[i] for i in (0, 1, 3, 4))
    x = run.image(source)
    x = np.clip((x - low) / (high - low), 0, 1) if high - low > 1e-5 else (x > low).astype(np.float32)
    return bottom + (top - bottom) * x


def splat(image, combine, pattern, x, y, width, height, turn, value):
    """Puts one pattern on an image that tiles; everything in shares of the image but `turn`, in turns."""
    if width <= 0 or height <= 0:
        return
    turn *= 2 * np.pi
    across, along = np.array([np.cos(turn), np.sin(turn)]) / width, np.array([-np.sin(turn), np.cos(turn)]) / height
    if abs(np.cos(turn)) < 0.7:  # closer to lying down: the same with rows and columns swapped
        image, x, y, across, along = image.T, y, x, across[::-1], along[::-1]
    rows, columns = image.shape
    tall = np.hypot(width, height)
    row = np.arange(np.floor((y - tall) * rows), np.ceil((y + tall) * rows) + 1)
    down = ((row + 0.5) / rows - y)[:, None]
    middle, half = -across[1] * down / across[0], 1 / abs(across[0])  # the part of the row inside the width
    first = np.floor((x + middle - half) * columns)
    column = first + np.arange(np.ceil(2 * half * columns) + 2)
    right = (column + 0.5) / columns - x
    u, v = across[0] * right + across[1] * down, along[0] * right + along[1] * down
    shape = np.where((abs(u) <= 1) & (abs(v) <= 1), pattern(u * u + v * v), 0) * value
    combine.at(image, (row[:, None].astype(int) % rows, column.astype(int) % columns), shape)


def fx_map(run, options, at):
    """Patterns scattered by a tree of settings, added over a background."""
    code, words = run.graph.code, run.graph.words
    flags, tree = words(at, 2)
    if not options & 0x80 or not options & 1 or flags & ~0x295:
        raise spp_effects.Unsupported(f"substance pattern map {flags:x}")
    seed = int(evaluate(read_function(code, BASE + words(at + 8, 1)[0]), run.inputs, {}, {}, None)[0])
    random, slots, at = run.common(options, at + 8)
    floats = []
    for bit in (1, 4, 16):  # background, roughness, opacity
        floats.append(struct.unpack_from("<f", code, at)[0] if flags & bit else {1: 0.0, 4: 0.0, 16: 1.0}[bit])
        at += 4 * bool(flags & bit)
    background, roughness, opacity = floats
    evaluate_at = lambda word, system, random: evaluate(read_function(code, BASE + word), run.inputs, slots, system, random)
    left, right, top, bottom = 0.0, 1.0, 0.0, 1.0
    if flags & 0x80:
        left, right, top, bottom = (float(x) for x in evaluate_at(words(at, 1)[0], {}, None))
    image = np.full(run.size, background)
    found = []  # (how to combine, pattern, depth, value, x, y, half width, half height, turn), for all the patterns of a branch at once
    system = {8: np.float32([0.5, 0.5])}

    def branch(node, seeds, centers, depth, direct):
        """One node for all the quadrants of its depth. direct: under an iterate node, with no tree."""
        head = words(BASE + node, 1)[0]
        bits, kind = head >> 16, head & 0xFFFF
        if head in (0x1CB, 0x18B) and direct:  # a function that sets variables, alone or as a count of 1
            setter, other, child = words(BASE + node + 4, 3)
            if head == 0x18B:
                other, child = 0, other
            result = evaluate_at(setter, system, TreeRandom(seeds, INNER_RANDOM))
            if other or head == 0x18B and np.any(result != 1):
                raise spp_effects.Unsupported("substance pattern tree")
            return branch(child, seeds, centers, depth, direct)
        # 4: the patterns do not add up, the highest wins
        if bits & ~0x174E or not (kind == 0x0008 and not bits & ~0x42 or kind & 0xFF == 0x48 and kind >> 8 in PATTERNS):
            raise spp_effects.Unsupported(f"substance pattern {head:x}")
        settings, child, at = BASE + node + 4, 0, BASE + node + 4
        if kind != 0x0008 or bits & 0x40:
            settings, at = BASE + words(at, 1)[0], at + 4
        if bits & 2:
            child = words(at, 1)[0]
        if direct and (kind == 0x0008):
            seeds, direct = step(seeds, QUADRANT[0]), False
        between = () if direct else QUADRANT[0]  # what comes between two numbers of a setting
        value, size, turn, offset = 1.0, np.ones((1, 2)), np.zeros((1, 1)), 0.0
        system[8] = centers.astype(np.float32)

        def drawn(generator):
            nonlocal settings
            result = np.atleast_2d(evaluate_at(words(settings, 1)[0], system, TreeRandom(seeds, generator, None)))
            settings += 4
            return result

        if bits & 8:
            value = struct.unpack_from("<f", code, settings)[0]
            settings += 4
        if bits & 0x40:  # moves the branch, 0x100 only its pattern
            centers = centers + evaluate_at(words(settings, 1)[0], system, TreeRandom(seeds, PATTERN_RANDOM, between))
            settings += 4
        if bits & 0x100:
            offset = evaluate_at(words(settings, 1)[0], system, TreeRandom(seeds, PATTERN_RANDOM, between))
            settings += 4
        if bits & 0x200:
            size = np.float64([struct.unpack_from("<2f", code, settings)])
            settings += 8
        if bits & 0x400:
            size = drawn(None if direct else SIZE_RANDOM)
        if bits & 0x1000 and np.any(size[:, 0] != size[:, -1]):  # these patterns are round
            turn = drawn(None if direct else TURN_RANDOM)
        if kind != 0x0008:
            parts = centers + offset, size / 2 ** (depth + 1), turn
            parts = (np.broadcast_to(part, (len(seeds), part.shape[-1])) for part in parts)
            found.append((np.maximum if bits & 4 else np.add, PATTERNS[kind >> 8], depth, value, *parts))
        if child:
            if depth + 1 >= len(QUADRANT):
                raise spp_effects.Unsupported("substance pattern depth")
            step_by = np.float64([(-1, -1), (1, -1), (-1, 1), (1, 1)]) / 2 ** (depth + 2)
            quadrants = []
            for _ in range(4):
                seeds = step(seeds, QUADRANT[depth + 1])
                quadrants.append(seeds)
            branch(child, np.stack(quadrants, 1).ravel(), (centers[:, None] + step_by).reshape(-1, 2), depth + 1, False)

    root = np.float64([[0.5, 0.5]])
    if words(BASE + tree, 1)[0] == 0x18B:
        count, child = words(BASE + tree + 4, 2)
        head, condition, other, inner = words(BASE + child, 4)
        if head == 0x89:
            child = inner
            if other:
                raise spp_effects.Unsupported("substance pattern tree")
        for index in range(int(evaluate_at(count, system, None)[0])):
            seed = step(seed, NEXT_PATTERN)
            system[8], system[10] = root[0].astype(np.float32), np.float32([index])
            if head != 0x89 or evaluate_at(condition, system, None)[0]:
                branch(child, np.array([seed]), root, 0, True)
    else:
        branch(tree, np.array([step(seed, QUADRANT[0])]), root, 0, False)
    deepest = max((branch[2] for branch in found), default=0)
    total = sum(roughness**i for i in range(deepest + 1))
    for combine, pattern, depth, value, places, sizes, turns in found:
        value *= opacity * (roughness**depth / total if roughness else 1)
        for (x, y), (width, height), (turn,) in zip(places, sizes, turns):
            x, y = (x - left) / (right - left), (y - top) / (bottom - top)
            splat(image, combine, pattern, x, y, width / (right - left), height / (bottom - top), float(turn), value)
    return np.clip(image, 0, 1)[..., None].astype(np.float32)


NODES = {0x08: fx_map, 0x28: pixel_processor, 0x16: directional_blur, 0x02: blend, 0x1E: levels}


@lru_cache(maxsize=4)  # projects show the same noise in layer after layer
def image_of(code, about, settings, size):
    """The image of a graph: its compiled code, the .xml that names its inputs, ((setting, values), ...) and (rows, columns)."""
    rows, columns = size
    if rows != columns or rows & rows - 1:
        raise spp_effects.Unsupported("substance that is not square")  # shortcut: measure the ratio settings to lift this
    settings, inputs = {**dict(settings), "$outputsize": (int(np.log2(columns)), int(np.log2(rows)))}, {}
    for uid, name, kind, default in re.findall(r'<input uid="(\d+)" identifier="([^"]+)"\s+type="(\d+)" default="([^"]*)"', about):
        values = settings.pop(name, None) or [float(value) for value in default.split(",")]
        inputs[int(uid)] = np.array(values, np.float32 if int(kind) < 4 else np.int32)
    if settings:
        raise spp_effects.Unsupported("substance setting")
    try:
        image = np.clip(Run(code, inputs, size).result(), 0, 1).astype(np.float32)
    except (LookupError, ValueError, TypeError, struct.error) as error:
        raise spp_effects.Unsupported("substance graph") from error
    image.flags.writeable = False
    return image
