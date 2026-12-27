"""Computes the graph of a .sbsar in numpy, node by node.

A .sbsasm is a list of nodes: a header, the nodes it reads, its settings. A setting is a number or a function, which is
a list of instructions that each read the results of earlier ones. Only the nodes the output needs are computed, so an
unknown node elsewhere in the graph does no harm. An unknown one that is needed raises Unsupported.
Images are HxWx1 or HxWx4 from 0 to 1, top row first; 1x1 when they are the same everywhere.
"""

import lzma
import re
import struct
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import imagecodecs
import numpy as np

import spp_effects
import spp_project

BASE = 0x34  # what positions in the file count from
BAND = 1 << 15  # pixels computed at once
CONSTANT, FUNCTION, IMAGE = 1, 2, 3  # how a setting is given
# What Substance makes of 8 white rows reduced to a third of the height, as measured
BAND_OF_THIRD = np.float32([0, 0.05, 0.62, 0.62, 0.62, 0.62, 0.05, 0])[:, None, None]
RAW = {1: (1, np.uint8), 2: (3, np.uint8), 5: (1, np.uint16), 7: (4, np.uint16)}  # channels of the pictures in a file
BLENDS = {
    0: lambda below, above: above,
    1: lambda below, above: below + above,
    2: lambda below, above: below - above,
    3: lambda below, above: below * above,
    4: lambda below, above: below + 2 * above - 1,
    5: np.maximum,
    6: np.minimum,
    7: lambda below, above: above,
}


def unsupported(what):
    return spp_effects.Unsupported(f"substance node ({what})")


def log2(x):
    return np.log(np.maximum(x, 1e-38))


UNARY = {
    0x11: lambda a: a.astype(np.float32),
    0x17: np.negative,
    0x1C: np.logical_not,
    0x23: np.abs,
    0x24: np.floor,
    0x25: np.ceil,
    0x26: np.cos,
    0x27: np.sin,
    0x28: lambda a: np.sqrt(np.maximum(a, 0)),
    0x29: log2,
    0x2B: np.exp2,
}
BINARY = {
    0x12: np.add,
    0x13: np.subtract,
    0x14: np.multiply,
    0x15: lambda a, b: a / np.where(b == 0, np.float32(1e-20), b),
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
}


class Graph:
    def __init__(self, code, about):
        """The content of the .sbsasm and of the .xml of an archive."""
        self.code = code
        about = about.decode("utf-8", "replace")
        self.names = {int(uid): name for uid, name in re.findall(r'<input\s+uid="(\d+)"\s+identifier="([^"]+)"', about)}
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
        """[(operation, width, type, operands)]"""
        count = struct.unpack_from("<H", self.code, at)[0]
        at, found = at + 2, []
        for _ in range(count):
            head = struct.unpack_from("<H", self.code, at)[0]
            operation, width, kind, end = head & 63, (head >> 6 & 3) + 1, head >> 8 & 3, at + 2 + 2 * (head >> 10)
            if operation == 0:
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
        seed, sized = self.word(at) >> 23 & 1, self.word(at) >> 16 & 1
        function = self.function(self.word(at + 8 + 4 * ((count & 0xFFFF) + seed + sized)) + BASE)
        return [operands[1] for operation, _, _, operands in function if operation == 6]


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


class Run:
    """One rendering. `images` maps the names of the image inputs to images."""

    def __init__(self, graph, settings, images, size):
        self.graph, self.settings, self.images, self.size = graph, settings, images, size
        self.done, self.values, self.node_size = {}, {}, size
        self.asked, self.uses = Counter(), None

    def value(self, position):
        return self.compute(self.graph.function(position + BASE))

    def compute(self, function, position=None, inputs=(), rows=None):
        """The result of a function, at the pixels `position` that are `rows` of the node."""
        found = []
        for operation, width, kind, operands in function:
            if operation == 0:
                result = operands
            elif operation == 1:
                if operands[0] == 8 and position is not None:
                    result = position
                elif operands[0] in (1, 3):
                    result = np.float32(self.node_size[::-1])
                    result = result if operands[0] == 1 else np.log2(result)
                else:
                    raise unsupported("system value")
            elif operation == 2:
                name = self.graph.names.get(operands)
                if name == "$outputsize":
                    result = np.log2(self.size[::-1]).astype(np.int32)
                elif name in self.settings:
                    result = np.atleast_1d(np.asarray(self.settings[name], np.float32 if kind == 1 else np.int32))
                else:
                    raise unsupported("setting")
            elif operation == 9:
                test, yes, no = (found[i] for i in operands)
                result = np.where(test, yes, no)
            elif operation == 13:
                parts = [found[i] for i in operands]
                shape = np.broadcast_shapes(*(part.shape[:-1] for part in parts))
                result = np.concatenate([np.broadcast_to(part, (*shape, part.shape[-1])) for part in parts], -1)
            elif operation == 16:
                result = found[operands[0]][..., [operands[1] >> 2 * i & 3 for i in range(width)]]
            elif operation == 3:
                result = self.shared(operands[0])
            elif operation == 6:
                result = found[operands[0]]
                self.values[operands[1]] = result
            elif operation == 0x2F:
                first, second, amount = (found[i] for i in operands)
                result = first + (second - first) * amount
            elif operation in (0x33, 0x34):
                image, at = inputs[operands[1]], found[operands[0]]
                if image.shape[:2] == (1, 1):
                    result = image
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
            found.append(result)
        return found[-1]

    def shared(self, slot):
        """A value that some nodes compute for others."""
        if slot not in self.values:
            for index, at in enumerate(self.graph.nodes):
                if slot in self.graph.shared_by(at):
                    self.image(index)
        if slot not in self.values:
            raise unsupported("shared value")
        return self.values[slot]

    def image(self, index):
        self.asked[index] += 1
        if index not in self.done:
            self.done[index] = self.draw(index)
        if self.uses and self.asked[index] == self.uses[index]:
            return self.done.pop(index)
        return self.done[index]

    def output(self, name):
        if name not in self.graph.outputs:
            raise unsupported(f"output {name}")
        tiny = Run(self.graph, self.settings, {key: image[:1, :1] for key, image in self.images.items()}, (16, 16))
        tiny.image(self.graph.outputs[name])
        self.asked, self.uses = Counter(), tiny.asked  # to forget each image after its last use: they are large
        return self.image(self.graph.outputs[name])

    def draw(self, index):
        settings = Settings(self, self.graph.nodes[index])
        head = settings.word()
        operation, flags = head & 63, head >> 16
        draw = getattr(self, f"node_{operation:02x}", None)
        if draw is None:
            raise unsupported(f"{operation:x}")
        image = draw(settings, flags, (1 << (head >> 12 & 15), 1 << (head >> 8 & 15)))
        if not flags & 0x20:  # floats go below 0 and above 1
            image = spp_effects.unit(image)
        return image if flags & 0x10 else np.floor(image * 255 + 0.25) / np.float32(255)  # stored with 8 bits, as measured

    def sized(self, settings, flags, size):
        """The size of a node: its own, or given by a function."""
        if flags & 1:
            width, height = 1 << np.maximum(self.value(settings.word()), 0)
            return int(height), int(width)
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

    def check_square(self, settings, flags, size):
        """The effects that look around a pixel can be given an aspect."""
        self.node_size = size
        if flags >> 10 & 3 and (settings.value(flags >> 10 & 3, 1) != 1).any():
            raise unsupported("not square")

    def blend(self, settings, flags, size):
        how, below, above = settings.word(), settings.word(), settings.word()
        size = self.sized(settings, flags, size)
        amount = spp_effects.unit(settings.value(how >> 4 & 3, 1)) if how >> 4 & 3 != IMAGE else self.fitted(self.image(settings.word()), size)
        if how >> 4 & 3 == IMAGE:
            amount = amount * settings.value(how >> 9 & 3, 1)
        if how & 15 not in BLENDS:
            raise unsupported(f"blend mode {how & 15}")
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
        x = spp_effects.unit((image - low) / np.where(high == low, 1e-5, high - low))
        if how >> 4 & 3:
            x = x ** np.where(middle > 0.5, 16 * middle - 7, 1 / (9 - 16 * np.minimum(middle, 0.5)))
        return (bottom + x * (top - bottom)).astype(np.float32)

    node_1e = levels

    def node_1f(self, settings, flags, size):
        return self.levels(settings, flags, size, 4)

    def node_04(self, settings, flags, size):
        how, source = settings.word(), settings.word()
        size = self.sized(settings, flags, size)
        image = self.image(source)
        if how == 63:
            for axis, repeats in ((1, flags & 0x100), (0, flags & 0x200)):
                times = size[axis] // image.shape[axis]
                if times > 1 and image.shape[:2] != (1, 1):  # enlarged smoothly
                    image = image.repeat(times, axis)
                    for _ in range(2):
                        image = spp_effects.averaged(image, times, 1 - axis, axis, repeats)
            return self.fitted(image, size)
        if how == 33 and image.shape[0] < size[0]:  # enlarged without smoothing
            return image.repeat(size[0] // image.shape[0], 0).repeat(size[1] // image.shape[1], 1)
        if how == 99 and size == (8, 8) and tuple(settings.number(4)) == (1, 0, 0, 3) and image.shape[:2] == (1, 1):
            return image * BAND_OF_THIRD
        raise unsupported("transform")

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
        return self.fitted(self.images[name], self.sized(settings, flags, size))

    def node_20(self, settings, flags, size):
        return self.input(settings, flags, size)[..., :1]

    def node_21(self, settings, flags, size):
        image = self.input(settings, flags, size)
        if image.shape[-1] == 4:
            return image
        colors = np.broadcast_to(image, (*image.shape[:2], 3))
        return np.concatenate([colors, np.ones_like(colors[..., :1])], -1)

    def pixels(self, settings, flags, size):
        count = settings.word()
        sources = [settings.word() for _ in range(count & 0xFFFF)]
        if flags & 0x80:
            settings.word()  # random seed
        size = self.sized(settings, flags, size)
        inputs, function = [self.image(source) for source in sources], self.graph.function(settings.word() + BASE)
        self.node_size = size
        if count >> 16:  # a single value
            return self.compute(function, np.zeros((1, 1, 2), np.float32), inputs)
        height, width = size
        step = max(BAND // width, 1)

        def draw(start):
            rows = np.s_[start : min(start + step, height)]
            y = (np.arange(rows.start, rows.stop, dtype=np.float32) + 0.5) / height
            position = np.stack(np.broadcast_arrays((np.arange(width, dtype=np.float32) + 0.5) / width, y[:, None]), -1)
            result = self.compute(function, position, inputs, rows)
            return np.broadcast_to(result, (*position.shape[:2], result.shape[-1])).astype(np.float32)

        with np.errstate(all="ignore"), ThreadPoolExecutor(4) as pool:
            return np.concatenate(list(pool.map(draw, range(0, height, step))))

    node_28 = node_29 = pixels

    def node_16(self, settings, flags, size):
        how, source = settings.word(), settings.word()
        size = self.sized(settings, flags, size)
        if flags & 0x300 != 0x300:
            raise unsupported("blur option")
        self.check_square(settings, flags, size)
        intensity, angle = settings.value(how & 3, 0.5), settings.value(how >> 2 & 3, 0)
        x = self.fitted(self.image(source), size)
        return x if x.shape[:2] == (1, 1) else spp_effects.blur_directional(x, {"intensity": float(intensity[0]), "mblurangle": float(np.atleast_1d(angle)[0])})

    def node_00(self, settings, flags, size):
        source, count, keys = settings.word(), settings.word(), settings.word() + BASE
        size = self.sized(settings, flags, size)
        keys = np.frombuffer(self.graph.code, np.dtype([("at", "<u2"), ("gray", "<u2"), ("middle", "<u2")]), count, keys)
        if (keys["middle"] != 0x8000).any():
            raise unsupported("curved gradient")
        order = np.argsort(keys["at"], kind="stable")
        return np.interp(self.fitted(self.image(source), size), keys["at"][order] / 65535, keys["gray"][order] / 65535).astype(np.float32)

    def node_01(self, settings, flags, size):
        source, count, keys = settings.word(), settings.word(), settings.word() + BASE
        size = self.sized(settings, flags, size)
        keys = np.frombuffer(self.graph.code, np.dtype([("at", "<u2"), ("color", "u1", 4), ("middle", "<u2")]), count, keys)
        if (keys["middle"] != 0x8000).any():
            raise unsupported("curved gradient")
        x = self.fitted(self.image(source), size)[..., 0]
        return np.stack([np.interp(x, keys["at"] / 65535, color / 255) for color in keys["color"].T], -1).astype(np.float32)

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
        self.check_square(settings, flags, size)
        intensity = float(settings.value(how & 3, 1).ravel()[0])
        x = self.fitted(self.image(source), size)
        if x.shape[:2] == (1, 1):
            return np.float32([[[0.5, 0.5, 1, 1]]])
        left, up = (x - spp_effects.shifted(x, *step, True) for step in ((0, -1), (-1, 0)))
        slope = np.concatenate([-left, up if how & 4 else -up], -1) * intensity * size[1] / 256
        z = 1 / np.sqrt(1 + (slope**2).sum(-1, keepdims=True))
        return np.concatenate([slope * z / 2 + 0.5, z / 2 + 0.5, np.ones_like(z)], -1).astype(np.float32)

    def node_15(self, settings, flags, size):
        source = settings.word()
        size = self.sized(settings, flags, size)
        self.check_square(settings, flags, size)
        length = settings.value(CONSTANT, 0)[0]
        x = self.fitted(self.image(source), size)
        for rows, columns, repeats in ((0, 1, flags & 0x100), (1, 0, flags & 0x200)):
            for _ in range(2):
                x = spp_effects.averaged(x, length * size[1] / 128, rows, columns, repeats)
        return x

    node_14 = node_15

    def node_08(self, settings, flags, size):
        # shortcut: of all FX-Maps only the one that draws a single gradient from top to bottom, read the others to support noises
        words = [settings.word() for _ in range(6)]
        if (words[0], words[2], words[3], words[5]) != (4, 0, 0x8000848, 0x3F400000):
            raise unsupported("FX-Map")
        return np.broadcast_to(1 - (np.arange(size[0], dtype=np.float32)[:, None, None] + 0.5) / size[0], (*size, 1))


# --- What was measured against Painter ---------------------------------------------------------

# Their channels that are noise raise Unsupported by themselves
MATERIALS = {
    "cotton_polyester_polar_fleece", "fabric_baseball_hat", "fabric_cotton_jersey", "fabric_denim", "human_skin_back", "human_skin_cheek",
    "leather_grain", "leather_skin", "skin_human_flat", "zombie_skin_bubbles", "Fur_Material_2048",
}  # fmt: skip
# filter -> (the channel it changes, the settings that were only measured with one value)
FILTERS = {
    "baked_lighting_stylized": ("basecolor", {"Micro_Details_Micro_Normal": 0, "Micro_Details_Micro_Height": 0, "normal_type": 1, "input": 0, "output": 0}),
    "color_correct": ("basecolor", {}),
    "height_to_normal": ("normal", {"switch_world_unit": 1, "overwrite_existing_normal": 1}),
}


def graph_of(procedural, spp):
    data = spp.resource(procedural["urlToSbsRes"])
    try:
        files = spp_effects.read_7z(data or b"")
        return Graph(*(next(content for path, content in files.items() if path.endswith(end)) for end in (".sbsasm", ".xml")))
    except (ValueError, LookupError, StopIteration, struct.error, lzma.LZMAError) as error:
        raise unsupported("unreadable") from error


def material(procedural, bit, size, spp):
    """The values of a channel of a whole material, see spp_effects.as_channel."""
    channel = spp_project.CHANNEL_NAMES.get(bit, "").lower()
    try:
        graph = graph_of(procedural, spp)
        space = graph.spaces.get(channel)
        if space not in (None, "sRGB"):
            raise unsupported("color space")
        pixels = Run(graph, spp_effects.settings_of(procedural), {}, size).output(channel)[..., :3]
    except spp_effects.Unsupported as error:
        raise spp_effects.Unsupported(f"substance {spp_project.substance_name(procedural)}") from error
    kind = spp_effects.kind_of(bit)
    if space and kind != "color":  # Painter takes it at its word
        return pixels if kind == "normal" else spp_effects.to_linear(pixels)
    return spp_effects.as_channel(pixels, kind, (0, 0))


def filtered(action, content, bit, spp, read):
    """`content` after one of FILTERS. `read("before", bit)` gives another channel of the layer, `read("mesh", name)` its mesh."""
    procedural = action["procedural"]
    name, p = spp_project.substance_name(procedural), spp_effects.settings_of(procedural)
    changed, measured = FILTERS[name]
    kind, channel = spp_effects.kind_of(bit), spp_project.CHANNEL_NAMES.get(bit, "").lower()
    if bit == spp_effects.MASK or any(p.get(key, value) != value for key, value in measured.items()):
        raise unsupported(f"setting of {name}")
    if channel != changed:
        if kind == "color" or not channel:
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
            elif key != "height" and 0 < np.max(alpha) and np.min(alpha) < 1:
                raise unsupported("transparent layer")
            else:
                images[key] = values
    result = spp_effects.unit(Run(graph, p, images, size).output(changed if changed in graph.outputs else "output"))[..., :3]
    if kind == "normal":
        result = result * np.float32([1, -1, 1]) + np.float32([0, 1, 0])
    after = np.broadcast_to(result, (*size, 3)).astype(np.float32), content[1]
    return spp_effects.blended(action, content, after, bit)
