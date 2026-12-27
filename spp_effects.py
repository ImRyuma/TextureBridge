"""Computes what Painter's fills, levels, mask comparisons and stock filters give, in numpy.

Images are (values HxWxC, alpha HxW), top row first: colors sRGB encoded, heights signed, the rest from 0 to 1.
Everything here was measured against Painter's own pixels, see VERIFIED. What was not raises Unsupported.
"""

import lzma
import struct
from concurrent.futures import ThreadPoolExecutor

import imagecodecs
import numpy as np

import spp_graph
import spp_project
import spp_substance
from spp2tcraft import CHANNELS, furbrush_curve
from spp_file import USER_CHANNELS, SppError, linear_to_srgb, srgb_to_linear
from spp_stack import by_bands

MASK = "mask"


class Unsupported(Exception):
    pass


def unit(v):
    return np.clip(v, 0, 1)


def to_linear(v):
    return by_bands(lambda part: srgb_to_linear(unit(part)).astype(np.float32), v)


def to_srgb(v):
    return by_bands(lambda part: linear_to_srgb(unit(part)).astype(np.float32), v)


def kind_of(bit, material=None):
    """How the values of a channel (or MASK) are kept; a user channel of its texture set can have three ("data"), blended as they are."""
    if bit == MASK:
        return "scalar"
    if known := CHANNELS.get(spp_project.CHANNEL_NAMES.get(bit, "").lower()):
        return known[2]
    channels = material["stacks"][0]["channels"] if material else ()
    has_three = any(channel["type"] == bit and bit in USER_CHANNELS and channel["format"] in spp_project.COLOR_FORMATS for channel in channels)
    return "data" if has_three else "scalar"


# --- Placement of images -----------------------------------------------------------------------

REPEAT, NO_REPEAT, REPEAT_U, REPEAT_V = 3, 0, 1, 2
NEAREST, SHARP, HIGH_QUALITY = 1, 0, 2
# (x, y, weight) of the samples Painter takes in a pixel to reduce an image, in thirds of a pixel; one of the nine is missing
SAMPLES = [(x - 1, y - 1, weight / 16) for y, row in enumerate(((1, 2, 0), (2, 5, 2), (1, 2, 1))) for x, weight in enumerate(row) if weight]
BAND = 1 << 16  # pixels placed at once, which fit in the cache of a processor


def box_reduced(image, axis, length):
    """An axis averaged down to `length` texels, each one over the part of the image it covers."""
    size = image.shape[axis]
    if size == length:
        return image
    if size == 2 * length:
        if axis:
            return by_bands(lambda part: (part[:, ::2] + part[:, 1::2]) / 2, image)
        return by_bands(lambda pairs: (pairs[:, 0] + pairs[:, 1]) / 2, image.reshape(length, 2, *image.shape[1:]))
    sums = np.cumsum(np.moveaxis(image, axis, 0), 0, dtype=np.float64)
    sums = np.concatenate([np.zeros_like(sums[:1]), sums])
    edges = np.arange(length + 1) * size / length
    whole = np.minimum(edges.astype(int), size - 1)
    part = (edges - whole).reshape(-1, *[1] * (image.ndim - 1))
    at_edges = sums[whole] * (1 - part) + sums[whole + 1] * part
    return np.moveaxis((np.diff(at_edges, axis=0) * length / size).astype(image.dtype), 0, axis)


def bilinear(image, x, y, repeats=(True, True)):
    """`image` at (x, y), from 0 to 1 and from the top left."""
    height, width = image.shape[:2]
    x, y = x * width - 0.5, y * height - 0.5
    left, top = np.floor(x), np.floor(y)
    fx, fy = (x - left)[..., None].astype(np.float32), (y - top)[..., None].astype(np.float32)

    def texels(at, length, is_repeated):
        at = at.astype(np.int64)
        return at % length if is_repeated else at.clip(0, length - 1)

    x0, x1 = (texels(left + step, width, repeats[0]) for step in (0, 1))
    y0, y1 = (texels(top + step, height, repeats[1]) for step in (0, 1))
    if x.ndim == 2 and len(x) == y.shape[1] == 1:  # a grid along the image: each row it needs is read once
        rows, at = np.unique([y0[:, 0], y1[:, 0]], return_inverse=True)
        (y0, y1), rows = at.reshape(2, -1), image[rows]
        across = np.take(rows, x0[0], 1) * (1 - fx) + np.take(rows, x1[0], 1) * fx
        return across[y0] * (1 - fy) + across[y1] * fy
    image, y0, y1 = image.reshape(-1, image.shape[2]), y0 * width, y1 * width
    a, b, c, d = (np.take(image, at, 0) for at in (y0 + x0, y0 + x1, y1 + x0, y1 + x1))
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def placed(image, size, scale=(1, 1), rotation=0.0, offset=(0, 0), wrap=REPEAT, filtering=HIGH_QUALITY):
    """(`image` as Painter's UV projection draws it, where it is drawn)."""
    height, width = size
    repeats = wrap in (REPEAT, REPEAT_U), wrap in (REPEAT, REPEAT_V)
    is_still = tuple(scale) == (1, 1) and rotation == 0 and tuple(offset) == (0, 0)
    if is_still and image.shape[:2] == size:
        return image, np.ones(size, np.float32)
    cosine, sine = np.cos(rotation), np.sin(rotation)
    turn = np.array([[cosine, sine], [-sine, cosine]]) * np.array(scale)[:, None]  # UV per UV of the texture set, v up
    pixel = turn / (width, height)
    footprint = np.hypot(*(pixel * np.array(image.shape[1::-1])[:, None]))  # texels per pixel, along x and y
    long, short = footprint.max(), footprint.min()
    is_high = filtering == HIGH_QUALITY
    reach = 3 if is_high else 2**1.5
    narrow = max(short / reach, 1)
    probes = int(np.clip(np.ceil(long / reach / narrow - 0.1), 1, 16))
    level = np.log2(max(narrow, long / reach / 16))
    fraction = min(1, 1.75 * (level % 1))
    spread = np.clip(short - 1, 0, 1) if is_high else 0
    levels = [image]
    for _ in range(int(level) + 1 if filtering != NEAREST else 0):
        last = levels[-1]
        levels.append(box_reduced(box_reduced(last, 0, max(last.shape[0] // 2, 1)), 1, max(last.shape[1] // 2, 1)))
    levels = levels[-2:]
    axis = pixel[:, int(footprint[1] > footprint[0])] / (3 if is_high else 1)
    samples = [(x, y, weight * spread + (1 - spread) * (x == y == 0)) for x, y, weight in SAMPLES] if spread else [(0, 0, 1)]

    result, drawn = np.empty((*size, image.shape[2]), np.float32), np.empty(size, np.float32)
    step = max(BAND // width, 1)

    def draw(start):
        rows = slice(start, min(start + step, height))
        right = (np.arange(width) + 0.5)[None] / width - 0.5 - offset[0]
        up = 0.5 - (np.arange(rows.start, rows.stop) + 0.5)[:, None] / height - offset[1]
        u, v = (turn[i, 0] * right + turn[i, 1] * up + 0.5 for i in (0, 1)) if rotation else (turn[0, 0] * right + 0.5, turn[1, 1] * up + 0.5)
        inside = np.ones((len(up), width), bool)
        for at, is_repeated in zip((u, v), repeats):
            if not is_repeated:
                inside &= (at >= 0) & (at < 1)
        drawn[rows] = inside
        if filtering == NEAREST:
            y, x = (np.floor(at * length).astype(int) % length for at, length in ((v, image.shape[0]), (u, image.shape[1])))
            result[rows] = image[image.shape[0] - 1 - y, x]
            return
        total = 0
        for x, y, weight in samples:
            for probe in range(probes):
                du, dv = pixel @ (x / 3, y / 3) + axis * ((probe + 0.5) / probes - 0.5)
                for reduced, share in zip(levels, (1 - fraction, fraction)):
                    if share:
                        total = total + bilinear(reduced, u + du, 1 - (v + dv), repeats) * np.float32(weight * share / probes)
        result[rows] = total

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(draw, range(0, height, step)))
    return result, drawn


# --- Sources -----------------------------------------------------------------------------------

AUTOMATIC, RAW, WORKING, SRGB = 0, 1, 2, 3
LEGACY_LINEAR, LEGACY_SRGB, DATA, DATA_SIGNED, NORMAL_OPENGL, NORMAL_DIRECTX = 1, 2, 3, 4, 5, 6


def color_space(bitmap):
    """(main, legacy) color space chosen for an image, 0 for automatic."""
    chosen = bitmap["colorSpaceOverride"] or {}
    known = {"main": range(4), "workflowLegacy": range(7)}
    for name, value in chosen.items():
        if name not in ("", "uid") and value and value not in known.get(name, ()):
            raise Unsupported("color space")
    return chosen.get("main", 0), chosen.get("workflowLegacy", 0)


def read_image(bitmap, spp):
    """The pixels from 0 to 1 and the alpha of an image of the project."""
    if not bitmap or not bitmap["urlToBitmapRes"] or bitmap["alphaType"]:
        raise Unsupported("image without pixels" if bitmap and not bitmap["alphaType"] else "image alpha mode")
    try:
        pixels, _ = spp.image(bitmap["urlToBitmapRes"])
    except SppError as error:
        raise Unsupported(str(error)) from error
    if pixels.dtype.kind != "u":
        raise Unsupported("HDR image")
    largest = np.float32(np.iinfo(pixels.dtype).max)
    pixels = by_bands(lambda part: part.astype(np.float32) / largest, pixels)
    has_alpha = pixels.shape[2] in (2, 4)
    return pixels[..., : 1 if pixels.shape[2] < 3 else 3], pixels[..., -1:] if has_alpha else np.ones_like(pixels[..., :1])


def as_channel(pixels, kind, space, is_mask=False):
    """An image as the values of a channel; colors stay linear."""
    main, legacy = space
    is_raw = main in (RAW, WORKING) or legacy in (LEGACY_LINEAR, DATA)
    if kind == "color":
        if legacy > DATA:
            raise Unsupported("color space")
        colors = np.broadcast_to(pixels, (*pixels.shape[:2], 3))
        return colors if is_raw else to_linear(colors)
    if kind == "normal":
        if legacy in (LEGACY_LINEAR, LEGACY_SRGB, DATA, DATA_SIGNED) or main in (WORKING, SRGB):
            raise Unsupported("color space")
        if pixels.shape[2] == 1:
            return np.repeat(pixels, 3, -1)
        is_opengl = main == RAW or legacy == NORMAL_OPENGL
        return pixels if is_opengl else pixels * np.float32([1, -1, 1]) + np.float32([0, 1, 0])
    if legacy >= NORMAL_OPENGL:
        raise Unsupported("color space")
    if kind == "data":
        return np.broadcast_to(pixels, (*pixels.shape[:2], 3))
    gray = pixels.mean(-1, keepdims=True)
    if kind == "signed":
        return gray if legacy == DATA else gray * 2 - 1
    return unit(gray * 2 - 1) if legacy == DATA_SIGNED else gray


def project(values, alpha, kind, action, size):
    """Channel values (colors linear) and their alpha, through the UV projection of a fill."""
    if action["projection"] != 0:
        raise Unsupported("projection other than UV")
    transform = action["uvTransformation"]
    if transform["scaleMode"]:
        raise Unsupported("physical size")
    if action["uvSamplingWrap"] not in (REPEAT, NO_REPEAT, REPEAT_U, REPEAT_V) or action["filtering"] not in (NEAREST, SHARP, HIGH_QUALITY):
        raise Unsupported("projection option")
    rotation = transform["rotation"]
    image, drawn = placed(
        np.concatenate([values, alpha], -1), size, transform["scaleFactors"], rotation, transform["translation"], action["uvSamplingWrap"], action["filtering"]
    )
    values, alpha = image[..., :-1], image[..., -1] * drawn
    if kind == "normal" and rotation:
        x, y = values[..., 0] * 2 - 1, values[..., 1] * 2 - 1
        if (x * x + y * y).max() > 1.05:
            raise Unsupported("rotated image that is not a normal map")
        cosine, sine = np.cos(rotation), np.sin(rotation)
        values = np.stack([(cosine * x - sine * y) / 2 + 0.5, (sine * x + cosine * y) / 2 + 0.5, values[..., 2]], -1)
    return (to_srgb(values) if kind == "color" else values).astype(np.float32), alpha


def uniform(source, kind, size):
    if source["opacity"] != 1:
        raise Unsupported("source opacity")
    color = np.float32(source["color"])
    if kind == "color":
        color = to_srgb(color)
    elif kind not in ("normal", "data"):
        color = color.mean(keepdims=True)
    return np.broadcast_to(color, (*size, len(color))), np.ones(size, np.float32)


def fill_source(source, bit, size, spp, geometry=None, material=None):
    """The image a source of a fill gives in a channel (or MASK); source["action"] is the fill, for its projection.

    An anchor point cannot be read from here: see `referenced`.
    """
    kind, action, name = kind_of(bit, material), source["action"], source[""]
    if name == "DataSourceUniform":
        if action["projection"] not in (0, 2) or action["uvSamplingWrap"] != REPEAT:
            raise Unsupported("projection of a color")
        return uniform(source, kind, size)
    if name == "DataSourceBitmap":
        pixels, alpha = read_image(source["bitmap"], spp)
        return project(as_channel(pixels, kind, color_space(source["bitmap"])), alpha, kind, action, size)
    if name == "DataSourceProcedural":
        if bit != MASK and spp_project.substance_name(source["procedural"]) in spp_graph.MATERIALS:
            values = spp_graph.material(source["procedural"], bit, size, spp)
            return project(values, np.ones_like(values[..., :1]), kind, action, size)
        pixels = substance_image(source["procedural"], size, spp)
        return project(as_channel(pixels, kind, (0, 0)), np.ones_like(pixels), kind, action, size)
    raise Unsupported("anchor point" if name == "DataSourceReference" else name.removeprefix("DataSource").lower())


# --- Substances that only show an image --------------------------------------------------------


class ArchiveReader:
    """The few parts of the 7z format that .sbsar files use."""

    CRC, SUBSTREAMS, COPY = 10, 13, (b"", b"\0")

    def __init__(self, data):
        self.data, self.at = data, 0

    def take(self, size):
        self.at += size
        if self.at > len(self.data):
            raise ValueError("the archive ends too early")
        return self.data[self.at - size : self.at]

    def number(self):
        first, value = self.take(1)[0], 0
        for index in range(8):
            bit = 0x80 >> index
            if not first & bit:
                return value | (first & (bit - 1)) << 8 * index
            value |= self.take(1)[0] << 8 * index
        return value

    def bits(self, count):
        packed = np.frombuffer(self.take((count + 7) // 8), np.uint8)
        return np.unpackbits(packed)[:count].astype(bool)

    def skip_checksums(self, count):
        self.take(4 * (count if self.take(1)[0] else int(self.bits(count).sum())))

    def folder(self):
        coders = []
        for _ in range(self.number()):
            flags = self.take(1)[0]
            coder = self.take(flags & 15)
            if flags & 0x10:
                raise ValueError("unknown compression")
            coders.append((coder, self.take(self.number()) if flags & 0x20 else b""))
        for _ in range(2 * (len(coders) - 1)):
            self.number()
        return coders

    def streams(self):
        """(position, packed sizes, [(coders, unpacked sizes)], sizes of the files in each folder)"""
        position, packed, folders, files = 0, [], [], None
        while part := self.number():
            if part == 6:
                position, count = self.number(), self.number()
                while field := self.number():
                    if field == 9:
                        packed = [self.number() for _ in range(count)]
                    else:
                        self.skip_checksums(count)
            elif part == 7:
                self.number()
                count = self.number()
                if self.take(1)[0]:
                    raise ValueError("unknown layout")
                coders = [self.folder() for _ in range(count)]
                self.number()
                folders = [(folder, [self.number() for _ in folder]) for folder in coders]
                while self.number():
                    self.skip_checksums(count)
            else:
                counts, field = [1] * len(folders), self.number()
                if field == self.SUBSTREAMS:
                    counts, field = [self.number() for _ in folders], self.number()
                files = []
                for (_, sizes), count in zip(folders, counts):
                    known = [self.number() for _ in range(count - 1)] if field == 9 else []
                    files.append([*known, sizes[-1] - sum(known)] if count else [])
                while field:
                    if field == self.CRC:
                        self.skip_checksums(sum(counts))
                    field = self.number()
        return position, packed, folders, files or [[sizes[-1]] for _, sizes in folders]


def unpack_streams(data, streams):
    position, packed, folders, files = streams
    at, found = 32 + position, []
    for (coders, sizes), size, lengths in zip(folders, packed, files):
        content = data[at : at + size]
        at += size
        for (coder, options), length in zip(coders, sizes):
            if coder == b"\x03\x01\x01":
                packing, dictionary = options[0], struct.unpack("<I", options[1:5])[0]
                chosen = {"id": lzma.FILTER_LZMA1, "lc": packing % 9, "lp": packing // 9 % 5, "pb": packing // 45, "dict_size": dictionary}
            elif coder == b"\x21":
                chosen = {"id": lzma.FILTER_LZMA2, "dict_size": 1 << 26}
            elif coder in ArchiveReader.COPY:
                continue
            else:
                raise ValueError("unknown compression")
            content = lzma.LZMADecompressor(lzma.FORMAT_RAW, filters=[chosen]).decompress(content, length)
        for length in lengths:
            found.append(content[:length])
            content = content[length:]
    return found


def read_7z(data):
    """{name: bytes} of the files in an archive."""
    if data[:6] != b"7z\xbc\xaf\x27\x1c":
        raise ValueError("not a 7z archive")
    start, size = struct.unpack_from("<2Q", data, 12)
    header = ArchiveReader(data[32 + start : 32 + start + size])
    kind = header.number()
    while kind == 0x17:  # the header is packed too
        header = ArchiveReader(unpack_streams(data, header.streams())[0])
        kind = header.number()
    if kind != 1 or header.number() != 4:
        raise ValueError("unknown layout")
    contents = iter(unpack_streams(data, header.streams()))
    header.number()
    count = header.number()
    names, is_empty = [], [False] * count
    while field := header.number():
        value = ArchiveReader(header.take(header.number()))
        if field == 0x11:
            names = value.data[1:].decode("utf-16-le").split("\0")[:count]
        elif field == 14:
            is_empty = value.bits(count)
    return {name: b"" if empty else next(contents) for name, empty in zip(names, is_empty)}


def settings_of(procedural):
    return {name: value for name, value in spp_project.tweaks(procedural).items() if not name.startswith("$")}


def scan(x, position, contrast):
    """Substance's histogram scan."""
    middle, width = 1 - position, (1 - contrast) * 2 * min(position, 1 - position)
    if width < 1e-5:
        return (x > np.float32(middle)).astype(np.float32)
    return unit((x - middle) / width + 0.5)


# Settings of the stock substances that show the image they hold -> how much of `hardness` counts
SHOWN_IMAGES = {
    frozenset({"invert", "hardness", "flip_horizontal", "flip_vertical"}): 1,
    frozenset({"invert"}): 0,
    frozenset({"hardness"}): 0.9,
    frozenset({"invert", "balance", "contrast", "flip_horizontal", "flip_vertical"}): 0,
}
# Number of settings -> bytes of the graph around the image, at most
LONGEST_GRAPH = {1: 430, 4: 700, 5: 870}
# Noises that are computed: the graphs measured against Painter -> bytes of their code, which tells other versions apart
NOISES = {
    "gaussian_spots_2": 460,
    "perlin_noise_zoom": 816,
    "ratio_anisotropic_noise": 3164,
    "ratio_cells_1": 4120,
    "ratio_fur_1": 4360,
    "ratio_gaussian_noise": 4152,
    "ratio_gaussian_spots_2": 4816,
    "ratio_perlin_noise": 9216,
}


def substance_image(procedural, size, spp):
    """The image of the stock alphas and grunges that are only a picture with a few settings, and of a few noises."""
    name = spp_project.substance_name(procedural)
    settings = {key.lower(): value for key, value in settings_of(procedural).items()}
    share = SHOWN_IMAGES.get(frozenset(settings))
    data = spp.resource(procedural["urlToSbsRes"]) if share is not None or name in NOISES else None
    if data is None:
        raise Unsupported(f"substance {name}")
    try:
        files = read_7z(data)
        code = next(content for path, content in files.items() if path.endswith(".sbsasm"))
        about = next(content for path, content in files.items() if path.endswith(".xml"))
    except (ValueError, LookupError, StopIteration, struct.error, lzma.LZMAError) as error:
        raise Unsupported(f"substance {name}") from error
    if name in NOISES:
        if len(code) != NOISES[name]:
            raise Unsupported(f"substance {name}")
        given = tuple((key, tuple(np.atleast_1d(value).tolist())) for key, value in spp_project.tweaks(procedural).items())
        return spp_substance.image_of(code, about.decode(), given, size)
    # The graph starts with its only image, behind the length of the .jpg
    if code[60:63] != b"\xff\xd8\xff" or code.count(b"\xff\xd8\xff") != 1:
        raise Unsupported(f"substance {name}")
    length = struct.unpack_from("<I", code, 56)[0]
    picture = imagecodecs.jpeg_decode(code[60 : 60 + length])
    # shortcut: a longer graph is told by its size alone, read its nodes when more substances are supported
    if picture.ndim != 2 or len(code) - length > LONGEST_GRAPH[len(settings)]:
        raise Unsupported(f"substance {name}")
    x = picture[..., None].astype(np.float32) / 255
    if b'dynamicsize="yes"' in about:
        x = box_reduced(box_reduced(x, 0, size[0]), 1, size[1]) if x.shape[0] >= size[0] and x.shape[1] >= size[1] else placed(x, size)[0]
    if "balance" in settings:
        x = scan(x, settings["balance"], settings["contrast"])
    elif share:
        x = scan(x, settings["hardness"] * share, 0)
    if settings.get("invert"):
        x = 1 - x
    if settings.get("flip_horizontal"):
        x = x[:, ::-1]
    return x[::-1] if settings.get("flip_vertical") else x


# --- Filters -----------------------------------------------------------------------------------


def shifted(x, rows, columns, wrap):
    """x[row + rows, column + columns], past the edges wrapped around or the edge itself."""
    for axis, step in ((0, rows), (1, columns)):
        if step:
            at = np.arange(x.shape[axis]) + step
            x = np.take(x, at % x.shape[axis] if wrap else at.clip(0, x.shape[axis] - 1), axis)
    return x


def summed(x, count, rows, columns, wrap):
    """The sum of x shifted by 1 to `count` steps."""
    if count == 0:
        return 0
    half = count // 2
    total = summed(x, half, rows, columns, wrap)
    total = total + shifted(total, half * rows, half * columns, wrap) if half else 0
    return total + shifted(x, count * rows, count * columns, wrap) if count % 2 else total


def averaged(x, length, rows, columns, wrap):
    """A blur by a box of `length` steps along one direction."""
    count = int(length / 2 - 0.5)
    part = length / 2 - 0.5 - count
    total = x + summed(x, count, rows, columns, wrap) + summed(x, count, -rows, -columns, wrap)
    if part > 1e-6:
        end = count + 1
        total = total + part * (shifted(x, end * rows, end * columns, wrap) + shifted(x, -end * rows, -end * columns, wrap))
    return (total / length).astype(np.float32)


def averaged_diagonal(x, length, rows, wrap, side=(0, 1)):
    """The same along a diagonal, where Substance also mixes the texels on each `side` from three texels on."""
    length = length / 2**0.5 + 1 - 0.5**0.5
    x = averaged(x, length, rows, 1, wrap)
    if length >= 3:
        x = x / 2 + (shifted(x, *side, wrap) + shifted(x, -side[0], -side[1], wrap)) / 4
    return x


def blurred(x, intensity, wrap):
    length = 2.64 * intensity * x.shape[1] / 512
    if length <= 1:
        return x
    x = averaged(averaged(x, length, 0, 1, wrap), length, 1, 0, wrap)
    return averaged_diagonal(averaged_diagonal(x, length, 1, wrap), length, -1, wrap)


def premultiplied(change):
    """A filter that mixes texels, each one by its alpha."""

    def changed(image, p):
        if image[1].min() == 1:
            return change(image[0], p), image[1]
        alpha = image[1][..., None]
        result = change(np.concatenate([image[0] * alpha, alpha], -1), p)
        return result[..., :-1] / np.maximum(result[..., -1:], 1e-6), result[..., -1]

    return changed


def values_only(change):
    return lambda image, p: (change(image[0], p), image[1])


def blur(x, p):
    return blurred(x, p["intensity"], p["blur_tilling"])


def blur_directional(x, p):
    length, eighth = 4 * p["intensity"] * x.shape[1] / 512, p["mblurangle"] * 8 % 8
    if abs(eighth - round(eighth)) > 1e-4:
        raise Unsupported("blur angle")
    if length <= 1:
        return x
    if round(eighth) % 2:
        return averaged_diagonal(x, length, -1 if round(eighth) % 4 == 3 else 1, True, (1, 0) if round(eighth) == 3 else (0, 1))
    return averaged(x, length, *((1, 0) if round(eighth) % 4 == 2 else (0, 1)), True)


def highpass(x, p):
    if p["color_space_mode"]:
        raise Unsupported("high pass mode")
    return unit(x - blurred(x, p["Radius"], True) + 0.5)


def sharpen(x, p):
    around = sum(shifted(x, rows, columns, True) for rows, columns in ((0, 1), (0, -1), (1, 0), (-1, 0)))
    return x + p["intensity"] * (4 * x - around)


def contrast_luminosity(x, p):
    fade = max(0, -p["Contrast"] / 2)
    low, high = unit(fade + p["Luminosity"]), unit(1 - fade + p["Luminosity"])
    return low + unit((x - 0.5) / max(1 - max(p["Contrast"], 0), 1e-5) + 0.5) * (high - low)


def histogram_scan(x, p):
    return scan(x, 1 - p["Position"] if p["Invert_Position"] else p["Position"], p["Contrast"])


def threshold(x, p):
    compare = (np.greater, np.greater_equal, np.less, np.less_equal)[p["mode"]]
    return compare(x, np.float32(p["threshold"])).astype(np.float32)


def smoothstep(t):
    t = unit(t)
    return t * t * (3 - 2 * t)


def smooth(image, p):
    """The only one of these filters that also changes the alpha."""
    if p["max"] <= p["min"]:
        raise Unsupported("reversed smoothstep")
    return tuple(smoothstep((x - p["min"]) / (p["max"] - p["min"])) for x in image)


def posterize(x, p):
    # Colors at the edge of a step fall on a side that was not worked out
    if p["apply_to_alpha"] or x.shape[-1] == 3:
        raise Unsupported("posterized color or alpha")
    count = p["colors_amount"]
    return srgb_to_linear(np.floor(linear_to_srgb(unit(x)) * count + 2e-4) / count)


def gray_of(x, kind, weights=None):
    """The gray of a color, by the choices Substance lists."""
    if x.shape[-1] == 1:
        return x * sum(weights) if kind == 1 and weights else x
    if kind == 1 and weights is None or kind == 2 and weights is not None:
        return x @ np.float32([[0.299], [0.587], [0.114]])
    if kind == 0:
        return (x.max(-1, keepdims=True) + x.min(-1, keepdims=True)) / 2
    if kind == 1:
        return x @ np.float32(weights)[:, None]
    return {2: x.mean, 3: x.max, 4: x.min}[kind](-1, keepdims=True)


def gradient(x, p):
    if p["Intensity"] or p["display_debug"]:
        raise Unsupported("gradient option")
    if p["grayscale_type"] > 4:
        raise Unsupported("gray conversion")
    gray = scan(gray_of(x, p["grayscale_type"]), p["Position"], p["Contrast"])
    if p["invert"]:
        gray = 1 - gray
    stops = sorted((p[f"color{i}_position"], i) for i in range(1, p["color_quantity"] + 1))
    colors = np.array([p[f"color{i}"][:3] for _, i in stops])
    if p["blend_linear_srgb"]:
        colors = srgb_to_linear(colors)
    at = (np.arange(512) + 0.5) / 512
    table = np.stack([np.interp(at, [position for position, _ in stops], channel) for channel in colors.T], -1)
    if p["blend_linear_srgb"]:
        table = table ** (1 / 2.2)
    if x.shape[-1] == 1:
        table = table.mean(-1, keepdims=True)
    return np.stack([np.interp(gray[..., 0] * 511, np.arange(512), channel) for channel in table.T], -1)


def grayscale_conversion(x, p):
    weights = [p[name] for name in ("Red", "Green", "Blue")]
    if p["channel_input"] or p["grayscale_type"] > 4 or p["grayscale_type"] == 1 and (p["Alpha"] or min(weights) < 0):
        raise Unsupported("gray conversion")
    gray = scan(unit(gray_of(x, p["grayscale_type"], weights)), p["balance"], p["contrast"])
    return np.repeat(1 - gray if p["invert"] else gray, x.shape[-1], -1)


def to_hsl(x):
    high, low = x.max(-1), x.min(-1)
    light, spread = (high + low) / 2, high - low
    saturation = np.where(spread > 1e-7, spread / np.maximum(np.where(light <= 0.5, high + low, 2 - high - low), 1e-7), 0)
    (r, g, b), spread = np.moveaxis(x, -1, 0), np.maximum(spread, 1e-7)
    hue = np.where(high == r, (g - b) / spread % 6, np.where(high == g, (b - r) / spread + 2, (r - g) / spread + 4)) / 6
    return hue, saturation, light


def from_hsl(hue, saturation, light):
    top = np.where(light < 0.5, light * (1 + saturation), light + saturation - light * saturation)
    bottom = 2 * light - top

    def channel(turn):
        t = (hue + turn) % 1 * 6
        return bottom + (top - bottom) * np.select([t < 1, t < 3, t < 4], [t, 1, 4 - t], 0)

    return np.stack([channel(1 / 3), channel(0), channel(-1 / 3)], -1)


def hsl_perceptive(x, p):
    is_gray = x.shape[-1] == 1
    x = np.repeat(x, 3, -1) if is_gray else x
    hue, saturation, luminosity = (2 * p[name] - 1 for name in ("hue", "saturation", "luminosity"))
    if p["mode"] == 0:
        if luminosity < 0:
            raise Unsupported("darkened HSL")
        h, s, l = to_hsl(x)
        x = from_hsl(h + hue, unit(s + saturation), unit(l + luminosity))
    else:
        if hue:
            h, s, l = to_hsl(x)
            x = from_hsl(h + hue, s, l)
        if saturation < 0:
            x = x + (to_hsl(x)[2][..., None] - x) * -saturation
        elif saturation > 0:
            mean = x.mean(-1, keepdims=True)
            x = x + (unit(mean + (1 + 9 * saturation) * (x - mean)) - x) * saturation
        x = x + (1 - x) * luminosity if luminosity > 0 else x * (1 + luminosity)
    return x.mean(-1, keepdims=True) if is_gray else x


def sampled(image, x, y, repeats):
    """An image at (x, y); empty outside unless it repeats."""
    result = bilinear(np.concatenate([image[0], image[1][..., None]], -1), x, y, (repeats, repeats))
    if not repeats:
        result = np.where(((x >= 0) & (x < 1) & (y >= 0) & (y < 1))[..., None], result, 0)
    return result[..., :-1], result[..., -1]


def pixel_centers(image):
    height, width = image[1].shape
    return np.meshgrid((np.arange(width) + 0.5) / width, (np.arange(height) + 0.5) / height)


def mirror(image, p):
    if p["draw_debug"]:
        raise Unsupported("mirror option")
    x, y = pixel_centers(image)
    if p["mirror_type"] == 2:
        x = 0.5 + abs(x - 0.5) * (1 if p["corner_type"] & 1 else -1)
        y = 0.5 + abs(y - 0.5) * (1 if p["corner_type"] & 2 else -1)
    elif p["mirror_type"] == 0:
        x = p["axis_x"] + abs(x - p["axis_x"]) * (1 if p["invert_x"] else -1)
    else:
        axis = 1 - p["axis_y"]
        y = axis + abs(y - axis) * (1 if p["invert_y"] else -1)
    return sampled(image, x, y, False)


def transform(image, p):
    if p["tile_safe_rotation"] and p["rotation"] * 4 % 1:
        raise Unsupported("tile safe rotation")
    if min(p["scale"]) < 1:
        raise Unsupported("reduced transform")
    x, y = pixel_centers(image)
    x, y = (x - 0.5 - p["offset"][0]) / p["scale"][0], (y - 0.5 + p["offset"][1]) / p["scale"][1]
    angle = -2 * np.pi * p["rotation"]
    x, y = np.cos(angle) * x - np.sin(angle) * y, np.sin(angle) * x + np.cos(angle) * y
    x, y = -x if p["flip_mode"] & 1 else x, -y if p["flip_mode"] & 2 else y
    return sampled(image, x + 0.5, y + 0.5, bool(p["repeat_mode"]))


def nearness(is_near, reach, wrap, is_angular=False):
    """1 on the pixels of a mask, down to 0 at `reach` pixels from them; angular corners take the longer side of the way there."""
    margin = int(np.ceil(reach * 2**0.5 if is_angular else reach))
    height, width = is_near.shape
    is_near = np.pad(is_near, margin, "wrap") if wrap else np.pad(is_near, margin)
    row, far = np.arange(len(is_near), dtype=np.float32)[:, None], np.float32(1e6)
    before = np.maximum.accumulate(np.where(is_near, row, -far))
    after = np.minimum.accumulate(np.where(is_near, row, far)[::-1])[::-1]
    along = np.minimum(np.minimum(row - before, after - row), far)[margin : margin + height]
    result = np.empty((height, width), np.float32)

    def draw(start):  # in bands that fit in the cache
        part = along[start : start + 32]
        squares = part * part
        best = squares[:, margin : margin + width].copy()
        longest = part[:, margin : margin + width].copy()
        for step in range(1, margin + 1):
            if best.max() <= step * step:
                break
            for side in (margin - step, margin + step):
                found = squares[:, side : side + width] + np.float32(step * step)
                if is_angular:
                    longest = np.where(found < best, np.maximum(part[:, side : side + width], np.float32(step)), longest)
                np.minimum(best, found, out=best)
        result[start : start + 32] = unit(1 - (longest if is_angular else np.sqrt(best)) / np.float32(reach))

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(draw, range(0, height, 32)))
    return result


def blurred_by_map(x, intensity, amount, wrap):
    """Substance's non uniform blur with 5 blades and 6 samples; `amount` (HxW) scales its reach."""
    height, width = amount.shape
    rounds = min(int(np.ceil(intensity * np.pi)), 6)
    for index in range(rounds):
        reach = 2 * intensity * np.exp(-3.1882 * index / rounds) / 512
        turns = np.radians(60 / (index + 1) + 72 * np.arange(5))
        result = x.copy()

        def draw(start):
            rows, columns = np.nonzero(amount[start : start + 64])
            rows += start
            far = amount[rows, columns] * np.float32(reach)
            across, down = (columns + np.float32(0.5)) / width, (rows + np.float32(0.5)) / height
            total = x[rows, columns]
            for turn in turns:
                total = total + bilinear(x, across + far * np.cos(turn), down + far * np.sin(turn), (wrap, wrap))
            result[rows, columns] = total / 6

        with ThreadPoolExecutor(4) as pool:
            list(pool.map(draw, range(0, height, 64)))
        x = result
    return x


def each_component(change):
    """A filter that sees each component, the alpha too, as an image of its own."""

    def changed(image, p):
        height, width = image[1].shape
        if height != width:
            raise Unsupported("distance in a texture set that is not square")
        values = np.concatenate([change(image[0][..., i : i + 1], p) for i in range(image[0].shape[-1])], -1)
        alpha = image[1]
        return values, alpha if alpha.min() == 1 else change(alpha[..., None], p)[..., 0]

    return changed


def bevel(x, p):
    size, distance, smoothing, wrap = x.shape[1], p["distance"], p["smoothing"], bool(p["uv_tiling"])
    if distance:
        is_inside = x[..., 0] > 0.5
        near = nearness(is_inside if distance > 0 else ~is_inside, abs(distance) * size / 10, wrap, p["bevel_mode"] == 1)[..., None]
        x = near if distance > 0 else 1 - near
    if smoothing <= 0:
        return x
    if p["non_uniform_blur"]:
        return blurred(x, smoothing, wrap)
    # Only the bevel and its white side are blurred, by a map that rises at once from the black side
    length = max(size / 256, 1)
    amount = unit(averaged(averaged(x, length, 0, 1, wrap), length, 1, 0, wrap)[..., 0] / 0.021401)
    return blurred_by_map(x, smoothing, amount, wrap)


def mask_outline(x, p):
    if p["blur"] or p["curve"] < 0:
        raise Unsupported("outline option")  # both come out up to 11/255 off
    if p["width"] <= 0:
        return np.zeros_like(x)
    is_inside, reach = x[..., 0] >= p["input_threshold"] * 0.9999, p["width"] ** 1.5 * x.shape[1]
    sides = [(is_inside, 1), (~is_inside, 2)]
    line = sum(np.where(side, 0, nearness(side, reach, False)) for side, place in sides if p["mask_position"] in (place, 3))[..., None]
    if p["switch"]:
        line = 1 - abs(2 * line - 1)
    low, high = line.min(), line.max()
    line = (line - low) / max(high - low, 1e-6)
    return line + (np.sqrt(line * (2 - line)) - line) * p["curve"]


# name -> (function, colors in linear light, settings); another list of settings means another substance of the same name
FILTERS = {
    "invert": (values_only(lambda x, p: 1 - x if p["invert"] else x), False, "invert"),
    "clamp": (values_only(lambda x, p: np.clip(x, p["min"], p["max"])), False, "min max"),
    "contrast_luminosity": (values_only(contrast_luminosity), False, "Contrast Luminosity"),
    "histogram_scan": (values_only(histogram_scan), False, "Position Contrast Invert_Position"),
    "threshold": (values_only(threshold), False, "threshold mode"),
    "smoothstep": (smooth, False, "min max"),
    "posterize": (values_only(posterize), True, "colors_amount apply_to_alpha"),
    "gradient": (values_only(gradient), False, "display_debug grayscale_type Intensity Position Contrast invert color_quantity blend_linear_srgb "
        + " ".join(f"color{i} color{i}_position" for i in range(1, 11))),
    "grayscale_conversion": (values_only(grayscale_conversion), False, "channel_input invert balance contrast grayscale_type Red Green Blue Alpha"),
    "hsl_perceptive": (values_only(hsl_perceptive), False, "mode hue saturation luminosity"),
    "mirror": (mirror, False, "draw_debug mirror_type axis_x axis_y invert_x invert_y corner_type"),
    "transform": (transform, False, "repeat_mode flip_mode scale offset tile_safe_rotation rotation"),
    "sharpen": (values_only(sharpen), False, "intensity"),
    "blur": (premultiplied(blur), True, "intensity blur_tilling"),
    "blur_directional": (premultiplied(blur_directional), False, "intensity mblurangle"),
    "highpass": (values_only(highpass), True, "color_space_mode Radius apply_to_alpha"),
    "bevel": (each_component(bevel), False, "uv_tiling distance bevel_mode smoothing non_uniform_blur"),
    "mask_outline": (each_component(mask_outline), False, "mask_position switch input_threshold width blur curve"),
}
# They leave the channels that are not colors alone, but do change masks and user channels
COLOR_FILTERS = {"gradient", "grayscale_conversion", "hsl_perceptive", "sharpen"}
UNMATCHED = {("signed", "highpass"), ("signed", "posterize")}
FURBRUSH = "Furbrush_Filter"
FURBRUSH_SETTINGS = {"invert", "cutoff_high", "cutoff_low", "Fur_Strengh", "Pattern_Hardness", "Pattern_Peak"}


def levels(x, found):
    """Levels, one setting per component of x."""
    low, high, gamma, bottom, top = (
        np.float32(found[name][: x.shape[-1]]) for name in ("inputMinimum", "inputMaximum", "gamma", "outputMinimum", "outputMaximum")
    )
    width = high - low
    t = (x - low) / np.where(width == 0, 1e-5, width)
    if found["clamp"]:
        t = unit(t)
    return (bottom + np.sign(t) * np.abs(t) ** gamma * (top - bottom)).astype(np.float32)


LAYERS_BELOW, THIS_LAYER, CONSTANT, THIS_MASK = range(4)
WITHIN_TOLERANCE, LESSER, GREATER = range(3)


def compared(action, mask, read, material=None):
    """The mask that compares two images of a channel."""
    bit = action["layerChannel"]

    def operand(which):
        if which == CONSTANT:
            return np.float32(action["constantValue"])
        if which == THIS_MASK:
            return mask
        values, alpha = read("below" if which == LAYERS_BELOW else "layer", bit)
        if np.min(alpha) < 1:
            raise Unsupported("comparison with a transparent image")
        return (to_linear(values) if kind_of(bit, material) == "color" else values).mean(-1, keepdims=True)

    apart = operand(action["operandLeft"]) - operand(action["operandRight"])
    softness = 1 - action["hardness"]
    if action["operation"] == WITHIN_TOLERANCE:
        tolerance = action["tolerance"]
        if tolerance <= 0:
            return np.zeros_like(mask)
        inside = tolerance - abs(apart)
        return smoothstep(inside / (tolerance * softness)) if softness > 1e-6 else (inside > 0).astype(np.float32)
    if action["operation"] == LESSER:
        apart = -apart
    return smoothstep(0.5 + apart / softness) if softness > 1e-6 else (apart > 0).astype(np.float32)


def furbrush(mask, p, pattern):
    low, high, at_low, at_high = furbrush_curve(p["Pattern_Hardness"], p["Pattern_Peak"], p["Fur_Strengh"], p["invert"])
    mask = mask - np.interp(pattern, (low, high), (at_low, at_high))
    low = p["cutoff_low"]
    high = max(low + (1 - low) * p["cutoff_high"], low + 1e-4)
    return unit((mask - low) / (high - low)).astype(np.float32)


def filter_name(action):
    if action.get("procedural"):
        return spp_project.substance_name(action["procedural"])
    return {"DataActionFilterLevels": "levels", "DataActionFilterCompareOp": "compare"}.get(action[""], action[""].removeprefix("DataAction").lower())


def fur_pattern(procedural, read):
    source = next((given["source"] for given in procedural["sourcesInputs"] if given["input"]["identifier"] == "Fur-Height"), None)
    if source is None:
        return np.float32(0)
    if source[""] == "DataSourceUniform":
        return np.float32(source["color"]).mean()
    if source[""] == "DataSourceReference":
        return referenced(source, read("anchor", source), MASK)[0]
    raise Unsupported("fur pattern")


def as_stored(values, kind):
    """Computed values as an image; colors come in linear light."""
    if kind == "color":
        return to_srgb(values)
    return (np.clip(values, -1, 1) if kind == "signed" else unit(values)).astype(np.float32)


def blended(action, before, after, bit, material=None):
    """A filter has a blending mode and an opacity of its own."""
    kind = kind_of(bit, material)
    blends = action["perChannelBlending"]
    if bit == MASK:  # its only entry names no channel
        blends, bit = [{**blend, "channelTypes": 1} for blend in blends], 1
    mode, opacity = spp_project.blending(bit, blends)
    if opacity == 1 and mode in ("Normal", "Replace"):
        return after
    if mode not in ("Normal", "Replace", "Multiply") or np.min(before[1]) < 1:
        raise Unsupported("filter blending")
    first, second = (to_linear(image[0]) if kind == "color" else image[0] for image in (before, after))
    drawn = first * second if mode == "Multiply" else second
    return as_stored(first + (drawn - first) * opacity, kind), after[1]


KEEP_ALPHA, EXTRACT_ALPHA, DEFAULT_BACKGROUND = range(3)
BASE_COLOR = 1


def anchored_channel(source, bit):
    """The channel an anchor point is read in, for a channel or a mask."""
    bindings = source["reference"]["bindings"]
    if bit == MASK:
        return bindings[0]["source"] if bindings else BASE_COLOR
    if any(binding["output"] == -1 for binding in bindings):  # Painter 12.2, not seen outside masks
        raise Unsupported("anchor point of another channel")
    return next((binding["source"] for binding in bindings if binding["output"] == bit), bit)


def referenced(source, content, bit, material=None):
    """An anchored image, whose colors are in linear light, as the values of a channel or a mask."""
    chosen, matte = source["levels"], source["alphaMatte"]
    has_levels = (levels(np.float32([0, 0.5, 1]), chosen) != np.float32([0, 0.5, 1])).any()
    if source["opacity"] != 1 or matte and has_levels:
        raise Unsupported("anchor point option")
    values, alpha = content
    if matte == EXTRACT_ALPHA:
        values, alpha = alpha[..., None], np.ones_like(alpha)
    elif matte == DEFAULT_BACKGROUND and alpha.min() < 1:
        channel = anchored_channel(source, bit)
        if channel != BASE_COLOR and channel not in USER_CHANNELS:
            raise Unsupported("anchor point option")
        background = 0.5 if channel == BASE_COLOR else 1
        values, alpha = background + (values - background) * alpha[..., None], np.ones_like(alpha)
    if has_levels:
        values = levels(values, chosen)
    if bit == MASK:
        values, alpha = values * alpha[..., None], np.ones_like(alpha)
    kind = kind_of(bit, material)
    if kind in ("scalar", "signed"):
        values = values.mean(-1, keepdims=True)
    elif values.shape[-1] == 1:
        values = np.repeat(values, 3, -1)
    return as_stored(values, kind), alpha


def nothing_to_read(what, _):
    raise Unsupported(f"reads the {what}")


def apply_filter(action, content, bit, spp, material, read=nothing_to_read):
    """`content` after a levels, mask comparison or substance filter.

    `read(what, which)` gives the other images some need: ("below", channel bit), ("layer", channel bit)
    ("before", channel bit) or None, ("mesh", "normals" or "tangents") or ("anchor", DataSourceReference).
    """
    kind, name = kind_of(bit, material), filter_name(action)
    values, alpha = content
    if name == "levels":
        if bit != MASK and not action["channelTypes"] & bit:
            return content
        return as_stored(levels(to_linear(values) if kind == "color" else values, action["levels"]), kind), alpha
    if name == "compare":
        return compared(action, values, read, material), alpha
    if "procedural" not in action:
        raise Unsupported(name)
    if not action["procedural"]:  # no filter chosen yet
        return content
    if name in spp_graph.FILTERS:
        return spp_graph.filtered(action, content, bit, spp, read)
    p = settings_of(action["procedural"])
    if name == FURBRUSH and p.keys() == FURBRUSH_SETTINGS and bit == MASK:
        after = furbrush(values, p, fur_pattern(action["procedural"], read)), alpha
        return blended(action, content, after, bit, material)
    change, is_linear, expected = FILTERS.get(name, (None, False, ""))
    if change is None or p.keys() != set(expected.split()) or (kind, name) in UNMATCHED or kind == "normal" and name not in ("invert", "blur"):
        raise Unsupported(f"filter {name}")
    if name == "mask_outline" and bit != MASK:  # Painter also empties the alpha
        raise Unsupported(f"filter {name}")
    if name == "sharpen" and alpha.min() < 1:
        raise Unsupported("sharpened transparency")
    if name in COLOR_FILTERS and bit != MASK and kind != "color" and bit not in USER_CHANNELS:
        return content
    is_encoded = kind == "signed" and not is_linear
    if kind == "color" and is_linear:
        values = to_linear(values)
    elif is_encoded:
        values = values * 0.5 + 0.5
    values, alpha = change((values, alpha), p)
    if is_encoded:
        values = unit(values) * 2 - 1
    after = as_stored(values, kind if is_linear or kind == "signed" else "scalar"), unit(alpha).astype(np.float32)
    return blended(action, content, after, bit, material)


# Largest error measured against Painter's own pixels, in 1/255: mean / 99th percentile over the settings and images tried
VERIFIED = {
    "uniform": "0.52 / 0.71",
    "bitmap": "0.52 / 4.00",
    "substance image": "0.28 / 0.75",
    "substance noise": "1.15 / 3.96",
    "levels": "0.48 / 2.3",
    "color_correct": "0.42 / 1.96",
    "compare": "0.10 / 1.93",
    "bevel": "0.71 / 6.13",
    "baked_lighting_stylized": "0.73 / 4.70",
    "blur": "0.88 / 4.26",
    "blur_directional": "0.41 / 2.65",
    "clamp": "0.59 / 1.19",
    "contrast_luminosity": "0.30 / 2.04",
    "gradient": "0.56 / 2.24",
    "grayscale_conversion": "0.54 / 3.12",
    "height_to_normal": "0.07 / 0.14",
    "highpass": "0.87 / 2.73",
    "histogram_scan": "0.24 / 2.54",
    "hsl_perceptive": "0.66 / 3.74",
    "invert": "0.32 / 1.89",
    "mask_outline": "0.35 / 0.95",
    "material": "1.04 / 2.58",
    "mirror": "0.49 / 1.76",
    "posterize": "0.13 / 0.42",
    "sharpen": "0.18 / 0.64",
    "smoothstep": "0.27 / 2.92",
    "threshold": "0.39 / 0.00",
    "transform": "0.46 / 1.43",
}
