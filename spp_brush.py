"""Renders the paint of an .spp project (brush, eraser and smudge strokes) without Painter.

Strokes are not stored in UV: a point is a position in the viewport the stroke was painted in, with its view and projection
matrices. Every stamp is cast onto the mesh and projected from there, so the 3D mesh is needed.
"""
import itertools
import re
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import cached_property, lru_cache
from types import SimpleNamespace

import numpy as np

import spp_gpu
import spp_strokes
from spp_effects import SAMPLES, bilinear, box_reduced
from spp_effects import Unsupported as NoImage
from spp_apart import apart
from spp_stack import THREADS

CHUNK = 1 << 21
LARGE = 1 << 12  # texels around a stamp from which it is worth measuring alone
ROWS = 32  # of a texture that a thread draws at once with the brushes that are flat on it
BLOCK = 1 << 16  # pairs of a stamp and a texel measured at once, which fit in the cache of a processor
MOST_TEXELS = 80 << 20  # of a mesh in a texture, 100 bytes each: 8 GB
PART = 1 << 14  # texels changed at once by a thread
FINEST = 2.0  # width of a texel in radii of the brush, beyond which stamps are not told apart
SAMPLE = 1 / 1024  # longest part of a stroke measured at once, in heights of the viewport; shorter where stamps are closer
PROBE = 1 / 7  # part of a step whose direction and length tell those of the step
VOID_STEP, UV_VOID_STEP = 0.05, 0.01  # how far a stroke moves on where it misses the mesh, in the viewport and in the UV view
AT_ONCE = 32  # stamps of a smudge prepared at once: the same on any computer, as numbers are rounded differently with other stamps beside them
SHARE = 4  # the part of the radius that smudges go along at once, if that is not too few stamps for the threads
TILE = 8  # pixels on a side of the tiles of a texture where smudges are skipped when all is the same
STILL = 1e-5  # difference below which it is
HIDDEN = np.log(1e-6)  # what stamps let through where one more changes nothing
LONGEST = 1e11 if spp_strokes.library else 3e9  # pixels that the images of the brushes of a paint effect may cover in all: about 90 s
CURVE = 256  # parts a piece of a curve in space is measured in
TRIANGLE, MESH_PART = 1, 2  # what the fill tool fills, besides polygons (0) and UV islands (3, and any above)


class Unsupported(Exception):
    pass


class TooManyTexels(Unsupported):
    pass


def ranges(counts):
    """0..counts[0]-1, 0..counts[1]-1, ... and the index of the range each number belongs to."""
    if counts.sum(dtype=float) > 1 << 30:  # np.repeat writes beyond its memory when the sum is over 64 bits
        raise MemoryError("a mesh or a brush over too many pixels")
    owner = np.repeat(np.arange(len(counts)), counts)
    return np.arange(len(owner)) - np.repeat(np.cumsum(counts) - counts, counts), owner


def counted(first, count, step):
    """first[0], first[0] + step... `count[0]` times, first[1]...: as np.repeat, that no other thread can run beside."""
    each = np.full(count.sum(), step, np.int64)
    each[:1] = first[:1]
    each[np.cumsum(count[:-1])] = first[1:] - first[:-1] - step * (count[:-1] - 1)
    return np.cumsum(each, out=each)


def chunks(counts, limit=CHUNK):
    """Slices of items whose counts add up to about the limit."""
    total, start = np.cumsum(counts), 0
    while start < len(counts):
        end = max(start + 1, int(np.searchsorted(total, (total[start - 1] if start else 0) + limit, "right")))
        yield slice(start, end)
        start = end


def by_stamp(stamp, count, limit):
    """`chunks` of pairs of a stamp and `count` texels, each of a lone stamp when they are large: what is the same for a whole chunk is
    then taken once."""
    edge = np.flatnonzero(np.diff(stamp, prepend=-1, append=-1))
    if len(stamp) and count.sum() < LARGE * (len(edge) - 1):
        yield from chunks(count, limit)
        return
    for start, end in zip(edge[:-1].tolist(), edge[1:].tolist()):
        for part in chunks(count[start:end], limit):
            yield slice(start + part.start, start + part.stop)


def lone(stamp):
    """The stamps of texels, or only the first one, which numpy repeats, when all are the same."""
    return stamp[:1] if len(stamp) and stamp[0] == stamp[-1] else stamp


def in_threads(function, items):
    with ThreadPoolExecutor(THREADS) as pool:
        return list(pool.map(function, items))


def in_parts(change, first, opacity, whole, ranges=None):
    """change(some pixels, the opacity there, the same pixels counted from the first) where a stroke paints, in several threads. whole: its opacity.

    ranges: where to look, everywhere if None.
    """

    def go(part):
        if opacity[part].any():
            change(slice(first + part.start, first + part.stop), opacity[part] * whole, part)

    parts = [slice(at, min(at + PART, end)) for start, end in ([(0, len(opacity))] if ranges is None else ranges) for at in range(start, end, PART)]
    in_threads(go, parts) if len(parts) > 8 else [go(part) for part in parts]


def dotted(vectors, others):
    """The products of vectors and others, or of all and a single one."""
    return vectors @ others[0] if len(others) == 1 else np.einsum("ij,ij->i", vectors, others)


def smoothstep(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def tausworthe(state):
    """The next numbers of such generators, which moves their states on."""
    for i, (used, left, first, right) in enumerate(((0xFFFFFFFE, 12, 13, 19), (0xFFFFFFF8, 4, 2, 25), (0xFFFFFFF0, 17, 3, 11))):
        x = state[i]
        state[i] = (x & np.uint32(used)) << np.uint32(left) ^ (x << np.uint32(first) ^ x) >> np.uint32(right)
    return state[0] ^ state[1] ^ state[2]


def seeded(seeds):
    """The state of such generators, whose parts cannot be too small."""
    return [np.where(seeds < least, seeds + np.uint32(least), seeds) for least in (2, 8, 16)]


def seed_of(stroke, number):
    """The seed of a copy of a stroke by a symmetry, 0: itself."""
    seed = np.array([stroke["randomSeed"]], np.uint32)
    state = seeded(seed)
    for _ in range(number):
        seed = tausworthe(state)
    return int(seed[0])


def numbered(owner):
    """How many items before each one have the same owner."""
    order = np.argsort(owner, kind="stable")
    count, found = np.bincount(owner), np.empty(len(owner), np.int64)
    found[order] = np.arange(len(owner)) - np.repeat(np.cumsum(count) - count, count)
    return found


def number_of(seed, stamp):
    """The random number that the substance of a brush gets for a stamp of a stroke: a MurmurHash3 of the seventh number of drand48 and of the stamp."""
    most, state = np.uint64(0xFFFFFFFF), np.atleast_1d(np.asarray(seed, np.uint64)) << np.uint64(16) | np.uint64(0x330E)
    for _ in range(7):  # Shake uses the first five
        state = state * np.uint64(0x5DEECE66D) + np.uint64(11) & np.uint64((1 << 48) - 1)
    state = state >> np.uint64(17)
    word = (state ^ state >> np.uint64(16)) << np.uint64(16) & most | np.asarray(stamp, np.uint64)
    word = word * np.uint64(0xCC9E2D51) & most
    word = (word << np.uint64(15) & most | word >> np.uint64(17)) * np.uint64(0x1B873593) & most
    word = ((word << np.uint64(13) & most | word >> np.uint64(19)) * np.uint64(5) + np.uint64(0xE6546B64) & most) ^ np.uint64(4)
    for right, factor in ((16, 0x85EBCA6B), (13, 0xC2B2AE35)):
        word = (word ^ word >> np.uint64(right)) * np.uint64(factor) & most
    return (word ^ word >> np.uint64(16)).astype(np.int64)


class Shake:
    """The random numbers that move the stamps of strokes: a Tausworthe generator for each use, all seeded in turn by one of drand48."""

    FLOW, SIZE, TURN, WAY, FAR = range(5)

    def __init__(self, brushes, seeds):
        """The brush of each stroke, and its seed."""
        state, drawn = np.asarray(seeds, np.uint64) << np.uint64(16) | np.uint64(0x330E), []
        for _ in range(5):
            state = state * np.uint64(0x5DEECE66D) + np.uint64(11) & np.uint64((1 << 48) - 1)
            drawn.append((state >> np.uint64(17)).astype(np.uint32))
        self.state = seeded(np.array(drawn))
        emitters = [brush["stampsEmitter"] for brush in brushes]
        self.is_normal = np.array([emitter["positionJitterDistribution"] == 1 for emitter in emitters])
        self.is_around = np.array([emitter["positionJitterBothAxes"] != 0 for emitter in emitters])
        self.amounts = np.array([[*map(brush.get, ("flowJitter", "brushSizeJitter")), *map(emitter.get, ("rotationJitter", "positionJitter"))] for brush, emitter in zip(brushes, emitters)], float).T

    def draw(self, use=slice(None)):
        state = [part[use] for part in self.state]
        numbers = tausworthe(state)
        for part, new in zip(self.state, state):
            part[use] = new
        return numbers / 2.0**32

    def next(self):
        """(share of the flow, share of the size, turn, moves in sizes of the brush) of the next stamp of each stroke.

        The moves are along the axes of the brush, or the first one across the path when there is only one.
        """
        numbers = self.draw()
        far, normal = 2 * numbers[self.FAR] - 1, self.is_normal
        if normal.any():  # which takes two numbers
            far[normal] = np.sqrt(-2 * np.log1p(-self.draw((self.FAR, normal)))) * np.cos(2 * np.pi * numbers[self.FAR, normal])
        flow, size, turn, move = self.amounts
        way = np.pi * numbers[self.WAY]
        right, up = np.where(self.is_around, [-np.cos(way), -np.sin(way)], [-np.ones_like(way), np.zeros_like(way)]) * far * move
        return 1 - flow * (1 - numbers[self.FLOW]), 1 - size * (1 - numbers[self.SIZE]), turn * (1 - 2 * numbers[self.TURN]), right, up


    def moved(self, stroke, axes, right, up, towards, move, is_flat, in_uv_view):
        """How far `next` moves stamps. A brush that is flat on the texture is moved the other way, whatever its rotation."""
        around = -np.stack([right, up], 1) if is_flat else axes
        across = turned(right, up, towards, 0) * (-1 if is_flat or in_uv_view else 1)
        frame = np.where(self.is_around[stroke, None, None], around, across)
        return (frame * move[..., None]).sum(1)


def morton(cells):
    """Interleave the bits of three coordinates below 1024."""
    key = np.zeros(len(cells), np.int64)
    for axis in range(3):
        x = cells[:, axis].astype(np.int64)
        for shift, mask in ((16, 0x30000FF), (8, 0x300F00F), (4, 0x30C30C3), (2, 0x9249249)):
            x = (x | x << shift) & mask
        key |= x << axis
    return key


def connected(points, faces):
    """A number for each triangle, the same for those that touch through equal vertices."""
    place = np.unique(points, axis=0, return_inverse=True)[1].reshape(-1)[faces]
    label = np.arange(place.max() + 1)
    while True:
        lower = label.copy()
        np.minimum.at(lower, place, label[place].min(1, keepdims=True))
        lower = lower[lower]
        if (lower == label).all():
            return label[place[:, 0]]
        label = lower


class Surface:
    """The part of the mesh a texture set covers: its triangles, which strokes are cast on (others do not hide it), and its texels."""

    def __init__(self, meshes, material, size, grid=(0, 0, 1, 1)):
        height, width = self.size = size
        self.grid = grid  # of the UV tiles, see spp_project.grid_of
        own = [m for m in meshes if m["material"] == material and m["uvs"]]
        if not own:
            raise Unsupported("the mesh does not use this texture set")
        self.positions, self.vertex_normals, self.uv, self.faces, polygon = self.join(own)
        self.groups = {0: polygon}
        self.corners, self.view = np.ascontiguousarray(self.faces.T), {}  # the last view strokes were cast from
        pixel, points, normals, texel, face = self.rasterize(width, height)
        self.low = points.min(0) - 1e-6
        self.cell = max((points.max(0) - self.low).max() * 1.0001, 1e-6) / 1024
        parts = (points[at : at + BLOCK] for at in range(0, len(points), BLOCK))
        key = np.concatenate(in_threads(lambda part: morton(((part - self.low) / self.cell).astype(np.int64)).astype(np.int32), parts))
        points = points.astype(np.float32)  # an image can have 16 million texels or more
        order = np.argsort(key, kind="stable")
        self.key = key[order]
        # Pixels are numbered in the order of the texels, so that a small stamp touches a small range of them
        pixel = pixel[order]
        number = np.empty(width * height, np.int32)
        number[pixel[::-1]] = np.arange(len(pixel) - 1, -1, -1)  # the first texel of each pixel
        self.pixels = pixel[number[pixel] == np.arange(len(pixel))]
        number[self.pixels] = np.arange(len(self.pixels))
        self.texel_pixel = number[pixel]
        self.points, self.normals = np.take(points, order, 0), np.take(normals, order, 0)
        self.texel = texel[order]
        self.texel_face = face[order]
        self.texel_size = float(np.median(self.texel))
        self.largest_texel = float(np.quantile(self.texel, 0.999))

    @cached_property
    def flat(self):
        """The texture itself as a mesh, for smudges that are flat on it."""
        uv = np.column_stack([self.uv, np.zeros(len(self.uv))]).astype(np.float32)
        return Surface([{"material": 0, "positions": uv, "normals": np.tile([0.0, 0, 1], (len(uv), 1)), "uvs": [self.uv], "faces": self.faces, "polygons": self.groups[0]}], 0, self.size, self.grid)

    @staticmethod
    def join(meshes):
        start = np.cumsum([0] + [len(m["positions"]) for m in meshes])
        faces = np.concatenate([m["faces"].astype(np.int64) + s for m, s in zip(meshes, start)])
        positions = np.concatenate([np.float64(m["positions"]) for m in meshes])
        middle = positions[faces].mean(1)
        low = middle.min(0)
        order = np.argsort(morton((middle - low) / max((middle - low).max(), 1e-9) * 1023))
        polygon = np.concatenate([m["polygons"].astype(np.int64) + s for m, s in zip(meshes, np.cumsum([0] + [len(m["faces"]) + 1 for m in meshes]))])
        uv = np.concatenate([np.zeros((len(m["positions"]), 2)) if not m["uvs"] else np.float64(m["uvs"][0]) for m in meshes])
        return positions, np.concatenate([np.float64(m["normals"]) for m in meshes]), uv, faces[order], polygon[order]

    def rasterize(self, width, height):
        positions, normals, uv, faces = self.positions, self.vertex_normals, self.uv, self.faces
        left, top, columns, rows = self.grid
        uv = (uv - (left, top - rows + 1)) / (columns, rows)
        t = np.round(uv[faces] * (width, height) * 256) / 256 - 0.5  # GPUs snap to 1/256 pixel
        low, high = np.ceil(t.min(1)).astype(int), np.floor(t.max(1)).astype(int)
        side = np.maximum(high - low + 1, 0)
        a, b = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
        area = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        if np.abs(area).sum() / 2 > MOST_TEXELS:
            raise TooManyTexels("too many surfaces over each other in the UVs")
        ids = np.nonzero((side.prod(1) > 0) & (area != 0))[0]
        e1, e2 = (positions[faces[:, i]] - positions[faces[:, 0]] for i in (1, 2))
        safe = np.where(area == 0, 1, area)[:, None]
        along_x, along_y = (e1 * b[:, 1:] - e2 * a[:, 1:]) / safe, (e2 * a[:, :1] - e1 * b[:, :1]) / safe
        texel = (np.linalg.norm(along_x, axis=1) + np.linalg.norm(along_y, axis=1)) / 2

        def texels(k):
            i, owner = ranges(side[k].prod(1))
            f = k[owner]
            x, y = low[f, 0] + i % side[f, 0], low[f, 1] + i // side[f, 0]
            dx, dy = x - t[f, 0, 0], y - t[f, 0, 1]
            v, w = (dx * b[f, 1] - dy * b[f, 0]) / area[f], (dy * a[f, 0] - dx * a[f, 1]) / area[f]
            inside = np.ones(len(f), bool)
            for corner, value in ((1, 1 - v - w), (2, v), (0, w)):  # the edge from this corner to the next
                edge = (t[f, (corner + 1) % 3] - t[f, corner]) * np.sign(area[f])[:, None]
                # Of two triangles that share an edge only one gets the texels on it
                owns = (edge[:, 1] < 0) | (edge[:, 1] == 0) & (edge[:, 0] > 0)
                inside &= (value > 1e-9) | (value > -1e-9) & owns
            x, y, f, v, w = x[inside], y[inside], f[inside], v[inside], w[inside]
            weights = np.stack([1 - v - w, v, w], 1)[..., None]
            points = (positions[faces[f]] * weights).sum(1)
            n = (normals[faces[f]] * weights).sum(1)
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
            return (height - 1 - y % height) * width + x % width, points, n.astype(np.float32), texel[f].astype(np.float32), f.astype(np.int32)

        parts = (ids[part] for part in chunks(side[ids].prod(1), CHUNK // 8))
        columns = list(zip(*in_threads(texels, parts)))[::-1]
        return [np.concatenate(columns.pop()) for _ in range(len(columns))]  # frees each when it is done

    def seen(self, matrix):
        """(position of the vertices in a view, their depth, lowest and highest corner of each triangle, whether it is in front)."""
        key = None if matrix is None else matrix.tobytes()
        found = self.view.get(key)
        if found is None:
            if matrix is None:
                flat, w = self.uv, np.ones(len(self.uv))
            else:
                clip = self.positions @ matrix[:3, [0, 1, 3]] + matrix[3, [0, 1, 3]]
                w = clip[:, 2]
                flat = clip[:, :2] / np.where(w > 1e-9, w, 1)[:, None] * 0.5 + 0.5
            a, b, c = (np.take(flat, corner, 0) for corner in self.corners)
            in_front = np.take(w > 1e-9, self.corners)
            box = np.minimum(np.minimum(a, b), c), np.maximum(np.maximum(a, b), c)
            found = flat, w, *box, in_front[0] & in_front[1] & in_front[2]
            self.view = {key: found}  # threads look at several views at once
        return found

    def cast(self, points, matrix, which=None):
        """What viewport points (0..1, up) hit: face or -1, position, shading normal. matrix None: points are UV. which: with several matrices,
        that of each point."""
        positions, normals, faces = self.positions, self.vertex_normals, self.faces
        if spp_strokes.library:
            hit, weights = spp_strokes.cast(self.uv_tree if matrix is None else self.tree, points, matrix, np.zeros(len(points)) if which is None else which)
            return hit, *self.between(hit, weights)
        if matrix is not None and matrix.ndim == 3:
            hit, position, normal = np.full(len(points), -1), np.zeros((len(points), 3)), np.zeros((len(points), 3))
            for view in np.unique(which):
                some = np.flatnonzero(which == view)
                hit[some], position[some], normal[some] = self.cast(points[some], matrix[view])
            return hit, position, normal
        m = len(points)
        hit, best = np.full(m, -1), np.zeros(m)
        weights = np.zeros((m, 3))
        flat, w, lowest, highest, in_front = self.seen(matrix)
        low, high = points.min(0), points.max(0)
        near = in_front & (highest[:, 0] >= low[0]) & (highest[:, 1] >= low[1]) & (lowest[:, 0] <= high[0]) & (lowest[:, 1] <= high[1])
        ids = np.nonzero(near)[0]
        if len(ids):
            t, iw = flat[faces[ids]], 1 / w[faces[ids]]
            grid = int(np.clip(np.sqrt(min(len(ids), m)), 1, 256))
            scale = grid / np.maximum(high - low, 1e-9)
            a, b = (np.clip(((v - low) * scale).astype(int), 0, grid - 1) for v in (t.min(1), t.max(1)))
            side = b - a + 1
            i, owner = ranges(side.prod(1))
            cell = (a[owner, 1] + i // side[owner, 0]) * grid + a[owner, 0] + i % side[owner, 0]
            order = np.argsort(cell, kind="stable")
            cell, owner = cell[order], owner[order]
            home = np.clip(((points - low) * scale).astype(int), 0, grid - 1)
            home = home[:, 1] * grid + home[:, 0]
            first, last = np.searchsorted(cell, home), np.searchsorted(cell, home, "right")
            for part in chunks(last - first):
                i, who = ranges((last - first)[part])
                who += part.start
                f = owner[first[who] + i]
                q, o = points[who], t[f, 0]
                e, g, d = t[f, 1] - o, t[f, 2] - o, q - o
                area = e[:, 0] * g[:, 1] - e[:, 1] * g[:, 0]
                with np.errstate(divide="ignore", invalid="ignore"):
                    u, v = (d[:, 0] * g[:, 1] - d[:, 1] * g[:, 0]) / area, (d[:, 1] * e[:, 0] - d[:, 0] * e[:, 1]) / area
                    inside = (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9)
                who, f, u, v = who[inside], f[inside], u[inside], v[inside]
                bary = np.stack([1 - u - v, u, v], 1) * iw[f]
                depth = bary.sum(1)
                order = np.lexsort((depth, who))
                who, f, bary, depth = who[order], f[order], bary[order], depth[order]
                last_of = np.nonzero(np.append(who[1:] != who[:-1], True))[0] if len(who) else []
                k = who[last_of]
                hit[k], best[k], weights[k] = ids[f[last_of]], depth[last_of], bary[last_of] / depth[last_of, None]
        return hit, *self.between(hit, weights)

    def between(self, faces, weights):
        """(positions, normals) of points of triangles, from what their corners weigh."""
        points, normals = ((values[self.faces[faces]] * weights[..., None]).sum(1) for values in (self.positions, self.vertex_normals))
        return points, normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)

    @cached_property
    def tree(self):
        return spp_strokes.tree_of(self.positions[self.faces], np.arange(len(self.faces)))  # which are in order, see `join`

    @cached_property
    def uv_tree(self):
        corners = np.pad(self.uv[self.faces], ((0, 0), (0, 0), (0, 1)))
        middle = corners.mean(1)
        low = middle.min(0)
        return spp_strokes.tree_of(corners, np.argsort(morton((middle - low) / max((middle - low).max(), 1e-9) * 1023)))

    def faces_in(self, corners, matrix):
        """Triangles that a rectangle of a view touches, hidden or not."""
        if spp_strokes.library:
            return spp_strokes.touched(self.uv_tree if matrix is None else self.tree, corners, matrix)
        low, high = corners.min(0), corners.max(0)
        flat, *_, in_front = self.seen(matrix)
        t = flat[self.faces]
        touches = in_front & ((t.max(1) >= low) & (t.min(1) <= high)).all(1)
        middle, half = (low + high) / 2, (high - low) / 2
        for i in range(3):  # separating axes: the sides of the triangle
            side = t[:, (i + 1) % 3] - t[:, i]
            across = np.stack([-side[:, 1], side[:, 0]], 1)
            along = (t * across[:, None]).sum(2)
            centre, reach = across @ middle, np.abs(across) @ half
            touches &= (along.max(1) >= centre - reach) & (along.min(1) <= centre + reach)
        return np.nonzero(touches)[0]

    def at(self, faces, place):
        """(positions, normals) of triangles at a place of the UV view, None: at their centres."""
        weights = np.full((len(faces), 3), 1 / 3)
        if place is not None:
            a, b, c = (self.uv[corner[faces]] - place for corner in self.corners)
            weights = np.stack([p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0] for p, q in ((b, c), (c, a), (a, b))], 1)
            weights = weights / np.where(weights.sum(1) == 0, 1, weights.sum(1))[:, None]
        return self.between(faces, weights)

    def filled_from(self, faces, granularity):
        """All triangles of what the fill tool fills when it hits these."""
        if granularity == TRIANGLE:
            return faces
        if granularity not in self.groups:
            self.groups[granularity] = connected(self.positions if granularity == MESH_PART else self.uv, self.faces)
        group = self.groups[granularity]
        return np.nonzero(np.isin(group, group[faces]))[0]

    def below(self, points, normals, faces):
        """The first triangles met on the way down to each point, that is one of `faces` at the other side of a symmetry.

        Painter starts as far above as the square root of the area of the triangle: measured between 0.95 and 1.06 of it on real projects.
        """
        a, b, c = self.positions[self.faces[faces]].swapaxes(0, 1)
        aboves = np.sqrt(np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2)
        if spp_strokes.library:
            return spp_strokes.cast_down(self.tree, points, normals, aboves)
        found = []
        # shortcut: 17 ms a point on 180 000 triangles, a grid when symmetric rectangles over thousands of triangles take too long
        for point, normal, above in zip(points, normals, aboves):
            side = np.cross(normal, np.eye(3)[np.abs(normal).argmin()])
            x, y, height = ((self.positions - point) @ np.array([side, np.cross(normal, side), normal]).T).T
            (ax, bx, cx), (ay, by, cy) = x[self.corners], y[self.corners]
            weights = np.array([bx * cy - by * cx, cx * ay - cy * ax, ax * by - ay * bx])
            ids = np.nonzero(((weights >= 0).all(0) | (weights <= 0).all(0)) & weights.any(0))[0]
            height = (weights[:, ids] * height[self.corners[:, ids]]).sum(0) / weights[:, ids].sum(0)
            ids, height = ids[height <= above], height[height <= above]
            if len(ids):
                found.append(ids[height.argmax()])
        return np.array(found, int)

    def mirrored(self, faces, mirror):
        """The triangles at the other side of a symmetry plane."""
        order, middle = self.middles
        wanted = self.positions[self.faces[faces]].mean(1) @ mirror[:3, :3] + mirror[3, :3]
        found = []
        for point in wanted:
            reach = 1 / 256  # only the triangles this close along x are compared, more when none is near enough
            while True:
                first, last = np.searchsorted(middle[:, 0], [point[0] - reach, point[0] + reach])
                distance = ((middle[first:last] - point) ** 2).sum(1)
                if last > first and distance.min() <= reach * reach or last - first == len(middle):
                    break
                reach *= 2
            found.append(order[first + np.argmin(distance)])
        return np.array(found, int)

    @cached_property
    def uv_ratios(self):
        """How long the sides of each triangle are in the texture for their length: the mean of the two at each corner."""
        ends = [part[self.faces] for part in (self.uv, self.positions)]
        flat, solid = (np.linalg.norm(np.roll(part, -1, 1) - part, axis=2).astype(np.float64) for part in ends)
        side = flat / np.maximum(solid, 1e-12)
        return np.maximum((side + np.roll(side, 1, 1)) / 2, 1e-12)

    def uv_scale(self, face, position):
        """How much larger the mesh is than its texture at points of triangles, as Painter measures it."""
        ratio = self.uv_ratios[face]
        return 1 / np.maximum((self.weights(face, position) * ratio).sum(1), ratio.min(1))

    @cached_property
    def planes(self):
        """The planes of the triangles: normal and height, UV as slope and start, direction in which u grows."""
        (a, b, c), (p, q, r) = ([part[self.faces[:, i]] for i in range(3)] for part in (self.positions, self.uv))
        b, c = b - a, c - a
        normal = np.cross(b, c)
        area = np.maximum((normal * normal).sum(1, keepdims=True), 1e-30)
        slope = (np.cross(c, normal) / area)[:, None] * (q - p)[..., None] + (np.cross(normal, b) / area)[:, None] * (r - p)[..., None]
        normal = normal / np.sqrt(area)
        along_u = np.cross(slope[:, 1], normal) * np.sign((np.cross(slope[:, 0], slope[:, 1]) * normal).sum(1, keepdims=True))
        found = {"normal": normal, "height": (normal * a).sum(1), "slope": slope, "start": p - (slope * a[:, None]).sum(2), "along_u": along_u}
        return {name: values.astype(np.float32) for name, values in found.items()}

    @cached_property
    def steps(self):
        """How far the next pixel is on each triangle, to the right and downwards."""
        slope = self.planes["slope"].astype(np.float64)
        uu, uv, vv = ((slope[:, i] * slope[:, j]).sum(1) for i, j in ((0, 0), (0, 1), (1, 1)))
        area = np.maximum(uu * vv - uv * uv, 1e-30)[:, None]
        right = (slope[:, 0] * vv[:, None] - slope[:, 1] * uv[:, None]) / area / self.size[1] * self.grid[2]
        up = (slope[:, 1] * uu[:, None] - slope[:, 0] * uv[:, None]) / area / self.size[0] * self.grid[3]
        return np.stack([right, -up], 1).astype(np.float32)

    def seen_along(self, face, normal, centre, axes, cell, shift):
        """(pixels in x and in y, how sharp each is read) of the places at `shift` along the axes of a stamp, seen along its normal on the planes
        of triangles."""
        slot = np.zeros(len(self.faces), np.int32)
        slot[face] = 1
        used = np.flatnonzero(slot)
        slot[used] = np.arange(len(used))
        plane, height, slope, start = (self.planes[name][used].astype(np.float64) for name in ("normal", "height", "slope", "start"))
        facing = plane @ normal
        facing[np.abs(facing) < 0.05] = np.inf
        left, top, columns, rows = self.grid
        size, low = np.array([self.size[1] / columns, self.size[0] / rows]), np.array([left, top - rows + 1])
        along = slope @ normal / facing[:, None]
        slope -= plane[:, None] * along[..., None]
        middle = (slope @ centre + along * height[:, None] + start - low) * size
        across, up = (slope @ axis * size for axis in axes)
        blur = np.clip(1.5 - 2 * cell * np.hypot(across, up), 1e-3, 1)
        middle[:, 1], across[:, 1], up[:, 1] = self.size[0] - middle[:, 1], -across[:, 1], -up[:, 1]
        middle, across, up, blur = (np.take(part.T.astype(np.float32), slot[face], 1) for part in (middle, across, up, blur))
        return middle + across * shift[:, 0] + up * shift[:, 1], blur

    @cached_property
    def rank(self):
        """The number of each pixel of the texture, -1 for those without texels."""
        rank = np.full(self.size[0] * self.size[1], -1, np.int32)
        rank[self.pixels] = np.arange(len(self.pixels))
        return rank

    @cached_property
    def native_mesh(self):
        return spp_strokes.mesh_of(self)

    @cached_property
    def native_texture(self):
        return spp_strokes.texture_of(self)

    @cached_property
    def native_ground(self):
        return spp_strokes.ground_of(self)

    @cached_property
    def texels_by_face(self):
        """(the texels of face 0, then those of face 1..., where each face starts): a mask can have thousands of small fills."""
        counts = np.bincount(self.texel_face, minlength=len(self.faces) + 1)
        return np.argsort(self.texel_face, kind="stable").astype(np.int32), np.cumsum(counts) - counts

    def pixels_of(self, faces):
        """The pixels that some faces reach, in order."""
        texels, starts = self.texels_by_face
        faces = np.unique(faces)
        counts = starts[faces + 1] - starts[faces]
        if counts.sum() < len(self.pixels) // 64:
            within, owner = ranges(counts)
            return np.unique(self.texel_pixel[texels[starts[faces][owner] + within]])
        is_chosen, is_reached = np.zeros(len(starts), bool), np.zeros(len(self.pixels), bool)
        is_chosen[faces] = True

        def reach(part):  # threads may write the same True at the same place
            is_reached[self.texel_pixel[part][is_chosen[self.texel_face[part]]]] = True

        in_threads(reach, [slice(start, start + PART) for start in range(0, len(self.texel_face), PART)])
        return np.flatnonzero(is_reached)

    @cached_property
    def longest_step(self):
        """How far a pixel goes in each triangle, across or down."""
        return np.linalg.norm(self.steps.astype(float), axis=2).max(1).astype(np.float32)  # some triangles are almost flat in UV

    @cached_property
    def tiles(self):
        """(tile of the texture of each pixel, of each texel; rows and columns of tiles; tiles with pixels outside the UV islands)"""
        height, width = self.size
        shape = -(-height // TILE), -(-width // TILE)
        tile = (self.pixels // width // TILE * shape[1] + self.pixels % width // TILE).astype(np.int32)
        side = [np.bincount(np.arange(size) // TILE) for size in (height, width)]
        return tile, tile[self.texel_pixel], shape, np.bincount(tile, minlength=shape[0] * shape[1]).reshape(shape) < np.outer(*side)

    def closest(self, centres, radii):
        """The texel closest to each stamp."""
        if spp_strokes.library:
            return spp_strokes.closest(self, centres, radii)
        best = np.zeros(len(centres), int)
        who = np.arange(len(centres))
        for reach in (np.minimum(2 * self.largest_texel, radii), radii):
            found = [(who[stamp], texel) for stamp, texel in ((counted(owner, count, 0), counted(first, count, 1)) for owner, first, count in self.texels_near(centres[who], reach[who]))]
            if found:
                stamp, texel = (np.concatenate(part) for part in zip(*found))
                far = np.square(self.points[texel] - centres[stamp]).sum(1)
                order = np.lexsort((far, stamp))
                order = order[far[order] < reach[stamp[order]] ** 2]
                stamp, first = np.unique(stamp[order], return_index=True)
                best[stamp] = texel[order[first]]
                who = np.setdiff1d(who, stamp)
        return best

    @cached_property
    def middles(self):
        """(triangles sorted along x, their centres)"""
        middle = self.positions[self.faces].mean(1)
        order = np.argsort(middle[:, 0], kind="stable")
        return order, middle[order]

    def texels_near(self, centres, radii):
        """Slices of (stamp, first texel, count of texels) that contain every texel within the radius of each stamp."""
        level = np.clip(np.floor(np.log2(np.maximum(radii / self.cell, 1))), 0, 9).astype(int)
        for lv in np.unique(level).tolist():  # as an int, or the search below converts all its keys each time
            who = np.nonzero(level == lv)[0]
            low = np.floor((centres[who] - radii[who, None] - self.low) / self.cell).astype(np.int64)
            high = np.floor((centres[who] + radii[who, None] - self.low) / self.cell).astype(np.int64)
            ok = ((high >= 0) & (low < 1024)).all(1)
            who, low, high = who[ok], np.clip(low[ok], 0, 1023) >> lv, np.clip(high[ok], 0, 1023) >> lv
            side = high - low + 1
            i, owner = ranges(side.prod(1))
            s = side[owner]
            cells = low[owner] + np.stack([i % s[:, 0], i // s[:, 0] % s[:, 1], i // (s[:, 0] * s[:, 1])], 1)
            # Without the cells of the corners, which no stamp reaches
            middle, half = (centres[owner_of := who[owner]] - self.low) / self.cell, (1 << lv) / 2
            away = np.maximum(np.abs(middle - (cells + 0.5) * (2 * half)) - half, 0)
            some = np.nonzero((away * away).sum(1) <= (radii[owner_of] / self.cell + 1e-3) ** 2)[0]
            cells, owner = cells[some], owner[some]
            key = morton(cells).astype(np.int32) << 3 * lv
            first, last = np.searchsorted(self.key, key), np.searchsorted(self.key, key + (1 << 3 * lv))
            keep = last > first
            first, count, owner = first[keep], (last - first)[keep], who[owner[keep]]
            for part in chunks(count):
                yield owner[part], first[part], count[part]

    def unit(self, space, in_uv, face, position, matrix):
        """What a brush size of 1 is on the mesh, or on the texture for a brush that is flat on it. matrix: that of each point."""
        if space == OBJECT:
            size = np.ones(len(face))
        elif space == TEXTURE or matrix is None:
            size = self.uv_scale(face, position)
        else:
            size = 2 * depth_of(position, matrix) / np.linalg.norm(matrix[:, :3, 1], axis=1)
        return size / self.uv_scale(face, position) if in_uv else size

    def follow(self, drawn, matrix):
        """Stamps of [(action, stroke, number of the copy)] painted from the views in `matrix`, None for the UV view: (stroke, position, normal, pressure, size of a brush of 1 there, the
        axes of the brush, right and up, share of the flow, its number among those of the stroke) of each that hits the mesh.

        A brush that is flat on the texture moves there and not on the surface, and the position is in UV; one that faces the
        camera moves in the view, and the normal is towards the camera. All brushes have the same alignment and size space.
        They are `spacing` apart on the surface, measured on the tangent plane of each stamp, and closer where the pen, whose
        pressure is given at each point, makes them smaller: down to `smallest`, 1 when it does not.
        """
        brush = drawn[0][0]["brush"]
        alignment, space = brush["alignment"], brush["brushSizeSpace"]
        strokes = [column(stroke["points"], "position") for _, stroke, _ in drawn]
        spacing, smallest = np.array([spacing_of(action) for action, *_ in drawn], float).T
        pressure = [pressure_of(stroke) for _, stroke, _ in drawn]
        emitters = [action["brush"]["stampsEmitter"] for action, *_ in drawn]
        turn, is_led = (np.array([emitter[name] for emitter in emitters], kind) for name, kind in (("rotation", float), ("followPath", bool)))
        sizes = np.array([action["brush"]["brushSize"] for action, *_ in drawn])
        shake = Shake([action["brush"] for action, *_ in drawn], [seed_of(stroke, copy) for _, stroke, copy in drawn]) if any(is_shaken(action["brush"]) for action, *_ in drawn) else None
        in_uv, in_view = alignment == UV, alignment in (CAMERA, VIEW) and matrix is not None  # there is no camera in the UV view
        count = np.array([len(points) for points in strokes])
        points = np.concatenate([np.column_stack([place[:, :2], press]) for place, press in zip(strokes, pressure)])
        if spp_strokes.library:
            shaken = np.zeros((len(drawn), 22))
            if shake:
                shaken = np.column_stack([np.ones(len(drawn)), shake.is_normal, shake.is_around, shake.amounts.T, np.array(shake.state).transpose(2, 1, 0).reshape(-1, 15)])
            pens = np.column_stack([spacing, smallest, sizes, turn, is_led, shaken])
            return spp_strokes.follow(self, pens, alignment, space, matrix, count, points, [SAMPLE, PROBE, UV_VOID_STEP if matrix is None else VOID_STEP, VOID_STEP])
        stroke = np.repeat(np.arange(len(strokes)), count)
        # Each point starts a part, the last one of a stroke an empty part
        delta = np.append(np.diff(points, axis=0), [[0, 0, 0]], 0)
        delta[np.cumsum(count) - 1] = 0
        longest = np.clip(spacing / 4, SAMPLE / 16, SAMPLE)
        split = np.maximum(np.ceil(np.linalg.norm(delta[:, :2], axis=1) / longest[stroke]), 1).astype(int)
        i, owner = ranges(split)
        delta = delta[owner] / split[owner, None]
        points, stroke = points[owner] + delta * i[:, None], stroke[owner]
        points, delta, pressure, harder = points[:, :2], delta[:, :2], points[:, 2], delta[:, 2]
        is_flat = in_uv and matrix is None and space != OBJECT  # what a stamp touches does not matter then
        face, position, normal = self.cast(points, matrix, stroke)
        valid = (face >= 0) & (not is_flat)
        size = np.linalg.norm(delta, axis=1)
        travelled = np.cumsum(size) - size
        first = np.searchsorted(stroke, np.arange(len(strokes)))
        last = np.searchsorted(stroke, np.arange(len(strokes)), "right") - 1

        def along(owner, here):
            """The place `here` of a stroke: its part, the viewport position and the pressure."""
            at = np.clip(np.searchsorted(travelled, here + 1e-9, "right") - 1, first[owner], last[owner])
            part = np.clip((here - travelled[at]) / np.maximum(size[at], 1e-12), 0, 1)
            return at, points[at] + delta[at] * part[:, None], pressure[at] + harder[at] * part
        step = spacing[stroke] if is_flat else np.full(len(size), UV_VOID_STEP if matrix is None else VOID_STEP)
        some = np.nonzero(valid)[0]
        if len(some):
            owner, here = stroke[some], travelled[some]
            ahead = np.full(len(some), SAMPLE)
            views = None if matrix is None else matrix[owner]
            unit = self.unit(space, in_uv, face[some], position[some], views)
            for _ in range(2):
                towards = along(owner, np.minimum(here + ahead, travelled[last[owner]]))[1] - points[some]
                moved = self.move(face[some], position[some], normal[some], towards, views)
                moved = np.linalg.norm(moved, axis=1)
                if in_uv and matrix is None:
                    moved = np.linalg.norm(towards, axis=1)
                if matrix is not None:  # at least as far as on a plane that faces the camera, the only one for a brush flat on the texture
                    facing = 2 * towards * depth_of(position[some], views)[:, None] / np.linalg.norm(views[:, :3, :2], axis=1)
                    facing = np.linalg.norm(facing, axis=1)
                    moved = facing / self.uv_scale(face[some], position[some]) if in_uv else facing if in_view else np.maximum(moved, facing)
                step[some] = spacing[owner] * unit * np.linalg.norm(towards, axis=1) / np.maximum(moved, 1e-12)
                ahead = np.maximum(step[some] * PROBE, 1e-6)
        # From stamp to stamp, all strokes at once
        owner, here = np.arange(len(strokes)), travelled[first]
        at, _, press = along(owner, here)
        found, shaken = [], []
        while len(owner):
            found.append((owner, here))
            if shake:
                shaken.append(np.array(shake.next())[:, owner])
            on = step[at] * (shaken[-1][1] if shake else 1) * np.where(valid[at] | is_flat, smallest[owner] + (1 - smallest[owner]) * press, 1)
            here = here + np.where(on < 1e-7, VOID_STEP, np.maximum(on, 1e-6))  # a pen that does not press jumps
            go = here <= travelled[last[owner]] + 1e-6
            owner, here = owner[go], here[go]
            at, _, press = along(owner, here)
        owner, here = (np.concatenate(part) for part in zip(*found))
        flow, scale, twist, right, up = np.concatenate(shaken, 1) if shake else (np.ones(len(owner)), np.ones(len(owner)), 0, 0, 0)
        # How far a stamp is moved along its axes
        move = np.stack(np.broadcast_arrays(right, up, scale)[:2], 1) * (sizes[owner] * scale)[:, None]
        at, place, press = along(owner, here)
        turn, is_led = turn[owner] + twist, is_led[owner]
        # Where the stroke goes at each stamp: from half a step before
        begin, end = travelled[first[owner]], travelled[last[owner]]
        at = np.maximum(np.where(size[at] == 0, at - 1, at), first[owner])  # nothing is ahead of the last point
        ahead, behind = (along(owner, np.clip(here + step[at] * part, begin, end))[1] for part in (0.005, -0.5))
        heading = ahead - behind
        if is_flat:
            across, up = np.eye(3)[:1], np.eye(3)[1:2]
            moved = np.column_stack([heading, np.zeros(len(heading))])
            axes = turned(across, up, np.where(is_led[:, None], moved, up), turn)
            position = np.column_stack([place, np.zeros(len(place))])
            if shake:
                position += shake.moved(owner, axes, across, up, moved, move, True, True)
            return owner, position, np.zeros((len(place), 3)), press, scale, axes, flow, numbered(owner)
        face, position, normal = self.cast(place, matrix, owner)
        valid = face >= 0
        owner, position, normal, press, face, turn, is_led, heading, flow, scale, move = (part[valid] for part in (owner, position, normal, press, face, turn, is_led, heading, flow, scale, move))
        views = None if matrix is None else matrix[owner]
        unit = self.unit(space, in_uv, face, position, views)
        if in_view:
            eye = np.linalg.solve(matrix[:, :3, [0, 1, 3]].swapaxes(1, 2), -matrix[:, 3, [0, 1, 3], None])[owner, :, 0]
            ray = (eye - position) / np.linalg.norm(eye - position, axis=1, keepdims=True)
            normal = ray if alignment == CAMERA else -views[:, :3, 3] / np.linalg.norm(views[:, :3, 3], axis=1, keepdims=True)
        # The axes of each stamp follow those of the view, and the direction of the stroke is the one in the view
        side = 1 if matrix is None else -np.sign(np.linalg.det(matrix[:, :3, [0, 1, 3]]))[owner, None]  # a symmetry mirrors the brush too
        lengths = 1 if matrix is None else np.linalg.norm(views[:, :3, :2], axis=1)
        across = self.planes["along_u"][face] if matrix is None else views[:, :3, 0]
        across = across - normal * (across * normal).sum(1, keepdims=True)
        across, up = (np.eye(3)[:1], np.eye(3)[1:2]) if in_uv else (across, np.cross(normal, across) * side)
        heading = heading / lengths
        moved = heading[:, :1] * across + heading[:, 1:] * up if in_uv or matrix is None else (views[:, :3, :2] @ (heading / lengths)[..., None])[..., 0]
        if in_uv:
            position = np.column_stack([self.uv_of(face, position), np.zeros(len(face))])
        axes = turned(across, up, np.where(is_led[:, None], moved, up), turn)
        if shake:  # shortcut: on the plane of the stamp, cast it on the mesh again if wide jitters differ
            position = position + shake.moved(owner, axes, across, up, moved, move * unit[:, None], in_uv, matrix is None)
        if in_view and alignment == VIEW:  # what is before or behind the stamp is seen along the ray to its centre
            ray = ray / (ray * normal).sum(1, keepdims=True)
            axes -= (axes * ray[:, None]).sum(2, keepdims=True) * normal[:, None]
        return owner, position, normal, press, unit * scale, axes, flow, numbered(owner)

    def follow_curve(self, action, stroke, mirror=None):
        """What `follow` gives for a stroke that is a curve in space, whose stamps are brought to the mesh along its normals."""
        spacing, smallest = spacing_of(action)
        ends = [key for key in stroke["points"] if key["type"] % 4 < 2]
        size = np.array([key.get("size", key.get("pressure")) for key in ends], float)
        # The opacity has the same least value as the size, even when the pressure of the pen does not change it
        is_faded = action["brush"]["stampsEmitter"]["pressureFlowEnabled"]
        opacity = np.array([key.get("opacity", key.get("pressure") if is_faded else 1.0) for key in ends], float)
        normal = np.array([key["normal"] for key in ends], float)
        handles = np.array([key["position"] for key in stroke["points"]], float)
        up = np.array(action["brush"]["stampsEmitter"]["upVector"], float)
        if mirror is not None:
            normal, handles, up = normal @ mirror[:3, :3], handles @ mirror[:3, :3] + mirror[3, :3], up @ mirror[:3, :3]
        if len(ends) == 1:
            place, along, towards = np.zeros(1, int), np.zeros(1), up[None]
            points = handles[:1]
        else:
            part = np.arange(CURVE + 1)[:, None, None] / CURVE
            a, b, c, d = (handles[i::3][: len(ends) - 1] for i in range(4))
            points = (1 - part) ** 3 * a + 3 * part * (1 - part) ** 2 * b + 3 * part * part * (1 - part) * c + part**3 * d
            points = np.concatenate([points[:-1].swapaxes(0, 1).reshape(-1, 3), handles[-1:]])
            lengths = np.append(0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1)))
            here, found, at = 0.0, [], np.arange(len(points)) / CURVE
            sizes = np.interp(at, np.arange(len(ends)), size)
            while here <= lengths[-1] + 1e-6:
                found.append(here)
                here += max(spacing * (smallest + (1 - smallest) * np.interp(here, lengths, sizes)), 1e-5)
            here = np.array(found)
            line = lambda where: np.column_stack([np.interp(where, lengths, axis) for axis in points.T])  # noqa: E731
            towards = line(np.minimum(here + spacing / 200, lengths[-1])) - line(np.maximum(here - spacing / 2, 0))
            place, along = np.divmod(np.interp(here, lengths, at), 1)
            points, place = line(here), place.astype(int)
        share, last = along[:, None], np.minimum(place + 1, len(ends) - 1)
        normal = normal[place] * (1 - share) + normal[last] * share
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
        size, opacity = (value[place] * (1 - along) + value[last] * along for value in (size, opacity))
        face, position = self.reached(points, normal)
        if (np.linalg.norm(position - points, axis=1) > action["brush"]["stampsEmitter"]["tolerance"]).any():
            raise Unsupported("3D stroke away from the mesh")
        weights = self.weights(face, position)
        normal = (self.vertex_normals[self.faces[face]] * weights[..., None]).sum(1)
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
        up, towards = (way - normal * (way * normal).sum(1, keepdims=True) for way in (np.broadcast_to(up, normal.shape), towards))
        right = np.cross(up, normal) * (1 if mirror is None else np.sign(np.linalg.det(mirror[:3, :3])))
        emitter = action["brush"]["stampsEmitter"]
        axes = turned(right, up, towards if emitter["followPath"] else up, emitter["rotation"])
        return np.zeros(len(face), int), position, normal, size, np.ones(len(face)), axes, smallest + (1 - smallest) * opacity, np.arange(len(face))

    def reached(self, points, ways):
        """(triangles, positions): the closest place of the mesh on a line through each point, both ways; far when there is none."""
        found, positions = np.zeros(len(points), int), np.full((len(points), 3), np.inf)
        corner = self.positions[self.faces]
        low, high = corner.min(1), corner.max(1)
        for i, (point, way) in enumerate(zip(points, ways)):
            # shortcut: 1 ms a point on 180 000 triangles, a grid if thousands of 3D strokes show up
            for reach in (0.02, 4):
                ids = np.nonzero(((low <= point + reach) & (high >= point - reach)).all(1))[0]
                a, b, c = corner[ids].swapaxes(0, 1)
                b, c, o = b - a, c - a, point - a
                p, q = np.cross(way, c), np.cross(o, b)
                area = (b * p).sum(1)
                with np.errstate(divide="ignore", invalid="ignore"):
                    u, v, far = (o * p).sum(1) / area, (q @ way) / area, (c * q).sum(1) / area
                    hit = np.nonzero((u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6) & (abs(far) <= reach))[0]
                if len(hit):
                    best = hit[abs(far[hit]).argmin()]
                    found[i], positions[i] = ids[best], point + far[best] * way
                    break
        return found, positions

    def weights(self, face, position):
        """How much of each corner of triangles there is in points on their planes."""
        a, b, c = (self.positions[self.faces[face, i]] for i in range(3))
        b, c, d = b - a, c - a, position - a
        bb, bc, cc, db, dc = ((x * y).sum(1) for x, y in ((b, b), (b, c), (c, c), (d, b), (d, c)))
        area = np.maximum(bb * cc - bc * bc, 1e-30)
        second, third = (cc * db - bc * dc) / area, (bb * dc - bc * db) / area
        return np.column_stack([1 - second - third, second, third])

    def uv_of(self, face, position):
        """The UV of points on the planes of triangles."""
        return (self.weights(face, position)[..., None] * self.uv[self.faces[face]]).sum(1)

    def move(self, face, position, plane, delta, matrix):
        """How far points move on their planes (normals) when their viewport positions move by delta. matrix: that of each point."""
        positions, uv, faces = self.positions, self.uv, self.faces
        corner = positions[faces[face]]
        sides = corner[:, 1:] - corner[:, :1]
        if matrix is None:
            flat = uv[faces[face]]
            return (np.linalg.solve(np.swapaxes(flat[:, 1:] - flat[:, :1], 1, 2), delta[..., None]) * sides).sum(1)
        clip = (position[:, None] @ matrix[:, :3, [0, 1, 3]])[:, 0] + matrix[:, 3, [0, 1, 3]]
        target = clip[:, :2] / clip[:, 2:] + 2 * delta
        # The point of the plane that is seen there
        rows, right = np.empty((len(position), 3, 3)), np.empty((len(position), 3))
        for axis in (0, 1):
            rows[:, axis] = matrix[:, :3, axis] - target[:, axis, None] * matrix[:, :3, 3]
            right[:, axis] = target[:, axis] * matrix[:, 3, 3] - matrix[:, 3, axis]
        rows[:, 2], right[:, 2] = plane, (plane * position).sum(1)
        flat = np.abs(np.linalg.det(rows)) < 1e-9  # seen from the side
        rows[flat], right[flat] = np.eye(3), position[flat]
        return np.linalg.solve(rows, right[..., None])[..., 0] - position


def depth_of(position, matrix):
    """How far points are in the views of each."""
    return (position * matrix[:, :3, 3]).sum(1) + matrix[:, 3, 3]


def turned(right, up, towards, angle):
    """The axes, right and up, of a brush whose up goes `towards`, then turned clockwise. `right` and `up` have the same length."""
    x, y = (towards * right).sum(1), (towards * up).sum(1)
    x, y = np.where((x == 0) & (y == 0), 0, x), np.where((x == 0) & (y == 0), 1, y)
    angle = np.arctan2(x, y) + angle
    cosine, sine = np.cos(angle)[:, None], np.sin(angle)[:, None]
    found = np.stack([cosine * right - sine * up, sine * right + cosine * up], 1)
    return found / np.maximum(np.linalg.norm(found, axis=2, keepdims=True), 1e-12)


ALPHAS = {
    "shape_v2": lambda r, hardness: smoothstep((1 - r) / max(1 - hardness, 1e-3)),
    "shape": lambda r, hardness: np.minimum(smoothstep((1 - r) / 0.8) / max(1 - hardness, 1e-3), 1),
    "shape_bell": lambda r, hardness: np.minimum(np.maximum(1 - r * r, 0) ** 4 / max(1 - hardness, 1e-3), 1),
    "shape_paraboloid": lambda r, hardness: np.minimum(np.maximum(1 - r * r, 0) / max(1 - hardness, 1e-3), 1),
}


def brush_alpha(action, read=None):
    """The opacity of the brush: by distance to its centre, see `averaged`, or the Picture of a square around it.

    read(source) gives the Picture of an alpha, or raises an Unsupported.
    """
    source, = action["sourceTransparent"] or [None]
    if not source:
        raise Unsupported("brush without alpha")
    name = source[""].removeprefix("DataSource").lower() + " as brush alpha"
    if source[""] == "DataSourceUniform":
        return Picture(np.full((1, 1), source["color"][0], np.float32))
    if source[""] == "DataSourceProcedural":
        name = source["procedural"]["urlToSbsRes"].split("?")[0].split("/")[-1]
        tweaks = {t["identifier"]: t["value"] for t in source["procedural"]["tweaks"]}
        if name in ALPHAS and tweaks.get("roundness", 1) == 1 and tuple(tweaks.get("size", (1, 1))) == (1, 1) and tweaks.get("shape", 5) == 5:
            if read and name == "shape" and tweaks["hardness"] == 1:  # with an edge of its own
                try:
                    return read(source)
                except NoImage:
                    pass
            return averaged(name, tweaks["hardness"])
        name = f"brush alpha {name}"
    if read is None:
        raise Unsupported(name)
    try:
        return read(source)
    except NoImage as error:
        raise Unsupported(name) from error


class Looks:
    """What a brush shows that changes from stamp to stamp.

    which: gives the look of each stamp from the seed of its stroke and its number in it. draw: gives what a look shows, as for a brush that has
    only this one.
    """

    def __init__(self, which, draw):
        self.which, self.draw, self.is_ready = which, draw, False

    def used(self, numbers):
        looks, at = np.unique(self.which(*numbers.T), return_inverse=True)
        with apart.used(len(looks)), ThreadPoolExecutor(THREADS) as pool:
            return list(pool.map(self.draw, looks.tolist())), at


class Picture:
    """The image of a brush alpha, from 0 to 1, with its smaller versions."""

    def __init__(self, image):
        if not np.size(image):
            raise ValueError("an image without pixels")
        self.levels = [np.ascontiguousarray(image, np.float32)[..., None]]
        while max(self.levels[-1].shape) > 1:
            last = self.levels[-1]
            self.levels.append(box_reduced(box_reduced(last, 0, max(last.shape[0] // 2, 1)), 1, max(last.shape[1] // 2, 1)))
        self.shapes = np.array([level.shape[:2] for level in self.levels], np.int32).T
        sizes = np.prod(self.shapes + 1, 0, dtype=np.int64)
        self.starts, self.squares, self.filled = np.cumsum(sizes[::-1])[::-1] - sizes, np.zeros(0, np.complex128), {}

    @cached_property
    def native(self):
        return spp_strokes.picture_of(self.levels)

    def squares_from(self, level):
        """The images from `level` to the smallest one, last one first, all in one array to read several at once. Each square between four texels
        is one item of four numbers, a + b x + c y + d x y: one place to read for a bilinear value."""
        if len(self.squares) <= self.starts[level]:
            parts = []
            for image in self.levels[:level - 1 if level else None:-1]:
                image = np.pad(image[..., 0], 1, "edge")
                right, under = np.diff(image, axis=1), np.diff(image, axis=0)
                parts.append(np.stack([image[:-1, :-1], right[:-1], under[:, :-1], np.diff(under, axis=1)], 2).ravel())
            self.squares = np.concatenate(parts).view(np.complex128)
        return self.squares

    def may_paint(self, across, up, steps):
        """Whether the image may be over 0 near each place, for pixels that move it by `steps` at most."""
        steps = steps * (max(self.levels[0].shape[:2]) / 2)
        usual = 1.5 * float(steps.mean()) if len(steps) else 1
        reach = 1.5 * usual + 2
        level = max(int(np.ceil(np.log2(reach / 4))), 0)
        around = int(np.ceil(reach / 2**level))  # cells, 4 at most
        if (level, around) not in self.filled:
            cells = self.levels[0][..., 0] > 0
            for axis in (0, 1):
                cells = np.logical_or.reduceat(cells, np.arange(0, cells.shape[axis], 1 << level), axis)
                size = cells.shape[axis]
                cells = np.pad(cells, [(around, around + 1) if i == axis else (0, 0) for i in (0, 1)])
                cells = np.logical_or.reduce([np.take(cells, np.arange(size + 1) + i, axis) for i in range(2 * around + 1)])
            self.filled[level, around] = cells
        cells = self.filled[level, around]
        height, width = self.levels[0].shape[:2]
        x, y = ((np.clip(at, -1, 1) * (size / 2) + size / 2).astype(np.int64) >> level for at, size in ((across, width), (-up, height)))
        return cells[y, x] | (steps > usual)

    def __call__(self, across, up, pixel):
        """The opacity at places of the square, both -1..1; pixel: how much (across, up) change from a pixel to the next, and down."""
        texels = np.sqrt(np.prod(self.levels[0].shape[:2])) / 2 * np.sqrt(np.abs(pixel[0][0] * pixel[1][1] - pixel[0][1] * pixel[1][0]))
        is_small = texels <= 1  # one sample is enough there
        if 0 < is_small.sum() < len(texels):
            total = np.empty(len(across), np.float32)
            for some in (np.nonzero(is_small)[0], np.nonzero(~is_small)[0]):
                total[some] = self(across[some], up[some], [[part[some] for part in parts] for parts in pixel])
            return total
        spread, level = np.clip(texels - 1, 0, 1), np.log2(np.maximum(texels / 3, 1))
        samples = [(x / 3, -y / 3, weight) for x, y, weight in SAMPLES] if texels.max(initial=0) > 1 else [(0, 0, 1)]
        lowest, fraction = np.floor(level).astype(np.int32), (level % 1).astype(np.float32)
        steps = []  # (rows, columns, first texel, share) of the two levels, one number each when it is the same for all
        for step in (0, 1) if fraction.any() else (0,):
            number = np.minimum(lowest + step, len(self.levels) - 1)
            number = number[0] if len(number) and (number == number[0]).all() else number
            rows, columns = self.shapes[:, number]
            steps.append((rows, columns, self.starts[number], fraction if step else 1 - fraction))
        squares = self.squares_from(lowest.min(initial=len(self.levels) - 1))
        total = np.zeros(len(across), np.float32)
        each = max(1, BLOCK // max(len(across), 1))  # samples at once, for small arrays
        for some in range(0, len(samples), each):
            x, y, weight = (np.float32(part)[:, None] for part in zip(*samples[some : some + each]))
            a, b = across[None], up[None]
            if len(samples) > 1:
                a, b = (place + (x * right + y * down) * spread for place, right, down in zip((across, up), *pixel))
            inside = ((np.abs(a) <= 1) & (np.abs(b) <= 1)) * weight
            a, b = (np.clip(a, -1, 1) + 1) / 2, (1 - np.clip(b, -1, 1)) / 2
            for rows, columns, start, share in steps:
                left, right = np.modf(np.float32(a * columns + 0.5))
                top, down = np.modf(np.float32(b * rows + 0.5))
                square = squares[down.astype(np.int64) * (columns + 1) + right.astype(np.int64) + start].view(np.float32).reshape(*a.shape, 4)
                square = np.moveaxis(square, 2, 0)
                total += ((square[0] + square[1] * left + (square[2] + square[3] * left) * top) * inside * share).sum(0)
        return total


@lru_cache(64)
def averaged(name, hardness):
    """alpha(r, texel, is_fine): the mean of the brush alpha over a square texel at r, both in radii of the brush."""
    side = (np.arange(8) + 0.5) / 8 - 0.5
    x, y = (part.ravel() for part in np.meshgrid(side, side))
    angle = (np.arange(4) + 0.5) / 4 * np.pi / 4
    x, y = np.concatenate([x * np.cos(a) - y * np.sin(a) for a in angle]), np.concatenate([x * np.sin(a) + y * np.cos(a) for a in angle])
    texels, radii = np.arange(65) / 64 * FINEST, np.arange(385) / 384 * (1 + FINEST)
    table = np.array([ALPHAS[name](np.hypot(radii[:, None] + x * t, y * t), hardness).mean(1) for t in texels], np.float32)
    across, down = np.float32(384 / (1 + FINEST)), np.float32(64 / FINEST)

    def alpha(r, texel, is_fine):
        if hardness < 0.9 and is_fine:
            return ALPHAS[name](r, hardness)
        r, texel = np.minimum(r * across, 383.999), np.minimum(texel * down, 63.999)
        i, j = r.astype(np.int64), texel.astype(np.int64)
        r, texel, at = r - i.astype(np.int32), texel - j.astype(np.int32), j * 385 + i
        a, b, c, d = (np.take(table, at + step) for step in (0, 1, 385, 386))
        return (a * (1 - r) + b * r) * (1 - texel) + (c * (1 - r) + d * r) * texel

    alpha.name, alpha.hardness, alpha.table = name, hardness, table
    return alpha


CAMERA, TANGENT_PLANAR, UV, TANGENT_WRAP, VIEW = 0, 1, 2, 3, 4  # what the brush faces: the eye, the surface, ..., the plane of the view
VIEWPORT, OBJECT, TEXTURE = 0, 1, 2


def check(action):
    brush = action["brush"]
    if brush[""] != "DataBrushStamp" or brush["stampsEmitter"][""] not in ("DataEmitterStroke", "DataEmitterStroke3D"):
        raise Unsupported("particle or ribbon")
    if is_curve := brush["stampsEmitter"][""] == "DataEmitterStroke3D":
        check_curves(action)
    if action["stampBlendingMode"] > 1 or brush["filtering"]:  # paintThrough and projSamplingWrap change nothing here
        raise Unsupported("brush option")
    if brush["alignment"] not in (CAMERA, TANGENT_PLANAR, UV, TANGENT_WRAP, VIEW):
        raise Unsupported(f"brush alignment {brush['alignment']}")
    if not is_curve and brush["alignment"] in (CAMERA, VIEW) and not all(not stroke["viewType"] or any(view_of(stroke)[:3, 3]) for stroke in action["strokes"]):
        raise Unsupported("brush that faces the camera of a view without perspective")


def check_curves(action):
    brush, strokes = action["brush"], action["strokes3D"]
    if brush["alignment"] not in (TANGENT_PLANAR, TANGENT_WRAP) or brush["brushSizeSpace"] != OBJECT or is_shaken(brush) or action["strokes"]:
        raise Unsupported("3D stroke option")
    for stroke in strokes:
        types = [key["type"] for key in stroke["points"]]
        ends = [key for key, kind in zip(stroke["points"], types) if kind % 4 < 2]
        varies = {key.get("size", key.get("pressure")) for key in ends} != {1.0}
        if not ends or any(kind % 4 > 1 for kind in types[::3]) or len(types) != 3 * len(ends) - 2 or varies and not brush["stampsEmitter"]["pressureSizeEnabled"] or stroke["duplicateCount"] > 1:
            raise Unsupported("3D stroke option")


def radius_of(action):
    """In units of the mesh, which fits in -1..1, or of the texture for a brush that is flat on it."""
    return action["brush"]["brushSize"] / 2


def is_shaken(brush):
    return any((brush["brushSizeJitter"], brush["flowJitter"], brush["stampsEmitter"]["positionJitter"], brush["stampsEmitter"]["rotationJitter"]))


def view_of(seen):
    return np.reshape(seen["viewMatrix"], (4, 4)) @ np.reshape(seen["projectionMatrix"], (4, 4))


def filled(action, surface):
    """[(color, pixels)] of the polygon fill tool; since Painter 12.2 the colors are in the sources of the action instead."""
    found = []
    for hit in action["hits"]:
        is_point, matrix = hit[""] == "DataDecalHitPunctual", None
        corners = np.array([hit["position"]] * 2 if is_point else [hit["position0"], hit["position1"]])
        if not is_point and (corners[0] == corners[1]).any():
            continue  # a rectangle without an area
        if hit["viewType"]:
            is_old = "projViewInvMatrix" in hit
            matrix = np.linalg.inv(np.reshape(hit["projViewInvMatrix"], (4, 4))) if is_old else view_of(hit)
        views, turn = [matrix], np.eye(4)
        for _ in range(hit["duplicateCount"]):
            turn = turn @ np.reshape(hit["duplicateMatrix"], (4, 4))
            views.append(turn if matrix is None else np.linalg.inv(turn) @ matrix)
        if matrix is None:
            # In the UV view everything under a point is filled, and what is at the other side is looked for from the surface
            faces = [surface.faces_in(corners, None)]
            points, normals = surface.at(faces[0], corners[0] if is_point else None)
            faces += [surface.below(points @ m[:3, :3] + m[3, :3], normals @ m[:3, :3], faces[0]) for m in views[1:]]
        elif is_point:
            faces = [surface.cast(corners[:1], m)[0] for m in views]
        else:
            faces = [surface.faces_in(corners, m) for m in views]
        faces = np.concatenate(faces)
        faces = surface.filled_from(faces[faces >= 0], hit["granularity"])
        color = hit.get("color")
        if found and np.array_equal(found[-1][0], color):  # thousands of clicks of one color are one fill
            found[-1][1].append(faces)
        else:
            found.append((color, [faces]))
    return [(color, surface.pixels_of(np.concatenate(parts))) for color, parts in found]


def column(items, name):
    """A field of all items: objects, or an array of structures when there are many."""
    return np.array(items[name] if isinstance(items, np.ndarray) else [item[name] for item in items], np.float64)


def pressure_of(stroke):
    """The pressure of the pen at each point, 1 for a mouse."""
    keys = stroke["pressure"]
    if not len(keys):
        return np.ones(len(stroke["points"]))
    return np.interp(*(column(items, name) for items, name in ((stroke["points"], "time"), (keys, "x"), (keys, "value"))))


def spacing_of(action):
    """(distance of the stamps, what is left of it where the pen does not press)"""
    emitter = action["brush"]["stampsEmitter"]
    return max(2 * radius_of(action) * emitter["spacing"], 1e-6), emitter["pressureSizeMinimum"] if emitter["pressureSizeEnabled"] else 1


def radii_of(action, pressure, unit=1):
    smallest = spacing_of(action)[1]
    return np.maximum(radius_of(action) * unit * (smallest + (1 - smallest) * pressure), 1e-9)


def copies_of(stroke):
    """[(view, or None for the UV view, and what mirrors its stamps)] of a stroke and of its symmetry."""
    if stroke["duplicateCount"] > 1:
        raise Unsupported("radial symmetry")
    matrix = view_of(stroke) if stroke["viewType"] else None
    copies = [(matrix, None)]
    if stroke["duplicateCount"]:
        mirror = np.reshape(stroke["duplicateMatrix"], (4, 4))
        # In the viewport the ray is mirrored, in the UV view the stamp
        copies.append((None, mirror) if matrix is None else (np.linalg.inv(mirror) @ matrix, None))
    return copies


def following(drawn, surface):
    """(which ones, what `Surface.follow` gives) for groups of [(action, stroke, number, copy, ...)] that have the same alignment, size space and symmetry."""
    groups = {}
    for i, (action, stroke, _, (matrix, mirror), *_) in enumerate(drawn):
        key = action["brush"]["alignment"], action["brush"]["brushSizeSpace"], matrix is None, mirror is not None and mirror.tobytes()
        groups.setdefault(key, []).append(i)
    # A few thousand points at once: for the threads and the memory
    parts = [group[part] for group in groups.values() for part in chunks([len(drawn[i][1]["points"]) + 32 for i in group], 1 << 13)]

    def follow(some):
        matrices = [drawn[i][3][0] for i in some]
        return some, *surface.follow([drawn[i][:3] for i in some], None if matrices[0] is None else np.array(matrices))

    return in_threads(follow, parts)


def mirrored_flat(surface, centre, mirror):
    """(which ones, centre, normal) of stamps that are flat on the texture, where the mirrored mesh has their place."""
    # shortcut: Painter leaves out some stamps of a mesh that is not symmetric, find its rule if such projects differ
    face, place, normal = surface.cast(centre[:, :2], None)
    hit = np.nonzero(face >= 0)[0]
    used, which = np.unique(face[hit], return_inverse=True)
    place = place[hit] @ mirror[:3, :3] + mirror[3, :3]
    return hit, np.column_stack([surface.uv_of(surface.mirrored(used, mirror)[which], place), np.zeros(len(hit))]), normal[hit]


def stamps_of(actions, surface):
    """(index of the action, centre, normal, pressure of the pen, size of a brush of 1, its axes, share of the flow, seed of the stroke and number in it) of all stamps, stroke by stroke."""
    drawn = []
    for index, action in enumerate(actions):
        if action[""] not in ("DataActionDecal", "DataActionSmudge"):
            drawn += [(action, stroke, number, copy, index) for stroke in action["strokes"] for number, copy in enumerate(copies_of(stroke)) if stroke.get("copy", number) == number]
    found = []
    for index, action in enumerate(actions):
        for stroke in action.get("strokes3D", ()):
            for mirror in [None, np.reshape(stroke["duplicateMatrix"], (4, 4))][: 1 + stroke["duplicateCount"]]:
                _, *parts = surface.follow_curve(action, stroke, mirror)
                *parts, number = parts
                found.append((np.full(len(parts[0]), len(drawn) + index), *parts, np.stack([np.zeros_like(number), number], 1)))
    for some, stroke, centre, normal, press, unit, axes, flow, number in following(drawn, surface):
        mirror, alignment = drawn[some[0]][3][1], drawn[some[0]][0]["brush"]["alignment"]
        if mirror is not None and alignment == UV:  # it is the place of the mesh that is mirrored
            hit, centre, normal = mirrored_flat(surface, centre, mirror)
            stroke, press, unit, axes, flow, number = (part[hit] for part in (stroke, press, unit, axes, flow, number))
        elif mirror is not None:
            centre, normal, axes = centre @ mirror[:3, :3] + mirror[3, :3], normal @ mirror[:3, :3], axes @ mirror[:3, :3]
        seeds = np.array([seed_of(drawn[i][1], drawn[i][2]) for i in some], np.int64)
        found.append((np.array(some)[stroke], centre, normal, press, unit, axes, flow, np.stack([seeds[stroke], number], 1)))
    if not found:
        return np.zeros(0, int), *(np.zeros(shape) for shape in ((0, 3), (0, 3), 0, 0, (0, 2, 3), 0, (0, 2)))
    which, *columns = (np.concatenate(part) for part in zip(*found))
    order = np.argsort(which, kind="stable")
    return np.array([one[4] for one in drawn] + list(range(len(actions))))[which[order]], *(part[order] for part in columns)


def measures_of(action, alpha, pressure, unit, shares, surface):
    """(radius, flow, how far it goes) of each stamp."""
    brush, emitter = action["brush"], action["brush"]["stampsEmitter"]
    flow = emitter["pressureFlowMinimum"] if emitter["pressureFlowEnabled"] else 1
    radii = radii_of(action, pressure, unit).astype(np.float32)
    flows = (brush["flow"] * (flow + (1 - flow) * pressure) * shares).astype(np.float32)
    widest = (2**0.5 if isinstance(alpha, (Picture, Looks)) else 1.01) * (3 if brush["alignment"] == VIEW else 1)
    return radii, flows, radii * widest + 0.75 * np.minimum(surface.largest_texel, FINEST * radii)


def looks_of(look, numbers):
    """(what the stamps of a brush show, which one each has or None): `look` is the same for all, or Looks."""
    return look.used(numbers) if isinstance(look, Looks) else ([look], None)


def alike(source):
    """What two sources have in common when they show the same."""
    return re.sub(r"'uid': \d+", "", repr(source))


def draw_ahead(source, look, sources, index, numbers):
    """Draw what all the strokes with the same brush show at once: a stroke alone often has too few stamps to share between processes."""
    if isinstance(look, Looks) and not look.is_ready:
        same = [i for i, other in enumerate(sources) if other and alike(other) == alike(source)]
        look.used(numbers[np.isin(index, same)])
        look.is_ready = True


def native_brush(action, alpha, centres, normals, pressure, unit, axes, shares, numbers, surface, colors=()):
    """A brush and its stamps for strokes.c."""
    radii, flows, reach = measures_of(action, alpha, pressure, unit, shares, surface)
    limit = np.cos(np.pi * action["brush"]["cullingAngle"])
    alpha, alpha_at = looks_of(alpha, numbers) if isinstance(alpha, (Picture, Looks)) else (alpha, None)
    colors, colors_at = looks_of(colors, numbers) if colors else ((), None)
    made = spp_strokes.brush_of(action["brush"]["alignment"], action["brush"]["cullingEnabled"], limit, alpha, centres, normals, axes, radii, flows, reach, colors, alpha_at, colors_at)
    if action.get("sourceStencil"):
        made.hold(stencil=stencil_on(action, surface, spp_strokes.parts_near(surface.native_mesh, made)))
    return made


def one_by_one(actions, read):
    """The actions, with those that have a stencil cut into their strokes and the copies of these: each shows it from its own view."""
    found = []
    for action in actions:
        if not action.get("sourceStencil"):
            found.append(action)
            continue
        picture = read(action["sourceStencil"])
        found += [{**action, "stencil": picture, "strokes": [{**stroke, "copy": number}]} for stroke in action["strokes"] for number in range(len(copies_of(stroke)))]
    return found


def stencil_on(action, surface, starts):
    """What the stencil of an action, that has one stroke, leaves of its stamps on the texels of some parts: an image held before the view."""
    stroke, = action["strokes"]
    matrix, _ = copies_of(stroke)[stroke["copy"]]
    held = np.reshape(action["projMatrix"], (3, 3))[:, :2].astype(float)  # from -1..1 in the view to 0..1 in the image
    levels, found = action["stencil"].levels, np.zeros(len(surface.points), np.float32)
    size = max(levels[0].shape[:2]) * np.linalg.norm(matrix[:3, 0]) * np.linalg.norm(held[0])

    def show(start):
        part = np.s_[start : start + spp_strokes.PART]
        seen = np.column_stack([surface.points[part], np.ones(len(surface.points[part]))]) @ matrix
        depth = np.maximum(seen[:, 3], 1e-9)
        x, y = (seen[:, :2] / depth[:, None] @ held[:2] + held[2]).T
        level = np.clip(np.log2(np.maximum(surface.texel_size[part] if np.ndim(surface.texel_size) else surface.texel_size, 1e-30) * size / depth / 2), 0, len(levels) - 1)  # Painter shows it sharper than its texels would
        shown = (x >= 0) & (x <= 1) & (y >= 0) & (y <= 1) & (seen[:, 3] > 0)
        for i in range(int(level[shown].min(initial=0)), int(level[shown].max(initial=0)) + 2):
            some = np.flatnonzero(shown & (np.abs(level - i) < 1))
            if len(some):
                found[part][some] += (1 - np.abs(level[some] - i)) * bilinear(levels[i], x[some], 1 - y[some], (False, False))[:, 0]

    in_threads(show, starts)
    return found


def coverage(action, centres, normals, pressure, unit, axes, shares, numbers, surface, found=None, read=None, active=None, colors=()):
    """(first pixel, opacity of consecutive pixels) painted by one action, before its own opacity.

    found: a list that gets the (stamp, texel, opacity) of what each stamp covers instead, in the tiles of the texture that are `active`,
    and what the pictures in `colors` show there.
    """
    brush, alpha = action["brush"], brush_alpha(action, read)
    radii, flows, reach = measures_of(action, alpha, pressure, unit, shares, surface)
    if brush["alignment"] == UV:
        return flat_coverage(action, alpha, centres, radii, flows, axes, surface, numbers)
    if spp_strokes.library:
        native = native_brush(action, alpha, centres, normals, pressure, unit, axes, shares, numbers, surface, colors)
        first, opacity, values, places = spp_strokes.painted(surface, native, bool(action["stampBlendingMode"]), in_threads)
        return (first, opacity, values, places) if colors else (first, opacity, places)
    if isinstance(alpha, Looks):
        raise Unsupported("brush that changes from stamp to stamp")  # shortcut: only strokes.c does it, build it to lift this
    limit = np.cos(np.pi * brush["cullingAngle"])
    centres32, normals32 = centres.astype(np.float32), normals.astype(np.float32)
    is_image = isinstance(alpha, Picture)
    has_axes = is_image or colors or brush["alignment"] == VIEW
    axes = axes.astype(np.float32).swapaxes(0, 1)
    farthest = (reach / radii) ** 2

    def measured(stamp, first, count):
        stamp, texel = counted(stamp, count, 0), counted(first, count, 1)
        if found is None:
            some = np.nonzero(np.take(total, np.take(surface.texel_pixel, texel)) > HIDDEN)[0]
        else:
            some = np.nonzero(active[surface.tiles[1][texel]])[0]
        if len(some) < len(texel):
            stamp, texel = stamp[some], texel[some]
        return seen(stamp, texel, np.take(surface.points, texel, 0), surface.normals, surface.texel, texel)

    def seen(stamp, texel, points, normals, sizes, at):
        """at: where the normal and the size of each texel are in `normals` and `sizes`."""
        who = lone(stamp)
        d = (points - np.take(centres32, who, 0)) / np.take(radii, who)[:, None]
        square = np.einsum("ij,ij->i", d, d)
        near = np.nonzero(square < np.take(farthest, who))[0]
        stamp, texel, at, square = stamp[near], texel[near], at[near], square[near]
        who = lone(stamp)
        facing = dotted(np.take(normals, at, 0), np.take(normals32, who, 0))
        if brush["cullingEnabled"]:  # the other side of the mesh
            some = np.nonzero(facing > limit - 0.25)[0]
            near, stamp, texel, at, square, facing = (part[some] for part in (near, stamp, texel, at, square, facing))
            who = lone(stamp)
        d = np.take(d, near, 0)
        height = np.abs(dotted(d, np.take(normals32, who, 0)))
        across = np.sqrt(np.maximum(square - height * height, 0))
        # Exact where the axes of the texels follow the tilt, close elsewhere
        width = sizes[at] / np.take(radii, who) * (1 + np.abs(facing)) / 2
        if has_axes:
            across = np.stack([dotted(d, np.take(axis, who, 0)) for axis in axes])
        return stamp, texel, facing, height, across, width

    def opacity_of(stamp, texel, facing, height, across, width, is_fine, found=found):
        if is_image:  # which takes the longest: only what the stamp covers
            some = np.nonzero((np.abs(across) < 1 + 2 * width).all(0) & (height - width < 1))[0]
            stamp, texel, facing, height, width, across = (part[some] for part in (stamp, texel, facing, height, width, across.T))
            across = across.T
        height = np.maximum(height - (width if brush["alignment"] in (TANGENT_PLANAR, TANGENT_WRAP) else width / 2), 0)
        is_wrapped = brush["alignment"] == TANGENT_WRAP
        wider = 1 / np.maximum(1 - 0.9 * height * height, 1e-3) if is_wrapped else 1
        if is_image or colors:
            across = across * wider
            if is_image:
                some = np.nonzero(alpha.may_paint(*across, surface.longest_step[surface.texel_face[texel]] / np.take(radii, lone(stamp)) * wider))[0]
                stamp, texel, facing, height = (part[some] for part in (stamp, texel, facing, height))
                across, wider = np.take(across, some, 1), wider[some] if is_wrapped else 1
            who = lone(stamp)
            steps = np.take(surface.steps, surface.texel_face[texel], 0) / np.take(radii, who)[:, None, None]
            steps = [[dotted(steps[:, i], np.take(axis, who, 0)) * wider for axis in axes] for i in (0, 1)]
            opacity = alpha(*across, steps) if is_image else alpha(np.hypot(*across), width, is_fine)
        else:
            across = np.hypot(*across) if has_axes else across
            opacity = alpha(across * wider, width, is_fine)
        opacity = opacity * (smoothstep((1 - height) * 5) if is_wrapped else np.maximum(1 - height, 0))
        if brush["cullingEnabled"]:
            opacity = opacity * smoothstep(0.5 + 2 * (facing - limit))
        opacity = opacity * np.take(flows, lone(stamp))
        used = np.nonzero(opacity > 1e-6)[0]
        if found is not None:
            places = [across[:, used], [[part[used] for part in parts] for parts in steps]] if colors else []
            found.append((stamp[used], texel[used], opacity[used], *(color(*places[0], places[1]) for color in colors)))
            return texel[:0], opacity[:0]
        with np.errstate(divide="ignore"):
            return surface.texel_pixel[texel[used]], np.log1p(-np.minimum(opacity[used], 1))

    first, last, total = len(surface.pixels), 0, np.zeros(len(surface.pixels) if found is None else 0)
    def runs_left():
        """What texels_near gives, without the texels the stamps before already hide: spread stamps come first, those between them after."""
        if found is not None or action["stampBlendingMode"] or np.square(reach / surface.texel_size).sum() < CHUNK:
            yield from surface.texels_near(centres, reach)
            return
        for start, step in ((0, 16), (8, 16), (4, 8), (2, 4), (1, 2)):
            left = np.append(0, np.cumsum(total[surface.texel_pixel] > HIDDEN, dtype=np.int32))
            for stamp, texel, count in surface.texels_near(centres[start::step], reach[start::step]):
                some = np.flatnonzero(left[texel + count] > left[texel])
                yield start + step * stamp[some], texel[some], count[some]

    def together(stamps):
        """Adds to `found` what stamps close to each other cover, from one list of the texels around them all."""
        middle, normal = centres[stamps].mean(0), normals32[stamps].mean(0)
        far = (np.linalg.norm(centres[stamps] - middle, axis=1) + reach[stamps]).max()
        tilt = np.linalg.norm(normals32[stamps] - normal, axis=1).max()
        parts = {stamp: [] for stamp in range(stamps.start, stamps.stop)}
        for _, first, count in surface.texels_near(middle[None], np.array([far])):
            for block in chunks(count, BLOCK):
                texel = counted(first[block], count[block], 1)
                texel = texel[active[surface.tiles[1][texel]]]
                points = np.take(surface.points, texel, 0)
                away = points - middle.astype(np.float32)
                some = np.nonzero(np.einsum("ij,ij->i", away, away) < far * far * 1.0001)[0]
                if brush["cullingEnabled"]:
                    some = some[np.take(surface.normals, texel[some], 0) @ normal > limit - 0.26 - tilt]
                texel, points = texel[some], np.take(points, some, 0)
                normals, sizes, at = np.take(surface.normals, texel, 0), surface.texel[texel], np.arange(len(texel))
                if not len(texel):
                    continue
                each = max(1, BLOCK // len(texel))  # stamps at once, if they are small
                for low in range(stamps.start, stamps.stop, each):
                    several = np.arange(low, min(low + each, stamps.stop))
                    if len(several) == 1:
                        block = seen(np.broadcast_to(low, len(texel)), texel, points, normals, sizes, at)
                    else:
                        block = seen(np.repeat(several, len(texel)), *(np.tile(part, (len(several),) + (1,) * (part.ndim - 1)) for part in (texel, points)), normals, sizes, np.tile(at, len(several)))
                    opacity_of(*block, (block[-1] < 0.02).all(), parts[low])
        for part in parts.values():
            found.extend(part)

    if found is not None and np.square(reach / surface.texel_size).sum() > LARGE / 8 * len(centres):
        start = 0
        while start < len(centres):
            is_near = np.linalg.norm(centres[start : start + 16] - centres[start], axis=1) < radii[start] / 2
            end = start + int(is_near.argmin() or len(is_near))
            together(slice(start, end))
            start = end
        return
    each = in_threads if found is None else lambda function, items: list(map(function, items))  # smudges have their own threads
    for runs in runs_left():
        if not len(runs[0]):
            continue
        blocks = each(lambda block: measured(*(part[block] for part in runs)), chunks(runs[2], 2 * BLOCK) if is_image else by_stamp(runs[0], runs[2], BLOCK))
        is_fine = all((width < 0.02).all() for *_, width in blocks)
        if is_image:  # threads that work on small arrays wait for each other
            blocks = [blocks[part] for part in chunks([len(block[0]) for block in blocks], BLOCK)]
            blocks = [part[0] if len(part) == 1 else [np.concatenate(values, -1) for values in zip(*part)] for part in blocks]
        pixel, opacity = (np.concatenate(part) for part in zip(*each(lambda block: opacity_of(*block, is_fine), blocks)))
        if len(pixel):
            start = pixel.min()
            values = combined(action, pixel - start, opacity)
            mine = slice(start, start + len(values))
            total[mine] = np.minimum(total[mine], values) if action["stampBlendingMode"] else total[mine] + values
            first, last = min(first, start), max(last, start + len(values))
    return (first, -np.expm1(total[first:last])) if last else (0, np.zeros(0))


def painted(action, stamps, surface, colors, read):
    """(first pixel, opacity of consecutive pixels, their colors times it) of one action whose brush has the pictures of `colors`, one for each
    component and one for the opacity or None: as `coverage`, but what a stamp leaves depends on those that come after it."""
    if spp_strokes.library:
        return coverage(action, *stamps, surface, read=read, colors=colors)
    if isinstance(colors, Looks):
        raise Unsupported("brush that changes from stamp to stamp")
    *colors, clear = colors
    radii, active = radii_of(action, *stamps[2:4]), np.ones(surface.tiles[1].max(initial=0) + 1, bool)
    each, through = np.pi * (radii / surface.texel_size) ** 2 + 1, np.ones(len(surface.pixels))
    values = np.zeros((len(surface.pixels), len(colors)))
    for some in chunks(each):
        found = []
        coverage(action, *(part[some] for part in stamps), surface, found, read, active, colors + [clear] * (clear is not None))
        stamp, texel, opacity, *shades = (np.concatenate(part) for part in zip(*found)) if found else ((),) * 3
        if not len(stamp):
            continue
        if clear is not None:
            opacity = opacity * shades.pop()
        order = np.lexsort((stamp, surface.texel_pixel[texel]))
        pixel, shades = surface.texel_pixel[texel[order]], np.stack(shades, 1)[order]
        kept = np.log1p(-np.minimum(opacity[order].astype(np.float64), 1 - 1e-9))
        total = np.cumsum(kept)
        last = np.append(np.flatnonzero(np.diff(pixel)), len(pixel) - 1) 
        ends = np.repeat(total[last], np.diff(last, prepend=-1))
        weight = -np.expm1(kept) * np.exp(ends - total)
        own = pixel[last]
        left = np.exp(np.diff(total[last], prepend=0))
        values[own] = values[own] * left[:, None] + np.stack([np.add.reduceat(weight * shade, np.append(0, last[:-1] + 1)) for shade in shades.T], 1)
        through[own] *= left
    used = np.flatnonzero(through < 1)
    if not len(used):
        return 0, np.zeros(0), np.zeros((0, len(colors)))
    mine = slice(used[0], used[-1] + 1)
    return used[0], 1 - through[mine], values[mine]


def covered(action, surface, active, centre, normal, pressure, unit, axis, share, read):
    """What each stamp of a smudge covers in the `active` tiles: (texels, their pixels, their places along its axes in radii, opacity)."""
    found = []
    coverage(action, centre, normal, pressure, unit, axis, share, None, surface, found, read, active)
    stamp, texel, opacity = (np.concatenate(values) for values in zip(*found)) if found else (np.zeros(0, int), np.zeros(0, int), np.zeros(0, np.float32))
    key = stamp * len(surface.points) + texel  # always in the same order, whatever stamps are measured together
    if (np.diff(key) < 0).any():
        order = np.argsort(key, kind="stable")
        stamp, texel, opacity = stamp[order], texel[order], opacity[order]
    start = np.searchsorted(stamp, np.arange(len(centre) + 1))
    own, radius = surface.texel_pixel[texel].astype(np.int64), radii_of(action, pressure, unit)
    parts = []
    for i, part in enumerate(map(slice, start, start[1:])):
        offset = np.take(surface.points, texel[part], 0) - centre[i].astype(np.float32)
        parts.append((texel[part], own[part], offset @ (np.float64(axis[i]).T / radius[i]).astype(np.float32), opacity[part]))
    return parts


def drag(surface, centre, normal, radius, axes, cells, size, before, after):
    """How a stamp changes the image: its pixels, the four pixels each gets a value from and their weights, how much is left of its own.

    centre...: of the stamp before. size: how many cells the stamp has on a side, `cells` the one before. before, after: what they cover.
    """
    texel, own, place, opacity = after

    def spot(place, size):
        """Numbers below side * side of the places of a stamp, in squares of a quarter of its cells: they go from -3 to 3."""
        x, y = np.floor((place + 1) / 8 * np.float32(size)).astype(np.int32).T + side // 3
        return y * side + x

    half, cell = cells / 2, 2 * radius / cells
    shift = (np.floor((place + 1) * np.float32(half)) + np.float32(0.5 - half)) * np.float32(cell)
    position, blur = surface.seen_along(surface.texel_face[texel], normal, centre, np.float64(axes), cell, shift)
    first = np.floor(position + np.float32(0.5))
    (fx, fy), limit = smoothstep((position - first) / blur + 0.5), np.array(surface.size[::-1])[:, None] - 1
    x, y = np.clip(first, 1, limit).astype(np.int32) - 1
    pixels = y * surface.size[1] + x
    pixels = [surface.rank[pixels + step] for step in (0, 1, surface.size[1], surface.size[1] + 1)]
    weights = [(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy]
    if min(part.min() for part in pixels) < 0:
        weights = [weight * (part >= 0) for weight, part in zip(weights, pixels)]
        total = sum(weights)
        # Beyond the edge of a UV island, what the stamp before covered at the same place
        lost = np.nonzero(total < 0.5)[0]
        if len(lost):
            side = 3 * (max(cells, size) // 4 + 2)
            known = np.full(side * side, -1, np.int32)
            known[spot(before[2], cells)[::-1]] = before[1][::-1]  # the first of each square stays
            source = known[spot(place[lost], size)]
            source = np.where(source < 0, own[lost], source)
            for weight, part in zip(weights, pixels):
                weight[lost], part[lost] = 0.25, source
            total[lost] = 1
        weights = [weight / total for weight in weights]
    return own, [part.astype(np.int64) for part in pixels], [weight * opacity for weight in weights], 1 - opacity


def uneven(surface, image):
    """(tiles of the texture that a smudge can change, a pixel of each tile): the others are all of one color, as those around them."""
    tile, _, shape, is_edge = surface.tiles
    first = np.zeros(is_edge.size, int)
    first[tile] = np.arange(len(tile))
    sample = image[first]
    busy = is_edge.copy()
    busy.reshape(-1)[tile[(np.abs(image - sample[tile]) > STILL).any(1)]] = True
    grid = sample.reshape(*shape, -1)
    for here, there in ((np.s_[1:], np.s_[:-1]), (np.s_[:, 1:], np.s_[:, :-1])):
        differs = (np.abs(grid[here] - grid[there]) > STILL).any(2)
        busy[here] |= differs
        busy[there] |= differs
    return busy, sample


def spread(tiles, reach):
    """The tiles and those up to `reach` tiles from them."""
    for _ in range(2):
        total = np.cumsum(np.pad(tiles, ((reach + 1, reach), (0, 0))), 0, dtype=np.int32)
        tiles = (total[2 * reach + 1 :] > total[: -2 * reach - 1]).T
    return tiles


def followed(actions, surface):
    """The strokes of each smudge that touch the mesh: (columns of the stamps as `coverage` takes them, radius, cells on a side, how far one is from
    the one before in pixels, radius in pixels)."""
    drawn = [(action, stroke, number, copy) for action in actions for stroke in action["strokes"] for number, copy in enumerate(copies_of(stroke))]
    found = [None] * len(drawn)
    for some, owner, *columns, _ in following(drawn, surface):
        order, mirror = np.argsort(owner, kind="stable"), drawn[some[0]][3][1]
        centres, normals, pressure, unit, axes, shares = (part[order] for part in columns)
        if mirror is not None and drawn[some[0]][0]["brush"]["alignment"] == UV:
            hit, centres, normals = mirrored_flat(surface, centres, mirror)
            order, pressure, unit, axes, shares = (part[hit] for part in (order, pressure, unit, axes, shares))
        elif mirror is not None:
            centres, normals, axes = centres @ mirror[:3, :3] + mirror[3, :3], normals @ mirror[:3, :3], axes @ mirror[:3, :3]
        start = np.searchsorted(owner[order], np.arange(len(some) + 1))
        for index, part in zip(some, map(slice, start, start[1:])):
            radii = radii_of(drawn[index][0], pressure[part], unit[part])
            found[index] = [values[part] for values in (centres, normals, pressure, unit, axes, shares)], radii
    strokes, sizes = {id(action): [] for action in actions}, [None] * len(found)
    for is_flat in (False, True):
        some = [i for i, (_, radii) in enumerate(found) if len(radii) and (drawn[i][0]["brush"]["alignment"] == UV) == is_flat]
        if some:
            place = surface.flat if is_flat else surface
            closest = place.closest(np.concatenate([found[i][0][0] for i in some]), np.concatenate([found[i][1] for i in some]))
            for i, size in zip(some, np.split(place.texel[closest], np.cumsum([len(found[i][1]) for i in some])[:-1])):
                sizes[i] = size
    for (action, *_), (columns, radii), size in zip(drawn, found, sizes):
        if len(radii):
            steps = np.append(0, np.linalg.norm(np.diff(columns[0], axis=0), axis=1) / size[1:])
            cells = 2 ** np.clip(np.ceil(np.log2(3 * radii / size)), 3, 12).astype(int)
            strokes[id(action)].append((columns, radii, cells, steps, radii / size))
    return list(strokes.values())


def native_moves(action, surface, read, strokes, image, is_touched, told):
    """Does the stamps of a smudge to an image: prepared a few at once, which takes the time, then applied in order."""
    alpha, waiting, held = brush_alpha(action, read), deque(), 0
    with ThreadPoolExecutor(THREADS) as pool:
        try:
            for index, (columns, radii, cells, _, _) in enumerate(strokes):
                (centres, normals, *_, axes, _), pairs = columns, 4 * np.square(radii / surface.texel_size) + LARGE / 16
                brush, stamps = native_brush(action, alpha, *columns, None, surface), spp_strokes.stamps_of(centres, normals, axes, radii, cells)
                each = np.minimum(pairs[1:], len(surface.points))
                # The graphics card is faster with more at once, as long as `told` hears of it now and then
                parts = list(chunks(each, np.clip(each.sum() / 16, 2 * BLOCK, 16 * BLOCK) if spp_gpu.card(spp_strokes.library) else 2 * BLOCK))  # the first one has nothing to show
                for some in parts + [None] * (index == len(strokes) - 1):
                    size = pairs[1:][some].sum() if some else CHUNK
                    while waiting and (held + size > CHUNK or len(waiting) > 4 * THREADS):
                        part, count, done, less = waiting.popleft()
                        spp_strokes.apply(surface, part.result(), count, image, is_touched)
                        told(done)
                        held -= less
                    if some:
                        waiting.append((pool.submit(spp_strokes.prepared, surface, brush, stamps, some.start + 1, some.stop + 1), some.stop - some.start, (index + (some.stop + 1) / len(radii)) / len(strokes), size))
                        held += size
        finally:
            for part, *_ in waiting:  # when the conversion is cancelled
                spp_strokes.forget(part.result())


def smudge(action, surface, image, before, tiles, strokes, read=None, told=lambda share: None):
    """Drag the image (one row of values per pixel of the surface) along the strokes. `before` is a copy of it, kept the same, and `tiles` what
    `uneven` gives for it, kept up to date, which strokes.c does not need. `strokes`: see `followed`.

    Through its alpha, each stamp shows what the one before it covered. Painter keeps that in a square of 1.5 to 3 cells per
    texel, read back without interpolation: this is followed cell by cell, as hundreds of stamps add up the smallest shift. `told` hears what
    share of the strokes is done.
    """
    if min(surface.size) < 2:  # four pixels are read at once
        raise Unsupported("smudge on a texture of one pixel")
    is_touched = np.zeros(len(image), bool)
    if spp_strokes.library:
        native_moves(action, surface, read, strokes, image, is_touched.view(np.uint8), told)
        touched = np.flatnonzero(is_touched)
        before[touched] += (image[touched] - before[touched]) * action["opacity"]
        image[touched] = before[touched]
        return
    (busy, sample), tile = tiles, surface.tiles[0]
    pairs, samples = image.view(np.complex128).T, sample.view(np.complex128).T  # two values at once, four times faster than rows of an array
    low, high = len(image), 0

    def moves():
        """The parts of the strokes, a few at once: they are prepared from the tiles that can change before the last of them."""
        with ThreadPoolExecutor(THREADS) as pool:
            for index, (columns, radii, cells, steps, wide) in enumerate(strokes):
                (centres, normals, *_, axes, _), before = columns, None
                pairs_of = np.pi * (radii / surface.texel_size) ** 2 + 1
                # A few stamps at once: what can change goes as far as they do
                for some in chunks(np.minimum(steps * SHARE / np.maximum(wide, SHARE * TILE), 1 / AT_ONCE), 1):
                    reach = int(min(1.5 * steps[some].sum() / TILE, max(busy.shape))) + 2
                    active = spread(busy, reach).reshape(-1)
                    parts = [slice(some.start + part.start, some.start + part.stop) for part in chunks(pairs_of[some], max(pairs_of[some].sum() / THREADS, BLOCK))]
                    each = pool.map if len(parts) > 1 else map
                    covers = [before, *itertools.chain.from_iterable(each(lambda part: covered(action, surface, active, *(values[part] for values in columns), read), parts))]
                    stamps = [i for i in range(max(some.start, 1), some.stop) if len(covers[i - some.start + 1][0])]
                    yield from list(each(lambda i: drag(surface, centres[i - 1], normals[i - 1], radii[i - 1], axes[i - 1], cells[i - 1], cells[i],
                                                        *covers[i - some.start : i - some.start + 2]), stamps))
                    before = covers[-1]
                    told((index + some.stop / len(radii)) / len(strokes))

    # shortcut: about 8 million texels a second, do it on the GPU if smudges are slow
    for own, pixels, weights, left in moves():
        calm = np.nonzero(~busy.reshape(-1)[tile[own]])[0]
        for pair, still in zip(pairs, samples):
            dragged = pair[own] * left
            for part, weight in zip(pixels, weights):
                dragged += pair[part] * weight
            pair[own] = dragged
            if len(calm):
                at = tile[own[calm]]
                busy.reshape(-1)[at[np.abs(dragged[calm] - still[at]) > STILL]] = True
        is_touched[own] = True
        low, high = min(low, own.min()), max(high, own.max() + 1)
    touched = low + np.flatnonzero(is_touched[low:high])
    before[touched] += (image[touched] - before[touched]) * action["opacity"]
    image[touched] = before[touched]


def clone(action, surface, stamps, state, read):
    """Paint each stroke of a clone tool with what the image has beside it: as far as `cloneTranslation` in the view of the stroke."""
    seeds = stamps[-1][:, 0]
    texel_of = np.zeros(len(surface.pixels), np.int64)
    texel_of[surface.texel_pixel[::-1]] = np.arange(len(surface.texel_pixel))[::-1]
    for stroke in action["strokes"]:
        for number, (matrix, mirror) in enumerate(copies_of(stroke)):
            if mirror is not None:
                raise Unsupported("clone tool with a symmetry in the texture")
            mine = seeds == seed_of(stroke, number)
            if not mine.any():
                continue
            first, opacity, *_ = coverage(action, *(part[mine] for part in stamps), surface, read=read)
            touched = np.flatnonzero(opacity > 0)
            pixels, weights = beside(surface, texel_of[first + touched], matrix, stroke["cloneTranslation"])
            shown = weights.sum(1) > 0
            touched, pixels, weights, share = first + touched[shown], pixels[shown], weights[shown], opacity[touched[shown]] * action["opacity"]
            for channel, (values, alpha) in state.items():
                for image in (values, alpha[:, None]):
                    image[touched] += ((image[pixels] * weights[..., None]).sum(1) - image[touched]) * share[:, None]


def beside(surface, texels, matrix, shift):
    """(pixels, their weights) of the four around what a view, or the texture, shows at `shift` from texels; without weight where there is nothing."""
    if matrix is None:
        places = surface.uv_of(surface.texel_face[texels], surface.points[texels])
    else:
        seen = np.column_stack([surface.points[texels], np.ones(len(texels))]) @ matrix
        places = seen[:, :2] / seen[:, 3:] / 2 + 0.5
    face, position, _ = surface.cast(places + shift, matrix)
    hit = face >= 0
    uv = np.full((len(texels), 2), np.nan)
    uv[hit] = surface.uv_of(face[hit], position[hit])
    (height, width), (left, top, columns, rows) = surface.size, surface.grid
    x, y = (uv[:, 0] - left) / columns * width - 0.5, (top + 1 - uv[:, 1]) / rows * height - 0.5
    x, y = np.where(hit, x, 0), np.where(hit, y, 0)
    a, b = np.floor(x).astype(int), np.floor(y).astype(int)
    pixels, weights = [], []
    for down in (0, 1):
        for right in (0, 1):
            pixel = surface.rank[np.clip(b + down, 0, height - 1) * width + np.clip(a + right, 0, width - 1)]
            weights.append(np.abs(1 - right - (x - a)) * np.abs(1 - down - (y - b)) * hit * (pixel >= 0))
            pixels.append(np.maximum(pixel, 0))
    pixels, weights = np.stack(pixels, 1), np.stack(weights, 1)
    return pixels, weights / np.maximum(weights.sum(1, keepdims=True), 1e-9) * (weights.sum(1, keepdims=True) > 1e-6)


def covered_by_images(action, pressure, unit, surface, read):
    """How many pixels the stamps of an action cover when its alpha is an image, which take long to read; about."""
    if not len(unit):
        return 0
    count = isinstance(brush_alpha(action, read), (Picture, Looks)) + 3 * any(source[""] != "DataSourceUniform" for source in action.get("sourceColor", ()))
    if not count:
        return 0
    size = np.sqrt(surface.grid[2] * surface.grid[3] / (surface.size[0] * surface.size[1])) if action["brush"]["alignment"] == UV else surface.texel_size
    return np.minimum(4 * (radii_of(action, pressure, unit) / size) ** 2, len(surface.pixels)).sum() * count


def combined(action, pixel, values, size=0):
    """The stamps of each pixel (log of what they let through): one over the other, or only the strongest."""
    if not action["stampBlendingMode"]:
        return np.bincount(pixel, values, size)
    total = np.zeros(max(size, pixel.max(initial=-1) + 1))
    np.minimum.at(total, pixel, values)
    return total


def flat_coverage(action, alpha, centres, radii, flows, axes, surface, numbers=None):
    """What `coverage` gives for a brush that is flat on the texture."""
    is_image = isinstance(alpha, (Picture, Looks))
    height, width = surface.size
    if surface.grid != (0, 0, 1, 1):  # tile by tile: one is as wide as the texture of other projects
        left, highest, columns, rows = surface.grid
        height, width, total, rank = height // rows, width // columns, None, surface.rank.reshape(surface.size)
        far = 1.5 * radii + 1 / min(height, width)
        for row, column in np.ndindex(rows, columns):
            place = centres - (left + column, highest - row, 0)
            near = np.flatnonzero(((place[:, :2] > -far[:, None]) & (place[:, :2] < 1 + far[:, None])).all(1))
            ranks = np.ascontiguousarray(rank[row * height : (row + 1) * height, column * width : (column + 1) * width]).ravel()
            if len(near) and (ranks >= 0).any():
                tile = SimpleNamespace(size=(height, width), grid=(0, 0, 1, 1), rank=ranks, pixels=surface.pixels)
                found = flat_coverage(action, alpha, *(part[near] for part in (place, radii, flows, axes)), tile, None if numbers is None else numbers[near])[1]
                total = found if total is None else total + found  # a pixel is in one tile
        return 0, np.zeros(len(surface.pixels)) if total is None else total
    texel = 1 / np.sqrt(height * width)
    reach = radii * (2**0.5 if is_image else 1.01) + 0.75 * np.minimum(texel, FINEST * radii)
    middle, half = np.stack([centres[:, 0] * width, (1 - centres[:, 1]) * height], 1) - 0.5, reach[:, None] * (width, height)
    low = np.maximum(np.ceil(middle - half), 0).astype(int)
    side = np.maximum(np.minimum(np.floor(middle + half).astype(int), (width - 1, height - 1)) - low + 1, 0)
    if spp_strokes.library:
        alpha, alpha_at = looks_of(alpha, numbers) if is_image else (alpha, None)
        native = spp_strokes.brush_of(UV, False, 0, alpha, centres, centres, axes, radii, flows, reach, alpha_at=alpha_at)
        return spp_strokes.flat(surface, native, centres, bool(action["stampBlendingMode"]), ROWS, in_threads)
    if isinstance(alpha, Looks):
        raise Unsupported("brush that changes from stamp to stamp")
    total = np.zeros(len(surface.pixels))

    def draw(top):
        """The stamps on some rows of the texture: each thread has its own."""
        place = surface.rank[top * width : (top + ROWS) * width]
        under, over = np.maximum(low[:, 1], top), np.minimum(low[:, 1] + side[:, 1], top + ROWS)
        here = np.flatnonzero((over > under) & (side[:, 0] > 0))
        if not len(here):
            return
        mine = np.zeros(len(place))
        count = (over - under)[here] * side[here, 0]
        for part in chunks(count, BLOCK):
            i, stamp = ranges(count[part])
            stamp = here[part][stamp]
            x, y = low[stamp, 0] + i % side[stamp, 0], under[stamp] + i // side[stamp, 0]
            pixel = (y - top) * width + x
            used = np.nonzero(place[pixel] >= 0)[0]
            pixel, stamp, x, y = pixel[used], stamp[used], x[used], y[used]
            x, y = (((at - middle[stamp, i]) / size).astype(np.float32) / radii[stamp] for i, (at, size) in enumerate(((x, width), (y, -height))))
            if is_image:
                (a, b), (c, d) = axes[stamp, :, :2].astype(np.float32).transpose(1, 2, 0)
                steps = [[a / width, c / width], [-b / height, -d / height]] / radii[stamp]
                opacity = alpha(x * a + y * b, x * c + y * d, steps) * flows[stamp]
            else:
                wide = texel / radii[stamp]
                opacity = alpha(np.hypot(x, y), wide, (wide < 0.02).all()) * flows[stamp]
            with np.errstate(divide="ignore"):
                values = combined(action, pixel, np.log1p(-np.minimum(opacity, 1)), len(mine))
            mine = np.minimum(mine, values) if action["stampBlendingMode"] else mine + values
        shown = place >= 0
        total[place[shown]] = -np.expm1(mine[shown])

    in_threads(draw, range(0, height, ROWS))
    return 0, total


def check_actions(actions, read=None):
    """Raise Unsupported when `render_paint` would, without the time it takes, except for a few cases found on the way."""
    for action in actions:
        if not action["enabled"]:
            continue
        if action[""] == "DataActionDecal":
            sources = action.get("sources", [])
            if any(s[""] != "DataSourceUniform" or s["opacity"] != 1 for s in sources) or action.get("opacity", 1) != 1 or action.get("blendingMode", 2) != 2:
                raise Unsupported("polygon fill option")
            for hit in action["hits"]:
                # Painter 12.2 added these, with other values than what older projects do
                in_front = hit.get("occlusionCulling") and hit["viewType"] and hit[""] == "DataDecalHitRect"
                if in_front or hit.get("collisionMode", 1) != 1 or not hit.get("restrictToQuads", 1):
                    raise Unsupported("rectangular fill option")
            continue
        if action[""] not in ("DataActionPaint", "DataActionEraser", "DataActionSmudge", "DataActionClone"):
            raise Unsupported(action[""][len("DataAction"):].lower())
        check(action)
        if action["sourceStencil"]:
            # shortcut: `stencilPostBlending` was never seen with a stencil, compare it with Painter to lift this
            if action[""] not in ("DataActionPaint", "DataActionEraser") or action["brush"]["alignment"] == UV or action["strokes3D"] or action["projSamplingWrap"] or action.get("stencilPostBlending") or not (read and spp_strokes.library):
                raise Unsupported("stencil option")
            read(action["sourceStencil"])
        if isinstance(brush_alpha(action, read), Looks) and (action[""] == "DataActionSmudge" or action["strokes3D"]):
            raise Unsupported("brush alpha with random numbers")
        if action[""] == "DataActionSmudge" and (action["brush"]["alignment"] not in (TANGENT_PLANAR, TANGENT_WRAP, UV) or action["brush"]["alignment"] == UV and not spp_strokes.library or action["stampBlendingMode"] or action["brush"]["paintThrough"]):
            raise Unsupported("smudge brush option")
        for source in action.get("sourceColor", []):
            if source[""] != "DataSourceUniform":
                if read is None or action["stampBlendingMode"] or action["brush"]["alignment"] == UV:
                    raise Unsupported("material brush")
                try:
                    if read(source, ()) and action["strokes3D"]:
                        raise Unsupported("3D stroke option")
                except NoImage as error:
                    raise Unsupported(str(error)) from error


def refusal(action, read=None):
    """Why an action cannot be computed, or None."""
    try:
        check_actions([action], read)
        for stroke in action.get("strokes", ()) if action["enabled"] else ():
            copies_of(stroke)
    except Unsupported as error:
        return str(error)
    return None


def colors_of(strokes, refused, channel):
    """The colors that strokes can leave in a channel, () for any, or None when those that are refused do not change it."""
    found, changes = [], False
    for action in strokes:
        sources = written(action.get("sourceColor"), channel)
        if action in refused:
            if action[""] not in ("DataActionPaint", "DataActionEraser") or any(source[""] != "DataSourceUniform" for source in sources):
                return () if sources or action[""] != "DataActionPaint" else None
            changes |= bool(sources) or action[""] == "DataActionEraser"
        found += [tuple(source["color"]) for source in sources if source[""] == "DataSourceUniform"]
    return tuple(dict.fromkeys(found)) if changes else None


def reach(actions, surface):
    """The numbers of the pixels that strokes can paint, whatever their brush looks like, or None when that is not known."""
    simple = []
    for action in actions:
        brush = action["brush"] if action[""] != "DataActionDecal" else {"": None}
        if brush[""] != "DataBrushStamp" or brush["stampsEmitter"][""] != "DataEmitterStroke" or action["strokes3D"] or any(tuple(s["cloneTranslation"]) != (0, 0) or s["duplicateCount"] > 1 for s in action["strokes"]):
            return None
        emitter = brush["stampsEmitter"]
        largest = brush["brushSize"] * (1 + brush["brushSizeJitter"]) * (2**0.5 + 2 * emitter["positionJitter"])  # a square alpha, turned
        disc = {"identifier": "hardness", "value": 1.0}
        alpha = {"": "DataSourceProcedural", "procedural": {"urlToSbsRes": "shape", "tweaks": [disc]}}
        simple.append({
            **action, "": "DataActionPaint", "sourceTransparent": [alpha], "sourceStencil": None, "stampBlendingMode": 0,
            "brush": {**brush, "brushSize": largest, "flow": 1.0, "stampsEmitter": {**emitter, "spacing": emitter["spacing"] * brush["brushSize"] / largest, "pressureFlowEnabled": 0}},
        })  # fmt: skip
    index, *stamps = stamps_of(simple, surface)
    found = np.zeros(len(surface.pixels), bool)
    for i, action in enumerate(simple):
        mine = index == i
        if mine.any():
            first, opacity, *_ = coverage(action, *(part[mine] for part in stamps), surface)
            found[first : first + len(opacity)] |= opacity > 0.01
    return found


def render_paint(actions, size, below=None, surface=None, channels=None, read=None, told=lambda share: None):
    """Paint `actions` (bottom to top) over `below`.

    size: (height, width). surface: Surface(scene.meshes, index of the material, size); strokes need the mesh.
    channels: the channel bits to return ("mask" in a mask), by default those the brushes write.
    read: gives the image of an alpha, see `brush_alpha`, and read(source, channel) those of the components of a color, then that of its own
    opacity or None; read(source, ()) only raises Unsupported if there are none.
    told: hears now and then what share of the work is done.
    below: {channel: (values, alpha)}. Returns the same: values as Painter exports them, straight alpha; unchanged outside the UV islands.
    Raises Unsupported for what was not verified against Painter (brushes made of a Substance, particles...).
    """
    actions = [a for a in actions if a["enabled"]]
    check_actions(actions, read)
    if surface is None:
        raise Unsupported("strokes without their mesh")
    actions = one_by_one(actions, read)
    if channels is None:
        channels = sorted({s["channelTypes"] or "mask" for a in actions for s in a.get("sourceColor", [])}, key=str)
    index, *stamps = stamps_of(actions, surface)
    order = np.argsort(index, kind="stable")
    index, stamps = index[order], [part[order] for part in stamps]
    # shortcut: 4 million a second, do it on the GPU if the paint of large images at 4096 pixels has to be computed
    if LONGEST < sum(covered_by_images(action, *(part[index == i] for part in stamps[2:4]), surface, read) for i, action in enumerate(actions)):
        raise Unsupported("images painted over too many pixels")
    has_smudge = any(a[""] == "DataActionSmudge" for a in actions)
    state, base = {}, {}
    for channel in channels:
        width = next((len(s.get("color", "rgb")) for a in actions for s in a.get("sourceColor", []) if writes(s, channel)), 3)
        width = 1 if channel == "mask" else width
        if (below or {}).get(channel):
            values, alpha = below[channel]
            alpha = alpha.reshape(-1)[surface.pixels].astype(np.float64)
            values = values.reshape(size[0] * size[1], -1)[surface.pixels] * alpha[:, None]
        else:
            values, alpha = np.zeros((len(surface.pixels), width)), np.zeros(len(surface.pixels))
        if has_smudge:  # which moves both at once: views of one array, as there can be hundreds of smudges
            image = np.column_stack([values, alpha])
            values, alpha = image[:, :-1], image[:, -1]
        state[channel] = values, alpha
        if any(a[""] == "DataActionEraser" for a in actions):
            base[channel] = values.copy(), alpha.copy()
    copies = {}  # the images as they are, between smudges
    strokes = iter(followed([a for a in actions if a[""] == "DataActionSmudge"], surface))
    for i, action in enumerate(actions):
        told(i / len(actions))
        if action[""] == "DataActionDecal":
            copies.clear()
            sources = action.get("sources", ())
            for color, pixels in filled(action, surface):
                for channel, (values, alpha) in state.items():
                    chosen = color or next((s["color"] for s in written(sources, channel)), None)
                    if chosen:
                        values[pixels], alpha[pixels] = chosen[:values.shape[1]], 1
            continue
        if action[""] == "DataActionSmudge":
            mine = next(strokes)
            if action["brush"]["alignment"] == UV:
                copies.clear()
                flat, order = {**action, "brush": {**action["brush"], "alignment": TANGENT_PLANAR, "cullingEnabled": 0}}, surface.rank[surface.flat.pixels]
                for values, _ in state.values():
                    image = values.base[order]
                    smudge(flat, surface.flat, image, image.copy(), None, mine, read)
                    values.base[order] = image
                continue
            for number, (channel, (values, _)) in enumerate(state.items()):
                if channel not in copies:
                    copies[channel] = values.base.copy(), None if spp_strokes.library else uneven(surface, values.base)
                smudge(action, surface, values.base, *copies[channel], mine, read, lambda share: told((i + (number + share) / len(state)) / len(actions)))
            continue
        copies.clear()  # what the other tools change is not in them
        mine = slice(*np.searchsorted(index, [i, i + 1]))
        if mine.start == mine.stop:
            continue
        if action[""] == "DataActionClone":
            clone(action, surface, [part[mine] for part in stamps], state, read)
            continue
        colors = {channel: next(iter(written(action.get("sourceColor"), channel)), None) for channel in state}
        images = {channel: s for channel, s in colors.items() if s and s[""] != "DataSourceUniform"}
        source = (action.get("sourceTransparent") or [None])[0]
        draw_ahead(source, brush_alpha(action, read), [(a.get("sourceTransparent") or [None])[0] for a in actions], index, stamps[-1])
        for channel, source in images.items():
            values, alpha = state[channel]
            used = [next(iter(written(a.get("sourceColor"), channel)), None) for a in actions]
            draw_ahead(source, read(source, channel), used, index, stamps[-1])
            first, opacity, shades, *places = painted(action, [part[mine] for part in stamps], surface, read(source, channel), read)

            def lay_image(touched, opacity, part):
                values[touched] += shades[part] * action["opacity"] - values[touched] * opacity[:, None]
                alpha[touched] += (1 - alpha[touched]) * opacity

            in_parts(lay_image, first, opacity, action["opacity"], *places)
        if len(images) == len(state):
            continue
        first, opacity, *places = coverage(action, *(part[mine] for part in stamps), surface, read=read)
        for channel, (values, alpha) in state.items():
            if action[""] == "DataActionEraser":
                old_values, old_alpha = base[channel]

                def erase(touched, opacity, _):
                    values[touched] += (old_values[touched] - values[touched]) * opacity[:, None]
                    alpha[touched] += (old_alpha[touched] - alpha[touched]) * opacity

                in_parts(erase, first, opacity, action["opacity"], *places)
                continue
            color = colors[channel]
            if color is None or channel in images:
                continue
            shade = np.array(color["color"][:values.shape[1]])

            def lay_color(touched, opacity, _):
                values[touched] += (shade - values[touched]) * opacity[:, None]
                alpha[touched] += (1 - alpha[touched]) * opacity

            in_parts(lay_color, first, opacity, action["opacity"], *places)
    result = {}
    for channel, (values, alpha) in state.items():
        image, cover = (below or {}).get(channel) or (np.zeros((*size, values.shape[1])), np.zeros(size))
        image, cover = (np.array(part, np.float32).reshape(size[0] * size[1], -1) for part in (image, cover))
        cover = cover[:, 0]

        def put(part):
            at = surface.pixels[part]
            image[at], cover[at] = values[part] / np.maximum(alpha[part], 1e-9)[:, None], alpha[part]

        in_threads(put, [slice(start, start + (PART << 4)) for start in range(0, len(alpha), PART << 4)])
        result[channel] = image.reshape(*size, -1), cover.reshape(size)
    return result


def written(sources, channel):
    """The sources of a tool that give the values of a channel."""
    # The lone source of a mask names no channel, but the base color in a curve and all of them when Painter 12.2 converted an older project
    return [source for source in sources or () if channel == "mask" and len(sources) == 1 or writes(source, channel)]


def writes(source, channel):
    if channel == "mask":
        return source["channelTypes"] == 0
    return bool(source["channelTypes"] & channel) and (source.get("mode") != 1 or any(output["channelTypes"] & channel for output in source["procedural"]["outputs"]))
