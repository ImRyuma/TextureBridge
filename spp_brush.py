"""Renders the paint of an .spp project (brush, eraser and smudge strokes) without Painter.

Strokes are not stored in UV: a point is a position in the viewport the stroke was painted in, with its view and projection
matrices. Every stamp is cast onto the mesh and projected from there, so the 3D mesh is needed.
"""
import os
from concurrent.futures import ThreadPoolExecutor
from functools import cached_property, lru_cache

import numpy as np

CHUNK = 1 << 21
BLOCK = 1 << 16  # pairs of a stamp and a texel measured at once, which fit in the cache of a processor
THREADS = min(os.cpu_count() or 1, 4)
FINEST = 2.0  # width of a texel in radii of the brush, beyond which stamps are not told apart
SAMPLE = 1 / 1024  # longest part of a stroke measured at once, in heights of the viewport; shorter where stamps are closer
PROBE = 1 / 7  # part of a step whose direction and length tell those of the step
VOID_STEP, UV_VOID_STEP = 0.05, 0.01  # how far a stroke moves on where it misses the mesh, in the viewport and in the UV view
ABOVE = 1 / 6  # how far above the surface the fill tool looks for the other side of a symmetry: 0.16 to 0.173
TRIANGLE, MESH_PART = 1, 2  # what the fill tool fills, besides polygons (0) and UV islands (3, and any above)


class Unsupported(Exception):
    pass


def ranges(counts):
    """0..counts[0]-1, 0..counts[1]-1, ... and the index of the range each number belongs to."""
    owner = np.repeat(np.arange(len(counts)), counts)
    return np.arange(len(owner)) - np.repeat(np.cumsum(counts) - counts, counts), owner


def chunks(counts, limit=CHUNK):
    """Slices of items whose counts add up to about the limit."""
    total, start = np.cumsum(counts), 0
    while start < len(counts):
        end = max(start + 1, int(np.searchsorted(total, (total[start - 1] if start else 0) + limit, "right")))
        yield slice(start, end)
        start = end


def in_threads(function, items):
    with ThreadPoolExecutor(THREADS) as pool:
        return list(pool.map(function, items))


def smoothstep(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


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

    def __init__(self, meshes, material, size):
        height, width = self.size = size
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
        t = np.round(uv[faces] * (width, height) * 256) / 256 - 0.5  # GPUs snap to 1/256 pixel
        low, high = np.ceil(t.min(1)).astype(int), np.floor(t.max(1)).astype(int)
        side = np.maximum(high - low + 1, 0)
        a, b = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
        area = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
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
        if key not in self.view:
            if matrix is None:
                flat, w = self.uv, np.ones(len(self.uv))
            else:
                clip = self.positions @ matrix[:3, [0, 1, 3]] + matrix[3, [0, 1, 3]]
                w = clip[:, 2]
                flat = clip[:, :2] / np.where(w > 1e-9, w, 1)[:, None] * 0.5 + 0.5
            a, b, c = (np.take(flat, corner, 0) for corner in self.corners)
            in_front = np.take(w > 1e-9, self.corners)
            box = np.minimum(np.minimum(a, b), c), np.maximum(np.maximum(a, b), c)
            self.view = {key: (flat, w, *box, in_front[0] & in_front[1] & in_front[2])}
        return self.view[key]

    def cast(self, points, matrix):
        """What viewport points (0..1, up) hit: face or -1, position, shading normal. matrix None: points are UV."""
        positions, normals, faces = self.positions, self.vertex_normals, self.faces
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
        corner = faces[hit]
        position = (positions[corner] * weights[..., None]).sum(1)
        normal = (normals[corner] * weights[..., None]).sum(1)
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
        return hit, position, normal

    def faces_in(self, corners, matrix):
        """Triangles that a rectangle of a view touches, hidden or not."""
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
        points, normals = ((values[self.faces[faces]] * weights[..., None]).sum(1) for values in (self.positions, self.vertex_normals))
        return points, normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)

    def filled_from(self, faces, granularity):
        """All triangles of what the fill tool fills when it hits these."""
        if granularity == TRIANGLE:
            return faces
        if granularity not in self.groups:
            self.groups[granularity] = connected(self.positions if granularity == MESH_PART else self.uv, self.faces)
        group = self.groups[granularity]
        return np.nonzero(np.isin(group, group[faces]))[0]

    def below(self, points, normals):
        """The first triangles met on the way down from above each point."""
        found = []
        # shortcut: 17 ms a point on 180 000 triangles, a grid when symmetric rectangles over thousands of triangles take too long
        for point, normal in zip(points, normals):
            side = np.cross(normal, np.eye(3)[np.abs(normal).argmin()])
            x, y, height = ((self.positions - point) @ np.array([side, np.cross(normal, side), normal]).T).T
            (ax, bx, cx), (ay, by, cy) = x[self.corners], y[self.corners]
            weights = np.array([bx * cy - by * cx, cx * ay - cy * ax, ax * by - ay * bx])
            ids = np.nonzero(((weights >= 0).all(0) | (weights <= 0).all(0)) & weights.any(0))[0]
            height = (weights[:, ids] * height[self.corners[:, ids]]).sum(0) / weights[:, ids].sum(0)
            ids, height = ids[height <= ABOVE], height[height <= ABOVE]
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
    def uv_scale(self):
        """How much larger each triangle is than in the texture."""
        (a, b, c), (p, q, r) = ([part[self.faces[:, i]] for i in range(3)] for part in (self.positions, self.uv))
        (px, py), (qx, qy) = (q - p).T, (r - p).T
        return np.sqrt(np.linalg.norm(np.cross(b - a, c - a), axis=1) / np.maximum(np.abs(px * qy - py * qx), 1e-12))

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
    def rank(self):
        """The number of each pixel of the texture, -1 for those without texels."""
        rank = np.full(self.size[0] * self.size[1], -1, np.int32)
        rank[self.pixels] = np.arange(len(self.pixels))
        return rank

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
            key = morton(cells).astype(np.int32) << 3 * lv
            first, last = np.searchsorted(self.key, key), np.searchsorted(self.key, key + (1 << 3 * lv))
            keep = last > first
            first, count, owner = first[keep], (last - first)[keep], who[owner[keep]]
            for part in chunks(count):
                yield owner[part], first[part], count[part]

    def follow(self, strokes, spacing, matrix, pressure, smallest, in_uv):
        """Stamps of strokes painted from one view: (stroke, position, normal, pressure) of each that hits the mesh.

        in_uv: the brush is flat on the texture, so it moves there and not on the surface; the position is in UV.

        They are `spacing` apart on the surface, measured on the tangent plane of each stamp, and closer where the pen, whose
        pressure is given at each point, makes them smaller: down to `smallest`, 1 when it does not.
        """
        count = np.array([len(points) for points in strokes])
        points = np.concatenate([np.column_stack(part) for part in zip(strokes, pressure)])
        stroke = np.repeat(np.arange(len(strokes)), count)
        # Each point starts a part, the last one of a stroke an empty part
        delta = np.append(np.diff(points, axis=0), [[0, 0, 0]], 0)
        delta[np.cumsum(count) - 1] = 0
        longest = np.clip(np.asarray(spacing) / 4, SAMPLE / 16, SAMPLE)
        split = np.maximum(np.ceil(np.linalg.norm(delta[:, :2], axis=1) / longest[stroke]), 1).astype(int)
        i, owner = ranges(split)
        delta = delta[owner] / split[owner, None]
        points, stroke = points[owner] + delta * i[:, None], stroke[owner]
        points, delta, pressure, harder = points[:, :2], delta[:, :2], points[:, 2], delta[:, 2]
        is_flat = in_uv and matrix is None  # what a stamp touches does not matter then
        face, position, normal = self.cast(points, matrix)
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
        smallest = np.asarray(smallest, np.float64)
        step = np.asarray(spacing)[stroke] if is_flat else np.full(len(size), UV_VOID_STEP if matrix is None else VOID_STEP)
        some = np.nonzero(valid)[0]
        if len(some):
            owner, here = stroke[some], travelled[some]
            ahead = np.full(len(some), SAMPLE)
            for _ in range(2):
                towards = along(owner, np.minimum(here + ahead, travelled[last[owner]]))[1] - points[some]
                moved = self.move(face[some], position[some], normal[some], towards, matrix)
                moved = np.linalg.norm(moved, axis=1)
                if matrix is not None:  # at least as far as on a plane that faces the camera, the only one for a brush flat on the texture
                    facing = 2 * towards * (position[some] @ matrix[:3, 3] + matrix[3, 3])[:, None] / np.linalg.norm(matrix[:3, :2], axis=0)
                    facing = np.linalg.norm(facing, axis=1)
                    moved = facing / self.uv_scale[face[some]] if in_uv else np.maximum(moved, facing)
                step[some] = np.asarray(spacing)[owner] * np.linalg.norm(towards, axis=1) / np.maximum(moved, 1e-12)
                ahead = np.maximum(step[some] * PROBE, 1e-6)
        # From stamp to stamp, all strokes at once
        owner, here = np.arange(len(strokes)), travelled[first]
        at, _, press = along(owner, here)
        found = []
        while len(owner):
            found.append((owner, at, here))
            on = step[at] * np.where(valid[at] | is_flat, smallest[owner] + (1 - smallest[owner]) * press, 1)
            here = here + np.where(on < 1e-7, VOID_STEP, np.maximum(on, 1e-6))  # a pen that does not press jumps
            go = here <= travelled[last[owner]] + 1e-6
            owner, here = owner[go], here[go]
            at, _, press = along(owner, here)
        owner, _, here = (np.concatenate(part) for part in zip(*found))
        _, place, press = along(owner, here)
        if is_flat:
            return owner, np.column_stack([place, np.zeros(len(place))]), np.zeros((len(place), 3)), press
        face, position, normal = self.cast(place, matrix)
        valid = face >= 0
        if in_uv:
            position[valid] = np.column_stack([self.uv_of(face[valid], position[valid]), np.zeros(valid.sum())])
        return owner[valid], position[valid], normal[valid], press[valid]

    def uv_of(self, face, position):
        """The UV of points on the planes of triangles."""
        a, b, c = (self.positions[self.faces[face, i]] for i in range(3))
        p, q, r = (self.uv[self.faces[face, i]] for i in range(3))
        b, c, d = b - a, c - a, position - a
        bb, bc, cc, db, dc = ((x * y).sum(1) for x, y in ((b, b), (b, c), (c, c), (d, b), (d, c)))
        area = np.maximum(bb * cc - bc * bc, 1e-30)
        return p + (q - p) * ((cc * db - bc * dc) / area)[:, None] + (r - p) * ((bb * dc - bc * db) / area)[:, None]

    def move(self, face, position, plane, delta, matrix):
        """How far points move on their planes (normals) when their viewport positions move by delta."""
        positions, uv, faces = self.positions, self.uv, self.faces
        corner = positions[faces[face]]
        sides = corner[:, 1:] - corner[:, :1]
        if matrix is None:
            flat = uv[faces[face]]
            return (np.linalg.solve(np.swapaxes(flat[:, 1:] - flat[:, :1], 1, 2), delta[..., None]) * sides).sum(1)
        clip = position @ matrix[:3, [0, 1, 3]] + matrix[3, [0, 1, 3]]
        target = clip[:, :2] / clip[:, 2:] + 2 * delta
        # The point of the plane that is seen there
        rows, right = np.empty((len(position), 3, 3)), np.empty((len(position), 3))
        for axis in (0, 1):
            rows[:, axis] = matrix[:3, axis] - target[:, axis, None] * matrix[:3, 3]
            right[:, axis] = target[:, axis] * matrix[3, 3] - matrix[3, axis]
        rows[:, 2], right[:, 2] = plane, (plane * position).sum(1)
        flat = np.abs(np.linalg.det(rows)) < 1e-9  # seen from the side
        rows[flat], right[flat] = np.eye(3), position[flat]
        return np.linalg.solve(rows, right[..., None])[..., 0] - position


ALPHAS = {
    "shape_v2": lambda r, hardness: smoothstep((1 - r) / max(1 - hardness, 1e-3)),
    "shape": lambda r, hardness: np.minimum(smoothstep((1 - r) / 0.8) / max(1 - hardness, 1e-3), 1),
    "shape_bell": lambda r, hardness: np.minimum(np.maximum(1 - r * r, 0) ** 4 / max(1 - hardness, 1e-3), 1),
    "shape_paraboloid": lambda r, hardness: np.minimum(np.maximum(1 - r * r, 0) / max(1 - hardness, 1e-3), 1),
}


def brush_alpha(action):
    """The opacity of the brush by distance to its centre, 0..1."""
    source, = action["sourceTransparent"] or [None]
    if action["sourceStencil"] or not source or source[""] != "DataSourceProcedural":
        raise Unsupported("stencil or image alpha")
    name = source["procedural"]["urlToSbsRes"].split("?")[0].split("/")[-1]
    tweaks = {t["identifier"]: t["value"] for t in source["procedural"]["tweaks"]}
    if name not in ALPHAS or tweaks.get("roundness", 1) != 1 or tuple(tweaks.get("size", (1, 1))) != (1, 1):
        raise Unsupported(f"brush alpha {name}")
    return averaged(name, tweaks["hardness"])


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
    return alpha


TANGENT_PLANAR, UV, TANGENT_WRAP = 1, 2, 3
VIEWPORT, OBJECT, TEXTURE = 0, 1, 2


def check(action):
    brush, emitter = action["brush"], action["brush"]["stampsEmitter"]
    if brush[""] != "DataBrushStamp" or emitter[""] != "DataEmitterStroke" or action["strokes3D"]:
        raise Unsupported("particle or 3D stroke")
    jitter = (brush["brushSizeJitter"], brush["flowJitter"], emitter["positionJitter"])
    if any(jitter):
        raise Unsupported("brush jitter")
    if action["stampBlendingMode"] > 1 or action["projSamplingWrap"] or brush["filtering"]:  # paintThrough changes nothing here
        raise Unsupported("brush option")
    if (brush["alignment"], brush["brushSizeSpace"]) not in ((TANGENT_PLANAR, OBJECT), (TANGENT_WRAP, OBJECT), (UV, TEXTURE)):
        raise Unsupported(f"brush alignment {brush['alignment']} with size space {brush['brushSizeSpace']}")


def radius_of(action):
    """In units of the mesh, which fits in -1..1, or of the texture for a brush that is flat on it."""
    return action["brush"]["brushSize"] / 2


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
            faces += [surface.below(points @ m[:3, :3] + m[3, :3], normals @ m[:3, :3]) for m in views[1:]]
        elif is_point:
            faces = [surface.cast(corners[:1], m)[0] for m in views]
        else:
            faces = [surface.faces_in(corners, m) for m in views]
        faces = np.concatenate(faces)
        faces = surface.filled_from(faces[faces >= 0], hit["granularity"])
        found.append((hit.get("color"), np.unique(surface.texel_pixel[np.isin(surface.texel_face, faces)])))
    return found


def pressure_of(stroke):
    """The pressure of the pen at each point, 1 for a mouse."""
    keys = stroke["pressure"]
    if not len(keys):
        return np.ones(len(stroke["points"]))
    return np.interp([point["time"] for point in stroke["points"]], [key["x"] for key in keys], [key["value"] for key in keys])


def spacing_of(action):
    """(distance of the stamps, what is left of it where the pen does not press)"""
    emitter = action["brush"]["stampsEmitter"]
    return max(2 * radius_of(action) * emitter["spacing"], 1e-6), emitter["pressureSizeMinimum"] if emitter["pressureSizeEnabled"] else 1


def radii_of(action, pressure):
    smallest = spacing_of(action)[1]
    return np.maximum(radius_of(action) * (smallest + (1 - smallest) * pressure), 1e-9)


def copies_of(stroke):
    """[(view, or None for the UV view, and what mirrors its stamps)] of a stroke and of its symmetry."""
    if tuple(stroke["cloneTranslation"]) != (0, 0):
        raise Unsupported("clone tool")
    if stroke["duplicateCount"] > 1:
        raise Unsupported("radial symmetry")
    matrix = view_of(stroke) if stroke["viewType"] else None
    copies = [(matrix, None)]
    if stroke["duplicateCount"]:
        mirror = np.reshape(stroke["duplicateMatrix"], (4, 4))
        # In the viewport the ray is mirrored, in the UV view the stamp
        copies.append((None, mirror) if matrix is None else (np.linalg.inv(mirror) @ matrix, None))
    return copies


def stamps_of(actions, surface):
    """(index of the action, centre, normal, pressure of the pen) of all stamps."""
    views = {}
    for index, action in enumerate(actions):
        if action[""] in ("DataActionDecal", "DataActionSmudge"):
            continue
        spacing, smallest = spacing_of(action)
        in_uv = action["brush"]["alignment"] == UV
        for stroke in action["strokes"]:
            points = np.array([point["position"] for point in stroke["points"]])
            for copy in copies_of(stroke):
                key = in_uv, *(None if m is None else m.tobytes() for m in copy)
                for part, value in zip(views.setdefault(key, (copy, [], [], [], [], []))[1:], (points, spacing, index, pressure_of(stroke), smallest)):
                    part.append(value)
    found = []
    for (in_uv, *_), ((matrix, mirror), points, spacing, index, pressure, smallest) in views.items():
        stroke, centre, normal, press = surface.follow(points, spacing, matrix, pressure, smallest, in_uv)
        if mirror is not None and in_uv:  # it is the place of the mesh that is mirrored
            # shortcut: Painter leaves out some stamps of a mesh that is not symmetric, find its rule if such projects differ
            face, centre, normal = surface.cast(centre[:, :2], None)
            hit = np.nonzero(face >= 0)[0]
            stroke, centre, normal, press = stroke[hit], centre[hit] @ mirror[:3, :3] + mirror[3, :3], normal[hit], press[hit]
            used, which = np.unique(face[hit], return_inverse=True)
            centre = np.column_stack([surface.uv_of(surface.mirrored(used, mirror)[which], centre), np.zeros(len(hit))])
        elif mirror is not None:
            centre, normal = centre @ mirror[:3, :3] + mirror[3, :3], normal @ mirror[:3, :3]
        found.append((np.array(index)[stroke], centre, normal, press))
    return tuple(np.concatenate(part) for part in zip(*found)) if found else (np.zeros(0, int), np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0))


def coverage(action, centres, normals, pressure, surface, found=None):
    """(first pixel, opacity of consecutive pixels) painted by one action, before its own opacity.

    found: a list that gets the (stamp, texel, opacity) of what each stamp covers instead.
    """
    brush, alpha, emitter = action["brush"], brush_alpha(action), action["brush"]["stampsEmitter"]
    flow = emitter["pressureFlowMinimum"] if emitter["pressureFlowEnabled"] else 1
    radii = radii_of(action, pressure).astype(np.float32)
    flows = (brush["flow"] * (flow + (1 - flow) * pressure)).astype(np.float32)
    if brush["alignment"] == UV:
        return flat_coverage(action, centres, radii, flows, surface)
    limit = np.cos(np.pi * brush["cullingAngle"])
    centres32, normals32 = centres.astype(np.float32), normals.astype(np.float32)
    reach = radii * 1.01 + 0.75 * np.minimum(surface.largest_texel, FINEST * radii)
    farthest = (reach / radii) ** 2

    def measured(stamp, first, count):
        stamp = np.repeat(stamp, count)
        texel = np.repeat(first - (np.cumsum(count) - count), count) + np.arange(len(stamp))
        d = (np.take(surface.points, texel, 0) - np.take(centres32, stamp, 0)) / np.take(radii, stamp)[:, None]
        square = np.einsum("ij,ij->i", d, d)
        near = np.nonzero(square < np.take(farthest, stamp))[0]
        stamp, texel, d, square = stamp[near], texel[near], np.take(d, near, 0), square[near]
        n = np.take(normals32, stamp, 0)
        facing = np.einsum("ij,ij->i", np.take(surface.normals, texel, 0), n)
        height = np.abs(np.einsum("ij,ij->i", d, n))
        across = np.sqrt(np.maximum(square - height * height, 0))
        # Exact where the axes of the texels follow the tilt, close elsewhere
        width = surface.texel[texel] / np.take(radii, stamp) * (1 + np.abs(facing)) / 2
        return stamp, texel, facing, height, across, width

    def opacity_of(stamp, texel, facing, height, across, width, is_fine):
        height = np.maximum(height - width, 0)
        if brush["alignment"] == TANGENT_WRAP:
            opacity = alpha(across / np.maximum(1 - 0.9 * height * height, 1e-3), width, is_fine) * smoothstep((1 - height) * 5)
        else:
            opacity = alpha(across, width, is_fine) * np.maximum(1 - height, 0)
        if brush["cullingEnabled"]:
            opacity = opacity * smoothstep(0.5 + 2 * (facing - limit))
        opacity = opacity * np.take(flows, stamp)
        used = np.nonzero(opacity > 1e-6)[0]
        if found is not None:
            found.append((stamp[used], texel[used], opacity[used]))
            return texel[:0], opacity[:0]
        with np.errstate(divide="ignore"):
            return surface.texel_pixel[texel[used]], np.log1p(-np.minimum(opacity[used], 1))

    first, last, total = len(surface.pixels), 0, np.zeros(len(surface.pixels) if found is None else 0)
    for runs in surface.texels_near(centres, reach):
        blocks = in_threads(lambda block: measured(*(part[block] for part in runs)), chunks(runs[2], BLOCK))
        is_fine = all((width < 0.02).all() for *_, width in blocks)
        pixel, opacity = (np.concatenate(part) for part in zip(*in_threads(lambda block: opacity_of(*block, is_fine), blocks)))
        if len(pixel):
            start = pixel.min()
            values = combined(action, pixel - start, opacity)
            mine = slice(start, start + len(values))
            total[mine] = np.minimum(total[mine], values) if action["stampBlendingMode"] else total[mine] + values
            first, last = min(first, start), max(last, start + len(values))
    return (first, -np.expm1(total[first:last])) if last else (0, np.zeros(0))


def drag(action, surface, matrix, centre, normal, radius, pressure):
    """How consecutive stamps change the image: (their pixels, the four pixels each gets a value from and their weights, opacity,
    where the pixels of each stamp start)."""
    (height, width), planes, found = surface.size, surface.planes, []
    coverage(action, centre, normal, pressure, surface, found)
    if not found:
        return None
    stamp, texel, opacity = (np.concatenate(values) for values in zip(*found))
    order = np.argsort(stamp, kind="stable")
    stamp, texel, opacity = stamp[order], texel[order], opacity[order]
    start = np.searchsorted(stamp, np.arange(len(centre) + 1))
    centre, normal, radius = (part.astype(np.float32) for part in (centre, normal, radius))
    offset = surface.points[texel] - centre[stamp]
    far = np.einsum("ij,ij->i", offset, offset)
    middle = np.array([texel[a + np.argmin(far[a:b])] if b > a else 0 for a, b in zip(start, start[1:])])  # the closest to the centres
    # The axes of each stamp follow those of the view
    right = planes["along_u"][surface.texel_face[middle]] if matrix is None else matrix[None, :3, 0].astype(np.float32)
    across = right - normal * (right * normal).sum(1, keepdims=True)
    across /= np.maximum(np.linalg.norm(across, axis=1, keepdims=True), 1e-12)
    axes = across, np.cross(normal, across)
    place = np.stack([(offset * axis[stamp]).sum(1) for axis in axes], 1) / radius[stamp, None]
    cells = 2 ** np.clip(np.ceil(np.log2(3 * radius / surface.texel[middle])), 3, 12).astype(int)
    late = np.arange(start[1], len(stamp))  # the first stamp only shows what it covers
    before = stamp[late] - 1
    count, face = cells[before].astype(np.float32), surface.texel_face[texel[late]]
    cell = radius[before] * 2 / count
    shift = (np.floor((place[late] + 1) / 2 * count[:, None]) + 0.5 - count[:, None] / 2) * cell[:, None]
    source = centre[before] + axes[0][before] * shift[:, :1] + axes[1][before] * shift[:, 1:]
    # Seen along the normal of the stamp, on the plane of the triangle
    plane, along = planes["normal"][face], normal[before]
    facing = (plane * along).sum(1)
    facing = np.where(np.abs(facing) < 0.05, np.float32(np.inf), facing)
    source += along * ((planes["height"][face] - (plane * source).sum(1)) / facing)[:, None]
    corner, weight = [], []
    for axis, size in enumerate((width, height)):
        slope = planes["slope"][face, axis]
        position = ((slope * source).sum(1) + planes["start"][face, axis]) * size
        position = height - position if axis else position
        slope = slope - plane * ((slope * along).sum(1) / facing)[:, None]
        blur = np.clip(1.5 - 2 * cell * size * np.hypot(*((slope * vector[before]).sum(1) for vector in axes)), 1e-3, 1)
        first = np.floor(position + np.float32(0.5))
        corner.append(np.clip(first, 1, size - 1).astype(int) - 1)
        weight.append(smoothstep((position - first) / blur + 0.5))
    (x, y), (fx, fy) = corner, weight
    pixels = surface.rank[np.stack([y, y, y + 1, y + 1]) * width + np.stack([x, x + 1, x, x + 1])]
    weights = np.stack([(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy]) * (pixels >= 0)
    # Beyond the edge of a UV island, what the stamp before covered at the same place
    lost = np.nonzero(weights.sum(0) < 0.5)[0]
    own = surface.texel_pixel[texel]
    if len(lost):
        spot = np.floor((place + 1) / 8 * cells[stamp, None]).astype(np.int64)
        known, which = np.unique((stamp.astype(np.int64) << 24) + (spot[:, 1] << 12) + spot[:, 0], return_index=True)
        wanted = (before[lost].astype(np.int64) << 24) + (spot[late[lost], 1] << 12) + spot[late[lost], 0]
        at = np.minimum(np.searchsorted(known, wanted), len(known) - 1)
        pixels[:, lost], weights[:, lost] = np.where(known[at] == wanted, own[which[at]], own[late[lost]]), 0.25
    weights = (weights / weights.sum(0) * opacity[late])[..., None]
    return own[late], pixels, weights, opacity[late, None], start - start[1]


def smudge(action, surface, image, before):
    """Drag the image (one row of values per pixel of the surface) along the strokes. `before` is a copy of it, kept the same.

    Through its alpha, each stamp shows what the one before it covered. Painter keeps that in a square of 1.5 to 3 cells per
    texel, read back without interpolation: this is followed cell by cell, as hundreds of stamps add up the smallest shift.
    """
    spacing, smallest = spacing_of(action)
    is_touched, low, high = np.zeros(len(image), bool), len(image), 0
    for stroke in action["strokes"]:
        points = np.array([point["position"] for point in stroke["points"]])
        for matrix, mirror in copies_of(stroke):
            _, centres, normals, pressure = surface.follow([points], [spacing], matrix, [pressure_of(stroke)], [smallest], False)
            if mirror is not None:
                centres, normals = centres @ mirror[:3, :3] + mirror[3, :3], normals @ mirror[:3, :3]
            radii = radii_of(action, pressure)
            parts = chunks(np.pi * (radii[1:] / surface.texel_size) ** 2 + 1, CHUNK / 8)
            parts = [slice(part.start, part.stop + 1) for part in parts]  # with the stamp before the first one
            for some in range(0, len(parts), 8):  # shortcut: about 10 million texels a second, do it on the GPU if smudges are slow
                ready = in_threads(lambda part: drag(action, surface, matrix, centres[part], normals[part], radii[part], pressure[part]), parts[some : some + 8])
                for own, pixels, weights, opacity, start in filter(None, ready):
                    for first, last in zip(start[1:-1], start[2:]):
                        mine = own[first:last]
                        dragged = (image[pixels[:, first:last]] * weights[:, first:last]).sum(0)
                        image[mine] = image[mine] * (1 - opacity[first:last]) + dragged
                    is_touched[own] = True
                    low, high = min(low, own.min(initial=low)), max(high, own.max(initial=0) + 1)
    touched = low + np.flatnonzero(is_touched[low:high])
    before[touched] += (image[touched] - before[touched]) * action["opacity"]
    image[touched] = before[touched]


def combined(action, pixel, values, size=0):
    """The stamps of each pixel (log of what they let through): one over the other, or only the strongest."""
    if not action["stampBlendingMode"]:
        return np.bincount(pixel, values, size)
    total = np.zeros(max(size, pixel.max(initial=-1) + 1))
    np.minimum.at(total, pixel, values)
    return total


def flat_coverage(action, centres, radii, flows, surface):
    """What `coverage` gives for a brush that is flat on the texture."""
    alpha = brush_alpha(action)
    height, width = surface.size
    texel = 1 / np.sqrt(height * width)
    reach = radii * 1.01 + 0.75 * np.minimum(texel, FINEST * radii)
    middle, half = np.stack([centres[:, 0] * width, (1 - centres[:, 1]) * height], 1) - 0.5, reach[:, None] * (width, height)
    low = np.maximum(np.ceil(middle - half), 0).astype(int)
    side = np.maximum(np.minimum(np.floor(middle + half).astype(int), (width - 1, height - 1)) - low + 1, 0)
    total = np.zeros(len(surface.pixels))
    for part in chunks(side.prod(1)):
        i, stamp = ranges(side[part].prod(1))
        stamp += part.start
        x, y = low[stamp, 0] + i % side[stamp, 0], low[stamp, 1] + i // side[stamp, 0]
        pixel = surface.rank[y * width + x]
        used = np.nonzero(pixel >= 0)[0]
        pixel, stamp, x, y = pixel[used], stamp[used], x[used], y[used]
        r = np.hypot((x - middle[stamp, 0]) / width, (y - middle[stamp, 1]) / height).astype(np.float32) / radii[stamp]
        wide = texel / radii[stamp]
        opacity = alpha(r, wide, (wide < 0.02).all()) * flows[stamp]
        with np.errstate(divide="ignore"):
            values = combined(action, pixel, np.log1p(-np.minimum(opacity, 1)), len(total))
        total = np.minimum(total, values) if action["stampBlendingMode"] else total + values
    return 0, -np.expm1(total)


def check_actions(actions):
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
        if action[""] not in ("DataActionPaint", "DataActionEraser", "DataActionSmudge"):
            raise Unsupported(action[""][len("DataAction"):].lower())
        check(action)
        brush_alpha(action)
        if action[""] == "DataActionSmudge" and (action["brush"]["alignment"] != TANGENT_WRAP or action["stampBlendingMode"] or action["brush"]["paintThrough"]):
            raise Unsupported("smudge brush option")
        if any(s[""] != "DataSourceUniform" for s in action.get("sourceColor", [])):
            raise Unsupported("material brush")


def render_paint(actions, size, below=None, surface=None, channels=None):
    """Paint `actions` (bottom to top) over `below`.

    size: (height, width). surface: Surface(scene.meshes, index of the material, size); strokes need the mesh.
    channels: the channel bits to return ("mask" in a mask), by default those the brushes write.
    below: {channel: (values, alpha)}. Returns the same: values as Painter exports them, straight alpha; unchanged outside the UV islands.
    Raises Unsupported for what was not verified against Painter (smudged colors, brushes made of a Substance, jitter...).
    """
    actions = [a for a in actions if a["enabled"]]
    check_actions(actions)
    if surface is None:
        raise Unsupported("strokes without their mesh")
    if channels is None:
        channels = sorted({s["channelTypes"] or "mask" for a in actions for s in a.get("sourceColor", [])}, key=str)
    if any(a[""] == "DataActionSmudge" for a in actions) and list(channels) != ["mask"]:
        raise Unsupported("smudge of colors")
    index, *stamps = stamps_of(actions, surface)
    order = np.argsort(index, kind="stable")
    index, stamps = index[order], [part[order] for part in stamps]
    has_smudge = any(a[""] == "DataActionSmudge" for a in actions)
    state, base = {}, {}
    for channel in channels:
        width = next((len(s["color"]) for a in actions for s in a.get("sourceColor", []) if writes(s, channel)), 3)
        width = 1 if channel == "mask" else width
        values, alpha = (below or {}).get(channel) or (np.zeros((*size, width)), np.zeros(size))
        alpha = alpha.reshape(-1)[surface.pixels].astype(np.float64)
        values = values.reshape(size[0] * size[1], -1)[surface.pixels] * alpha[:, None]
        if has_smudge:  # which moves both at once: views of one array, as there can be hundreds of smudges
            image = np.column_stack([values, alpha])
            values, alpha = image[:, :-1], image[:, -1]
        state[channel] = values, alpha
        if any(a[""] == "DataActionEraser" for a in actions):
            base[channel] = values.copy(), alpha.copy()
    copies = {}  # the images as they are, between smudges
    for i, action in enumerate(actions):
        if action[""] == "DataActionDecal":
            copies.clear()
            for color, pixels in filled(action, surface):
                for channel, (values, alpha) in state.items():
                    chosen = color or next((s["color"] for s in action["sources"] if writes(s, channel)), None)
                    if chosen:
                        values[pixels], alpha[pixels] = chosen[:values.shape[1]], 1
            continue
        if action[""] == "DataActionSmudge":
            for channel, (values, _) in state.items():
                if channel not in copies:
                    copies[channel] = values.base.copy()
                smudge(action, surface, values.base, copies[channel])
            continue
        copies.clear()  # what the other tools change is not in them
        mine = slice(*np.searchsorted(index, [i, i + 1]))
        if mine.start == mine.stop:
            continue
        first, opacity = coverage(action, *(part[mine] for part in stamps), surface)
        opacity = opacity * action["opacity"]
        touched = slice(first, first + len(opacity))
        for channel, (values, alpha) in state.items():
            if action[""] == "DataActionEraser":
                values[touched] += (base[channel][0][touched] - values[touched]) * opacity[:, None]
                alpha[touched] += (base[channel][1][touched] - alpha[touched]) * opacity
                continue
            color = next((s for s in action["sourceColor"] if writes(s, channel)), None)
            if color is None:
                continue
            values[touched] += (np.array(color["color"][:values.shape[1]]) - values[touched]) * opacity[:, None]
            alpha[touched] += (1 - alpha[touched]) * opacity
    result = {}
    for channel, (values, alpha) in state.items():
        image, cover = (below or {}).get(channel) or (np.zeros((*size, values.shape[1])), np.zeros(size))
        image, cover = (np.array(part, np.float32).reshape(size[0] * size[1], -1) for part in (image, cover))
        cover = cover[:, 0]
        image[surface.pixels], cover[surface.pixels] = values / np.maximum(alpha, 1e-9)[:, None], alpha
        result[channel] = image.reshape(*size, -1), cover.reshape(size)
    return result


def writes(source, channel):
    return source["channelTypes"] == 0 if channel == "mask" else bool(source["channelTypes"] & channel)
