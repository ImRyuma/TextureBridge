"""Renders the paint of an .spp project (brush, eraser and smudge strokes) without Painter.

Strokes are not stored in UV: a point is a position in the viewport the stroke was painted in, with its view and projection
matrices. Every stamp is cast onto the mesh and projected from there, so the 3D mesh is needed.
"""
from functools import cached_property, lru_cache

import numpy as np

CHUNK = 1 << 21
FINEST = 2.0  # width of a texel in radii of the brush, beyond which stamps are not told apart
SAMPLE = 1 / 1024  # longest part of a stroke measured at once, in heights of the viewport
PROBE = 1 / 7  # part of a step whose direction and length tell those of the step
VOID_STEP = 0.05  # how far a stroke moves on where it misses the mesh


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


class Surface:
    """The part of the mesh a texture set covers: its triangles, which strokes are cast on (others do not hide it), and its texels."""

    def __init__(self, meshes, material, size):
        height, width = self.size = size
        own = [m for m in meshes if m["material"] == material and m["uvs"]]
        if not own:
            raise Unsupported("the mesh does not use this texture set")
        self.positions, self.vertex_normals, self.uv, self.faces = self.join(own)
        self.corners, self.view = np.ascontiguousarray(self.faces.T), {}  # the last view strokes were cast from
        pixel, points, normals, texel, face = self.rasterize(width, height)
        self.low = points.min(0) - 1e-6
        self.cell = max((points.max(0) - self.low).max() * 1.0001, 1e-6) / 1024
        key = morton(((points - self.low) / self.cell).astype(np.int64))
        order = np.argsort(key, kind="stable")
        self.key = key[order]
        # Pixels are numbered in the order of the texels, so that a small stamp touches a small range of them
        used, first, inverse = np.unique(pixel[order], return_index=True, return_inverse=True)
        rank = np.empty(len(used), np.int64)
        rank[np.argsort(first)] = np.arange(len(used))
        self.pixels = np.empty(len(used), np.int64)
        self.pixels[rank] = used
        self.texel_pixel = rank[inverse].astype(np.int32)
        self.points, self.normals = points[order].astype(np.float32), normals[order].astype(np.float32)
        self.texel = texel[order].astype(np.float32)
        self.texel_face = face[order]
        self.largest_texel = float(np.quantile(self.texel, 0.999))

    @staticmethod
    def join(meshes):
        start = np.cumsum([0] + [len(m["positions"]) for m in meshes])
        faces = np.concatenate([m["faces"].astype(np.int64) + s for m, s in zip(meshes, start)])
        positions = np.concatenate([np.float64(m["positions"]) for m in meshes])
        middle = positions[faces].mean(1)
        low = middle.min(0)
        faces = faces[np.argsort(morton((middle - low) / max((middle - low).max(), 1e-9) * 1023))]
        uv = np.concatenate([np.zeros((len(m["positions"]), 2)) if not m["uvs"] else np.float64(m["uvs"][0]) for m in meshes])
        return positions, np.concatenate([np.float64(m["normals"]) for m in meshes]), uv, faces

    def rasterize(self, width, height):
        positions, normals, uv, faces = self.positions, self.vertex_normals, self.uv, self.faces
        t = np.round(uv[faces] * (width, height) * 256) / 256 - 0.5  # GPUs snap to 1/256 pixel
        low, high = np.ceil(t.min(1)).astype(int), np.floor(t.max(1)).astype(int)
        side = np.maximum(high - low + 1, 0)
        a, b = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
        area = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        ids = np.nonzero((side.prod(1) > 0) & (area != 0))[0]
        found = []
        for part in chunks(side[ids].prod(1)):
            k = ids[part]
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
            found.append((x[inside], y[inside], f[inside], v[inside], w[inside]))
        x, y, f, v, w = (np.concatenate(z) for z in zip(*found))
        weights = np.stack([1 - v - w, v, w], 1)[..., None]
        points = (positions[faces[f]] * weights).sum(1)
        n = (normals[faces[f]] * weights).sum(1)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        e1, e2 = (positions[faces[:, i]] - positions[faces[:, 0]] for i in (1, 2))
        safe = np.where(area == 0, 1, area)[:, None]
        along_x, along_y = (e1 * b[:, 1:] - e2 * a[:, 1:]) / safe, (e2 * a[:, :1] - e1 * b[:, :1]) / safe
        texel = (np.linalg.norm(along_x, axis=1) + np.linalg.norm(along_y, axis=1)) / 2
        return (height - 1 - y % height) * width + x % width, points, n, texel[f], f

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
        """Triangles that a rectangle of a view touches."""
        low, high = corners.min(0), corners.max(0)
        if matrix is None:
            flat = self.uv
        else:
            raise Unsupported("rectangular fill in the 3D view")
        t = flat[self.faces]
        touches = ((t.max(1) >= low) & (t.min(1) <= high)).all(1)
        middle, half = (low + high) / 2, (high - low) / 2
        for i in range(3):  # separating axes: the sides of the triangle
            side = t[:, (i + 1) % 3] - t[:, i]
            across = np.stack([-side[:, 1], side[:, 0]], 1)
            along = (t * across[:, None]).sum(2)
            centre, reach = across @ middle, np.abs(across) @ half
            touches &= (along.max(1) >= centre - reach) & (along.min(1) <= centre + reach)
        return np.nonzero(touches)[0]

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
    def middles(self):
        """(triangles sorted along x, their centres)"""
        middle = self.positions[self.faces].mean(1)
        order = np.argsort(middle[:, 0], kind="stable")
        return order, middle[order]

    def texels_near(self, centres, radii):
        """Slices of pairs (stamp, texel) that contain every texel within the radius of each stamp."""
        level = np.clip(np.floor(np.log2(np.maximum(radii / self.cell, 1))), 0, 9).astype(int)
        for lv in np.unique(level):
            who = np.nonzero(level == lv)[0]
            low = np.floor((centres[who] - radii[who, None] - self.low) / self.cell).astype(np.int64)
            high = np.floor((centres[who] + radii[who, None] - self.low) / self.cell).astype(np.int64)
            ok = ((high >= 0) & (low < 1024)).all(1)
            who, low, high = who[ok], np.clip(low[ok], 0, 1023) >> lv, np.clip(high[ok], 0, 1023) >> lv
            side = high - low + 1
            i, owner = ranges(side.prod(1))
            s = side[owner]
            cells = low[owner] + np.stack([i % s[:, 0], i // s[:, 0] % s[:, 1], i // (s[:, 0] * s[:, 1])], 1)
            key = morton(cells) << 3 * lv
            first, last = np.searchsorted(self.key, key), np.searchsorted(self.key, key + (1 << 3 * lv))
            keep = last > first
            first, count, owner = first[keep], (last - first)[keep], who[owner[keep]]
            for part in chunks(count):
                i, k = ranges(count[part])
                yield owner[part][k], first[part][k] + i

    def follow(self, strokes, spacing, matrix):
        """Stamps of strokes painted from one view: (stroke, position, normal) of each that hits the mesh.

        They are `spacing` apart on the surface, measured on the tangent plane of each stamp.
        """
        count = np.array([len(points) for points in strokes])
        points = np.concatenate(strokes)
        stroke = np.repeat(np.arange(len(strokes)), count)
        # Each point starts a part, the last one of a stroke an empty part
        delta = np.append(np.diff(points, axis=0), [[0, 0]], 0)
        delta[np.cumsum(count) - 1] = 0
        split = np.maximum(np.ceil(np.linalg.norm(delta, axis=1) / SAMPLE), 1).astype(int)
        i, owner = ranges(split)
        delta = delta[owner] / split[owner, None]
        points, stroke = points[owner] + delta * i[:, None], stroke[owner]
        face, position, normal = self.cast(points, matrix)
        valid = face >= 0
        size = np.linalg.norm(delta, axis=1)
        travelled = np.cumsum(size) - size
        first = np.searchsorted(stroke, np.arange(len(strokes)))
        last = np.searchsorted(stroke, np.arange(len(strokes)), "right") - 1

        def along(owner, here):
            """The place `here` of a stroke: its part, and the viewport position."""
            at = np.clip(np.searchsorted(travelled, here + 1e-9, "right") - 1, first[owner], last[owner])
            part = np.clip((here - travelled[at]) / np.maximum(size[at], 1e-12), 0, 1)
            return at, points[at] + delta[at] * part[:, None]
        step = np.full(len(size), VOID_STEP)
        some = np.nonzero(valid)[0]
        if len(some):
            owner, here = stroke[some], travelled[some]
            ahead = np.full(len(some), SAMPLE)
            for _ in range(2):
                towards = along(owner, np.minimum(here + ahead, travelled[last[owner]]))[1] - points[some]
                moved = np.linalg.norm(self.move(face[some], position[some], normal[some], towards, matrix), axis=1)
                step[some] = np.asarray(spacing)[owner] * np.linalg.norm(towards, axis=1) / np.maximum(moved, 1e-12)
                ahead = np.maximum(step[some] * PROBE, 1e-6)
        # From stamp to stamp, all strokes at once
        owner, here, at = np.arange(len(strokes)), travelled[first], first
        found = []
        while len(owner):
            found.append((owner, at, here))
            here = here + np.maximum(step[at], 1e-6)
            go = here <= travelled[last[owner]] + 1e-9
            owner, here = owner[go], here[go]
            at = along(owner, here)[0]
        owner, _, here = (np.concatenate(part) for part in zip(*found))
        face, position, normal = self.cast(along(owner, here)[1], matrix)
        valid = face >= 0
        return owner[valid], position[valid], normal[valid]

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
    """alpha(r, texel): the mean of the brush alpha over a square texel at r, both in radii of the brush."""
    side = (np.arange(8) + 0.5) / 8 - 0.5
    x, y = (part.ravel() for part in np.meshgrid(side, side))
    angle = (np.arange(4) + 0.5) / 4 * np.pi / 4
    x, y = np.concatenate([x * np.cos(a) - y * np.sin(a) for a in angle]), np.concatenate([x * np.sin(a) + y * np.cos(a) for a in angle])
    texels, radii = np.arange(65) / 64 * FINEST, np.arange(385) / 384 * (1 + FINEST)
    table = np.array([ALPHAS[name](np.hypot(radii[:, None] + x * t, y * t), hardness).mean(1) for t in texels], np.float32)
    across, down = np.float32(384 / (1 + FINEST)), np.float32(64 / FINEST)

    def alpha(r, texel):
        if hardness < 0.9 and (texel < 0.02).all():
            return ALPHAS[name](r, hardness)
        r, texel = np.minimum(r * across, 383.999), np.minimum(texel * down, 63.999)
        i, j = r.astype(np.int32), texel.astype(np.int32)
        r, texel, at, flat = r - i, texel - j, j * 385 + i, table.ravel()
        return (flat[at] * (1 - r) + flat[at + 1] * r) * (1 - texel) + (flat[at + 385] * (1 - r) + flat[at + 386] * r) * texel
    return alpha


TANGENT_PLANAR, UV, TANGENT_WRAP = 1, 2, 3
OBJECT, VIEWPORT, TEXTURE = 0, 1, 2


def check(action):
    brush, emitter = action["brush"], action["brush"]["stampsEmitter"]
    if brush[""] != "DataBrushStamp" or emitter[""] != "DataEmitterStroke" or action["strokes3D"]:
        raise Unsupported("particle or 3D stroke")
    jitter = (brush["brushSizeJitter"], brush["flowJitter"], emitter["positionJitter"])
    if any(jitter):
        raise Unsupported("brush jitter")
    if action["stampBlendingMode"] or action["projSamplingWrap"] or brush["filtering"] or brush["paintThrough"]:
        raise Unsupported("brush option")
    if any(stroke["pressure"] for stroke in action["strokes"]) and (emitter["pressureSizeEnabled"] or emitter["pressureFlowEnabled"]):
        raise Unsupported("pen pressure")
    if brush["alignment"] not in (TANGENT_PLANAR, TANGENT_WRAP) or brush["brushSizeSpace"] not in (OBJECT, VIEWPORT):
        raise Unsupported(f"brush alignment {brush['alignment']} with size space {brush['brushSizeSpace']}")


def radius_of(action):
    """In units of the mesh, which fits in -1..1."""
    size = action["brush"]["brushSize"]
    return size if action["brush"]["brushSizeSpace"] == OBJECT else size / 2


def view_of(seen):
    return np.reshape(seen["viewMatrix"], (4, 4)) @ np.reshape(seen["projectionMatrix"], (4, 4))


def filled(action, surface):
    """[(color, pixels)] of the polygon fill tool; since Painter 12.2 the colors are in the sources of the action instead."""
    found = []
    for hit in action["hits"]:
        if hit["granularity"]:
            raise Unsupported("fill of more than triangles")
        if hit.get("paintThrough"):
            raise Unsupported("fill through the mesh")
        matrix = None
        if hit["viewType"]:
            is_old = "projViewInvMatrix" in hit
            matrix = np.linalg.inv(np.reshape(hit["projViewInvMatrix"], (4, 4))) if is_old else view_of(hit)
        if hit[""] == "DataDecalHitPunctual":
            faces = surface.cast(np.array([hit["position"]]), matrix)[0]
            faces = faces[faces >= 0]
        else:
            faces = surface.faces_in(np.array([hit["position0"], hit["position1"]]), matrix)
        if hit["duplicateCount"]:
            faces = np.append(faces, surface.mirrored(faces, np.reshape(hit["duplicateMatrix"], (4, 4))))
        found.append((hit.get("color"), np.unique(surface.texel_pixel[np.isin(surface.texel_face, faces)])))
    return found


def stamps_of(actions, surface):
    """(index of the action, centre, normal) of all stamps."""
    views = {}
    for index, action in enumerate(actions):
        if action[""] == "DataActionDecal":
            continue
        spacing = max(2 * radius_of(action) * action["brush"]["stampsEmitter"]["spacing"], 1e-6)
        for stroke in action["strokes"]:
            if tuple(stroke["cloneTranslation"]) != (0, 0):
                raise Unsupported("clone tool")
            points = np.array([point["position"] for point in stroke["points"]])
            matrix = None
            if stroke["viewType"]:
                matrix = view_of(stroke)
            if stroke["duplicateCount"] > 1:
                raise Unsupported("radial symmetry")
            mirror = np.reshape(stroke["duplicateMatrix"], (4, 4)) if stroke["duplicateCount"] else None
            copies = [(matrix, None)]
            if mirror is not None:
                # In the viewport the ray is mirrored, in the UV view the stamp
                copies.append((None, mirror) if matrix is None else (np.linalg.inv(mirror) @ matrix, None))
            for copy in copies:
                key = tuple(None if m is None else m.tobytes() for m in copy)
                for part, value in zip(views.setdefault(key, (copy, [], [], []))[1:], (points, spacing, index)):
                    part.append(value)
    found = []
    for (matrix, mirror), points, spacing, index in views.values():
        stroke, centre, normal = surface.follow(points, spacing, matrix)
        if mirror is not None:
            centre, normal = centre @ mirror[:3, :3] + mirror[3, :3], normal @ mirror[:3, :3]
        found.append((np.array(index)[stroke], centre, normal))
    return tuple(np.concatenate(part) for part in zip(*found)) if found else (np.zeros(0, int), np.zeros((0, 3)), np.zeros((0, 3)))


def coverage(action, centres, normals, surface):
    """(first pixel, opacity of consecutive pixels) painted by one action, before its own opacity."""
    brush, radius, alpha = action["brush"], radius_of(action), brush_alpha(action)
    limit = np.cos(np.pi * brush["cullingAngle"])
    centres32, normals32 = centres.astype(np.float32), normals.astype(np.float32)
    reach = radius * 1.01 + 0.75 * min(surface.largest_texel, FINEST * radius)
    parts = []
    for stamp, texel in surface.texels_near(centres, np.full(len(centres), reach)):
        d = (surface.points[texel] - centres32[stamp]) / np.float32(radius)
        square = np.einsum("ij,ij->i", d, d)
        near = np.nonzero(square < (reach / radius) ** 2)[0]
        stamp, texel, d, square = stamp[near], texel[near], d[near], square[near]
        n = normals32[stamp]
        facing = np.einsum("ij,ij->i", surface.normals[texel], n)
        height = np.abs(np.einsum("ij,ij->i", d, n))
        across = np.sqrt(np.maximum(square - height * height, 0))
        # Exact where the axes of the texels follow the tilt, close elsewhere
        width = surface.texel[texel] / np.float32(radius) * (1 + np.abs(facing)) / 2
        height = np.maximum(height - width, 0)
        if brush["alignment"] == TANGENT_WRAP:
            opacity = alpha(across / np.maximum(1 - 0.9 * height * height, 1e-3), width) * smoothstep((1 - height) * 5)
        else:
            opacity = alpha(across, width) * np.maximum(1 - height, 0)
        if brush["cullingEnabled"]:
            opacity = opacity * smoothstep(0.5 + 2 * (facing - limit))
        opacity = opacity * brush["flow"]
        used = np.nonzero(opacity > 1e-6)[0]
        if len(used):
            pixel = surface.texel_pixel[texel[used]]
            first = pixel.min()
            with np.errstate(divide="ignore"):
                parts.append((first, np.bincount(pixel - first, np.log1p(-np.minimum(opacity[used], 1)))))
    if not parts:
        return 0, np.zeros(0)
    first, last = min(f for f, _ in parts), max(f + len(v) for f, v in parts)
    total = np.zeros(last - first)
    for start, values in parts:
        total[start - first:start - first + len(values)] += values
    return first, -np.expm1(total)


def check_actions(actions):
    """Raise Unsupported when `render_paint` would, without the time it takes, except for a few cases found on the way."""
    for action in actions:
        if not action["enabled"]:
            continue
        if action[""] == "DataActionDecal":
            sources = action.get("sources", [])
            if any(s[""] != "DataSourceUniform" or s["opacity"] != 1 for s in sources) or action.get("opacity", 1) != 1 or action.get("blendingMode", 2) != 2:
                raise Unsupported("polygon fill option")
            continue
        if action[""] not in ("DataActionPaint", "DataActionEraser"):
            raise Unsupported(action[""][len("DataAction"):].lower())
        check(action)
        brush_alpha(action)
        if any(s[""] != "DataSourceUniform" for s in action.get("sourceColor", [])):
            raise Unsupported("material brush")


def render_paint(actions, size, below=None, surface=None, channels=None):
    """Paint `actions` (bottom to top) over `below`.

    size: (height, width). surface: Surface(scene.meshes, index of the material, size); strokes need the mesh.
    channels: the channel bits to return ("mask" in a mask), by default those the brushes write.
    below: {channel: (values, alpha)}. Returns the same: values as Painter exports them, straight alpha; unchanged outside the UV islands.
    Raises Unsupported for what was not verified against Painter (smudge, brushes made of a Substance, jitter...).
    """
    actions = [a for a in actions if a["enabled"]]
    check_actions(actions)
    if surface is None:
        raise Unsupported("strokes without their mesh")
    if channels is None:
        channels = sorted({s["channelTypes"] or "mask" for a in actions for s in a.get("sourceColor", [])}, key=str)
    index, centres, normals = stamps_of(actions, surface)
    order = np.argsort(index, kind="stable")
    index, centres, normals = index[order], centres[order], normals[order]
    state, base = {}, {}
    for channel in channels:
        width = next((len(s["color"]) for a in actions for s in a.get("sourceColor", []) if writes(s, channel)), 3)
        width = 1 if channel == "mask" else width
        values, alpha = (below or {}).get(channel) or (np.zeros((*size, width)), np.zeros(size))
        alpha = alpha.reshape(-1)[surface.pixels].astype(np.float64)
        values = values.reshape(size[0] * size[1], -1)[surface.pixels] * alpha[:, None]
        state[channel], base[channel] = (values, alpha), (values.copy(), alpha.copy())
    for i, action in enumerate(actions):
        if action[""] == "DataActionDecal":
            for color, pixels in filled(action, surface):
                for channel, (values, alpha) in state.items():
                    chosen = color or next((s["color"] for s in action["sources"] if writes(s, channel)), None)
                    if chosen:
                        values[pixels], alpha[pixels] = chosen[:values.shape[1]], 1
            continue
        mine = slice(*np.searchsorted(index, [i, i + 1]))
        if mine.start == mine.stop:
            continue
        first, opacity = coverage(action, centres[mine], normals[mine], surface)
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
