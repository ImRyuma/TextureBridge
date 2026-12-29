"""Fills projected through the mesh: their pixels as Painter draws them, and the same projections in TextureCraft.

Positions are those of the mesh in the .spp, whose longest side goes from -1 to 1. Measured with Painter 12.2 and texturecraft-cli 0.7.4.
"""

import numpy as np

import spp_effects
import spp_project
from spp_brush import in_threads, smoothstep

UV, PLANAR, TRIPLANAR, SPHERICAL, CYLINDRICAL, PER_TILE, WARP = 0, 1, 2, 3, 4, 6, 7
IN_3D = PLANAR, TRIPLANAR, SPHERICAL, CYLINDRICAL, WARP
PART = 1 << 18  # texels computed at once
FAR = 1e3  # further than any part of a mesh, in the unit of a projection
IMAGE_MEMORY = 2 << 30  # TextureCraft holds every texel of an image fill in 16 bytes
FADE = 0.75  # the depth culling hardness TextureCraft's warp always has


def turned(angles):
    """The matrix whose columns are the axes of a projection turned around x, y and z."""
    matrix = np.eye(3)
    for axis, angle in enumerate(angles):
        i, j = (axis + 1) % 3, (axis + 2) % 3
        turn = np.eye(3)
        turn[i, i] = turn[j, j] = np.cos(angle)
        turn[i, j], turn[j, i] = -np.sin(angle), np.sin(angle)
        matrix = matrix @ turn
    return matrix


def warp_reach(action):
    """How far a warp goes along its axis, in the unit of the mesh."""
    return action["dddGrid"]["depth"] * np.linalg.norm(turned(action["dddEulerAngles"])[2] * action["dddSize"])


def check(action):
    """Raise Unsupported for the options of a projection through the mesh that were not measured."""
    if action["projection"] not in IN_3D:
        raise spp_effects.Unsupported("projection from another UV set")
    if action["uvTransformation"]["scaleMode"]:
        raise spp_effects.Unsupported("physical size")
    if (action.get("symmetry") or {}).get("enabled"):
        raise spp_effects.Unsupported("projection symmetry")
    if action["projection"] == WARP:
        for vertex in action["dddGrid"]["vertices"]:
            flat = (*(2 * at - 1 for at in vertex["positionUV"]), 0)
            if np.abs(np.subtract(vertex["position3D"], flat)).max() > 1e-3:
                raise spp_effects.Unsupported("deformed warp")


def in_repeats(action, scene):
    """The transform of a triplanar fill whose image has a size in centimeters, as how often it is repeated on the mesh."""
    # shortcut: compared with Painter for a projection of the usual size only, measure how another one counts to lift this
    placed = action["uvTransformation"]
    if placed.get("scaleMode") != 2 or action["projection"] != TRIPLANAR or tuple(action["dddSize"]) != (1, 1, 1) or placed["physicalSizeBoundedByScaleFactors"] or min(placed["scalePhysicalSize"]) <= 0:
        return placed
    whole = 2 * float(scene().normalization[1]) * scene().unit
    return {**placed, "scaleFactors": tuple(whole / size for size in placed["scalePhysicalSize"]), "scaleMode": 0}


class Geometry:
    """Where the mesh is at each texel of a texture set, from the surface strokes are cast on."""

    def __init__(self, surface, padding):
        self.surface, self.padding = surface, padding
        order = np.lexsort((surface.groups[0][surface.texel_face], surface.texel_pixel))  # in the order of the mesh
        counts = np.bincount(surface.texel_pixel, minlength=len(surface.pixels))
        starts = np.cumsum(counts) - counts
        # Parts of the mesh can share their UV: (pixels, the texel of each)
        self.copies = [(np.nonzero(counts > number)[0], order[(starts + number)[counts > number]]) for number in range(counts.max())]
        height, width = surface.size
        left, top, columns, rows = surface.grid
        faces, uv = surface.faces, (surface.uv - (left, top - rows + 1)) / (columns, rows) * (width, height)
        # Strokes go on across the edges of the texture, projections do not
        row, column = np.divmod(surface.pixels[surface.texel_pixel], width)
        self.is_inside = np.ones(len(column), bool)
        for at, corners in ((column, uv[faces, 0]), (height - 1 - row, uv[faces, 1])):
            self.is_inside &= (at > corners.min(1)[surface.texel_face] - 0.51) & (at < corners.max(1)[surface.texel_face] - 0.49)
        (a, b), (e1, e2) = (((values[faces[:, 1]] - values[faces[:, 0]]), values[faces[:, 2]] - values[faces[:, 0]]) for values in (uv, surface.positions))
        area = (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])[:, None]
        area = np.where(area == 0, 1, area)
        # From a texel to the next one, right and up
        self.steps = ((e1 * b[:, 1:] - e2 * a[:, 1:]) / area).astype(np.float32), ((e2 * a[:, :1] - e1 * b[:, :1]) / area).astype(np.float32)

    def parts(self, texels):
        """(positions, normals, (steps right, steps up)) of `texels`, a part at a time."""
        for start in range(0, len(texels), PART):
            part = texels[start : start + PART]
            face = self.surface.texel_face[part]
            yield self.surface.points[part], self.surface.normals[part], tuple(step[face] for step in self.steps)

    def image(self, values):
        """Values of the covered pixels as an image, that goes on around the UV islands."""
        found = np.zeros((self.surface.size[0] * self.surface.size[1], values.shape[1]), np.float32)
        found[self.surface.pixels] = values
        return found[self.padding].reshape(*self.surface.size, -1)

    def projected(self, image, action, is_normal=False):
        """(`image`, or None for a plain color, as a projection draws it on the mesh, where it is drawn). Normals are turned into the frame of the texture."""
        limits = "depthCulling", "backfaceCulling", "cylinderHideCaps"
        goes_on = action["dddWrap"] and action["uvSamplingWrap"] == spp_effects.REPEAT and action["cylinderCullingAngle"] == 1 and not any(action[name] for name in limits)
        if image is None and goes_on and action["projection"] != WARP:  # a plain color, even where the mesh is not
            check(action)
            return np.zeros((*self.surface.size, 0), np.float32), np.ones(self.surface.size, np.float32)
        found = self.image(self.texels(image, action, is_normal=is_normal))
        return found[..., :-1], found[..., -1]

    def texels(self, image, action, sampled=None, every=1, is_last=False, is_normal=False):
        """The same at the pixels the mesh covers, or one out of `every`, with where it is drawn as the last value; `sampled` replaces `seen`.

        Where parts of the mesh share their UV, Painter draws the least faded one and then the nearest to the
        middle of the projection, TextureCraft the last one (`is_last`).
        """
        check(action)
        if not self.is_inside.any():
            raise spp_effects.Unsupported("projection on UV beyond the texture")
        matrix, size = turned(action["dddEulerAngles"]).astype(np.float32), np.float32(action["dddSize"])
        turn, middle = tiling(action), np.float32(action["uvTransformation"]["translation"]) + np.float32(0.5)
        levels = [image] if image is not None else []
        while levels and max(levels[-1].shape[:2]) > 1 and action["filtering"] != spp_effects.NEAREST:
            last = levels[-1]
            levels.append(spp_effects.box_reduced(spp_effects.box_reduced(last, 0, max(last.shape[0] // 2, 1)), 1, max(last.shape[1] // 2, 1)))

        is_framed = action["projection"] == WARP and action["uvSamplingWrap"] == spp_effects.NO_REPEAT and tuple(action["uvTransformation"]["scaleFactors"]) == (1, 1)

        def away(texels):
            def of(part):
                points, normals, _ = part
                points = (points - np.float32(action["dddPosition"])) @ matrix / size
                shown = coverage(action, points, normals @ matrix)
                if is_framed:
                    shown *= (abs(points[:, :2]) <= 1).all(1)
                return np.linalg.norm(points, axis=1) - FAR * shown

            if is_last:
                return np.where(self.is_inside[texels], 0, np.inf)
            return np.where(self.is_inside[texels], np.concatenate(in_threads(of, self.parts(texels))), np.inf)

        def draw(part):
            points, normals, steps = part
            points = (points - np.float32(action["dddPosition"])) @ matrix / size
            steps = [step @ matrix / size for step in steps]
            normals = normals @ matrix
            shown = coverage(action, points, normals)
            planes = shares(action, normals) if action["projection"] == TRIPLANAR else np.ones((len(points), 1), np.float32)
            values = np.zeros((len(points), 0 if image is None else image.shape[2]), np.float32)
            alpha = np.zeros(len(points), np.float32)
            for axis, share in enumerate(planes.T):
                k = np.nonzero((share > 0) & (shown > 0))[0]
                if not len(k):
                    continue
                side = np.where(normals[k, axis] >= 0, 1, -1)
                uv = mapped(action, points[k], axis, side)
                moves = []
                for step in steps:
                    move = mapped(action, points[k] + step[k], axis, side) - uv
                    if action["projection"] in (SPHERICAL, CYLINDRICAL):  # across the seam
                        whole = 1 / action["cylinderCullingAngle"] if action["projection"] == CYLINDRICAL else 1
                        move[:, 0] -= np.round(move[:, 0] / whole) * whole
                    moves.append(move @ turn.T)
                uv = (uv - middle) @ turn.T + np.float32(0.5)
                found, inside = (sampled or seen)(levels or [np.zeros((1, 1, 1), np.float32)], action, uv, *moves)
                if is_normal:
                    found = in_frame(found, turn, axis, side, normals[k], *(step[k] for step in steps))
                if levels:
                    values[k] += found * share[k, None]
                alpha[k] += inside * share[k]
            return np.concatenate([values, (alpha * shown)[:, None]], 1)

        nearest, depth, clashes = self.copies[0][1].copy(), None, 0
        for pixels, texels in self.copies[1:]:
            depth = away(nearest) if depth is None else depth
            found = away(texels)
            clashes += np.count_nonzero((found < -1) & (depth[pixels] < -1))
            closer = (found <= depth[pixels]) if is_last else found < depth[pixels]
            nearest[pixels[closer]], depth[pixels[closer]] = texels[closer], found[closer]
        if action["projection"] == WARP and clashes > 0.005 * len(nearest):
            raise spp_effects.Unsupported("warp on several parts of the mesh with the same UV")
        nearest = nearest[::every]
        result = np.concatenate(in_threads(draw, self.parts(nearest)))
        if is_normal:
            ways = result[:, :3] * 2 - 1
            result[:, :3] = ways / np.maximum(np.linalg.norm(ways, axis=1, keepdims=True), 1e-6) / 2 + 0.5
        result[~self.is_inside[nearest], -1] = 0
        return result


def in_frame(found, turn, axis, side, normals, right, up):
    """Normals of an image that shows on a plane of a triplanar projection, in the frame of the texture: `right` and `up` of it on the mesh."""
    zero, one = np.zeros_like(side), np.ones_like(side)
    plane = [((zero, zero, -side), (zero, one, zero)), ((one, zero, zero), (zero, zero, -side)), ((side, zero, zero), (zero, one, zero))][axis]
    plane = np.stack([np.stack(way, 1) for way in plane], 1).astype(np.float32)  # where u and v grow
    ways = turn / np.maximum(np.linalg.norm(turn, axis=1, keepdims=True), 1e-9) @ plane
    x, y, z = (found[:, :3] * 2 - 1).T
    bent = x[:, None] * ways[:, 0] + y[:, None] * ways[:, 1]
    result = found.copy()
    for i, way in enumerate((right, up)):
        way = way - normals * (way * normals).sum(1, keepdims=True)
        result[:, i] = (bent * way).sum(1) / np.maximum(np.linalg.norm(way, axis=1), 1e-12) / 2 + 0.5
    return result


def tiling(action):
    """What turns and repeats the UV of a projection, around its middle."""
    placed = action["uvTransformation"]
    cosine, sine = np.cos(placed["rotation"]), np.sin(placed["rotation"])
    return (np.array([[cosine, sine], [-sine, cosine]]) * np.array(placed["scaleFactors"])[:, None]).astype(np.float32)


def around(points):
    """How far around the y axis, in turns."""
    return (np.arctan2(points[:, 0], points[:, 2]) / (2 * np.pi) + 0.25) % 1


def mapped(action, points, axis, side):
    """Where local `points` are in the tile of a projection; `axis` and `side` choose a plane of a triplanar one."""
    kind = action["projection"]
    x, y, z = points.T
    if kind in (PLANAR, WARP):
        return np.stack([x, y], 1) / 2 + 0.5
    if kind == TRIPLANAR:
        return np.stack([(-side * z, y), (x, -side * z), (side * x, y)][axis], 1) / 2 + 0.5
    if kind == SPHERICAL:
        return np.stack([around(points), np.arcsin(np.clip(y / np.maximum(np.linalg.norm(points, axis=1), 1e-9), -1, 1)) / np.pi + 0.5], 1)
    return np.stack([around(points) / action["cylinderCullingAngle"], y / 2 + 0.5], 1)


def coverage(action, points, normals):
    """Where a projection is seen, without the edges of its image; `points` are local, `normals` only turned."""
    kind, z = action["projection"], abs(points[:, 2])
    shown = np.ones(len(points), np.float32)
    if not action["dddWrap"]:
        if kind == SPHERICAL:
            shown *= np.linalg.norm(points, axis=1) <= 1
        elif kind == CYLINDRICAL:
            shown *= (np.hypot(points[:, 0], points[:, 2]) <= 1) & (abs(points[:, 1]) <= 1)
        else:
            shown *= (abs(points[:, : 2 if kind == WARP else 3]) <= 1).all(1)
    if kind == WARP:
        z = z * action["dddSize"][2] / warp_reach(action)
        shown *= z <= 1
    if kind in (PLANAR, WARP) and action["depthCulling"]:
        shown *= smoothstep((1 - z) / max(1 - action["depthCullingHardness"], 1e-6))
    if kind == PLANAR and action["backfaceCulling"]:
        angle = np.degrees(np.arccos(np.clip(normals[:, 2], -1, 1)))
        shown *= smoothstep((action["backfaceCullingAngle"] * 180 - angle) / max(45 * (1 - action["backfaceCullingHardness"]), 1e-3))
    if kind == CYLINDRICAL:
        shown *= around(points) <= action["cylinderCullingAngle"]
        if action["cylinderHideCaps"]:
            shown *= smoothstep((0.75 - abs(normals[:, 1])) / 0.5)
    return shown.astype(np.float32)


def shares(action, normals):
    """How much each plane of a triplanar projection counts."""
    size = abs(normals)
    size = size / np.maximum(size.max(1, keepdims=True), 1e-9)
    low = min(0.5 + action["sideHardness"] / 2, 0.9999)
    found = smoothstep((size - low) / (1 - low))
    return (found / found.sum(1, keepdims=True)).astype(np.float32)


def seen(levels, action, uv, right, up):
    """Texels of an image, reduced to each of its `levels`, at `uv`; `right` and `up` lead to those of the next pixels.

    The same filter as spp_effects.placed, whose steps are the same everywhere.
    """
    wrap, filtering = action["uvSamplingWrap"] if action["projection"] != TRIPLANAR else spp_effects.REPEAT, action["filtering"]
    repeats = wrap in (spp_effects.REPEAT, spp_effects.REPEAT_U), wrap in (spp_effects.REPEAT, spp_effects.REPEAT_V)
    inside = np.ones(len(uv), np.float32)
    for at, is_repeated in zip(uv.T, repeats):
        if not is_repeated:
            inside *= (at >= 0) & (at < 1)
    height, width = levels[0].shape[:2]
    if filtering == spp_effects.NEAREST:
        x, y = (np.floor(at * length).astype(int) % length for at, length in zip(uv.T, (width, height)))
        return levels[0][height - 1 - y, x], inside
    footprint = np.stack([np.hypot(step[:, 0] * width, step[:, 1] * height) for step in (right, up)])
    long, short = np.minimum(footprint.max(0), 1e6), footprint.min(0)
    is_high = filtering == spp_effects.HIGH_QUALITY
    reach = 3 if is_high else 2**1.5
    narrow = np.maximum(short / reach, 1)
    probes = np.clip(np.ceil(long / reach / narrow - 0.1), 1, 16).astype(int)
    level = np.minimum(np.log2(np.maximum(narrow, long / reach / 16)), len(levels) - 1)
    lower = np.minimum(level.astype(int), max(len(levels) - 2, 0))
    fraction = np.minimum(1, 1.75 * (level - lower))
    spread = np.clip(short - 1, 0, 1) if is_high else np.zeros(len(uv))
    axis = np.where((footprint[1] > footprint[0])[:, None], up, right) / (3 if is_high else 1)
    result = np.zeros((len(uv), levels[0].shape[2]), np.float32)
    for number in np.unique(lower):
        for upper in (0, 1):
            share = fraction if upper else 1 - fraction
            at_level = np.nonzero((lower == number) & (share > 0))[0]
            if not len(at_level):
                continue
            image = levels[min(number + upper, len(levels) - 1)]
            for x, y, weight in spp_effects.SAMPLES if is_high else [(0, 0, 1)]:
                weights = (weight * spread + (1 - spread) * (x == y == 0))[at_level]
                for probe in range(probes[at_level].max()):
                    is_used = (probes[at_level] > probe) & (weights > 0)
                    k = at_level[is_used]
                    if len(k):
                        spot = uv[k] + right[k] * (x / 3) + up[k] * (y / 3) + axis[k] * ((probe + 0.5) / probes[k] - 0.5)[:, None]
                        found = spp_effects.bilinear(image, spot[:, 0], 1 - spot[:, 1], repeats)
                        result[k] += found * (weights[is_used] * share[k] / probes[k])[:, None].astype(np.float32)
    return result, inside


# --- In TextureCraft ---------------------------------------------------------------------------

WRAPS = {spp_effects.REPEAT: "Repeat", spp_effects.NO_REPEAT: "None", spp_effects.REPEAT_U: "RepeatHorizontally", spp_effects.REPEAT_V: "RepeatVertically"}
KINDS = {PLANAR: "Planar", TRIPLANAR: "Triplanar", SPHERICAL: "Spherical", CYLINDRICAL: "Cylindrical"}


def alike(a, b, most=0.01):
    """Whether two images differ by less than half a level of 255 on average, and `most` nearly everywhere."""
    gap = np.abs(a - b)
    return gap.mean() <= most / 5 and (gap > most).mean() <= 0.005


def place_of(action):
    """The UV projection of a fill as TextureCraft writes it, from the top left instead of the middle, v down."""
    placed = action["uvTransformation"]
    (across, up), (right, high) = placed["scaleFactors"], placed["translation"]
    cosine, sine = np.cos(placed["rotation"]), np.sin(placed["rotation"])
    offset = 0.5 - across * (cosine * (0.5 + right) - sine * (0.5 - high)), 0.5 - up * (sine * (0.5 + right) + cosine * (0.5 - high))
    return {"scale": [across, up], "rotation": float(np.degrees(placed["rotation"])), "offset": [float(v) for v in offset]}


class Bounds:
    """The place and size of the whole mesh in the .spp and in the .glb, which TextureCraft's projections are given in."""

    def __init__(self, scene):
        points = [mesh["positions"] for mesh in scene.meshes if len(mesh["positions"])]
        low, high = np.min([part.min(0) for part in points], 0), np.max([part.max(0) for part in points], 0)
        self.middle, self.radius = (low + high) / 2, float(np.linalg.norm(high - low) / 2)
        center, scale = scene.normalization
        self.center, self.unit = center * scene.unit / 100, float(scale * scene.unit / 100)


def angles_of(matrix):
    """The degrees around x, y and z that give TextureCraft a turned projection: it turns them in the other order."""
    around_y = np.arcsin(np.clip(-matrix[2, 0], -1, 1))
    return [float(np.degrees(angle)) for angle in (np.arctan2(matrix[2, 1], matrix[2, 2]), around_y, np.arctan2(matrix[1, 0], matrix[0, 0]))]


def projection_of(action, bounds, fades=False):
    """The projection of a fill as TextureCraft writes it, or None when it has no such one.

    `fades` tells whether the depth culling of a planar one shows on the mesh: a warp has the same.
    """
    kind, placed = action["projection"], place_of(action)
    if kind == PER_TILE:
        return "UvTile"
    if kind == UV:
        return None if action["uvTransformation"]["scaleMode"] else {"Uv": placed}
    try:
        check(action)
    except spp_effects.Unsupported:
        return None
    matrix, size = turned(action["dddEulerAngles"]), np.array(action["dddSize"], np.float64)
    culled = {"on": bool(action["backfaceCulling"]) and kind == PLANAR, "angle": action["backfaceCullingAngle"] * 180, "hardness": action["backfaceCullingHardness"]}
    # What TextureCraft calls depth culling hides what is behind the mesh, which Painter does not
    projector = {"rotation": [0.0] * 3, "scale": [1.0] * 3, "crop": "ExtendsOutside" if action["dddWrap"] else "Cropped", "backface": culled, "depth": {"on": False, "hardness": FADE}}
    if culled["on"] and action["backfaceCullingHardness"] < 1:  # shortcut: its fade is up to 20/255 off, fit it when a project uses it
        return None
    if kind == WARP or kind == PLANAR and fades:
        is_same = action["depthCulling"] and abs(action["depthCullingHardness"] - FADE) < 1e-3 and not culled["on"] and (kind == WARP or action["dddWrap"])
        return {"Warp": warp_of(action, bounds, matrix, size, projector)} if is_same else None
    if kind == CYLINDRICAL and (action["cylinderCullingAngle"] < 1 or action["cylinderHideCaps"]):
        return None
    offset = (bounds.middle - action["dddPosition"]) @ matrix / size
    size = size / bounds.radius
    if kind in (SPHERICAL, CYLINDRICAL):  # it goes around the other way
        offset[2], size[2] = -offset[2], -size[2]
    projector |= {"rotation": angles_of(matrix), "scale": size.tolist()}
    tiles = {"tiling": placed["scale"], "rotation": placed["rotation"], "offset": placed["offset"]}
    more = {PLANAR: {"axis": 2}, CYLINDRICAL: {"axis": 1}}.get(kind, {})
    if kind == TRIPLANAR:
        # Only close: its sides blend by a power of the normal, and three of the six are mirrored. It turns and repeats around a corner
        more, offset = {"sharpness": float(min(4 / max(1 - action["sideHardness"], 1e-3), 64))}, offset / 2
        (across, down), angle = placed["scale"], np.radians(placed["rotation"])
        middle = across * (np.cos(angle) - np.sin(angle)) / 2, down * (np.sin(angle) + np.cos(angle)) / 2
        tiles["offset"] = [float(at + more_) for at, more_ in zip(placed["offset"], middle)]
    return {KINDS[kind]: {"scale": 1.0, **more, "offset": offset.tolist(), "uv": tiles, "projector": projector}}


def warp_of(action, bounds, matrix, size, projector):
    """A frame in the unit of the .glb, with the fade that Painter calls depth culling: a warp that was not deformed, or a planar projection."""
    reach, wider = size[2], 1.0
    if action["projection"] == WARP:
        reach = warp_reach(action)
    else:  # a frame around the whole mesh
        far = bounds.radius + np.linalg.norm(bounds.middle - action["dddPosition"])
        wider = float(max(far / size[:2].min(), 1))
        size = size * wider
    frame = {
        "center": (bounds.center + np.array(action["dddPosition"]) * bounds.unit).tolist(),
        "normal": matrix[:, 2].tolist(),
        "up": matrix[:, 1].tolist(),
        "size": (2 * size[:2] * bounds.unit).tolist(),
        "rotation": 0.0,
        "offset": [0.0, 0.0],
        "depth": 0.0,
    }
    placed = action["uvTransformation"]
    across, up = (float(times * wider) for times in placed["scaleFactors"])
    right, high = (at / wider for at in placed["translation"])
    cosine, sine = np.cos(placed["rotation"]), np.sin(placed["rotation"])
    # It repeats the image from the top left, but turns it around the middle
    offset = 0.5 - across / 2 - across * (cosine * right + sine * high), 0.5 - up / 2 + up * (cosine * high - sine * right)
    return {
        "frame": frame,
        "corners": [[-0.5, 0.5], [0.5, 0.5], [0.5, -0.5], [-0.5, -0.5]],
        "depth": float(reach / (2 * size[:2].max())),
        "uv": {"tiling": [across, up], "rotation": float(np.degrees(placed["rotation"])), "offset": [float(at) for at in offset]},
        "projector": {**projector, "crop": "Cropped"},
    }


def as_texturecraft(image, is_color):
    """What samples the levels of an image like TextureCraft: as `shown_image`, with the steps of each texel."""

    def sampled(levels, action, uv, right, up):
        repeats = [action["uvSamplingWrap"] in (spp_effects.REPEAT, one) for one in (spp_effects.REPEAT_U, spp_effects.REPEAT_V)]
        inside = np.ones(len(uv), np.float32)
        for at, is_repeated in zip(uv.T, repeats):
            if not is_repeated:
                inside *= (at >= 0) & (at < 1)
        u, v = uv[:, 0], 1 - uv[:, 1]
        level = np.zeros(len(uv))
        if action["filtering"] == spp_effects.HIGH_QUALITY:
            level = np.log2(np.clip(np.maximum(*(np.hypot(*(step * image.shape[1::-1]).T) for step in (right, up))), 1, 2.0 ** (len(levels) - 1)))
        if action["filtering"] == spp_effects.NEAREST:
            return levels[0][np.floor(v * image.shape[0]).astype(int) % image.shape[0], np.floor(u * image.shape[1]).astype(int) % image.shape[1]], inside
        result = np.zeros((len(uv), image.shape[2]), np.float32)
        for number in np.unique(np.floor(level).astype(int)):
            for upper in (0, 1):
                share = level - number if upper else number + 1 - level
                k = np.nonzero((np.floor(level) == number) & (share > 0))[0]
                if len(k):
                    values = spp_effects.bilinear(levels[number + upper] if number + upper else image, u[k], v[k], repeats)
                    result[k] += (spp_effects.to_linear(values) if is_color and not number + upper else values) * share[k, None].astype(np.float32)
        return result, inside

    return sampled


def shown_image(image, place, size, wrap, filtering, step=1, is_color=False, grid=(0, 0, 1, 1)):
    """(values, coverage) of an image in a UV fill of TextureCraft, one row out of `step`; it reduces colors in linear light.

    `grid` is that of the UV tiles, see spp_project.grid_of.
    """
    left, top, columns, rows = grid
    height, width = size[0] // rows, size[1] // columns
    x, y = (first + (np.arange(length * count)[::by] + 0.5) / length for first, length, count, by in ((left, width, columns, 1), (-top, height, rows, step)))
    x, y = x[None], y[:, None]
    (across, down), angle = place["scale"], np.radians(place["rotation"])
    cosine, sine = np.cos(angle), np.sin(angle)
    u, v = (x * cosine - y * sine) * across + place["offset"][0], (x * sine + y * cosine) * down + place["offset"][1]
    repeats = wrap in ("Repeat", "RepeatHorizontally"), wrap in ("Repeat", "RepeatVertically")
    inside = np.ones(u.shape, np.float32)
    for at, is_repeated in zip((u, v), repeats):
        if not is_repeated:
            inside[(at < 0) | (at >= 1)] = 0
    texels = np.array([[cosine * across, sine * down], [sine * across, cosine * down]]) * image.shape[1::-1] / np.array([[width], [height]])
    level = np.log2(max(np.hypot(*texels.T).max(), 1)) if filtering == "BilinearHq" else 0
    if level <= 1e-6:
        return spp_effects.bilinear(image, u, v, repeats), inside
    to_linear, to_srgb = (spp_effects.to_linear, spp_effects.to_srgb) if is_color else (lambda values: values,) * 2
    reduced = to_linear(image)
    for _ in range(int(level)):
        reduced = spp_effects.halved(reduced)
    result = spp_effects.bilinear(reduced, u, v, repeats) if level >= 1 else to_linear(spp_effects.bilinear(image, u, v, repeats))
    if level % 1 > 1e-6:
        result += (spp_effects.bilinear(spp_effects.halved(reduced), u, v, repeats) - result) * np.float32(level % 1)
    return to_srgb(result), inside


FILTERINGS = {spp_effects.HIGH_QUALITY: "BilinearHq", spp_effects.SHARP: "BilinearSharp", spp_effects.NEAREST: "Nearest"}


def picture(source, kind, size, spp):
    """(the image of a source as TextureCraft keeps it for a channel, from 0 to 1, its alpha, what tells it apart, its name)."""
    if source[""] == "DataSourceBitmap":
        url, space = source["bitmap"]["urlToBitmapRes"], spp_effects.color_space(source["bitmap"])
        pixels, alpha = spp_effects.read_image(source["bitmap"], spp, kind)
        key, name = (url, space, kind), url.partition("?")[0].rpartition("/")[2]
    else:
        pixels, space = spp_effects.substance_image(source["procedural"], size, spp), (0, 0)
        alpha, key, name = np.ones_like(pixels[..., :1]), (source["uid"], kind), spp_project.substance_name(source["procedural"])
    values = spp_effects.as_channel(pixels, kind, space)
    if kind == "color":
        values = spp_effects.to_srgb(values)
    elif kind == "signed":  # the layer brings it back to -1..1
        values = values * 0.5 + 0.5
    return values, alpha, key, name


def live_image(converter, action, source, kind, drawn, most=0.01):
    """A fill with an image as TextureCraft writes it: {"source", "projection", "sampling"} and the "alpha" of the image or None.

    `drawn` is the (values, alpha) Painter gives, `most` the difference allowed nearly everywhere: "is_exact" tells whether it holds.
    None when there is no such fill, or no memory for its image.
    """
    renderer, size = converter.renderer, drawn[1].shape
    tile, grid = spp_project.tile_size(converter.material)[::-1], spp_project.grid_of(converter.material)
    if source[""] not in ("DataSourceBitmap", "DataSourceProcedural") or kind == "data":
        return None
    try:
        image, alpha, key, name = picture(source, kind, tile, renderer.spp)
    except spp_effects.Unsupported:  # a pattern computed another way
        return None
    wrap = WRAPS[action["uvSamplingWrap"]] if action["projection"] != TRIPLANAR else "Repeat"
    has_alpha = alpha.min() < 1

    def written(image, alpha, projection, filtering, is_exact=True):
        if not is_exact and converter.image_memory > IMAGE_MEMORY / 2:  # the rest is for those that are seen
            return None
        found = converter.mask_image((*key, image.shape), image, name)
        more = converter.mask_image((*key, image.shape, "alpha"), alpha, f"{name}_alpha") if has_alpha and found else None
        if not found or has_alpha and not more:
            return None
        return {"source": {"Image": {"name": found}}, "projection": projection, "sampling": {"filtering": filtering, "wrap": wrap, "scale": "Tiling"}, "alpha": more, "is_exact": is_exact}

    if action["projection"] in IN_3D:
        if kind == "normal":
            return None
        geometry = renderer.geometry(converter.material)
        every = max(len(geometry.surface.pixels) >> 18, 1)
        shown = geometry.texels(None, action, every=every, is_last=True)[:, 0]
        fades = action["projection"] == PLANAR and action["depthCulling"] and not alike(shown, geometry.texels(None, {**action, "depthCulling": 0}, every=every, is_last=True)[:, 0])
        projection = projection_of(action, renderer.bounds, fades)
        if not projection:
            return None
        spots = np.unravel_index(geometry.surface.pixels[::every], size)
        wanted, seen_ = (np.broadcast_to(part, (*size, *part.shape[2:]))[spots] for part in drawn)
        used = [action["filtering"]] if action["filtering"] == spp_effects.NEAREST else [spp_effects.HIGH_QUALITY, spp_effects.SHARP]
        for filtering in used if action["projection"] != TRIPLANAR else ():
            tried = {**action, "filtering": filtering}
            values = geometry.texels(spp_effects.to_linear(image) if kind == "color" else image, tried, as_texturecraft(image, kind == "color"), every, True)[:, :-1]
            values = spp_effects.to_srgb(values) if kind == "color" else values
            if has_alpha and not alike(geometry.texels(alpha, tried, as_texturecraft(alpha, False), every, True)[:, 0] * shown, seen_, most):
                continue
            if alike(values * (seen_ > 0)[:, None], wanted * (seen_ > 0)[:, None], most):
                return written(image, alpha, projection, FILTERINGS[filtering])
        return written(image, alpha, projection, FILTERINGS[used[0]], False)
    if action["projection"] == PER_TILE:
        action = {**action, "uvTransformation": STILL, "uvSamplingWrap": spp_effects.REPEAT}
        wrap = "Repeat"
    elif action["uvTransformation"]["scaleMode"] or kind == "normal" and action["uvTransformation"]["rotation"]:
        return None
    scale, step = action["uvTransformation"]["scaleFactors"], max(size[0] // 512, 1)
    # Not more texels than the texture set shows: one tile as Painter draws it, or the image itself
    shown = [round(length / abs(times)) if times else 0 for length, times in zip(tile, scale[::-1])]
    is_whole = all(length and abs(length * abs(times) - full) < 1e-3 for length, times, full in zip(shown, scale[::-1], tile))
    candidates = [lambda: (image, alpha)]
    if is_whole and shown[0] <= image.shape[0] and shown[1] <= image.shape[1] and tuple(shown) != image.shape[:2] and not action["uvTransformation"]["rotation"]:

        def reduced():
            values = np.concatenate([spp_effects.to_linear(image) if kind == "color" else image, alpha], -1)
            values = spp_effects.placed(values, tuple(shown), filtering=action["filtering"])[0]
            return spp_effects.to_srgb(values[..., :-1]) if kind == "color" else values[..., :-1], values[..., -1:]

        candidates.insert(0, reduced)
    place = place_of(action)
    is_tile = np.ones((1, 1), np.float32)
    if converter.material.get("useUVTiles"):  # there can be holes between them
        is_tile = np.zeros((grid[3], grid[2]), np.float32)
        for part in converter.material["uvTiles"]:
            is_tile[grid[1] - part["indices"][1], part["indices"][0] - grid[0]] = 1
        is_tile = is_tile.repeat(tile[0], 0).repeat(tile[1], 1)[::step]
    wanted = np.broadcast_to(drawn[0], (*size, drawn[0].shape[-1]))[::step], np.broadcast_to(drawn[1], size)[::step]
    for candidate in candidates:
        found, clear = candidate()
        for filtering in ("BilinearHq", "BilinearSharp"):
            values, inside = shown_image(found, place, size, wrap, filtering, step, kind == "color", grid)
            if has_alpha:
                inside = inside * shown_image(clear, place, size, wrap, filtering, step, grid=grid)[0][..., 0]
            is_seen = (wanted[1] > 0)[..., None]
            if alike(values * is_seen, wanted[0] * is_seen, most) and alike(inside * is_tile, wanted[1], most):
                return written(found, clear, {"Uv": place}, filtering)
    return written(image, alpha, {"Uv": place}, "BilinearHq", False)


STILL = {"scaleFactors": (1.0, 1.0), "rotation": 0.0, "translation": (0.0, 0.0), "scaleMode": 0}


def live_color(converter, action, alpha):
    """The projection of a plain color, like `live_image`; what is seen of it must be `alpha`."""
    renderer = converter.renderer
    sampling = {"filtering": "BilinearHq", "wrap": WRAPS[action["uvSamplingWrap"]], "scale": "Tiling"}
    if alpha.min() > 0.999:
        projection = projection_of(action, renderer.bounds) if action["projection"] != TRIPLANAR else {"Uv": place_of({"uvTransformation": STILL})}
        return {"projection": projection or {"Uv": place_of({"uvTransformation": STILL})}, "sampling": sampling, "alpha": None, "is_exact": True}
    fades = action["projection"] == PLANAR and action["depthCulling"]
    projection = projection_of(action, renderer.bounds, fades) if action["projection"] != TRIPLANAR else None
    if projection:
        geometry = renderer.geometry(converter.material)
        spots = np.unravel_index(geometry.surface.pixels, geometry.surface.size)
        if not alike(geometry.texels(None, action, is_last=True)[:, 0], np.broadcast_to(alpha, geometry.surface.size)[spots]):
            return None
    return projection and {"projection": projection, "sampling": sampling, "alpha": None, "is_exact": True}
