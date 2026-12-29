"""strokes.c for spp_brush: how much brushes cover, and how smudges move the image. `library` is None where it was not built: numpy does it then."""
import ctypes
import os
from ctypes import c_double, c_int64, c_void_p
from pathlib import Path

import numpy as np
from numpy.ctypeslib import ndpointer

import spp_gpu
from spp_stack import THREADS

VERSION, SMALL, LARGE, FAN = 9, 64, 4096, 4  # as in strokes.c
PART = LARGE  # texels that a thread paints at once
KINDS = ["shape_v2", "shape", "shape_bell", "shape_paraboloid"]  # the round alphas, as numbered there

F32, F64, I32, I64, U8 = (ndpointer(kind, flags="C") for kind in (np.float32, np.float64, np.int32, np.int64, np.uint8))


class Struct(ctypes.Structure):
    """One made with arrays, that it keeps."""

    def __init__(self, **values):
        super().__init__()
        self.kept = {}
        self.hold(**values)

    def hold(self, **values):
        self.kept.update(values)
        kinds = dict(self._fields_)
        for name, value in values.items():
            setattr(self, name, value.ctypes.data if kinds[name] is c_void_p and isinstance(value, np.ndarray) else ctypes.addressof(value) if kinds[name] is c_void_p and value is not None else value)


def fields(numbers="", arrays="", doubles=""):
    return [(name, c_int64) for name in numbers.split()] + [(name, c_double) for name in doubles.split()] + [(name, c_void_p) for name in arrays.split()]


class Mesh(Struct):
    _fields_ = fields("texels", "points normals sizes faces steps longest small large")


class Picture(Struct):
    _fields_ = fields("levels", "rows columns starts pixels") + fields("depths", "filled_rows filled_columns filled_starts filled")


class Brush(Struct):
    _fields_ = fields("alignment culling shape", doubles="limit hardness") + fields("stamps", "centres normals axes radii flows reach table alpha alpha_at colors_at") + fields("shades", "colors") + fields("has_opacity", "stencil")


class Texture(Struct):
    _fields_ = fields("height width", "normals heights slopes starts texel_pixel rank", "left low columns rows")


class Tree(Struct):
    _fields_ = fields("depths", "starts counts boxes") + fields("triangles", "order corners")


class Ground(Struct):
    _fields_ = fields("", "tree uv_tree faces positions normals uv ratios along_u")


class Prints(ctypes.Structure):
    _fields_ = [("count", c_int64), ("room", c_int64), ("prints", ctypes.POINTER(c_double)), ("owners", ctypes.POINTER(c_int64))]


def load():
    try:
        found = ctypes.CDLL(str(Path(__file__).with_name("strokes.dll" if os.name == "nt" else "strokes.so")))
        found.strokes_version.restype = c_int64
        if found.strokes_version() != VERSION:
            return None
    except (OSError, AttributeError):
        return None
    pointer = ctypes.POINTER
    found.paint_texels.argtypes = pointer(Mesh), pointer(Brush), I64, c_int64, c_int64, c_int64, F64, F64
    found.join_texels.argtypes = c_int64, I32, c_int64, c_int64, c_int64, F64, F64, F64, F64
    found.paint_rows.argtypes = pointer(Brush), F64, I32, c_int64, c_int64, c_int64, c_int64, c_int64, F64
    found.prepare_moves.argtypes = pointer(Mesh), pointer(Texture), pointer(Brush), F64, c_int64, c_int64, c_int64, c_void_p, c_void_p
    found.near_stamps.argtypes = pointer(Mesh), pointer(Brush), I64, c_int64, I64, I64, c_int64, c_void_p
    found.near_blocks.argtypes = pointer(Mesh), pointer(Brush), c_int64, c_int64, c_int64, c_void_p
    found.near_stamps.restype = found.near_blocks.restype = c_int64
    found.apply_moves.argtypes = c_void_p, c_int64, I32, c_int64, F64, U8
    found.free_moves.argtypes = (c_void_p,)
    found.prepare_moves.restype, found.free_moves.restype = c_void_p, None
    found.cast_points.argtypes = pointer(Tree), c_void_p, I64, c_int64, F64, I64, F64
    found.cast_down.argtypes = pointer(Tree), c_int64, F64, F64, F64, I64
    found.follow_strokes.argtypes = pointer(Ground), c_int64, F64, c_int64, c_int64, c_void_p, I64, F64, F64
    found.free_prints.argtypes = (pointer(Prints),)
    found.follow_strokes.restype, found.free_prints.restype = pointer(Prints), None
    found.find_touched.argtypes = pointer(Tree), c_void_p, F64, F64, U8
    found.closest_texels.argtypes = pointer(Mesh), c_int64, F64, F64, I64
    found.find_touched.restype = found.closest_texels.restype = None
    found.cast_points.restype = found.cast_down.restype = None
    found.paint_texels.restype = found.apply_moves.restype = c_int64
    found.join_texels.restype = found.paint_rows.restype = None
    return found


library = load()


def as_kind(kind, *arrays):
    return [np.ascontiguousarray(array, kind) for array in arrays]


def check_sizes(count, *sizes):
    """Refuses arrays that strokes.c would read beyond their end. sizes: (array, its values for each of `count` items) of each."""
    if any(array.size != count * width for array, width in sizes):
        raise ValueError("strokes with another number of values than expected")


def tree_of(corners, order):
    """What rays are cast into. corners: those of the triangles, order: the triangles, those close to each other together."""
    corners = np.ascontiguousarray(corners[order], np.float64)
    low, high = corners.min(1), corners.max(1)
    wider = 1e-6 * max(float((high.max(0) - low.min(0)).max()), 1e-3)  # hits count a little beside the triangles
    low, high, boxes = low - wider, high + wider, []
    while not boxes or len(low) > 1:
        start = np.arange(0, len(low), FAN)
        low, high = np.minimum.reduceat(low, start), np.maximum.reduceat(high, start)
        boxes.append(np.concatenate([low, high], 1))
    counts = np.array([len(part) for part in boxes], np.int64)
    return Tree(depths=len(boxes), starts=np.cumsum(counts) - counts, counts=counts, boxes=np.concatenate(boxes), triangles=len(order), order=as_kind(np.int64, order)[0], corners=corners)


def cast(tree, points, matrix, which):
    """(triangle, or -1; weights of its corners) that points of a view show, see spp_brush.Surface.cast."""
    check_sizes(len(points), (points, 2))
    hits, weights = np.empty(len(points), np.int64), np.empty((len(points), 3))
    matrix = None if matrix is None else as_kind(np.float64, matrix)[0]
    library.cast_points(tree, None if matrix is None else matrix.ctypes.data, as_kind(np.int64, which)[0], len(points), *as_kind(np.float64, points), hits, weights)
    return hits, weights


def ground_of(surface):
    if not len(surface.positions) == len(surface.vertex_normals) == len(surface.uv):
        raise ValueError("a mesh without all its normals or UVs")
    positions, normals, uv, ratios = as_kind(np.float64, surface.positions, surface.vertex_normals, surface.uv, surface.uv_ratios)
    return Ground(tree=surface.tree, uv_tree=surface.uv_tree, faces=as_kind(np.int64, surface.faces)[0], positions=positions, normals=normals, uv=uv, ratios=ratios, along_u=as_kind(np.float32, surface.planes["along_u"])[0])


def follow(surface, pens, alignment, space, matrices, count, points, limits):
    """What spp_brush.Surface.follow gives. pens: the numbers of each stroke, see Pen in strokes.c; count: of the points of each."""
    pens, points, limits = as_kind(np.float64, pens, points, limits)
    starts, matrices = np.append(0, np.cumsum(count)).astype(np.int64), None if matrices is None else as_kind(np.float64, matrices)[0]
    check_sizes(len(count), (pens, 27), *([] if matrices is None else [(matrices, 16)]))
    check_sizes(starts[-1], (points, 3))
    found = library.follow_strokes(surface.native_ground, len(count), pens, alignment, space, None if matrices is None else matrices.ctypes.data, starts, points, limits)
    if not found:
        raise MemoryError("strokes with too many stamps")
    try:
        size = found.contents.count
        prints = np.ctypeslib.as_array(found.contents.prints, (size, 16)).copy() if size else np.empty((0, 16))
        owners = np.ctypeslib.as_array(found.contents.owners, (size,)).copy() if size else np.empty(0, np.int64)
    finally:
        library.free_prints(found)
    return owners, prints[:, :3], prints[:, 3:6], prints[:, 6], prints[:, 7], prints[:, 8:14].reshape(-1, 2, 3), prints[:, 14], prints[:, 15].astype(np.int64)


def touched(tree, corners, matrix):
    """The triangles that a rectangle of a view touches, see spp_brush.Surface.faces_in."""
    check_sizes(len(corners), (corners, 2))
    found, matrix = np.empty(tree.triangles, np.uint8), None if matrix is None else as_kind(np.float64, matrix)[0]
    library.find_touched(tree, None if matrix is None else matrix.ctypes.data, *as_kind(np.float64, corners.min(0), corners.max(0)), found)
    return np.sort(tree.kept["order"][found > 0])


def closest(surface, centres, radii):
    check_sizes(len(centres), (centres, 3), (radii, 1))
    found = np.empty(len(centres), np.int64)
    library.closest_texels(surface.native_mesh, len(centres), *as_kind(np.float64, centres, radii), found)
    return found


def cast_down(tree, points, normals, aboves):
    check_sizes(len(points), (points, 3), (normals, 3), (aboves, 1))
    hits = np.empty(len(points), np.int64)
    library.cast_down(tree, len(points), *as_kind(np.float64, points, normals, aboves), hits)
    return hits[hits >= 0]


def mesh_of(surface):
    points, normals, sizes, steps, longest = as_kind(np.float32, surface.points, surface.normals, surface.texel, surface.steps, surface.longest_step)

    def boxes(count):
        start = np.arange(0, len(points), count)
        return np.ascontiguousarray(np.concatenate([np.minimum.reduceat(points, start), np.maximum.reduceat(points, start)], 1))

    return Mesh(texels=len(points), points=points, normals=normals, sizes=sizes, faces=as_kind(np.int32, surface.texel_face)[0], steps=steps, longest=longest, small=boxes(SMALL), large=boxes(LARGE))


def texture_of(surface):
    left, top, columns, rows = surface.grid
    normals, heights, slopes, starts = as_kind(np.float32, *(surface.planes[name] for name in ("normal", "height", "slope", "start")))
    return Texture(height=surface.size[0], width=surface.size[1], left=left, low=top - rows + 1, columns=columns, rows=rows, normals=normals, heights=heights, slopes=slopes, starts=starts,
                   texel_pixel=as_kind(np.int32, surface.texel_pixel)[0], rank=surface.rank)  # fmt: skip


def picture_of(levels):
    """levels: the image and its smaller versions."""
    shapes = np.array([level.shape[:2] for level in levels], np.int64).T.copy()
    cells, filled = levels[0][..., 0] > 0, []
    while True:
        wide = np.pad(cells, 2)
        wide = np.logical_or.reduce([wide[i : i + cells.shape[0]] for i in range(5)])
        filled.append(np.logical_or.reduce([wide[:, i : i + cells.shape[1]] for i in range(5)]))
        if max(cells.shape) == 1:
            break
        for axis in (0, 1):
            cells = np.logical_or.reduceat(cells, np.arange(0, cells.shape[axis], 2), axis)
    filled_shapes = np.array([part.shape for part in filled], np.int64).T.copy()
    starts, filled_starts = (np.cumsum(np.append(0, shape.prod(0)[:-1])).astype(np.int64) for shape in (shapes, filled_shapes))
    return Picture(levels=len(levels), rows=shapes[0], columns=shapes[1], starts=starts, pixels=np.concatenate([level.reshape(-1) for level in levels]).astype(np.float32),
                   depths=len(filled), filled_rows=filled_shapes[0], filled_columns=filled_shapes[1], filled_starts=filled_starts, filled=np.concatenate([part.reshape(-1) for part in filled]).astype(np.uint8))  # fmt: skip


def side_by_side(looks):
    """What each look of a brush shows, one after the other: (their Pictures of strokes.c, the array)."""
    pictures = [part.native for look in looks for part in look if part is not None]
    array = (Picture * len(pictures))()
    for i, picture in enumerate(pictures):
        ctypes.memmove(ctypes.byref(array, i * ctypes.sizeof(Picture)), ctypes.byref(picture), ctypes.sizeof(Picture))
    return pictures, array


def brush_of(alignment, culling, limit, alpha, centres, normals, axes, radii, flows, reach, colors=(), alpha_at=None, colors_at=None):
    """alpha: the Pictures of spp_brush, one for each look of the brush, or the function of a round one. colors: what each look paints, Pictures and
    then that of its own opacity or None. alpha_at, colors_at: the look of each stamp, the first one by default."""
    centres, normals, axes, radii, flows, reach = as_kind(np.float32, centres, normals, axes, radii, flows, reach)
    check_sizes(len(radii), (centres, 3), (normals, 3), (axes, 6), (radii, 1), (flows, 1), (reach, 1))
    is_image, has_opacity = isinstance(alpha, list), bool(colors) and colors[0][-1] is not None
    looks_at = [np.zeros(len(radii), np.int64) if at is None else as_kind(np.int64, at)[0] for at in (alpha_at, colors_at)]
    for at, looks in zip(looks_at, (alpha if is_image else [alpha], colors or [()])):
        check_sizes(len(radii), (at, 1))
        if len(at) and not 0 <= at.min() <= at.max() < len(looks):
            raise ValueError("a stamp without its picture")
    values = {} if is_image else {"table": alpha.table, "shape": KINDS.index(alpha.name), "hardness": alpha.hardness}
    made = Brush(alignment=alignment, culling=bool(culling), limit=limit, stamps=len(radii), centres=centres, normals=normals, axes=axes, radii=radii, flows=flows, reach=reach,
                 shades=len(colors[0]) - 1 if colors else 0, has_opacity=has_opacity,
                 alpha_at=looks_at[0], colors_at=looks_at[1] * (len(colors[0]) - (not has_opacity) if colors else 1), **values)  # fmt: skip
    made.pictures = side_by_side([[part] for part in alpha] if is_image else []), side_by_side(colors)
    if is_image:
        made.alpha = ctypes.addressof(made.pictures[0][1])
    if colors:
        made.colors = ctypes.addressof(made.pictures[1][1])
    return made


def parts_near(mesh, brush):
    """The first texel of each part of the mesh that stamps may reach: often one in a hundred."""
    centres, reach = brush.kept["centres"].astype(float), brush.kept["reach"].astype(float)[:, None]
    if not len(centres):
        return []
    reach = reach * 1.001 + np.abs(centres).max() * 1e-6  # strokes.c looks again, in 32 bits
    some = np.arange(0, len(centres), max(16, -(-len(centres) // 64)))  # stamps that follow each other
    low, high = np.minimum.reduceat(centres - reach, some), np.maximum.reduceat(centres + reach, some)
    boxes, near = mesh.kept["large"], False
    for axis in range(3):
        near = (boxes[:, axis, None] <= high[:, axis]) & (boxes[:, 3 + axis, None] >= low[:, axis]) & (near if axis else True)
    return (np.flatnonzero(near.any(1)) * PART).tolist()


def on_card(work, *settings):
    """What the graphics card does of some work, or None: when there is no card, when the work is small and after a failure."""
    card = spp_gpu.card(library)
    try:
        return card and work(card, *settings)
    except spp_gpu.Failed:
        spp_gpu.give_up()


def painted_on_card(card, mesh, brush, order, starts, is_strongest):
    """[(first texel, let through, colors)] of `draw` in `painted`."""
    if brush.shades > 4 or len(starts) * brush.stamps < spp_gpu.WORTH:
        return None
    starts, counts = np.array(starts, np.int64), np.empty(len(starts), np.int64)
    near = np.empty(library.near_stamps(mesh, brush, order, len(starts), starts, counts, 0, None), np.int32)
    if len(near) < spp_gpu.WORTH:
        return None
    library.near_stamps(mesh, brush, order, len(starts), starts, counts, len(near), near.ctypes.data)
    starts, counts = starts[counts > 0], counts[counts > 0]
    return [
        (start, through.astype(float), values.astype(float))
        for first, *parts in card.paint(mesh, brush, starts, counts, near, is_strongest)
        for start, through, values in zip(starts[first:].tolist(), *parts)
    ]


def covered_on_card(card, mesh, brush, first, last):
    """(pairs, what the stamps leave on their texels) for prepare_moves."""
    pairs = np.empty((library.near_blocks(mesh, brush, first, last, 0, None), 2), np.int32)
    if len(pairs) < spp_gpu.WORTH:
        return None
    library.near_blocks(mesh, brush, first, last, len(pairs), pairs.ctypes.data)
    return pairs, card.cover(mesh, brush, pairs)


def painted(surface, brush, is_strongest, in_threads):
    """(first pixel, opacity of consecutive pixels, colors times it, where they are not 0: ranges) of the stamps of a brush."""
    mesh, pixel, shades, count = surface.native_mesh, surface.native_texture.kept["texel_pixel"], brush.shades, brush.stamps
    # Spread stamps first: they hide most of what those between them would do
    steps = [(0, 1)] if shades or is_strongest else [(0, 16), (8, 16), (4, 8), (2, 4), (1, 2)]
    order = np.concatenate([np.arange(start, count, step, np.int64) for start, step in steps])

    starts = parts_near(mesh, brush)
    parts = on_card(painted_on_card, mesh, brush, order, starts, is_strongest)
    starts = iter(starts)

    def draw(_):
        """Each thread takes the next part when it is free: a stroke is often in a few of them only."""
        done, through, values = [], np.empty(PART), np.empty((PART, shades))
        for first in starts:
            last = min(first + PART, mesh.texels)
            found = library.paint_texels(mesh, brush, order, first, last, is_strongest, through, values)
            if found < 0:
                raise MemoryError
            if found:
                done.append((first, pixel[first:last], through[: last - first], values[: last - first]))
                through, values = np.empty(PART), np.empty((PART, shades))
        return done

    if parts is None:
        parts = [part[1:] for part in sorted((part for done in in_threads(draw, range(THREADS)) for part in done), key=lambda part: part[0])]
    else:
        parts = [(pixel[first : first + PART], through[: mesh.texels - first], values[: mesh.texels - first]) for first, through, values in parts]
    if not parts:
        return 0, np.zeros(0), np.zeros((0, shades)), []
    # A small stroke can go from one end of the pixels to the other: only the blocks it reaches are written
    count, is_reached = len(surface.pixels), np.zeros(len(surface.pixels) // PART + 1, bool)
    for places, _, _ in parts:
        is_reached[places // PART] = True
    ranges = [(start, min(start + PART, count)) for start in (np.flatnonzero(is_reached) * PART).tolist()]
    left, opacity, total = np.empty(count), np.zeros(count), np.zeros((count, shades))
    for start, end in ranges:
        left[start:end] = 1
    for places, through, values in parts:
        library.join_texels(len(places), places, 0, is_strongest, shades, through, values, left, total)
    for start, end in ranges:
        opacity[start:end] = 1 - left[start:end]
    return 0, opacity, total, ranges


def flat(surface, brush, centres, is_strongest, rows, in_threads):
    """The opacity of each pixel under a brush that is flat on the texture."""
    height, width = surface.size
    total, centres = np.zeros(len(surface.pixels)), as_kind(np.float64, centres)[0]

    def draw(top):
        bottom = min(top + rows, height)
        through, place = np.empty((bottom - top) * width), surface.rank[top * width : bottom * width]
        library.paint_rows(brush, centres, surface.rank, height, width, top, bottom, is_strongest, through)
        shown = place >= 0
        total[place[shown]] = 1 - through[shown]

    in_threads(draw, range(0, height, rows))
    return 0, total


def stamps_of(centres, normals, axes, radii, cells):
    """The stamps of a smudge as strokes.c takes them. cells: how many each has on a side."""
    return np.ascontiguousarray(np.column_stack([centres, normals, axes.reshape(-1, 6), radii, cells]), np.float64)


def prepared(surface, brush, stamps, first, last):
    """What stamps of a smudge do, for `apply` or `forget`."""
    pairs, found = on_card(covered_on_card, surface.native_mesh, brush, first - 1, last) or (None, None)
    known = (0, None, None) if pairs is None else (len(pairs), pairs.ctypes.data, found.ctypes.data)
    moves = library.prepare_moves(surface.native_mesh, surface.native_texture, brush, stamps, first, last, *known)
    if not moves:
        raise MemoryError
    return moves


def apply(surface, moves, count, image, is_touched):
    if not library.apply_moves(moves, count, surface.native_texture.kept["texel_pixel"], image.shape[1], image, is_touched):
        raise MemoryError


def forget(moves):
    library.free_moves(moves)
