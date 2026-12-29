"""The graphics card for spp_strokes: what strokes.hlsl computes there, as strokes.c does. `card()` is None without a card, and once it has failed: strokes.c goes on alone."""
import ctypes
import multiprocessing
import os
import threading
import weakref
from ctypes import c_char_p, c_int64, c_void_p
from pathlib import Path

import numpy as np

SMALL, LARGE = 64, 4096  # as in strokes.c
MOST = 65535 // SMALL  # LARGE texels at once
AT_ONCE = 1 << 17  # LARGE texels times their stamps at once: a card that computes for 2 seconds is stopped by Windows
WORTH = 1 << 9  # as many are faster on the processor
STAMP = np.dtype([("places", np.float32, 12), ("measures", np.float32, 3), ("looks", np.int32, 2)])


class Failed(Exception):
    """The card did not do it: strokes.c does it instead."""


class Buffer:
    def __init__(self, card, items, stride=None):
        """items: an array whose rows go to the card, or how many items of `stride` bytes shaders write."""
        self.free = card.library.gpu_free
        data = items if isinstance(items, np.ndarray) else None
        self.slot = card.library.gpu_buffer(None if data is None else data.ctypes.data, items if data is None else len(data), stride or data.nbytes // max(len(data), 1))
        if not self.slot:
            raise Failed("no memory on the graphics card")

    def __del__(self):
        if getattr(self, "slot", None):
            self.free(self.slot)


class Card:
    def __init__(self, library):
        self.library, self.lock, self.mesh, self.shaders = library, threading.RLock(), None, {}
        library.gpu_shader.argtypes, library.gpu_shader.restype = (c_char_p, c_int64, c_char_p), c_void_p
        library.gpu_buffer.argtypes, library.gpu_buffer.restype = (c_void_p, c_int64, c_int64), c_void_p
        library.gpu_free.argtypes, library.gpu_free.restype = (c_void_p,), None
        library.gpu_run.argtypes = c_void_p, c_void_p, c_int64, c_int64, c_void_p, c_int64, c_void_p, c_int64
        library.gpu_read.argtypes = c_void_p, c_int64, c_void_p
        library.gpu_open.restype = library.gpu_run.restype = library.gpu_read.restype = c_int64
        self.memory = library.gpu_open() << 20

    def shader(self, name):
        if name not in self.shaders:
            source = Path(__file__).with_name("strokes.hlsl").read_bytes()
            self.shaders[name] = self.library.gpu_shader(source, len(source), name.encode())
        if not self.shaders[name]:
            raise Failed("the graphics card does not take the shader")
        return self.shaders[name]

    def run(self, name, settings, read, written, groups):
        slots = [(c_void_p * len(each))(*(None if buffer is None else buffer.slot for buffer in each)) for each in (read, written)]
        if not self.library.gpu_run(self.shader(name), settings.ctypes.data, settings.nbytes, len(read), slots[0], len(written), slots[1], groups):
            raise Failed("the graphics card stopped")

    def read(self, buffer, count):
        found = np.empty(count, np.float32)
        if not self.library.gpu_read(buffer.slot, found.nbytes, found.ctypes.data):
            raise Failed("the graphics card stopped")
        return found

    def mesh_buffers(self, mesh):
        """Those of the last mesh are kept: strokes come one after the other on the same one."""
        if self.mesh is None or self.mesh[0]() is not mesh:
            self.mesh = None
            kept = mesh.kept
            arrays = kept["points"], kept["normals"], kept["sizes"], kept["faces"], kept["steps"].reshape(-1, 3), kept["small"].reshape(-1, 3)
            if sum(array.nbytes for array in arrays) > self.memory / 3:  # the screen and other programs need the rest
                raise Failed("no memory on the graphics card")
            self.mesh = weakref.ref(mesh), [Buffer(self, array) for array in arrays]
        return self.mesh[1]

    def brush_buffers(self, brush):
        """The stamps and the pictures of a brush, kept with it."""
        if not hasattr(brush, "on_card"):
            kept, (alphas, _), (colors, _) = brush.kept, *brush.pictures
            stamps = np.empty(brush.stamps, STAMP)
            stamps["places"] = np.concatenate([kept["centres"], kept["normals"], kept["axes"].reshape(-1, 6)], 1)
            stamps["measures"] = np.stack([kept["radii"], kept["flows"], kept["reach"]], 1)
            stamps["looks"] = np.stack([kept["alpha_at"], kept["colors_at"]], 1)
            levels, heads, pixels, first, places = [], [], [], 0, {}
            for picture in [*alphas, *colors]:
                if id(picture) not in places:
                    places[id(picture)] = len(levels), picture.levels
                    levels += [(rows, columns, first + start) for rows, columns, start in zip(*(picture.kept[name].tolist() for name in ("rows", "columns", "starts")))]
                    pixels.append(picture.kept["pixels"])
                    first += len(pixels[-1])
                heads.append(places[id(picture)])
            table = kept.get("table")
            arrays = [stamps, None if table is None else table.reshape(-1), *([np.concatenate(pixels), np.int32(levels), np.int32(heads)] if heads else [None] * 3), kept.get("stencil")]
            brush.on_card = [None if array is None else Buffer(self, array) for array in arrays]
        return brush.on_card

    def settings(self, mesh, brush, is_strongest=False, first_job=0, first_near=0, most_near=0):
        whole = brush.alignment, brush.culling, brush.shape, bool(brush.alpha), 0, 0, brush.shades, brush.has_opacity, is_strongest, mesh.texels, first_job, first_near, most_near, len(brush.pictures[0][0]), bool(brush.stencil), 0
        found = np.array(whole, np.int32)
        found[4:6].view(np.float32)[:] = brush.limit, brush.hardness
        return found

    def paint(self, mesh, brush, starts, counts, near, is_strongest):
        """(texels let through, colors) of the LARGE texels from each of `starts`, as paint_texels. near: the `counts` stamps of each, in order."""
        shades, order = brush.shades, np.append(0, np.cumsum(counts))
        jobs = np.stack([starts // SMALL, order[:-1], counts], 1).astype(np.int32)
        with self.lock:
            read = [*self.mesh_buffers(mesh), *self.brush_buffers(brush)[:5], None, Buffer(self, near), None, self.brush_buffers(brush)[5]]
            for first in range(0, len(jobs), MOST):
                size = min(MOST, len(jobs) - first)
                some = jobs[first : first + size]
                read[11] = Buffer(self, some)
                through, values = Buffer(self, size * LARGE, 4), Buffer(self, size * LARGE * shades, 4) if shades else None
                step = max(AT_ONCE // size, 1)
                for start in range(0, int(some[:, 2].max()), step):
                    self.run("paint", self.settings(mesh, brush, is_strongest, 0, start, step), read, [through, values], size * SMALL)
                yield first, self.read(through, size * LARGE).reshape(size, LARGE), self.read(values, size * LARGE * shades).reshape(size, LARGE, shades) if shades else np.empty((size, LARGE, 0), np.float32)

    def cover(self, mesh, brush, pairs):
        """What the stamps leave on the texels of blocks. pairs: the stamp and the block of each."""
        with self.lock:
            read, found = [*self.mesh_buffers(mesh), *self.brush_buffers(brush)[:5], None, None, Buffer(self, pairs), self.brush_buffers(brush)[5]], []
            for first in range(0, len(pairs), 1 << 15):
                size = min(1 << 15, len(pairs) - first)
                through = Buffer(self, size * SMALL, 4)
                self.run("cover", self.settings(mesh, brush, first_job=first), read, [through], size)
                found.append(self.read(through, size * SMALL))
        return found[0] if len(found) == 1 else np.concatenate(found)


found, is_tried = None, False


def card(library):
    """The card, opened the first time. A process that helps another one leaves it to it. TEXTUREBRIDGE_NO_GPU does without."""
    global found, is_tried
    if not is_tried:
        is_tried = True
        if library and os.name == "nt" and multiprocessing.parent_process() is None and not os.environ.get("TEXTUREBRIDGE_NO_GPU"):
            made = Card(library)
            found = made if made.memory else None
    return found


def give_up():
    global found
    found = None
