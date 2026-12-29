"""The outlines of OpenType fonts with a "CFF " table (.otf), as Adobe's Technical Notes 5176 and 5177 describe them."""

import struct

import numpy as np

CURVE = np.linspace(0, 1, 9)[1:, None]
PRIVATE, SUBROUTINES, GLYPHS, FONTS, WHICH_FONT = 18, 19, 17, (12, 36), (12, 37)  # keys of the dictionaries


class Outlines:
    """`contours(glyph)`: arrays of points in units of the font, up is positive. A damaged table raises struct.error, LookupError or ValueError."""

    def __init__(self, data):
        self.data = data
        _, at = self.index(data[2])  # the names
        tops, at = self.index(at)
        _, at = self.index(at)  # the texts
        self.shared, _ = self.index(at)
        top = self.dictionary(tops[0])
        if top.get((12, 6), [2]) != [2]:
            raise ValueError("letters of another kind")
        self.glyphs, _ = self.index(top[GLYPHS][0])
        if FONTS in top:  # Chinese, Japanese and Korean fonts are made of several
            self.own = [self.subroutines(self.dictionary(font)) for font in self.index(top[FONTS][0])[0]]
            self.font_of = self.fonts(top[WHICH_FONT][0])
        else:
            self.own, self.font_of = [self.subroutines(top)], [0] * len(self.glyphs)

    def index(self, at):
        """(the parts of a table of parts, where it ends)"""
        count = struct.unpack_from(">H", self.data, at)[0]
        if not count:
            return [], at + 2
        size, start = self.data[at + 2], at + 3
        if not 1 <= size <= 4:
            raise ValueError("damaged font")
        offsets = [int.from_bytes(self.data[start + size * i : start + size * (i + 1)], "big") for i in range(count + 1)]
        start += size * (count + 1) - 1
        return [self.data[start + a : start + b] for a, b in zip(offsets, offsets[1:])], start + offsets[-1]

    def dictionary(self, data):
        found, values, at = {}, [], 0
        while at < len(data):
            byte = data[at]
            at += 1
            if byte <= 21:
                if byte == 12:
                    byte, at = (12, data[at]), at + 1
                found[byte], values = values, []
            elif byte == 30:  # a decimal number, not needed here
                while data[at] & 15 != 15 and data[at] >> 4 != 15:
                    at += 1
                at += 1
                values.append(None)
            elif byte in (28, 29):
                size = 2 if byte == 28 else 4
                values.append(int.from_bytes(data[at : at + size], "big", signed=True))
                at += size
            else:
                value, at = short(data, byte, at)
                values.append(value)
        return found

    def subroutines(self, font):
        size, start = font.get(PRIVATE, (0, 0))
        offset = self.dictionary(self.data[start : start + size]).get(SUBROUTINES)
        return self.index(start + offset[0])[0] if offset else []

    def fonts(self, at):
        """The number of the font of each glyph."""
        if self.data[at] == 0:
            return self.data[at + 1 : at + 1 + len(self.glyphs)]
        if self.data[at] != 3:
            raise ValueError("damaged font")
        count, found = struct.unpack_from(">H", self.data, at + 1)[0], []
        for i in range(count):
            first, font, last = struct.unpack_from(">HBH", self.data, at + 3 + 3 * i)
            found += [font] * (min(last, len(self.glyphs)) - first)
        return found

    def contours(self, glyph):
        pen = Pen(self.shared, self.own[self.font_of[glyph]])
        pen.run(self.glyphs[glyph], 0)
        return [np.array(shape, np.float64) for shape in pen.shapes if len(shape) > 2]


def short(data, byte, at):
    """(a number of one or two bytes, where the next one is)"""
    if byte <= 246:
        return byte - 139, at
    return ((byte - 247) * 256 + data[at] + 108 if byte <= 250 else -(byte - 251) * 256 - data[at] - 108), at + 1


class Pen:
    def __init__(self, shared, own):
        self.routines = {29: shared, 10: own}
        self.values, self.shapes, self.at, self.hints, self.has_width = [], [], np.zeros(2), 0, False

    def move(self, x, y):
        self.at = self.at + (x, y)
        self.shapes.append([self.at])

    def line(self, x, y):
        self.at = self.at + (x, y)
        self.shapes[-1].append(self.at)

    def curve(self, *steps):
        start = self.at
        first, second, self.at = start + np.cumsum(np.reshape(steps, (3, 2)), 0)
        self.shapes[-1].extend((1 - CURVE) ** 3 * start + 3 * CURVE * (1 - CURVE) ** 2 * first + 3 * CURVE**2 * (1 - CURVE) * second + CURVE**3 * self.at)

    def taken(self, count):
        """The values of an instruction; the first one of a glyph may have the width before them."""
        values, self.values = self.values, []
        if not self.has_width:
            self.has_width = True
            if len(values) > count if count is not None else len(values) % 2:
                values = values[1:]
        return values

    def run(self, code, depth):
        """Whether the glyph ends here."""
        if depth > 10:
            raise ValueError("damaged font")
        at = 0
        while at < len(code):
            byte = code[at]
            at += 1
            if byte >= 32 and byte != 255:
                value, at = short(code, byte, at)
                self.values.append(value)
            elif byte == 28:
                self.values.append(struct.unpack_from(">h", code, at)[0])
                at += 2
            elif byte == 255:
                self.values.append(struct.unpack_from(">i", code, at)[0] / 65536)
                at += 4
            elif byte in self.routines:
                routines = self.routines[byte]
                number = int(self.values.pop()) + (107 if len(routines) < 1240 else 1131 if len(routines) < 33900 else 32768)
                if not 0 <= number < len(routines):
                    raise ValueError("damaged font")
                if self.run(routines[number], depth + 1):
                    return True
            elif byte == 11:
                return False
            elif byte == 14:
                return True
            elif byte in (1, 3, 18, 23, 19, 20):  # hints
                self.hints += len(self.taken(None)) // 2
                if byte in (19, 20):
                    at += (self.hints + 7) // 8
            elif byte == 21:
                self.move(*self.taken(2))
            elif byte == 22:
                self.move(*self.taken(1), 0)
            elif byte == 4:
                self.move(0, *self.taken(1))
            elif byte == 12:
                self.flex(code[at], self.taken(None))
                at += 1
            else:
                self.draw(byte, self.taken(None))
        return False

    def draw(self, byte, v):
        if byte == 5:
            for i in range(0, len(v), 2):
                self.line(*v[i : i + 2])
        elif byte in (6, 7):
            for i, value in enumerate(v):
                self.line(*((value, 0) if (i + byte) % 2 == 0 else (0, value)))
        elif byte in (8, 24):
            last = len(v) - 2 * (byte == 24)
            for i in range(0, last, 6):
                self.curve(*v[i : i + 6])
            if byte == 24:
                self.line(*v[last:])
        elif byte == 25:
            for i in range(0, len(v) - 6, 2):
                self.line(*v[i : i + 2])
            self.curve(*v[-6:])
        elif byte in (26, 27):
            aside = v.pop(0) if len(v) % 4 else 0
            for i in range(0, len(v), 4):
                a, b, c, d = v[i : i + 4]
                self.curve(*((aside, a, b, c, 0, d) if byte == 26 else (a, aside, b, c, d, 0)))
                aside = 0
        elif byte in (30, 31):
            is_flat, odd = byte == 31, v.pop() if len(v) % 4 else 0
            for i in range(0, len(v), 4):
                a, b, c, d = v[i : i + 4]
                aside = odd if i + 4 == len(v) else 0
                self.curve(*((a, 0, b, c, aside, d) if is_flat else (0, a, b, c, d, aside)))
                is_flat = not is_flat
        else:
            raise ValueError("damaged font")

    def flex(self, byte, v):
        """Two curves that are nearly a line."""
        if byte == 35:
            steps = v[:12]
        elif byte == 34:
            a, b, c, d, e, f, g = v
            steps = a, 0, b, c, d, 0, e, 0, f, -c, g, 0
        elif byte == 36:
            a, b, c, d, e, f, g, h, i = v
            steps = a, b, c, d, e, 0, f, 0, g, h, i, -(b + d + h)
        elif byte == 37:
            across, up = sum(v[0:10:2]), sum(v[1:10:2])
            steps = *v[:10], *((v[10], -up) if abs(across) > abs(up) else (-across, v[10]))
        else:
            raise ValueError("arithmetic in a letter")
        self.curve(*steps[:6])
        self.curve(*steps[6:])
