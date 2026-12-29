"""Shapes drawn from outlines: the letters of fonts and the drawings of substances."""

import struct

import numpy as np

import spp_cff
import spp_effects

ROWS = 8  # lines looked at in each row of pixels
CURVE = np.linspace(0, 1, 9)[1:, None]


def filled(shapes, size, samples=None):
    """The share of each pixel that closed outlines cover, whichever way they turn. `shapes`: arrays of points (x, y) in pixels from the top left.

    With `samples`, only the points at these places of each line of a pixel count: [0.5] is its middle, as on a graphics card.
    """
    lines = ROWS if samples is None else len(samples)
    height, width = size
    starts = np.concatenate([np.zeros((0, 2)), *shapes]).astype(np.float64)
    ends = np.concatenate([np.zeros((0, 2)), *(np.roll(shape, -1, 0) for shape in shapes)]).astype(np.float64)
    ways = np.sign(ends[:, 1] - starts[:, 1])
    high, low = np.where((ways > 0)[:, None], starts, ends), np.where((ways > 0)[:, None], ends, starts)
    # The lines each edge crosses, at (line + 0.5) / lines
    first, last = (np.ceil(points[:, 1] * lines - 0.5).clip(0, height * lines).astype(np.int64) for points in (high, low))
    counts = np.where(ways == 0, 0, last - first).clip(0)
    edge = np.repeat(np.arange(len(counts)), counts)
    line = np.arange(len(edge)) - np.repeat(np.cumsum(counts) - counts, counts) + first[edge]
    slopes = (low[:, 0] - high[:, 0]) / np.where(ways == 0, 1, low[:, 1] - high[:, 1])
    x = (high[edge, 0] + ((line + 0.5) / lines - high[edge, 1]) * slopes[edge]).clip(0, width)
    if samples is not None:
        x = np.ceil(x - samples[line % lines]).clip(0, width)
    column, order, image = x.astype(np.int64), np.argsort(line, kind="stable"), np.zeros(size, np.float32)
    line, column, share, way = line[order], column[order], (x - column)[order], ways[edge][order]
    for row in np.unique(line // lines):
        here = slice(*np.searchsorted(line, (row * lines, (row + 1) * lines)))
        turns = np.zeros((lines, width + 2))
        np.add.at(turns, (line[here] % lines, column[here]), way[here] * (1 - share[here]))
        np.add.at(turns, (line[here] % lines, column[here] + 1), way[here] * share[here])
        image[row] = np.abs(turns.cumsum(1)[:, :width]).clip(0, 1).mean(0)
    return image


def traced(points, size):
    """Which pixels a line through points in pixels takes, one wide, the way a graphics card draws it."""
    found = np.zeros(size, bool)
    for start, end in zip(points[:-1], points[1:]):
        along = int(abs(end[1] - start[1]) > abs(end[0] - start[0]))
        if start[along] > end[along]:
            start, end = end, start
        at = np.arange(np.ceil(start[along] - 0.5), np.ceil(end[along] - 0.5))
        if len(at):
            across = np.floor(start[1 - along] + (at + 0.5 - start[along]) * (end[1 - along] - start[1 - along]) / (end[along] - start[along]))
            x, y = (across, at) if along else (at, across)
            is_in = (x >= 0) & (x < size[1]) & (y >= 0) & (y < size[0])
            found[y[is_in].astype(int), x[is_in].astype(int)] = True
    return found


class Font:
    """The outlines of a TrueType or OpenType font, in ems from the baseline, up is positive."""

    def __init__(self, data):
        self.data = data
        try:
            count = self.at(">H", 4)[0]
            self.tables = {data[at : at + 4]: self.at(">2I", at + 8) for at in range(12, 12 + 16 * count, 16)}
            head, across = self.tables[b"head"][0], self.tables[b"hhea"][0]
            self.em, self.is_long = self.at(">H", head + 18)[0], self.at(">h", head + 50)[0]
            self.ascent, self.descent = (value / self.em for value in self.at(">2h", across + 4))
            self.typographic = [value / self.em for value in self.at(">2h", self.tables[b"OS/2"][0] + 68)]
            self.widths = self.at(">H", across + 34)[0]
            self.characters, self.pairs = self.read_characters(), self.read_pairs()
            self.kerning = []
            for table in self.kerning_tables() if b"GPOS" in self.tables else ():
                form, offset = self.at(">2H", table)
                others = [self.classes(table + place) for place in self.at(">2H", table + 8)] if form == 2 else None
                self.kerning.append((table, {glyph: i for i, glyph in enumerate(self.covered(table + offset))}, others))
            self.tables[b"hmtx"]
            if b"CFF " in self.tables:
                start, size = self.at(">2I", 12 + 16 * list(self.tables).index(b"CFF ") + 8)
                self.contours = spp_cff.Outlines(data[start : start + size]).contours
            else:
                self.tables[b"glyf"], self.tables[b"loca"]
        except (LookupError, ValueError, TypeError, struct.error) as error:
            raise spp_effects.Unsupported("font") from error

    def at(self, form, position):
        return struct.unpack_from(form, self.data, position)

    def read_characters(self):
        """character -> number of its glyph"""
        start, found = self.tables[b"cmap"][0], {}
        for i in range(self.at(">H", start + 2)[0]):
            platform, _, offset = self.at(">2HI", start + 4 + 8 * i)
            table = start + offset
            form = self.at(">H", table)[0]
            if platform == 1 or form not in (4, 12):
                continue
            if form == 12:
                for j in range(self.at(">I", table + 12)[0]):
                    first, last, glyph = self.at(">3I", table + 16 + 12 * j)
                    found.update(zip(range(first, last + 1), range(glyph, glyph + last - first + 1)))
                continue
            count = self.at(">H", table + 6)[0] // 2
            lasts, firsts, moves, places = (self.at(f">{count}H", table + 14 + 2 * (count * j + (j > 0))) for j in range(4))
            for j, (last, first, move, place) in enumerate(zip(lasts, firsts, moves, places)):
                for character in range(first, last + 1) if first != 0xFFFF else ():
                    glyph = character if not place else self.at(">H", table + 16 + 6 * count + 2 * j + place + 2 * (character - first))[0]
                    if glyph or not place:
                        found[character] = glyph + move & 0xFFFF
        return found

    def read_pairs(self):
        """(glyph, next glyph) -> how much closer they are, from the "kern" table."""
        if b"kern" not in self.tables:
            return {}
        start, pairs = self.tables[b"kern"][0], {}
        version, tables = self.at(">2H", start)
        start += 4
        for _ in range(tables if version == 0 else 0):
            _, length, cover = self.at(">3H", start)
            if cover >> 8 == 0 and cover & 7 == 1:
                for i in range(self.at(">H", start + 6)[0]):
                    left, right, value = self.at(">2Hh", start + 14 + 6 * i)
                    pairs[left, right] = value / self.em
            start += length
        return pairs

    def covered(self, at):
        """The glyphs of a coverage table, in order."""
        form, count = self.at(">2H", at)
        if form == 1:
            return self.at(f">{count}H", at + 4)
        return [glyph for i in range(count) for first, last, _ in [self.at(">3H", at + 4 + 6 * i)] for glyph in range(first, last + 1)]

    def classes(self, at):
        """glyph -> class, 0 for those left out"""
        form, first = self.at(">2H", at)
        if form == 1:
            count = self.at(">H", at + 4)[0]
            return dict(enumerate(self.at(f">{count}H", at + 6), first))
        return {glyph: kind for i in range(first) for start, last, kind in [self.at(">3H", at + 4 + 6 * i)] for glyph in range(start, last + 1)}

    def kerning_tables(self):
        """Where the tables of pairs of the "kern" feature of "GPOS" are."""
        start = self.tables[b"GPOS"][0]
        features, lookups = (start + offset for offset in self.at(">2H", start + 6))
        wanted = set()
        for i in range(self.at(">H", features)[0]):
            name, offset = self.at(">4sH", features + 2 + 6 * i)
            if name == b"kern":
                wanted.update(self.at(f">{self.at('>H', features + offset + 2)[0]}H", features + offset + 4))
        for i in sorted(wanted):
            lookup = lookups + self.at(">H", lookups + 2 + 2 * i)[0]
            kind, _, count = self.at(">3H", lookup)
            for offset in self.at(f">{count}H", lookup + 6):
                table, inner = lookup + offset, kind
                if kind == 9:
                    inner, further = self.at(">HI", table + 2)
                    table += further
                if inner == 2:
                    yield table

    def placed_pair(self, left, right):
        """How much further the "GPOS" table puts the glyph after `left`, in units of the font."""
        for table, first, others in self.kerning:
            if left not in first:
                continue
            form, _, before, after = self.at(">4H", table)
            step, skipped = 2 * (before.bit_count() + after.bit_count()), 2 * (before & 3).bit_count()
            if form == 1:
                pairs = table + self.at(">H", table + 10 + 2 * first[left])[0]
                found = [pairs + 4 + (2 + step) * i for i in range(self.at(">H", pairs)[0]) if self.at(">H", pairs + 2 + (2 + step) * i)[0] == right]
            else:
                rows, columns = others
                count = self.at(">H", table + 14)[0]
                found = [table + 16 + step * (count * rows.get(left, 0) + columns.get(right, 0))]
            if found:
                return self.at(">h", found[0] + skipped)[0] if before & 4 else 0
        return 0

    def width(self, glyph):
        return self.at(">H", self.tables[b"hmtx"][0] + 4 * min(glyph, self.widths - 1))[0] / self.em

    def outlines(self, glyph):
        try:
            return [shape / self.em for shape in self.contours(glyph)]
        except (LookupError, ValueError, TypeError, struct.error) as error:
            raise spp_effects.Unsupported("font") from error

    def contours(self, glyph, depth=0):
        start, places = self.tables[b"glyf"][0], self.tables[b"loca"][0]
        first, last = self.at(">2I", places + 4 * glyph) if self.is_long else (2 * place for place in self.at(">2H", places + 2 * glyph))
        if first == last:
            return []
        at = start + first
        count = self.at(">h", at)[0]
        at += 10
        if count < 0:
            return self.parts(at, depth)
        ends = self.at(f">{count}H", at)
        at += 2 * count
        at += 2 + self.at(">H", at)[0]
        total, flags = ends[-1] + 1 if ends else 0, []
        while len(flags) < total:
            flag, times = self.data[at], 1
            at += 1
            if flag & 8:
                times += self.data[at]
                at += 1
            flags += [flag] * times
        axes = []
        for short, same in ((2, 16), (4, 32)):
            value, values = 0, []
            for flag in flags[:total]:
                if flag & short:
                    value += self.data[at] if flag & same else -self.data[at]
                    at += 1
                elif not flag & same:
                    value += self.at(">h", at)[0]
                    at += 2
                values.append(value)
            axes.append(values)
        points, is_on = np.array(axes, np.float64).T, np.array(flags[:total]) & 1
        return [curved(points[i:j], is_on[i:j]) for i, j in zip([0, *(end + 1 for end in ends)], [end + 1 for end in ends]) if j - i > 2]

    def parts(self, at, depth):
        """The outlines of a glyph made of others."""
        if depth > 5:
            raise spp_effects.Unsupported("font")
        found, flags = [], 32
        while flags & 32:
            flags, glyph = self.at(">2H", at)
            move = self.at(">2h" if flags & 1 else ">2b", at + 4)
            at += 8 if flags & 1 else 6
            if not flags & 2:
                raise spp_effects.Unsupported("font")
            count = 1 if flags & 8 else 2 if flags & 64 else 4 if flags & 128 else 0
            scale = [value / 16384 for value in self.at(f">{count}h", at)]
            at += 2 * count
            turn = np.array([[1, 0], [0, 1]] if not count else np.diag(scale * 2 if count == 1 else scale) if count < 4 else np.reshape(scale, (2, 2)))
            found += [shape @ turn + move for shape in self.contours(glyph, depth + 1)]
        return found


def curved(points, is_on):
    """The points of a TrueType outline, whose other points pull it into curves."""
    after = np.roll(points, -1, 0)
    middles = np.where((is_on | np.roll(is_on, -1))[:, None], np.nan, (points + after) / 2)  # between two that pull, it passes in the middle
    points = np.stack([points, middles], 1).reshape(-1, 2)
    is_on = np.stack([is_on, np.ones_like(is_on)], 1).reshape(-1)
    is_real = ~np.isnan(points[:, 0])
    points, is_on = points[is_real], is_on[is_real]
    first = int(np.argmax(is_on))
    points, is_on, found = np.roll(points, -first, 0), np.roll(is_on, -first), []
    for i in range(len(points)):
        if is_on[i]:
            found.append(points[i : i + 1])
        else:
            start, end = points[i - 1], points[(i + 1) % len(points)]
            found.append(((1 - CURVE) ** 2 * start + 2 * CURVE * (1 - CURVE) * points[i] + CURVE**2 * end)[:-1])
    return np.concatenate(found)


def line_of(font, text, spacing=0, adds_pairs=False):
    """(outlines, width) of a line of text, in ems. Substances add up both tables of pairs, Painter reads the first one there is."""
    x, shapes, last = 0, [], None
    for character in text:
        glyph = font.characters.get(ord(character), 0)
        if last is not None:
            x += font.placed_pair(last, glyph) / font.em
            x += font.pairs.get((last, glyph), 0) if adds_pairs or not font.kerning else 0
        shapes += [shape + [x, 0] for shape in font.outlines(glyph)]
        x, last = x + font.width(glyph) + spacing, glyph
    return shapes, x - spacing if text else 0


def substance_text(font, text, height, alignment, position, size):
    """The coverage of the text of a substance: `height` of its lines, `position` of the first baseline from the center, `alignment` 0 to 2."""
    rows, columns = size
    scale, shapes = height * rows / (font.ascent - font.descent), []
    for number, line in enumerate(text.split("\n")):
        letters, _ = line_of(font, line, adds_pairs=True)
        ink = np.ptp(np.concatenate([shape[:, 0] for shape in letters])) if letters else 0  # but the line starts before it
        start = (0.5 + position[0]) * columns - ink * scale * alignment / 2, (0.5 + position[1] + number * height) * rows
        shapes += [start + shape * [scale, -scale] for shape in letters]
    return filled(shapes, size)


def source_text(font, source, size):
    """The coverage of the text of a text source, whose lines are as large as they can by default."""
    if size[0] != size[1]:
        raise spp_effects.Unsupported("text that is not square")  # shortcut: only squares were compared with Painter
    side, (ascent, descent), lines = size[0], font.typographic, source["text"].split("\n")
    em = ascent - descent
    margin = [pad * side if source["autoSize"] else 0 for pad in source["autoPadding"]]
    tall = 1 + source["lineSpacing"] * (len(lines) - 1)
    height = source["size"] * side
    letters = [line_of(font, line, source["letterSpacing"] * em) for line in lines]
    if source["autoSize"]:
        widest = max(width for _, width in letters)
        height = min((side - 2 * margin[1]) / tall, (side - 2 * margin[0]) * em / max(widest, 1e-6))
    height = round(height)  # in whole pixels
    scale, shapes = height / em, []
    top = margin[1] + (side - 2 * margin[1] - tall * height) * source["verticalAlignment"] / 2 + round(ascent * scale)
    lowest = min((shape[:, 0].min() for outlines, _ in letters for shape in outlines), default=0) if source["autoSize"] and not source["horizontalAlignment"] else 0
    for number, (outlines, width) in enumerate(letters):
        left = margin[0] + (side - 2 * margin[0] - width * scale) * source["horizontalAlignment"] / 2 - min(lowest, 0) * scale
        start = np.array([left, top + number * source["lineSpacing"] * height]) + np.multiply(source["offset"], side)
        shapes += [start + shape * [scale, -scale] for shape in outlines]
    return filled(shapes, size)
