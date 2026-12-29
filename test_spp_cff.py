"""Checks of spp_cff on a made-up font: python test_spp_cff.py"""

import struct

import numpy as np

import spp_cff


def number(value):
    return b"\x1d" + struct.pack(">i", value)


def index(*parts):
    ends = np.cumsum([1, *map(len, parts)])
    return struct.pack(">HB", len(parts), 2) + b"".join(struct.pack(">H", end) for end in ends) + b"".join(parts) if parts else b"\0\0"


def code(*items):
    """Letters of a glyph: numbers, and instructions as bytes."""
    return b"".join(item if isinstance(item, bytes) else b"\x1c" + struct.pack(">h", item) for item in items)


def table(*glyphs, own=()):
    head, private = b"\x01\x00\x04\x02" + index(b"A"), number(6) + b"\x13"
    top = lambda glyphs_at, private_at: index(number(glyphs_at) + b"\x11" + number(len(private)) + number(private_at) + b"\x12")  # noqa: E731
    start = len(head) + len(top(0, 0)) + 4
    letters = index(*glyphs)
    return head + top(start, start + len(letters)) + b"\0\0" * 2 + letters + private + index(*own)


def drawn(*items, own=()):
    return spp_cff.Outlines(table(code(*items), own=own)).contours(0)


BOX = [[10, 20], [60, 20], [60, 120], [10, 120]]


def test_lines():
    # With a width, hints and a mask before them, by a subroutine, and with other instructions
    assert np.array_equal(drawn(500, 10, 20, b"\x15", 50, 100, -50, b"\x06\x0e"), [BOX])
    assert np.array_equal(drawn(500, 1, 2, b"\x12", 3, 4, b"\x13\xff", 10, 20, b"\x15", 50, 100, -50, b"\x06\x0e"), [BOX])
    assert np.array_equal(drawn(10, 20, b"\x15", -107, b"\x0a\x0e", own=[code(50, 0, 0, 100, -50, 0, b"\x05\x0b")]), [BOX])


def test_curves():
    whole = drawn(0, 0, b"\x15", 10, 0, 10, 10, 0, 10, b"\x08\x0e")[0]
    assert len(whole) == 9 and np.allclose(whole[4], (13.75, 6.25)) and np.allclose(whole[-1], (20, 20))
    assert np.allclose(drawn(0, b"\x16", 10, 10, 10, 10, b"\x1f\x0e")[0], whole)
    assert np.allclose(drawn(0, 0, b"\x15", 10, 0, 10, 10, 0, 10, 5, 5, b"\x18\x0e")[0], [*whole, (25, 25)])


def test_damaged_fonts():
    for data in (b"", b"\x01\x00\x04\x02", table(code(0, 0, b"\x15", 1, b"\x0a\x0e")), table(code(b"\x0a")), table(code(-107, b"\x0a"), own=[code(-107, b"\x0a")])):
        try:
            spp_cff.Outlines(data).contours(0)
        except (struct.error, LookupError, ValueError):
            continue
        raise AssertionError(data)


for name, test in list(globals().items()):
    if name.startswith("test_"):
        test()
print("ok")
