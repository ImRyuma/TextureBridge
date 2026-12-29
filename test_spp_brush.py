import copy

import numpy as np

import spp_brush
import spp_gpu
import spp_presets
import spp_strokes
from spp_brush import Surface, Unsupported, render_paint

SIZE = 128, 128
VIEW = (1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, -2, 1)
PROJECTION = (2, 0, 0, 0, 0, 2, 0, 0, 0, 0, -1, -1, 0, 0, -0.02, 0)  # the square -1..1 at z=0 fills the viewport
MIRROR = (-1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1)


def square(z=0.0, material=0):
    corners = np.array([[-1, -1, z], [1, -1, z], [1, 1, z], [-1, 1, z]], "<f4")
    return {"material": material, "positions": corners, "normals": np.tile([0, 0, 1.0], (4, 1)),
            "uvs": [corners[:, :2] / 2 + 0.5], "faces": np.array([[0, 1, 2], [0, 2, 3]], "<u4"), "polygons": np.array([1, 2])}


def paint(points, kind="Paint", color=(1, 1, 1), name="shape_v2", opacity=1.0, flow=1.0, size=0.4, spacing=0.2, mirror=False, view=1):
    tweaks = [{"identifier": "hardness", "value": 0.0}]
    action = {
        "": f"DataAction{kind}", "enabled": 255, "opacity": opacity, "stampBlendingMode": 0, "projSamplingWrap": 0, "strokes3D": [],
        "sourceStencil": None,
        "sourceTransparent": [{"": "DataSourceProcedural", "procedural": {"urlToSbsRes": f"resource://x/{name}/{name}?version=1", "tweaks": tweaks}}],
        "brush": {"": "DataBrushStamp", "alignment": 3, "brushSize": size, "brushSizeSpace": 1, "brushSizeJitter": 0, "flow": flow, "flowJitter": 0,
                  "cullingEnabled": 255, "cullingAngle": 0.5, "filtering": 0, "paintThrough": 0,
                  "stampsEmitter": {"": "DataEmitterStroke", "positionJitter": 0, "positionJitterBothAxes": 255, "positionJitterDistribution": 1, "rotation": 0, "rotationJitter": 0,
                                    "followPath": 0, "spacing": spacing, "pressureSizeEnabled": 255, "pressureFlowEnabled": 0,
                                    "pressureSizeMinimum": 0.2, "pressureFlowMinimum": 0.2}},
        "strokes": [{"points": [{"position": p} for p in points], "pressure": [], "randomSeed": 1234, "cloneTranslation": (0, 0), "viewType": view, "viewMatrix": VIEW,
                     "projectionMatrix": PROJECTION, "duplicateCount": int(mirror), "duplicateMatrix": MIRROR}],
    }
    if kind == "Paint":
        action["sourceColor"] = [{"": "DataSourceUniform", "channelTypes": 0, "color": color}]
    return action


def render(*actions, meshes=None, channels=("mask",), **options):
    surface = Surface(meshes or [square()], 0, SIZE)
    values, alpha = render_paint(list(actions), SIZE, surface=surface, channels=channels, **options)["mask"]
    return values[..., 0] * alpha


def refused(*actions, **options):
    try:
        render(*actions, **options)
    except Unsupported:
        return True
    return False


def test_one_stamp():
    image = render(paint([(0.25, 0.75)]))
    y, x = np.unravel_index(image.argmax(), SIZE)
    assert abs(x - 31.5) <= 1 and abs(y - 31.5) <= 1  # the top row comes first
    assert image.max() > 0.98 and abs(image[31, 32 + 6] - spp_brush.smoothstep(1 - 6.52 / 12.8)) < 0.01
    assert (image[64:] == 0).all() and (image[:, 64:] == 0).all()


def test_each_texel_is_painted_once():
    image = render(paint([(0.5, 0.5)], flow=0.5))
    assert np.allclose(image, image[:, ::-1], atol=1e-3) and image.max() < 0.501  # the diagonal of the square crosses it


def test_flow_and_opacity():
    strokes = paint([(0.5, 0.5)], flow=0.5, opacity=0.5)
    strokes["strokes"] *= 2
    assert abs(render(strokes).max() - 0.375) < 0.01  # strokes add up before the opacity of their action
    assert abs(render(paint([(0.5, 0.5)], flow=0.5, opacity=0.5), paint([(0.5, 0.5)], flow=0.5, opacity=0.5)).max() - 0.4375) < 0.01


def test_spacing_and_views():
    action = paint([(0.2, 0.5), (0.8, 0.5)], size=0.1, spacing=2.0)
    surface = Surface([square()], 0, SIZE)
    centres = spp_brush.stamps_of([action], surface)[1]
    assert np.allclose(np.diff(centres[:, 0]), 0.2, atol=2e-3) and len(centres) == 7
    assert np.allclose(render(action), render({**action, "strokes": [{**action["strokes"][0], "viewType": 0}]}), atol=0.02)


def press(action, *values):
    stroke, = action["strokes"]
    for time, point in enumerate(stroke["points"]):
        point["time"] = time
    stroke["pressure"] = [{"x": time, "value": value} for time, value in enumerate(values)]
    return action


def test_pen_pressure():
    light, smaller = render(press(paint([(0.5, 0.5)]), 0.5)), render(paint([(0.5, 0.5)], size=0.4 * 0.6))
    assert np.allclose(light, smaller, atol=1e-6)
    action = press(paint([(0.5, 0.5)]), 0.5)
    action["brush"]["stampsEmitter"].update(pressureSizeEnabled=0, pressureFlowEnabled=255)
    assert np.allclose(render(action), render(paint([(0.5, 0.5)], flow=0.6)), atol=1e-6)
    # The stamps follow each other at a distance that depends on the size of each
    surface = Surface([square()], 0, SIZE)
    centres = spp_brush.stamps_of([press(paint([(0.1, 0.5), (0.9, 0.5)], size=0.1, spacing=1.0), 0, 1)], surface)[1][:, 0]
    pressure = (centres / 2 + 0.4) / 0.8
    assert np.allclose(np.diff(centres), 0.1 * (0.2 + 0.8 * pressure[:-1]), atol=2e-3)


def test_brush_flat_on_the_texture():
    action = paint([(0.25, 0.5)], mirror=True, view=0)
    action["brush"].update(alignment=spp_brush.UV, brushSizeSpace=spp_brush.TEXTURE)
    image = render(action)
    assert image[64, 32] > 0.98 and abs(image[64, 32 + 13] - 0.5) < 0.05 and np.allclose(image, image[:, ::-1], atol=0.02)


def test_brush_flat_on_uv_tiles():
    action = paint([(0.25, 0.5)], view=0)
    action["brush"].update(alignment=spp_brush.UV, brushSizeSpace=spp_brush.TEXTURE)
    mesh, moved = square(), square()
    moved["uvs"] = [moved["uvs"][0] + (1, -1)]
    size, grid = (2 * SIZE[0], 2 * SIZE[1]), (0, 0, 2, 2)
    there = copy.deepcopy(action)
    there["strokes"][0]["points"][0]["position"] = (1.25, -0.5)
    alone = render_paint([action], SIZE, surface=Surface([mesh], 0, SIZE), channels=["mask"])["mask"][1]
    tiles = render_paint([there], size, surface=Surface([moved], 0, size, grid), channels=["mask"])["mask"][1]
    assert np.allclose(tiles[SIZE[0]:, SIZE[1]:], alone, atol=1e-4) and alone.max() > 0.9 and not tiles[: SIZE[0]].any()


def test_strongest_stamp_only():
    action = paint([(0.3, 0.5), (0.7, 0.5)], flow=0.5)
    assert render(action).max() > 0.7
    action["stampBlendingMode"] = 1
    assert abs(render(action).max() - 0.5) < 0.01


def test_smudge():
    dot, drag = paint([(0.4, 0.5)], size=0.2), [(0.4, 0.5), (0.6, 0.5)]
    before, after = render(dot), render(dot, paint(drag, kind="Smudge", size=0.8, spacing=0.25))  # two steps of 0.2 in the mesh
    x = np.arange(SIZE[1])
    assert (after[64] * x).sum() / after[64].sum() > (before[64] * x).sum() / before[64].sum() + 10
    assert np.allclose(render(dot, paint(drag[:1], kind="Smudge")), before)  # the first stamp has nothing to show
    even = paint([(0.5, 0.5)], size=0.8), paint([(0.5, 0.5)], size=0.8)
    assert render(*even, paint([(0.48, 0.5), (0.52, 0.5)], kind="Smudge", size=0.1))[64, 64] > 0.95


def test_strokes_say_how_far_they_are():
    told, drag = [], [(0.4, 0.5), (0.6, 0.5)]
    beside = paint([(2, 2), (2.1, 2)], kind="Smudge")
    assert np.array_equal(render(paint(drag), beside), render(paint(drag)))
    render(paint(drag), paint(drag, kind="Smudge", spacing=0.002), told=told.append)
    assert told == sorted(told) and told[:2] == [0, 0.5] and len(told) > 3 and told[-1] == 1


def test_brush_with_images_as_colors():
    colors = np.stack(np.broadcast_arrays(*np.meshgrid(np.linspace(0, 1, 64), np.linspace(0, 1, 64)), 0.25))
    pictures = [spp_brush.Picture(part) for part in colors]
    read = lambda source, channel=None: [*pictures[: 1 if channel == "mask" else 3], None]  # noqa: E731

    def drawn(*actions, channel=1):
        actions = [{**a, "sourceColor": [{"": "DataSourceBitmap", "channelTypes": channel % 2}]} for a in actions]
        return render_paint(actions, SIZE, surface=Surface([square()], 0, SIZE), channels=[channel or "mask"], read=read)[channel or "mask"]

    values, alpha = drawn(paint([(0.5, 0.5)], size=1.0))
    assert np.allclose(alpha, render(paint([(0.5, 0.5)], size=1.0)), atol=1e-6)
    assert np.allclose(values[64, 40:90:10], [[(x - 32) / 64, 0.5, 0.25] for x in range(40, 90, 10)], atol=0.03)
    # The last stamp is over the others, whether they come from the same stroke or not
    points = [(0.4, 0.5), (0.5, 0.5), (0.6, 0.5)]
    line = drawn(paint(points[::2], size=1.0, spacing=0.2, flow=0.5, opacity=0.5))
    apart = drawn(*(paint([p], size=1.0, flow=0.5) for p in points))
    assert np.allclose(line[1], apart[1] * 0.5, atol=1e-3) and np.allclose(line[0][apart[1] > 0.01], apart[0][apart[1] > 0.01], atol=5e-3)
    assert np.allclose(drawn(paint(points, size=1.0), channel=0)[0][..., 0], drawn(paint(points, size=1.0))[0][..., 0], atol=1e-6)
    strongest = {**paint(points), "stampBlendingMode": 1, "sourceColor": [{"": "DataSourceBitmap", "channelTypes": 0}]}
    assert refused(strongest, read=read) and refused({**strongest, "stampBlendingMode": 0})


def test_brush_that_changes_from_stamp_to_stamp():
    # Shown by a substance that Painter painted with, and the numbers of the copy of a stroke by its symmetry
    assert spp_brush.number_of(0, np.arange(4)).tolist() == [0x2EFF5245, 0x0E26A1EA, 0x80D20B13, 0x01067A24]
    assert (spp_brush.number_of(spp_brush.seed_of({"randomSeed": 1234}, 1), np.arange(4)) & 63).tolist() == [62, 6, 36, 30]
    if not spp_strokes.library:
        print("strokes.c is not built")
        return
    grays = [spp_brush.Picture(np.full((4, 4), (look + 1) / 4, np.float32)) for look in range(4)]
    alpha, color = spp_brush.Looks(lambda seeds, stamps: stamps % 4, grays.__getitem__), spp_brush.Looks(lambda seeds, stamps: stamps % 3, lambda look: [grays[look], grays[0]])
    read = lambda source, channel=None: alpha if channel is None else color  # noqa: E731
    # Five stamps side by side, on the mesh or on its texture; those before the mesh do not count
    line = paint([(0.1, 0.5), (0.95, 0.5)], name="other", size=0.36, spacing=1 / 0.9)
    places = np.s_[SIZE[0] // 2, [int(x * SIZE[1]) for x in (0.1, 0.3, 0.5, 0.7, 0.9)]]
    assert np.allclose(render(line, read=read)[places], [0.25, 0.5, 0.75, 1, 0.25], atol=0.01)
    before = {**line, "strokes": [{**line["strokes"][0], "points": [{"position": p} for p in ((-0.5, 0.5), (0.95, 0.5))]}]}
    assert spp_brush.stamps_of([before], Surface([square()], 0, SIZE))[-1].tolist() == [[1234, i] for i in range(len(spp_brush.stamps_of([before], Surface([square()], 0, SIZE))[0]))]
    flat = {**line, "brush": {**line["brush"], "alignment": spp_brush.UV}, "strokes": [{**line["strokes"][0], "viewType": 0}]}
    assert len(set(render(flat, read=read)[SIZE[0] // 2].round(2).tolist()) & {0.25, 0.5, 0.75, 1.0}) == 4
    material = {**line, "sourceColor": [{"": "DataSourceProcedural", "channelTypes": 0}]}
    values, opacity = render_paint([material], SIZE, surface=Surface([square()], 0, SIZE), channels=["mask"], read=read)["mask"]
    assert np.allclose(values[places][:, 0], [0.25, 0.5, 0.75, 0.25, 0.5], atol=0.01) and np.allclose(opacity[places], np.array([0.25, 0.5, 0.75, 1, 0.25]) / 4, atol=0.01)
    assert refused(paint([(0.2, 0.5), (0.8, 0.5)], name="other", kind="Smudge"), read=read)


def test_smudge_on_a_single_triangle():
    place, _ = Surface([square()], 0, SIZE).seen_along(np.array([0]), np.array([0, 0, 1.0]), np.zeros(3), np.eye(3)[:2], 0.1, np.zeros((1, 2), np.float32))
    assert place.shape == (2, 1)  # numpy 1 makes a number of an array of one


def test_other_texture_sets_hide_nothing():
    alone, covered = render(paint([(0.5, 0.5)])), render(paint([(0.5, 0.5)]), meshes=[square(), square(0.5, material=1)])
    assert np.array_equal(alone, covered)


def test_blocks_change_nothing():
    strokes, block = paint([(0.2, 0.5), (0.8, 0.4)], flow=0.3), spp_brush.BLOCK
    expected = render(strokes)
    try:
        spp_brush.BLOCK = 100
        assert np.array_equal(render(strokes), expected)
    finally:
        spp_brush.BLOCK = block


def test_parts_in_threads_change_nothing():
    actions = [paint([(0.2, 0.5), (0.8, 0.5)], flow=0.4, opacity=0.7), paint([(0.5, 0.2), (0.5, 0.8)], kind="Eraser", opacity=0.6)]
    whole, spp_brush.PART = [render(*actions), spp_brush.PART], 100
    try:
        assert np.array_equal(render(*actions), whole[0])
    finally:
        spp_brush.PART = whole[1]


def test_what_changes_nothing_is_skipped():
    """Stamps over what others hide, and smudges where all is the same color: with and without skipping them."""
    chunk, still = spp_brush.CHUNK, spp_brush.STILL
    strokes = paint([(0.2, 0.5), (0.8, 0.5)], size=1.0, spacing=0.05)
    drag = paint([(0.3, 0.3), (0.7, 0.7)], kind="Smudge", size=0.5, spacing=0.05)
    expected, dragged = render(strokes), render(paint([(0.5, 0.5)], size=0.8), drag)
    try:
        spp_brush.CHUNK = 1000
        assert np.allclose(render(strokes), expected, atol=2e-6)
        spp_brush.STILL = -1.0
        assert np.allclose(render(paint([(0.5, 0.5)], size=0.8), drag), dragged, atol=1e-3)
    finally:
        spp_brush.CHUNK, spp_brush.STILL = chunk, still


def test_symmetry():
    image = render(paint([(0.25, 0.5)], mirror=True))
    assert image[64, 32] > 0.9 and image[64, 95] > 0.9


def test_eraser_uncovers_what_was_below():
    below = {"mask": (np.full((*SIZE, 1), 0.25), np.ones(SIZE))}
    image = render(paint([(0.5, 0.5)]), paint([(0.5, 0.5)], kind="Eraser"), below=below)
    assert abs(image[64, 64] - 0.25) < 0.01 and image[0, 0] == 0.25


def test_polygon_fill():
    hit = {"": "DataDecalHitPunctual", "granularity": 0, "paintThrough": 0, "position": (0.75, 0.25), "viewType": 0, "duplicateCount": 0, "color": (1, 1, 1)}
    image = render({"": "DataActionDecal", "enabled": 255, "hits": [hit]})
    assert image[127, 127] == 1 and image[0, 0] == 0 and abs(image.mean() - 0.5) < 0.01
    # Since Painter 12.2 the color is in the action
    del hit["color"]
    source = {"": "DataSourceUniform", "channelTypes": 0, "color": (1, 1, 1), "opacity": 1}
    fill = {"": "DataActionDecal", "enabled": 255, "hits": [hit], "sources": [source], "opacity": 1, "blendingMode": 2}
    assert (render(fill) == image).all() and refused({**fill, "opacity": 0.5})
    assert (render({**fill, "sources": [{**source, "channelTypes": (1 << 128) - 1}]}) == image).all()  # converted from an older project


def fill(meshes, granularity=0, view=0, mirror=False, **places):
    kind = "Punctual" if "position" in places else "Rect"
    hit = {"": f"DataDecalHit{kind}", "granularity": granularity, "paintThrough": 1, "viewType": view, "viewMatrix": VIEW, "projectionMatrix": PROJECTION,
           "duplicateCount": int(mirror), "duplicateMatrix": MIRROR, "color": (1, 1, 1), **places}
    return render({"": "DataActionDecal", "enabled": 255, "hits": [hit]}, meshes=meshes)


def quads(*places):
    """A mesh of quads of 1/4: (x and y of the mesh, both 0..1, u, v, depth)."""
    corners = np.array([[0, 0], [1, 0], [1, 1], [0, 1]]) / 4
    count = len(places)
    positions = np.concatenate([np.c_[(corners + place[:2]) * 2 - 1, np.full(4, place[4])] for place in places]).astype("<f4")
    faces = np.concatenate([np.array([[0, 1, 2], [0, 2, 3]]) + 4 * i for i in range(count)]).astype("<u4")
    return {"material": 0, "positions": positions, "normals": np.tile([0, 0, 1.0], (4 * count, 1)),
            "uvs": [np.concatenate([corners + place[2:4] for place in places])], "faces": faces, "polygons": np.repeat(np.arange(count), 2)}


def test_what_a_fill_spreads_to():
    # The first two touch in the mesh, the last two in the UV
    mesh = [quads((0, 0, 0, 0, 0), (0.25, 0, 0.5, 0, 0), (0.75, 0.75, 0.75, 0.25, 0))]
    counts = [round(fill(mesh, granularity, position=(0.65, 0.1)).mean() * 32) for granularity in range(4)]
    assert counts == [2, 1, 4, 4]
    assert fill(mesh, 2, position=(0.65, 0.1))[127, 0] == 1 and fill(mesh, 3, position=(0.65, 0.1))[70, 127] == 1


def test_rectangular_fill():
    hidden = [quads((0, 0, 0, 0, 0), (0, 0, 0.5, 0, -0.5), (0.75, 0.75, 0.75, 0.75, 0))]
    image = fill(hidden, view=1, position0=(0.2, 0.2), position1=(0.1, 0.1))
    assert abs(image.mean() - 2 / 16) < 0.002 and image[127, 0] == image[127, 64] == 1  # hidden or not
    for view in (0, 1):
        assert not fill(hidden, view=view, position0=(0.1, 0.1), position1=(0.1, 0.2)).any()  # no width
    hit = {"": "DataDecalHitRect", "viewType": 1, "occlusionCulling": 255}
    assert refused({"": "DataActionDecal", "enabled": 255, "hits": [hit]})


def test_symmetric_fill():
    mesh = [quads((0, 0, 0, 0, 0), (0.75, 0, 0.5, 0, 0.05), (0.75, 0, 0.5, 0.5, -0.05), (0, 0.75, 0, 0.75, 0))]
    for places in ({"position": (0.1, 0.05)}, {"position0": (0.1, 0.05), "position1": (0.2, 0.06)}):
        image = fill(mesh, mirror=True, **places)
        assert abs(image.mean() - 2 / 16) < 0.002 and image[127, 0] == image[127, 64] == 1  # the first surface on the way down
    for depth, place in ((0.34, 64), (0.37, 0)):  # looked for from 0.354 above, the square root of the area of the triangle
        image = fill([quads((0, 0, 0, 0, 0), (0.75, 0, 0.5, 0, depth), (0.75, 0, 0.5, 0.5, -0.05))], mirror=True, position=(0.1, 0.05))
        assert image[127 - 64 * (place == 0), 64] == 1 and abs(image.mean() - 2 / 16) < 0.002
    assert abs(fill(mesh, view=1, mirror=True, position=(0.1, 0.05)).mean() - 2 / 16) < 0.002
    assert abs(fill(mesh, mirror=True, position=(0.1, 0.8)).mean() - 1 / 16) < 0.002  # nothing at the other side


def test_random_numbers():
    """Read in the flow, size, angle and place of the stamps of a stroke that Painter painted with this seed, and of its symmetry."""
    brush = {"flowJitter": 1, "brushSizeJitter": 1, "stampsEmitter": {"positionJitter": 1, "rotationJitter": 1, "positionJitterBothAxes": 0, "positionJitterDistribution": 0}}
    shake = spp_brush.Shake([brush], [1234])
    flow, size, turn, across, _ = np.array([shake.next() for _ in range(3)])[..., 0].T
    assert np.allclose(flow, [0.63244, 0.91284, 0.05299], atol=2e-5) and np.allclose(size, [0.1595, 0.5688, 0.6786], atol=3e-3)
    assert np.allclose(turn, [0.8425, 0.4192, -0.9341], atol=3e-3) and np.allclose(across, [0.2140, 0.2551, -0.4986], atol=3e-3)
    brush["stampsEmitter"]["positionJitterDistribution"] = 1
    shake = spp_brush.Shake([brush], [1234])
    assert np.allclose([shake.next()[3][0] for _ in range(3)], [0.755, 0.001, -1.300], atol=3e-3)
    assert spp_brush.seed_of({"randomSeed": 1234}, 0) == 1234 and spp_brush.seed_of({"randomSeed": 1234}, 1) == 0x09ED6D17


def test_jitter():
    line = [(0.1, 0.5), (0.9, 0.5)]
    shaken = {}
    for where, name in (("brush", "flowJitter"), ("brush", "brushSizeJitter"), ("stampsEmitter", "positionJitter"), ("stampsEmitter", "rotationJitter")):
        action = paint(line, size=0.1, spacing=1.0)
        (action["brush"] if where == "brush" else action["brush"][where])[name] = 0.5
        shaken[name] = render(action)
    plain = render(paint(line, size=0.1, spacing=1.0))
    assert np.array_equal(shaken.pop("rotationJitter"), plain)  # a round brush
    assert all(abs(image - plain).max() > 0.2 for image in shaken.values())


def test_brushes_of_texturecraft():
    action = paint([(0.5, 0.5)], size=0.5, spacing=0.1, flow=0.7)
    action["brush"]["stampsEmitter"].update(rotation=np.pi / 2, rotationJitter=np.pi / 4)
    (found,), _ = spp_presets.brushes_of(action, None, "round", radius=1.0)
    brush = found["brush"]
    assert found["image"] is None and brush["alpha"] == "Round" and brush["hardness"] == 0  # the same falloff in both programs
    assert np.allclose([brush[name] for name in ("size", "spacing", "flow", "angle", "jitter_angle")], [0.125, 0.1, 0.7, -90, 0.25])
    # Older presets have other fields
    del action["brush"]["flow"], action["brush"]["flowJitter"], action["stampBlendingMode"]
    action["brush"] |= {"opacity": 0.3, "opacityJitter": 0.0}
    action["brush"]["stampsEmitter"] = {"": "DataEmitterStroke", "rotation": 0.0, "rotationJitter": 0.0, "followPath": 0, "spacing": 0.1, "positionJitter": 0.0, "pressure2Size": 0.0, "pressure2Opacity": 1.0}
    assert abs(spp_presets.settings(action, 1.0)[0]["flow"] - 0.3) < 1e-6


def test_relief_of_a_material_shapes_its_brush():
    ridges = np.tile(np.linspace(0, 1, 64, dtype=np.float32)[:, None], (1, 64))[..., None]

    class Renderer:
        def brush_color(self, source, bit):
            return ridges if bit == source["height"] else np.full((64, 64, 3), 0.25, np.float32), None

    height = next(bit for bit, name in spp_presets.spp_project.CHANNEL_NAMES.items() if name.lower() == "height")
    source = {"": "DataSourceBitmap", "channelTypes": 1 | height, "height": height}
    values, shape, is_relief, _ = spp_presets.painted(Renderer(), [source], np.ones((64, 64), np.float32), 0)
    assert is_relief and np.allclose(values["BaseColor"], 0.25)
    assert abs(shape[0, 0] - spp_presets.FLOOR) < 0.02 and shape[-1, 0] > 0.98  # no holes between what stands out


def arrow(*points, size=0.5, rotation=0.0, led=0, **options):
    """A brush whose upper left quarter paints, as an image."""
    action = paint(points, size=size, spacing=10.0, **options)
    action["sourceTransparent"] = [{"": "DataSourceBitmap"}]
    action["brush"]["stampsEmitter"].update(rotation=rotation, followPath=led)
    return action


def quarter(source):
    return spp_brush.Picture(np.array([[1.0, 0], [0, 0]]).repeat(8, 0).repeat(8, 1))


def test_image_alpha():
    def corner(action, **options):
        image = render(action, read=quarter, **options)
        y, x = np.nonzero(image > 0.5)
        return round(x.mean() / 128, 2), round(1 - y.mean() / 128, 2)

    for alignment in range(5):
        action = arrow((0.5, 0.5))
        action["brush"]["alignment"] = alignment
        assert np.allclose(corner(action), (0.44, 0.56), atol=0.011), alignment
    assert np.allclose(corner(arrow((0.5, 0.5), rotation=np.pi / 2)), (0.56, 0.56), atol=0.011)  # clockwise
    assert np.allclose(corner(arrow((0.5, 0.5), (0.6, 0.5), led=255)), (0.56, 0.56), atol=0.011)  # its top goes first
    both = render(arrow((0.25, 0.5), mirror=True), read=quarter)
    assert abs(both - both[:, ::-1]).max() < 0.02
    small = render(arrow((0.5, 0.5), size=0.1), read=quarter)
    assert abs(small.sum() / 3.2**2 - 1) < 0.05 and ((small > 0.1) & (small < 0.9)).any()  # reduced, not picked
    assert refused(arrow((0.5, 0.5)))


def curve(*places, size=0.1, mirror=False, off=0.0):
    """A stroke that is a curve in space, straight between places of the texture."""
    action = paint([], size=size, spacing=0.5)
    action["brush"]["stampsEmitter"].update({"": "DataEmitterStroke3D", "tolerance": 0.05, "upVector": (0, 1, 0)})
    places = [np.array([2 * x - 1, 2 * y - 1, off]) for x, y in places]
    keys = [(1, places[0])]
    for last, place in zip(places, places[1:]):
        keys += [(3, last * 2 / 3 + place / 3), (2, last / 3 + place * 2 / 3), (1, place)]
    points = [{"type": kind, "position": tuple(place), "normal": (0, 0, 1), "size": 1.0, "opacity": 1.0} for kind, place in keys]
    action["strokes"], action["strokes3D"] = [], [{"points": points, "isClosed": 0, "randomSeed": 1, "duplicateCount": int(mirror), "duplicateMatrix": MIRROR}]
    return action


def test_curve_in_space():
    flat = paint([(0.1, 0.2), (0.4, 0.6)], size=0.1, spacing=0.5)
    assert abs(render(curve((0.1, 0.2), (0.4, 0.6), off=0.03)) - render(flat)).max() < 0.02  # it is brought to the mesh
    both = render(curve((0.1, 0.2), (0.4, 0.6), mirror=True))
    assert both.max() > 0.9 and abs(both - both[:, ::-1]).max() < 0.02
    assert refused(curve((0.1, 0.2), off=0.1))  # further than its tolerance
    named = curve((0.1, 0.2), (0.4, 0.6), mirror=True)
    named["sourceColor"][0]["channelTypes"] = 1  # as Painter writes them in a mask
    for point in named["strokes3D"][0]["points"]:
        point["type"] += 4 * (point["type"] < 2)  # points whose handles were moved one by one
    assert np.array_equal(render(named), both)
    action = curve((0.1, 0.2), (0.4, 0.6))
    action["brush"]["alignment"] = spp_brush.UV
    assert refused(action)


def test_smudge_of_colors():
    red, dragged = paint([(0.3, 0.5)], color=(1, 0, 0)), paint([(0.3, 0.5), (0.6, 0.5)], kind="Smudge", size=0.2, spacing=0.05)
    red["sourceColor"][0]["channelTypes"] = 1
    values, alpha = render_paint([red, dragged], SIZE, surface=Surface([square()], 0, SIZE), channels=[1])[1]
    assert alpha[64, 60] > 0.2 and np.allclose(values[64, 60], (1, 0, 0), atol=0.01)  # the color comes along undiluted


def test_stencil():
    """The left half of the view is shown through, for each copy of a stroke in its own view."""
    held = paint([(0.5, 0.5)], size=0.9, name="shape_v2")
    held.update(sourceStencil={"": "DataSourceBitmap"}, projMatrix=(0.5, 0, 0, 0, 0.5, 0, 0.5, 0.5, 1))
    half = spp_brush.Picture(np.float32([[1, 0]]).repeat(8, 0).repeat(8, 1))
    read = lambda source, channel=None: half  # noqa: E731
    if not spp_strokes.library:
        assert refused(held, read=read)
        return
    free, shown = render(paint([(0.5, 0.5)], size=0.9)), render(held, read=read)
    middle = SIZE[1] // 2
    assert abs(shown - free)[:, : middle - 8].max() < 1e-3 and shown[:, middle + 8 :].max() == 0 < free[:, middle + 8 :].max()
    held["strokes"][0]["duplicateCount"] = 1
    both = render(held, read=read)
    assert abs(both - both[:, ::-1]).max() < 0.02 and both[:, middle + 8 :].max() > 0.5
    assert refused({**held, "stencilPostBlending": 255}, read=read)


def test_clone():
    red = paint([(0.3, 0.5)], color=(1, 0, 0))
    red["sourceColor"][0]["channelTypes"] = 1
    for view in (0, 1):
        copied = paint([(0.7, 0.5)], kind="Clone", size=0.4, view=view)
        copied["strokes"][0]["cloneTranslation"] = (-0.4, 0)
        red["strokes"][0]["viewType"] = view
        values, alpha = render_paint([red, copied], SIZE, surface=Surface([square()], 0, SIZE), channels=[1])[1]
        there, here = np.unravel_index(alpha[:, : SIZE[1] // 2].argmax(), (SIZE[0], SIZE[1] // 2)), int(0.4 * SIZE[1])
        assert alpha[there] > 0.9 and alpha[there[0], there[1] + here] > 0.8 and np.allclose(values[there[0], there[1] + here], (1, 0, 0), atol=0.01)
        assert abs(alpha[:, -5:]).max() == 0  # nothing to copy there


def test_smudge_flat_on_the_texture():
    red = paint([(0.3, 0.5)], color=(1, 0, 0))
    along, flat = (paint([(0.3, 0.5), (0.6, 0.5)], kind="Smudge", size=0.2, spacing=0.05) for _ in range(2))
    along["brush"]["alignment"], flat["brush"]["alignment"] = spp_brush.TANGENT_PLANAR, spp_brush.UV
    if spp_strokes.library:  # the same on a mesh that is the texture
        assert abs(render(red, flat) - render(red, along)).max() < 0.05 < abs(render(red, flat) - render(red)).max()


def test_images_painted_over_too_many_pixels():
    longest = spp_brush.LONGEST
    try:
        spp_brush.LONGEST = 100
        assert refused(arrow((0.5, 0.5)), read=quarter)
        render(paint([(0.5, 0.5)]))  # the round ones are fast
    finally:
        spp_brush.LONGEST = longest


def test_size_of_a_brush_in_the_texture():
    """A square as wide as the mesh whose texture is narrower: the sides of the triangles tell its scale."""
    mesh = square()
    mesh["uvs"] = [mesh["uvs"][0] * (0.5, 1)]
    action = paint([(0.5, 0.5)], size=0.1, name="shape_v2")
    action["brush"].update(alignment=spp_brush.UV)
    image = render(action, meshes=[mesh])
    x = np.nonzero(image.max(0) > 0.01)[0]
    diagonal = np.sqrt(1.25 / 8)
    middle = ((0.25 + diagonal) / 2 + (0.5 + diagonal) / 2) / 2  # half way of the two corners the diagonal joins
    assert abs((x.max() - x.min() + 1) / 128 - 0.1 * middle) < 0.02


def test_a_flat_brush_is_the_same_in_any_number_of_threads():
    class Square:  # the pixels of a texture are not in order, and some are on no island
        size, grid, pixels = (100, 90), (0, 0, 1, 1), np.random.default_rng(1).permutation(9000)[:8000]
        rank = np.full(9000, -1, np.int32)

    Square.rank[Square.pixels] = np.arange(8000)
    centres, radii, alpha = np.float64([[0.2, 0.3, 0], [0.5, 0.5, 0], [0.99, 0.0, 0]]), np.array([0.05, 0.4, 0.1]), spp_brush.averaged("shape_v2", 0.0)
    draw = lambda: spp_brush.flat_coverage({"stampBlendingMode": 0}, alpha, centres, radii, np.full(3, 0.5), np.zeros((3, 2, 3)), Square)[1]  # noqa: E731
    kept, library, found = spp_brush.THREADS, spp_strokes.library, []
    try:
        for spp_brush.THREADS, spp_strokes.library in ((1, library), (7, library), (1, None), (7, None)):
            found.append(draw())
    finally:
        spp_brush.THREADS, spp_strokes.library = kept, library
    y, x = np.divmod(Square.pixels, 90)
    through = [1 - 0.5 * alpha(np.hypot((x + 0.5) / 90 - c[0], (y + 0.5) / 100 - 1 + c[1]) / r, np.full(8000, 1 / np.sqrt(9000) / r), False) for c, r in zip(centres, radii)]
    assert (found[0] == found[1]).all() and (found[2] == found[3]).all()
    assert all(np.abs(1 - np.prod(through, 0) - image).max() < 1e-5 for image in found)


def on_the_card(draw):
    """What `draw` gives when the graphics card does all it can, however small, or without one."""
    worth, spp_gpu.WORTH = spp_gpu.WORTH, 1
    try:
        return draw()
    finally:
        spp_gpu.WORTH = worth


def test_a_card_that_fails_is_left():
    line, card = [(0.2, 0.3), (0.7, 0.8)], spp_gpu.card(spp_strokes.library)
    if not card:
        print("no graphics card")
        return
    held = {**paint(line, name="shape_bell"), "sourceStencil": {"": "DataSourceBitmap"}, "projMatrix": (0.5, 0, 0, 0, 0.5, 0, 0.5, 0.5, 1)}
    draw = lambda: render(held, read=lambda source, channel=None: spp_brush.Picture(np.float32([[1, 0.2]])))  # noqa: E731
    shown = on_the_card(draw)
    run, asked = card.library.gpu_run, []
    try:
        card.library.gpu_run = lambda *args: asked.append(args) or 0
        left = on_the_card(draw)
        assert asked and not spp_gpu.card(spp_strokes.library) and left.max() > 0.5 and np.abs(left - shown).max() < 1e-3
    finally:
        card.library.gpu_run, spp_gpu.found = run, card


def test_the_library_does_what_numpy_does():
    library, threads = spp_strokes.library, spp_brush.THREADS
    if not library:
        print("strokes.c is not built")
        return
    picture = np.random.default_rng(1).random((40, 64), np.float32) * (np.arange(64) > 30)
    read = lambda source, channel=None: spp_brush.Picture(picture) if channel is None else [spp_brush.Picture(picture)] * 2  # noqa: E731
    line, tilted = [(0.2, 0.3), (0.7, 0.8)], square()
    tilted["positions"] = tilted["positions"] + np.outer(tilted["positions"][:, 0], [0, 0, 0.7])
    hill = {**square(), "normals": np.float64([[-0.6, 0, 0.8], [0.6, 0, 0.8], [0.6, 0, 0.8], [-0.6, 0, 0.8]])}
    drawings = [[paint(line, name=name, flow=0.6)] for name in ("shape_v2", "alpha_dirt_03")]
    drawings += [[{**paint(line, name=name), "stampBlendingMode": 1}] for name in ("shape", "alpha_dirt_03")]
    for alignment in (spp_brush.CAMERA, spp_brush.TANGENT_PLANAR, spp_brush.UV, spp_brush.VIEW):
        for name in ("shape_bell", "alpha_dirt_03"):
            drawings.append([paint(line, name=name, spacing=0.5)])
            drawings[-1][0]["brush"]["alignment"] = alignment
    drawings.append([{**paint(line, flow=0.7, opacity=0.8), "sourceColor": [{"": "DataSourceBitmap", "channelTypes": 0}]}])
    for alignment in (spp_brush.CAMERA, spp_brush.TANGENT_WRAP, spp_brush.UV, spp_brush.VIEW):  # strokes that do not go straight to their stamps
        drawings.append([paint(line, name="alpha_dirt_03", spacing=0.5)])
        drawings[-1][0]["brush"].update(alignment=alignment, brushSizeJitter=0.4, flowJitter=0.3)
        drawings[-1][0]["brush"]["stampsEmitter"].update(followPath=255, positionJitter=0.5, rotationJitter=1.0)
    drawings.append([paint(line), paint([(0.2, 0.7), (0.6, 0.4)], kind="Smudge")])
    try:
        for meshes in ([tilted], [hill, square(0.4)]):
            for actions in drawings:
                found = []
                for spp_strokes.library, spp_brush.THREADS in ((None, 4), (library, 1), (library, 7)):
                    found.append(render(*actions, meshes=meshes, read=read))
                assert found[0].any() and np.abs(found[0] - found[1]).max() < 1e-4 and np.array_equal(found[1], found[2]), actions
                assert np.abs(on_the_card(lambda: render(*actions, meshes=meshes, read=read)) - found[1]).max() < 1e-3, actions
        # Rays through the corners and the sides of a grid of triangles too
        place = np.arange(9) / 8
        points = np.array([(x, y, np.sin(5 * x) * 0.2) for y in place for x in place]) - (0.5, 0.5, 0)
        faces = np.array([[i, i + step, i + 10] for row in range(8) for i in range(9 * row, 9 * row + 8) for step in (1, 9)])
        mesh = {"material": 0, "positions": np.float32(points), "normals": np.float32(points + (0, 0, 2)), "uvs": [np.float32(points[:, :2] + 0.5)], "faces": np.uint32(faces), "polygons": np.arange(len(faces))}
        views = [None, *(spp_brush.view_of({"viewMatrix": VIEW, "projectionMatrix": p}) for p in (PROJECTION, (0.9, 0, 0, 0, 0.1, 1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 1)))]
        for matrix in views:
            targets, found = np.concatenate([np.stack(np.meshgrid(place, place), -1).reshape(-1, 2), np.random.default_rng(2).random((500, 2))]), []
            for spp_strokes.library in (None, library):
                surface = Surface([mesh], 0, SIZE)
                rectangles = [surface.faces_in(targets[i : i + 2], matrix) for i in range(81, 101)]
                found.append((*surface.cast(targets, matrix), np.concatenate(rectangles), surface.closest(points + 0.01, np.linspace(0.001, 0.2, 81)), surface.below(points[:, :3] + (0.013, 0.017, 0), np.tile([0, 0, 1.0], (81, 1)), np.arange(81) % len(surface.faces))))
            assert (found[0][0] >= 0).any() and all(len(a) == len(b) and np.allclose(a, b, atol=1e-9) for a, b in zip(*(part[1:] for part in found)))
            assert (found[0][0] != found[1][0])[81:].sum() == 0
    finally:
        spp_strokes.library, spp_brush.THREADS = library, threads


def raises(kind, function, *arguments):
    try:
        function(*arguments)
    except kind:
        return True
    return False


def test_damaged_projects_are_refused():
    """What strokes.c would read beyond its arrays, or take hours and all the memory for."""
    drag = paint([(0.1, 0.1), (0.9, 0.9)], kind="Smudge", size=0.8)
    for size in ((1, 1), (1, 128), (128, 1)):
        surface = Surface([square()], 0, size)
        assert raises(Unsupported, lambda: render_paint([drag], size, surface=surface, channels=["mask"]))
    assert raises(ValueError, spp_brush.Picture, np.zeros((0, 0)))
    assert raises(MemoryError, spp_brush.ranges, np.array([1 << 62] * 4 + [3]))  # their sum in 64 bits is 3
    if not spp_strokes.library:
        return
    turned = paint([(0.2, 0.5), (0.8, 0.5)])
    turned["brush"]["stampsEmitter"]["rotation"] = 0.5, 0.5
    assert raises(ValueError, render, turned)
    surface = Surface([square()], 0, SIZE)
    assert raises(ValueError, surface.faces_in, np.array([0.1, 0.7]), None)
    assert raises(ValueError, surface.cast, np.array([0.5]), None)
    long = paint([(0.5, 0.5), (1e5, 0.5)], size=1e-9, view=0)  # 100 million parts
    assert raises(MemoryError, spp_brush.stamps_of, [long], surface)
    shaken = paint([(0.5, 0.5), (0.6, 0.5)])
    shaken["brush"]["brushSizeJitter"] = float("nan")
    assert len(spp_brush.stamps_of([shaken], surface)[0]) == 1


def test_what_strokes_with_the_same_brush_show_is_drawn_at_once():
    asked, mine, other = [], {"": "DataSourceProcedural", "uid": 1}, {"": "DataSourceBitmap", "uid": 2}
    look = spp_brush.Looks(lambda seeds, stamps: stamps, asked.append)
    numbers = np.array([[7, 0], [7, 1], [8, 2], [9, 3]])
    for _ in range(2):  # only once
        spp_brush.draw_ahead(mine, look, [mine, other, None, {**mine, "uid": 3}], np.array([0, 0, 1, 3]), numbers)
    assert sorted(asked) == [0, 1, 3]


def test_refuses_the_rest():
    flat = paint([(0.5, 0.5)], kind="Smudge")
    flat["brush"].update(alignment=spp_brush.VIEW)
    assert refused(flat) and refused(paint([(0.5, 0.5)], name="alpha_dirt_03"))
    assert spp_brush.refusal({**paint([(0.5, 0.5)]), "brush": {"": "DataBrushRibbon"}}) == "particle or ribbon"
    through = paint([(0.5, 0.5)])
    through["brush"]["paintThrough"] = 1
    assert np.array_equal(render(through), render(paint([(0.5, 0.5)])))
    material = paint([(0.5, 0.5)])
    material["sourceColor"][0][""] = "DataSourceProcedural"
    assert refused(material)

    def no_image(source, channel=None):
        raise spp_brush.NoImage("material brush X")

    assert spp_brush.refusal(material, no_image) == "material brush X"


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
