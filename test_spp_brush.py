import numpy as np

import spp_brush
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
                  "stampsEmitter": {"": "DataEmitterStroke", "positionJitter": 0, "spacing": spacing, "pressureSizeEnabled": 255, "pressureFlowEnabled": 0,
                                    "pressureSizeMinimum": 0.2, "pressureFlowMinimum": 0.2}},
        "strokes": [{"points": [{"position": p} for p in points], "pressure": [], "cloneTranslation": (0, 0), "viewType": view, "viewMatrix": VIEW,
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
    assert refused(paint(drag, kind="Smudge"), channels=(1,))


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
    assert abs(fill(mesh, view=1, mirror=True, position=(0.1, 0.05)).mean() - 2 / 16) < 0.002
    assert abs(fill(mesh, mirror=True, position=(0.1, 0.8)).mean() - 1 / 16) < 0.002  # nothing at the other side


def test_refuses_the_rest():
    flat = paint([(0.5, 0.5)], kind="Smudge")
    flat["brush"].update(alignment=spp_brush.UV, brushSizeSpace=spp_brush.TEXTURE)
    assert refused(flat) and refused(paint([(0.5, 0.5)], name="alpha_dirt_03"))
    through = paint([(0.5, 0.5)])
    through["brush"]["paintThrough"] = 1
    assert np.array_equal(render(through), render(paint([(0.5, 0.5)])))
    material = paint([(0.5, 0.5)])
    material["sourceColor"][0][""] = "DataSourceProcedural"
    assert refused(material)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
