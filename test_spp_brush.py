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
            "uvs": [corners[:, :2] / 2 + 0.5], "faces": np.array([[0, 1, 2], [0, 2, 3]], "<u4")}


def paint(points, kind="Paint", color=(1, 1, 1), name="shape_v2", opacity=1.0, flow=1.0, size=0.4, spacing=0.2, mirror=False, view=1):
    tweaks = [{"identifier": "hardness", "value": 0.0}]
    action = {
        "": f"DataAction{kind}", "enabled": 255, "opacity": opacity, "stampBlendingMode": 0, "projSamplingWrap": 0, "strokes3D": [],
        "sourceStencil": None,
        "sourceTransparent": [{"": "DataSourceProcedural", "procedural": {"urlToSbsRes": f"resource://x/{name}/{name}?version=1", "tweaks": tweaks}}],
        "brush": {"": "DataBrushStamp", "alignment": 3, "brushSize": size, "brushSizeSpace": 1, "brushSizeJitter": 0, "flow": flow, "flowJitter": 0,
                  "cullingEnabled": 255, "cullingAngle": 0.5, "filtering": 0, "paintThrough": 0,
                  "stampsEmitter": {"": "DataEmitterStroke", "positionJitter": 0, "spacing": spacing, "pressureSizeEnabled": 255, "pressureFlowEnabled": 0}},
        "strokes": [{"points": [{"position": p} for p in points], "pressure": [], "cloneTranslation": (0, 0), "viewType": view, "viewMatrix": VIEW,
                     "projectionMatrix": PROJECTION, "duplicateCount": int(mirror), "duplicateMatrix": MIRROR}],
    }
    if kind == "Paint":
        action["sourceColor"] = [{"": "DataSourceUniform", "channelTypes": 0, "color": color}]
    return action


def render(*actions, meshes=None, **options):
    surface = Surface(meshes or [square()], 0, SIZE)
    values, alpha = render_paint(list(actions), SIZE, surface=surface, channels=["mask"], **options)["mask"]
    return values[..., 0] * alpha


def refused(*actions):
    try:
        render(*actions)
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


def test_other_texture_sets_hide_nothing():
    alone, covered = render(paint([(0.5, 0.5)])), render(paint([(0.5, 0.5)]), meshes=[square(), square(0.5, material=1)])
    assert np.array_equal(alone, covered)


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


def test_refuses_the_rest():
    assert refused(paint([(0.5, 0.5)], kind="Smudge")) and refused(paint([(0.5, 0.5)], name="alpha_dirt_03"))
    material, pen = paint([(0.5, 0.5)]), paint([(0.5, 0.5)])
    material["sourceColor"][0][""] = "DataSourceProcedural"
    pen["strokes"][0]["pressure"] = [{}]
    assert refused(material) and refused(pen)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
