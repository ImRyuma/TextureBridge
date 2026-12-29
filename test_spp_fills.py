"""Checks of spp_fills and spp_filters on a square facing the projection: python test_spp_fills.py"""

import numpy as np

import spp_effects
import spp_fills
import spp_filters
from spp_brush import Surface
from spp_offline import padding_source

SIZE = 64, 64
STILL = {"scaleFactors": (1.0, 1.0), "rotation": 0.0, "translation": (0.0, 0.0), "scaleMode": 0}
IMAGE = np.stack(np.meshgrid((np.arange(64) + 0.5) / 64, (np.arange(64)[::-1] + 0.5) / 64), -1).astype(np.float32)  # its own U and V


def geometry(*depths, shift=0):
    corners = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], "<f4")
    meshes = [square(corners + np.float32([0, 0, depth]), corners[:, :2] / 2 + 0.5 + shift) for depth in depths or (0,)]
    surface = Surface(meshes, 0, SIZE)
    return spp_fills.Geometry(surface, padding_source(surface.pixels, SIZE))


def square(corners, uv):
    return {"material": 0, "positions": corners, "normals": np.tile([0, 0, 1.0], (4, 1)), "uvs": [uv],
            "faces": np.array([[0, 1, 2], [0, 2, 3]], "<u4"), "polygons": np.array([1, 2])}


def fill(projection, **options):
    return {
        "projection": projection, "uvTransformation": STILL, "uvSamplingWrap": spp_effects.REPEAT, "filtering": spp_effects.NEAREST,
        "dddPosition": (0, 0, 0), "dddEulerAngles": (0, 0, 0), "dddSize": (1, 1, 1), "dddWrap": 1, "depthCulling": 0, "depthCullingHardness": 0.75,
        "backfaceCulling": 0, "backfaceCullingAngle": 0.5, "backfaceCullingHardness": 0.5, "sideHardness": 0.5, "cylinderCullingAngle": 1.0,
        "cylinderHideCaps": 0, **options,
    }


def test_parts_that_share_their_uv():
    near = fill(spp_fills.PLANAR, dddPosition=(0, 0, 3), depthCulling=1, depthCullingHardness=0)
    for depths in ((0, 3, 5), (5, 0, 3)):  # the one nearest to the projection is drawn, whatever the order
        assert (geometry(*depths).projected(IMAGE, near)[1] == 1).all()
    assert not geometry(0).projected(IMAGE, near)[1].any()
    # What is beyond the texture is not drawn, except by a plain color
    beyond = geometry(shift=0.5)
    assert abs(beyond.projected(IMAGE, fill(spp_fills.PLANAR))[1].mean() - 0.25) < 0.01 and beyond.projected(None, fill(spp_fills.PLANAR))[1].all()


def test_normals_follow_the_plane_they_show_on():
    slope = np.full((8, 8, 3), (0.8, 0.6, 0.9), np.float32)
    straight = np.float32([0.6, 0.2, 0.8]) / np.linalg.norm([0.6, 0.2, 0.8]) / 2 + 0.5
    assert np.allclose(geometry().projected(slope, fill(spp_fills.TRIPLANAR), True)[0][32, 32], straight, atol=1e-3)
    turned = fill(spp_fills.TRIPLANAR, uvTransformation={**STILL, "rotation": np.pi / 2})
    x, y, z = geometry().projected(slope, turned, True)[0][32, 32] * 2 - 1
    assert np.allclose(np.abs([y, x, z]), np.abs(straight * 2 - 1), atol=1e-3)


def test_sizes_in_centimeters():
    scene = lambda: type("Scene", (), {"normalization": ((0, 0, 0), 0.5), "unit": 100.0})  # noqa: E731
    placed = {**STILL, "scaleMode": 2, "scalePhysicalSize": (10.0, 20.0), "physicalSizeBoundedByScaleFactors": 0}
    found = spp_fills.in_repeats(fill(spp_fills.TRIPLANAR, uvTransformation=placed), scene)
    assert found["scaleFactors"] == (10, 5) and found["scaleMode"] == 0  # one meter across
    assert spp_fills.in_repeats(fill(spp_fills.PLANAR, uvTransformation=placed), scene) is placed


def test_images_go_on_across_uv_tiles():
    place = {"scale": [0.5, 1.0], "rotation": 0.0, "offset": [0.0, 0.0]}
    values, _ = spp_fills.shown_image(IMAGE, place, (64, 128), "Repeat", "BilinearSharp", grid=(0, 0, 2, 1))
    whole, _ = spp_fills.shown_image(IMAGE, {**place, "scale": [1.0, 1.0]}, (64, 128), "Repeat", "BilinearSharp")
    assert np.abs(values - whole).max() < 1e-5


def test_projections_follow_the_mesh():
    square = geometry()
    for projection in (spp_fills.PLANAR, spp_fills.TRIPLANAR):
        values, alpha = square.projected(IMAGE, fill(projection))
        assert np.abs(values - IMAGE).max() < 0.02 and (alpha == 1).all()
    # Half as large, it is seen in the middle only
    values, alpha = square.projected(IMAGE, fill(spp_fills.PLANAR, dddSize=(0.5, 0.5, 1), dddWrap=0))
    assert alpha[32, 32] == 1 and alpha[32, 8] == 0 and abs(alpha.mean() - 0.25) < 0.02 and np.abs(values[32, 32] - 0.5).max() < 0.04
    # Turned a quarter around z, its U goes along V
    values = square.projected(IMAGE, fill(spp_fills.PLANAR, dddEulerAngles=(0, 0, np.pi / 2)))[0]
    assert np.abs(values[..., 0] - IMAGE[..., 1]).max() < 0.02
    # The mesh faces the projection, whose back faces are left out
    assert square.projected(None, fill(spp_fills.PLANAR, backfaceCulling=1))[1].min() == 1
    assert square.projected(None, fill(spp_fills.PLANAR, backfaceCulling=1, dddEulerAngles=(0, np.pi, 0)))[1].max() == 0


def test_projections_not_measured_are_refused():
    for options in ({"uvTransformation": {**STILL, "scaleMode": 1}}, {"symmetry": {"enabled": 1}}):
        try:
            geometry().projected(None, fill(spp_fills.PLANAR, **options))
        except spp_effects.Unsupported:
            continue
        raise AssertionError(options)


class Bounds:
    middle, radius, center, unit = np.zeros(3), 1.5, np.zeros(3), 2.0


def test_projections_of_texturecraft():
    assert spp_fills.projection_of(fill(spp_fills.PER_TILE), Bounds) == "UvTile"
    planar = spp_fills.projection_of(fill(spp_fills.PLANAR, dddPosition=(0.5, 0, 0), dddSize=(0.5, 1, 1)), Bounds)["Planar"]
    assert planar["offset"] == [-1, 0, 0] and np.allclose(planar["projector"]["scale"], (1 / 3, 2 / 3, 2 / 3))
    # The fade of the depth culling only exists with a warp, at one hardness
    faded = fill(spp_fills.PLANAR, depthCulling=1)
    assert "Warp" in spp_fills.projection_of(faded, Bounds, True) and "Planar" in spp_fills.projection_of(faded, Bounds)
    assert spp_fills.projection_of({**faded, "depthCullingHardness": 0.5}, Bounds, True) is None
    assert spp_fills.projection_of(fill(spp_fills.PLANAR, backfaceCulling=1), Bounds) is None


def test_angles_give_the_matrix_back():
    x, y, z = np.radians(spp_fills.angles_of(spp_fills.turned((0.3, -0.7, 1.9))))
    matrix = spp_fills.turned((0, 0, z)) @ spp_fills.turned((0, y, 0)) @ spp_fills.turned((x, 0, 0))
    assert np.allclose(matrix, spp_fills.turned((0.3, -0.7, 1.9)))


def test_filters_of_texturecraft():
    assert spp_filters.exact("histogram_scan", {"Position": 0.5, "Contrast": 0.2, "Invert_Position": 0}) == {"Filter": {"HistogramScan": {"position": 0.5, "contrast": 0.19999999999999996}}}
    assert spp_filters.exact("contrast_luminosity", {"Contrast": -0.2, "Luminosity": 0.3}) is None  # its white is limited first
    assert spp_filters.close("sharpen", {"intensity": 0.3}) == {"Filter": {"Sharpen": {"amount": 0.6}}}
    assert spp_filters.close("sharpen", {}) is None and spp_filters.close("fxaa", {}) is None


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
    print("ok")
