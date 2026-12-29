"""TextureCraft's own generators in the place of Painter's.

Both share their formulas, as measured with texturecraft-cli 0.7.4: ambient occlusion, position, world space normals, linear
gradient and texture come out the same to 0.01/255. TextureCraft blurs with whole numbers of pixels, scales the curvature
another way, and has its own grunges. `twin_of` gives the effects, and what TextureCraft shows with them when it is known.
"""

import numpy as np

import spp_effects
import spp_generators
import spp_project
from spp_generators import NEUTRAL_LEVELS as NEUTRAL
from spp_generators import scan, unit

BASE = {"level": 0.5, "softness": 0.25, "noise_amount": 0.0, "noise_scale": 8.0, "seed": 7, "direction": [0.0, 1.0, 0.0]}
# In the order of the lists of Painter's generators: the names inside a generator, and those of the blend modes of effects
MODES = "normal", "add", "subtract", "multiply", "addSub", "max", "min", "overlay", "screen", "softLight", "normal"
BLENDS = "Normal", "LinearDodge", "Subtract", "Multiply", "SignedAddition", "Lighten", "Darken", "Overlay", "Screen", "SoftLight", "Normal"
GRAYS = "desaturation", "luma", "average", "max", "min", "red", "green", "blue"
CURVATURES = {1: "Edges", 2: "Cavities", 3: "Both", 4: "Raw"}
# Scale of the curvature -> which of TextureCraft's, how much it is magnified, its radius at 512 pixels
SCALES = {"sharp": (0, 1, 0), "fine": (2, 2.83, 1), "soft": (3, 5.66, 1), "medium": (4, 11.3, 2), "big": (5, 22.6, 4), "large": (6, 45, 8), "huge": (6, 45, 8)}
KINDS = {"ao": "AmbientOcclusion", "curvature": "Curvature", "position": "Position", "ws": "WorldSpaceNormals"}
WEARS = {"mg_dirt": "Dirt", "mg_dust": "Dirt", "mg_metal_edge_wear": "EdgeWear", "mg_mask_builder": "EdgeWear", "mg_fiber_glass_edge_wear": "FiberGlassEdgeWear"}
# Settings of the generators with a grunge -> the names their versions use, in lower case, and the default value
WEAR = {
    "level": (("wear_level", "dirt_level", "level"), 0.75),
    "contrast": (("wear_contrast", "dirt_contrast", "contrast"), 0.5),
    "grungeAmount": (("grunge_amount", "grunge"), 0.3),
    "grungeScale": (("grunge_scale",), 4.0),
    "triplanar": (("use_triplanar",), False),
    "triplanarContrast": (("triplanar_blending_contrast",), 0.5),
    "edgesSmoothness": (("edges_smoothness", "curvature_smoothness"), 1.0),
    "aoMasking": (("ambient_occlusion_masking", "ao"), 0.5),
    "curvatureWeight": (("curvature_weight", "curvature"), 1.0),
    "edgesMasking": (("edges_masking",), 0.5),
    "customGrunge": (("use_custom_grunge", "grunge_use_custom_grunge"), False),
}


def box_blurred(x, radius, wrap):
    """TextureCraft's blur: three boxes along each axis, black around the image unless it repeats."""
    taps = 2 * radius + 1
    for axis in (1, 0):
        x = np.moveaxis(x, axis, 0)
        x = np.pad(x, ((3 * radius, 3 * radius), *((0, 0),) * (x.ndim - 1)), "wrap" if wrap else "constant")
        for _ in range(3):
            sums = np.concatenate([np.zeros_like(x[:1], np.float64), np.cumsum(x, 0, np.float64)])
            x = ((sums[taps:] - sums[:-taps]) / taps).astype(np.float32)
        x = np.moveaxis(x, 0, axis)
    return x


def sampled(image, size):
    """A mesh map as TextureCraft reads it: the nearest texel, whatever the size."""
    rows, columns = (np.arange(length) * kept // length + kept // length // 2 for length, kept in zip(size, image.shape))
    return image if image.shape[:2] == size else image[rows][:, columns]


def is_known(procedural):
    return spp_generators.is_known(procedural) or spp_project.substance_name(procedural) in WEARS


class Shown(spp_generators.Maps):
    """What the generators read, blurred and scaled as TextureCraft does."""

    def blurred(self, x, radius):
        """TextureCraft only averages what the islands cover."""
        if "covered" not in self.kept:
            covered = (self("mesh_uv_mask") > 0.5).astype(np.float32)
            self.kept["covered"] = covered if covered.any() else np.ones_like(covered)
        covered = self.kept["covered"]
        weight = box_blurred(covered, radius, True)
        return np.where(weight > 1e-4, box_blurred(x * covered, radius, True) / np.maximum(weight, 1e-4), x).astype(np.float32)

    def softened(self, x, intensity):
        radius = round(1.13 * intensity * x.shape[1] / 512)
        return self.blurred(x, radius) if radius and x.shape[0] > 1 else x

    def detail(self, source, name):
        _, gain, radius = SCALES[name]
        if radius:
            source = self.blurred(source, max(round(radius * source.shape[1] / 512), 1))
        return unit((source - 0.5) * np.float32(gain) + 0.5)


class Twins:
    """`maps` is a Shown. `image(key, pixels)` gives the name of an image in the project, `anchor(source)` an anchor point as a source."""

    def __init__(self, maps, image, anchor):
        self.maps, self.image, self.anchor = maps, image, anchor

    def of(self, procedural, covers_all):
        """([(name, kind, blend mode, opacity)], the values they give or None), or (None, None) without a generator that is alike."""
        name = spp_project.substance_name(procedural)
        if name in WEARS:
            return [(name, self.wear(name, spp_effects.settings_of(procedural)), "Normal", 1.0)], None
        if name not in spp_generators.GENERATORS:
            return None, None
        compute, p = spp_generators.known_settings(procedural)
        if name == "mg_mask_editor":
            return self.editor(name, p, covers_all)
        if name == "3d_linear_gradient":
            ends = {"start": list(p["point_1_world"]), "end": list(p["point_2_world"]), "balance": p["Position"], "contrast": p["contrast"]}
            kind = self.generator("ThreeDLinearGradient", p["invert"], controls={"linearGradient": ends}, inputs=self.position())
        elif name == "mg_uv_border_distance":
            border = {"distance": p["distance"], "smoothness": p["Intensity"], "balance": p["position"], "contrast": p["contrast"]}
            kind = self.generator("UvBorderDistance", p["invert"], controls={"borderDistance": border})
        elif prefix := {"mg_ambient_occlusion": "ao", "mg_curvature": "curvature", "mg_position": "position"}.get(name):
            return self.section(name, prefix, p)
        else:
            return None, None
        return [(name, kind, "Normal", 1.0)], self.values(lambda: compute(p, self.maps))

    def values(self, compute):
        try:
            return compute()
        except spp_effects.Unsupported:
            return None

    def generator(self, kind, is_inverted=False, **more):
        return {"Generator": {"kind": kind, **BASE, "invert": bool(is_inverted), **more}}

    def position(self):
        """TextureCraft would take the bounds of the mesh, not those of the baked map."""
        name = self.image("position", self.maps("position"))
        return {"Position": {"Image": {"name": name}}} if name else {}

    def section(self, name, prefix, p):
        """A generator of a single mesh map, with its texture."""
        compute = {"ao": spp_generators.occlusion, "curvature": spp_generators.curvature, "position": spp_generators.position, "ws": spp_generators.normals}[prefix]
        # Kept as they are, without what only Painter has: a contrast below 0
        p = {key: max(value, 0.0) if key in (f"{prefix}_contrast", "texture_contrast") else value for key, value in p.items()}
        axes = [
            {"invert": bool(p.get(f"{prefix}_direction_{axis}_invert")), "blend": "add", "weight": float(p.get(f"{prefix}_direction_{axis}_opacity", 0))}
            for axis in ("rightleft", "topbottom", "frontback")
        ]
        for axis, found in zip(("rightleft", "topbottom", "frontback"), axes):
            if found["weight"]:
                found["blend"] = MODES[min(p[f"{prefix}_direction_{axis}_blendmode"], 5)]
        section = {"invert": bool(p[f"{prefix}_invert"]), "blur": p.get(f"{prefix}_blur", 0.0), "balance": 0.5, "contrast": p[f"{prefix}_contrast"]}
        section |= {"brightness": p.get(f"{prefix}_brightness", 0.0), "axes": axes}
        balance = p.get(f"{prefix}_balance", 0.5)
        if prefix == "ao":
            section["balance"] = balance
        elif balance != 0.5:  # the same power of the gray, which grows faster in TextureCraft
            section["balance"] = float(0.5 + np.sign(balance - 0.5) * np.log(1 + 16 * abs(balance - 0.5)) / 6.4378)
        more = {"section": section, "global": {"blur": p["global_blur"] / 16, "balance": p["global_balance"], "contrast": p["global_contrast"]}}
        if prefix == "position":
            more["inputs"] = self.position()
        if prefix == "curvature":
            weights = [0.0] * 7
            for scale, (index, *_) in SCALES.items():
                weights[index] = max(weights[index], p[f"curvature_{scale}"])
            more["detail"] = {"mode": CURVATURES[p["curvature_mode"]], "weights": weights}
        is_known = True
        if p.get("texture_opacity"):
            found = self.texture(p, "texture", "texture")
            is_known = bool(found) and not p["texture_triplanar"]
            if found:
                more["texture"] = found
        if prefix in ("ao", "curvature") and p.get("visibleifMicro", 1):
            found, is_plain = self.details(p)
            is_known &= is_plain
            if found:
                more["micro"] = found

        def shown():
            x = spp_generators.textured(compute(p, self.maps), p, self.maps, "texture", "texture")
            return spp_generators.finished(x, p, self.maps)

        return [(name, self.generator(KINDS[prefix], p["global_invert"], **more), "Normal", 1.0)], self.values(shown) if is_known else None

    def texture(self, p, prefix, source):
        """The texture of a generator. TextureCraft does not halve what it shows small, so the image is halved beforehand."""
        image = self.values(lambda: self.maps(source))
        if image is None or image.shape[0] == 1:
            return None
        for _ in range(0 if p[f"{prefix}_triplanar"] else max(round(np.log2(p[f"{prefix}_scale"])), 0) if p[f"{prefix}_scale"] > 0 else 0):
            image = spp_effects.box_reduced(spp_effects.box_reduced(image, 0, image.shape[0] // 2), 1, image.shape[1] // 2)
        name = self.image(source, image)
        return name and {
            "enabled": True,
            "source": {"Image": {"name": name}},
            "opacity": p[f"{prefix}_opacity"],
            "invert": bool(p["texutre_invert" if prefix == "texture" else "texture2_invert"]),
            "grayscale": GRAYS[p.get(f"{prefix}_grayscale_mode", 2)],
            "blend": MODES[p[f"{prefix}_blendmode"]],
            "scale": p[f"{prefix}_scale"],
            "contrast": p[f"{prefix}_contrast"],
            "brightness": p[f"{prefix}_brightness"],
            "triplanar": bool(p[f"{prefix}_triplanar"]),
            "triplanarContrast": p[f"{prefix}_triplanar_contrast"],
        }

    def details(self, p):
        """(the small details of an anchored height, whether they change nothing)."""
        is_used = p.get("microdetails_height") or p.get("microdetails_normal")
        if not is_used or self.maps.is_plain("micro_normal") and self.maps.is_plain("micro_height"):
            return None, True
        found = {
            "enabled": True,
            "height": bool(p.get("microdetails_height")),
            "normal": bool(p.get("microdetails_normal")),
            "curvatureType": ("Standard", "Sobel", "Smooth")[p.get("microdetails_curvature_type", 1) % 3],
            "curvatureIntensity": p.get("microdetails_curvature_intensity", 1.0),
            "heightIntensity": p.get("microdetails_height_details_intensity", 1.0),
            "aoRadius": p.get("microdetails_ao_radius", 0.3),
            "aoDepth": p.get("microdetails_ao_depth", 0.05),
        }
        for given, key in (("micro_height", "heightSource"), ("micro_normal", "normalSource")):
            if source := self.anchor(given):
                found[key] = source
        return found, False

    def editor(self, name, p, covers_all):
        """Several mesh maps over each other: one generator when it uses a single one, else an effect for each."""
        used = [prefix for prefix in ("thickness", "position", "ws", "curvature", "ao") if p[f"{prefix}_opacity"]]
        is_whole = len(used) == 1 and used[0] in KINDS and p[f"{used[0]}_opacity"] == 1 and p.get(f"{used[0]}_blendmode", 0) in (0, 1, 5, 8)
        if is_whole and not p["texture2_opacity"]:
            return self.section(name, used[0], p)
        used = [prefix for prefix in used if prefix in KINDS]
        if not used:
            return None, None
        if not covers_all:  # a single effect has to blend as the whole: the one that counts most
            return self.section(name, max(used, key=lambda prefix: p[f"{prefix}_opacity"]), p)[0], None
        effects, x, is_known = [], np.float32([[[0]]]), not p["thickness_opacity"]

        def put(label, kind, values, mode, opacity):
            nonlocal x, is_known
            is_known &= values is not None
            effects.append((f"{name} ({label})", kind, BLENDS[mode], float(opacity)))
            if mode in (1, 2, 4):
                effects.append(("Clamp", {"Filter": {"Clamp": {"min": 0.0, "max": 1.0}}}, "Normal", 1.0))
            if is_known:
                x = spp_generators.blend(x, values, mode, opacity)

        alone = {**p, **NEUTRAL, "texture_opacity": 0.0}
        for prefix in used:
            [(_, kind, _, _)], values = self.section(name, prefix, alone)
            put({"ao": "ambient occlusion", "ws": "normals"}.get(prefix, prefix), kind, values, p.get(f"{prefix}_blendmode", 0), p[f"{prefix}_opacity"])
        for prefix, source in (("texture", "texture"), ("texture2", "texture_sec")):
            if p[f"{prefix}_opacity"]:
                whole = {**p, f"{prefix}_opacity": 1.0, f"{prefix}_blendmode": 0}
                values = self.values(lambda: spp_generators.textured(np.float32([[[0]]]), whole, self.maps, prefix, source))
                image = values is not None and self.image(f"{source} of {name}", values)
                if image:
                    place = {"Uv": {"scale": [1.0, 1.0], "rotation": 0.0, "offset": [0.0, 0.0]}}
                    put("texture", {"Fill": {"source": {"Image": {"name": image}}, "projection": place}}, values, p[f"{prefix}_blendmode"], p[f"{prefix}_opacity"])
                else:
                    is_known = False
        if p["global_blur"]:
            radius = round(1.13 * p["global_blur"] * self.maps.size[1] / 512)
            effects.append((f"{name} (blur)", {"Filter": {"Blur": {"radius": radius * 2048 / self.maps.size[1], "wrap": True}}}, "Normal", 1.0))
            x = self.maps.softened(np.broadcast_to(x, (*self.maps.size, 1)), p["global_blur"])
        if p["global_balance"] != 0.5 or p["global_contrast"] or p["global_invert"]:
            middle, half = 1 - p["global_balance"], (1 - p["global_contrast"]) * min(p["global_balance"], 1 - p["global_balance"])
            low, high = float(middle - half), float(max(middle + half, middle - half + 1e-4))
            out = (1.0, 0.0) if p["global_invert"] else (0.0, 1.0)
            levels = {"in_low": low, "in_high": high, "gamma": 1.0, "out_low": out[0], "out_high": out[1]}
            effects.append((f"{name} (levels)", {"Levels": levels}, "Normal", 1.0))
            x = spp_generators.inverted(scan(x, p["global_balance"], p["global_contrast"]), p["global_invert"])
        return effects, x if is_known else None

    def wear(self, name, p):
        """The generators with a grunge: the same settings over another grunge."""
        given = {key.lower(): value for key, value in p.items()}
        wear = {key: next((type(default)(given[name]) for name in names if name in given), default) for key, (names, default) in WEAR.items()}
        wear["grungeScale"] = min(max(wear["grungeScale"], 1.0), 16.0)
        wear["customGrunge"] = False  # it would need its image
        return self.generator(WEARS[name], given.get("invert") or given.get("global_invert"), wear=wear)
