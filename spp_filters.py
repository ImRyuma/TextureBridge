"""The filters of TextureCraft that carry the settings of Painter's, measured with texturecraft-cli 0.7.4."""


def noise_of(p):
    mode = ("defaultNoise", "previousInput", "customNoise")[p["source_type"]]
    return {"mode": mode, "balance": p["noise_level"], "blur": p["noise_blur"], "contrast": p["noise_contrast"], "tiling": p["noise_scale"]}


def strength_of(p):
    """The intensity of a warp once divided; older versions of the filters kept the power of ten of the divider."""
    divider = p["intensity_divider"]
    return p["intensity"] / (divider if "warp_type" not in p and divider in (1, 10, 100, 1000) else 10**divider)


def exact(name, p):
    """The filter that gives the same grays (within 0.01/255), or None; `p` is what spp_effects computed the same filter with."""
    if name == "invert":
        return {"Filter": "Invert" if p["invert"] else "Empty"}
    if name == "clamp" and p["min"] <= p["max"]:
        return {"Filter": {"Clamp": {"min": p["min"], "max": p["max"]}}}
    # Painter limits the black and the white the luminosity moves, then puts the grays between them
    if name == "contrast_luminosity" and p["Contrast"] <= 0.5 and abs(p["Luminosity"]) <= max(-p["Contrast"] / 2, 0):
        return {"Filter": {"ContrastLuminosity": {"contrast": min(p["Contrast"], 0) or p["Contrast"] / (1 - p["Contrast"]), "luminosity": p["Luminosity"]}}}
    if name == "histogram_scan":
        position = p["Position"] if p["Invert_Position"] else 1 - p["Position"]
        contrast = 1 - (1 - p["Contrast"]) * 2 * min(position, 1 - position)
        if contrast < 0.99:  # else a cut, whose edge falls elsewhere
            return {"Filter": {"HistogramScan": {"position": position, "contrast": contrast}}}
    return None


# Those that only look alike: the settings mean the same, scaled to give the nearest result
CLOSE = {
    # 0.4/255 off on average, up to 11 where details are
    "sharpen": lambda p: {"Sharpen": {"amount": 2 * p["intensity"]}},
    "highpass": lambda p: {"HighPass": {"radius": 4 * p["Radius"]}},  # 2/255
    "blur_directional": lambda p: {"DirectionalBlur": {"radius": 8 * p["intensity"], "angle": -360 * p["mblurangle"]}},  # 1/255
    # Its rounded corners are drawn another way: 1 to 4/255
    "bevel": lambda p: {
        "DistanceBevel": {
            "distance": p["distance"] / 10,
            "smoothing": p["smoothing"],
            "wrap": bool(p["uv_tiling"]),
            "corner": "angular" if p["bevel_mode"] == 1 else "round",
            "blur": "uniform" if p["non_uniform_blur"] else "nonUniform",
        }
    },
    "mask_outline": lambda p: {
        "MaskOutline": {
            "width": max(p["width"], 0) ** 1.5 / 3,
            "blur": p["blur"],
            "curve": p["curve"],
            "threshold": p["input_threshold"],
            "fromBlack": True,
            "position": {1: "outside", 2: "inside"}.get(p["mask_position"], "both"),
        }
    },
    "warp": lambda p: {
        "SourceWarp": {
            "mode": {2: "directional", 3: "multiDirectional"}.get(p["warp_mode"] if "warp_mode" in p else p["warp_type"] + 1, "warp"),
            "intensity": min(0.3 * strength_of(p), 1),  # moves as far, by another noise
            "divider": 1,
            "angle": p["warpangle"] * 360,
            "directions": p.get("directions", 4),
            "blending": {1: "average", 2: "max", 3: "min"}.get(p.get("blending_mode", 1), "chain"),
            "seed": 0,
            "source": noise_of(p),
        }
    },
    "blur_slope": lambda p: {
        "SourceSlopeBlur": {
            "blending": {2: "min", 3: "max"}.get(p["mode_blend"], "blur"),
            "divider": 1,
            "intensity": min(0.06 * strength_of(p), 1),
            "quality": p["quality"],
            "seed": 0,
            "source": noise_of(p),
        }
    },
}


def close(name, p):
    """The filter with the nearest settings, to keep hidden beside the pixels of Painter's, or None."""
    try:
        return {"Filter": CLOSE[name](p)}
    except LookupError:  # another filter, or an older version of it
        return None
