"""Hand-engineered "identity function" presets: pictures built from scratch
as a nested sum of gated shape terms (see gates.py), in the same spirit as
Yeganeh's own constructions - e.g. his peacock sums over feather index u and
ring index r; these sum over petal/feather index i (and a ring index for
peacock's eyes) to place and color each term analytically. The loop is the
honest equivalent of his "for u=1..5, r=1..20" - one general pattern applied
N times, not N hand-typed unique equations.
"""

import numpy as np

PRESET_ORDER = ["sunflower", "starburst", "peacock"]

PRESETS = {
    "sunflower": {
        "label": "Sunflower",
        "params": {"petals": 16.0, "petal_len": 0.36, "petal_width": 0.09, "center_r": 0.14},
        "param_order": ["petals", "petal_len", "petal_width", "center_r"],
        "param_step": {"petals": 1.0, "petal_len": 0.01, "petal_width": 0.005, "center_r": 0.005},
        "param_range": {
            "petals": (3.0, 48.0),
            "petal_len": (0.08, 0.48),
            "petal_width": (0.015, 0.2),
            "center_r": (0.03, 0.3),
        },
    },
    "starburst": {
        "label": "Starburst",
        "params": {"spikes": 12.0, "len_a": 0.42, "len_b": 0.22, "width": 0.05},
        "param_order": ["spikes", "len_a", "len_b", "width"],
        "param_step": {"spikes": 1.0, "len_a": 0.01, "len_b": 0.01, "width": 0.004},
        "param_range": {
            "spikes": (3.0, 60.0),
            "len_a": (0.1, 0.49),
            "len_b": (0.05, 0.45),
            "width": (0.01, 0.15),
        },
    },
    "peacock": {
        "label": "Peacock",
        "params": {"feathers": 16.0, "spread_deg": 210.0, "feather_len": 0.40,
                   "eye_size": 0.05, "curve": 0.35},
        "param_order": ["feathers", "spread_deg", "feather_len", "eye_size", "curve"],
        "param_step": {"feathers": 1.0, "spread_deg": 5.0, "feather_len": 0.01,
                        "eye_size": 0.003, "curve": 0.02},
        "param_range": {
            "feathers": (5.0, 36.0),
            "spread_deg": (60.0, 320.0),
            "feather_len": (0.15, 0.48),
            "eye_size": (0.02, 0.10),
            "curve": (0.0, 0.7),
        },
    },
}


def _hue(t, s=0.75, v=0.95):
    """Cheap HSV->RGB for a hue fraction t in [0,1]."""
    i = int(t * 6) % 6
    f = (t * 6) - int(t * 6)
    p, q, r = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    return [(v, r, p), (q, v, p), (p, v, r), (p, q, v), (r, p, v), (v, p, q)][i]


def build_terms(name, params, T=0.0):
    """Returns a term list of (cx, cy, rx, ry, theta, (r,g,b)) in [0,1]^2,
    centered at (0.5, 0.5) - the same shape gates.render_blend expects."""
    if name == "sunflower":
        n = max(int(params["petals"]), 1)
        plen, pwid, center_r = params["petal_len"], params["petal_width"], params["center_r"]
        terms = []
        for i in range(n):
            angle = 2 * np.pi * i / n + 0.05 * T
            cx = 0.5 + (center_r + plen / 2) * np.cos(angle)
            cy = 0.5 + (center_r + plen / 2) * np.sin(angle)
            color = _hue(0.11 + 0.02 * np.sin(i))
            terms.append((cx, cy, plen / 2, pwid / 2, angle, color))
        terms.append((0.5, 0.5, center_r, center_r, 0.0, (0.25, 0.16, 0.05)))
        return terms

    if name == "starburst":
        n = max(int(params["spikes"]), 1)
        len_a, len_b, width = params["len_a"], params["len_b"], params["width"]
        terms = []
        for i in range(n):
            angle = 2 * np.pi * i / n + 0.08 * T
            spike_len = len_a if i % 2 == 0 else len_b
            cx = 0.5 + (spike_len / 2) * np.cos(angle)
            cy = 0.5 + (spike_len / 2) * np.sin(angle)
            color = _hue(i / n)
            terms.append((cx, cy, spike_len / 2, width / 2, angle, color))
        return terms

    if name == "peacock":
        return _build_peacock(params, T)

    raise AssertionError(name)


def _build_peacock(params, T=0.0):
    """Returns {"ellipse": [...], "leaf": [...]} - a mixed-shape term set for
    gates.render_mixed_blend, not the flat ellipse-only list the other
    presets use. Structure: long bronze feathers (curved leaf shapes) each
    with a 3-ring eye near the tip, shorter teal covert feathers layered in
    front near the base, and a vase-shaped body built from stacked ellipses
    (narrow at the top near the head, widening toward the base)."""
    n = max(int(params["feathers"]), 1)
    spread = np.radians(params["spread_deg"])
    flen = params["feather_len"]
    eye_size = params["eye_size"]
    curve = params["curve"]

    origin_x, origin_y = 0.5, 0.70
    base_angle = -np.pi / 2 - spread / 2

    leaf_terms = []
    ellipse_terms = []

    # Angular gap between adjacent feather centerlines at the tip radius -
    # width is capped well below that so neighboring feathers show a visible
    # gap instead of fusing into one solid fan.
    tip_gap = flen * (spread / max(n - 1, 1))
    width = min(eye_size * 1.7, tip_gap * 0.55)

    for u in range(n):
        angle = base_angle + spread * u / max(n - 1, 1) + 0.03 * T
        length = flen * (0.94 + 0.06 * np.cos(3 * u))
        leaf_terms.append((origin_x, origin_y, angle, length, width, curve, (0.55, 0.42, 0.12)))

        # eye position: follow the same quadratic bend as the feather's spine
        tip_u = length * 0.92
        bend_v = -curve * (tip_u / max(length, 1e-6)) ** 2 * length
        c, s = np.cos(angle), np.sin(angle)
        eye_cx = origin_x + tip_u * c - bend_v * s
        eye_cy = origin_y + tip_u * s + bend_v * c
        for scale, color in [
            (1.3, (0.62, 0.47, 0.10)),        # bronze outer ring
            (0.75, (0.06, 0.09, 0.06)),        # dark ring
            (0.35, (0.10, 0.55, 0.65)),        # bright center
        ]:
            ellipse_terms.append((eye_cx, eye_cy, eye_size * scale, eye_size * scale, 0.0, color))

    covert_n = max(n - 4, 3)
    covert_spread = spread * 0.55
    covert_base = -np.pi / 2 - covert_spread / 2
    covert_width = min(eye_size * 2.2, (flen * 0.5 * (covert_spread / max(covert_n - 1, 1))) * 0.6)
    for u in range(covert_n):
        angle = covert_base + covert_spread * u / max(covert_n - 1, 1) + 0.03 * T
        leaf_terms.append(
            (origin_x, origin_y + 0.01, angle, flen * 0.48, covert_width,
             curve * 0.5, (0.07, 0.32, 0.30))
        )

    # Vase-shaped body: many closely-spaced, tall (large ry) ellipses so
    # consecutive stops overlap heavily and blend into a smooth taper
    # instead of showing as a stack of distinct rings.
    body_top, body_bottom = 0.60, 0.95
    body_widths_at = [(0.0, 0.015), (0.25, 0.035), (0.55, 0.075), (0.8, 0.09), (1.0, 0.07)]
    n_body = 24
    for i in range(n_body):
        t = i / (n_body - 1)
        y = body_top + t * (body_bottom - body_top)
        rx = np.interp(t, [p[0] for p in body_widths_at], [p[1] for p in body_widths_at])
        ry = (body_bottom - body_top) / (n_body - 1) * 2.2
        ellipse_terms.append((0.5, y, rx, ry, 0.0, (0.05, 0.05, 0.75)))

    return {"ellipse": ellipse_terms, "leaf": leaf_terms}


def formula_text(name, params):
    if name == "peacock":
        n = int(params["feathers"])
        return (
            f"Peacock: for u = 1..{n}, one curved leaf-gate term places a feather "
            f"(root, angle=spread*u/N, length, width, curve), plus 3 concentric "
            f"ellipse-gate terms placing its eye; a second index places shorter "
            f"covert feathers over the base; a fixed sequence of stacked ellipse-gate "
            f"terms builds the vase-shaped body. color(x,y) = weighted blend of all "
            f"terms (see gates.formula_text_mixed for the exact per-term formula)."
        )
    n_map = {"sunflower": "petals", "starburst": "spikes"}
    count_param = n_map[name]
    return (
        f"{PRESETS[name]['label']}: for i = 1..{int(params[count_param])}, place one gated "
        f"ellipse term per index (angle = 2*pi*i/N), each an explicit "
        f"gate(x,y; center_i, axes_i, rotation_i) term; color(x,y) = weighted "
        f"blend of all terms (see gates.formula_text for the exact per-term formula)."
    )
