"""Hand-engineered "identity function" presets: pictures built from scratch
as a nested sum of gated ellipse terms (see gates.py), in the same spirit as
Yeganeh's own constructions - e.g. his peacock sums over feather index u and
ring index r; these sum over petal/feather index i (and a ring index for
eyefan) to place and color each term analytically. The loop is the honest
equivalent of his "for u=1..5, r=1..20" - one general pattern applied N
times, not N hand-typed unique equations.
"""

import numpy as np

PRESET_ORDER = ["sunflower", "starburst", "eyefan"]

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
    "eyefan": {
        "label": "Eye Fan (peacock-lite)",
        "params": {"feathers": 14.0, "spread_deg": 200.0, "feather_len": 0.42,
                   "eye_size": 0.08, "eye_ring": 0.55},
        "param_order": ["feathers", "spread_deg", "feather_len", "eye_size", "eye_ring"],
        "param_step": {"feathers": 1.0, "spread_deg": 5.0, "feather_len": 0.01,
                        "eye_size": 0.003, "eye_ring": 0.02},
        "param_range": {
            "feathers": (3.0, 40.0),
            "spread_deg": (30.0, 340.0),
            "feather_len": (0.1, 0.48),
            "eye_size": (0.02, 0.15),
            "eye_ring": (0.2, 0.9),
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

    if name == "eyefan":
        n = max(int(params["feathers"]), 1)
        spread = np.radians(params["spread_deg"])
        flen, eye_size, eye_ring = params["feather_len"], params["eye_size"], params["eye_ring"]
        terms = []
        base_angle = -np.pi / 2 - spread / 2
        for u in range(n):
            angle = base_angle + (spread * u / max(n - 1, 1)) + 0.03 * T
            stem_r = flen / 2
            cx_stem = 0.5 + stem_r * np.cos(angle)
            cy_stem = 0.72 + stem_r * np.sin(angle) * 0.8
            terms.append((cx_stem, cy_stem, flen / 2, eye_size * 0.3, angle, (0.10, 0.35, 0.32)))
            eye_cx = 0.5 + flen * 0.9 * np.cos(angle)
            eye_cy = 0.72 + flen * 0.9 * np.sin(angle) * 0.8
            for scale, color in [
                (1.3, (0.62, 0.47, 0.09)),   # bronze outer ring
                (eye_ring, (0.06, 0.10, 0.06)),  # dark ring
                (eye_ring * 0.45, (0.10, 0.55, 0.65)),  # bright center
            ]:
                terms.append((eye_cx, eye_cy, eye_size * scale, eye_size * scale, 0.0, color))
        terms.append((0.5, 0.85, 0.08, 0.16, 0.0, (0.05, 0.05, 0.7)))
        return terms

    raise AssertionError(name)


def formula_text(name, params):
    n_map = {"sunflower": "petals", "starburst": "spikes", "eyefan": "feathers"}
    count_param = n_map[name]
    return (
        f"{PRESETS[name]['label']}: for i = 1..{int(params[count_param])}, place one gated "
        f"ellipse term per index (angle = 2*pi*i/N), each an explicit "
        f"gate(x,y; center_i, axes_i, rotation_i) term; color(x,y) = weighted "
        f"blend of all terms (see gates.formula_text for the exact per-term formula)."
    )
