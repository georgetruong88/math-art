"""Building blocks for "identity function" art: pictures defined by summing
soft indicator ("gate") functions, in the spirit of Hamid Naderi Yeganeh's
hand-derived formulas (e.g. his peacock, where nested sums of sharp
sigmoid-like terms carve out feathers, eyes, and rings). A gate is a smooth
approximation of a 0/1 region membership test; summing weighted gates and
normalizing gives a soft painter's blend that is still one continuous,
differentiable, closed-form function of (x, y).
"""

import numpy as np


def gate(value, steepness=200.0):
    """Soft Heaviside step: ~0 where value < 0, ~1 where value > 0."""
    with np.errstate(over="ignore"):
        return 1.0 / (1.0 + np.exp(-steepness * value))


def ellipse_gate(x, y, cx, cy, rx, ry, theta=0.0, steepness=40.0):
    """~1 inside the ellipse centered at (cx,cy) with semi-axes (rx,ry)
    rotated by theta, ~0 outside, with a smooth transition band."""
    dx, dy = x - cx, y - cy
    c, s = np.cos(theta), np.sin(theta)
    xr = dx * c + dy * s
    yr = -dx * s + dy * c
    dist = (xr / max(rx, 1e-6)) ** 2 + (yr / max(ry, 1e-6)) ** 2
    return gate(1.0 - dist, steepness)


def leaf_gate(x, y, cx, cy, angle, length, width, curve=0.0, steepness=60.0):
    """~1 inside a curved, tapered leaf/feather shape: rooted at (cx,cy),
    pointing along `angle`, `length` long, up to `width` wide at its
    widest (tapering to a point at both the root and the tip), bent by
    `curve` (fraction of length the tip deflects sideways)."""
    dx, dy = x - cx, y - cy
    c, s = np.cos(angle), np.sin(angle)
    u = dx * c + dy * s          # distance along the feather's spine
    v = -dx * s + dy * c          # perpendicular offset from the spine
    length = max(length, 1e-6)
    t = np.clip(u / length, 0.0, 1.0)
    v_shift = v - curve * t * t * length  # spine bends away quadratically
    profile = np.clip(np.sin(np.pi * t), 0.0, 1.0) ** 0.6  # taper: 0 at both ends
    half_width = 0.5 * width * profile + 1e-6
    in_length = gate(u * (120.0 / length)) * gate((length - u) * (120.0 / length))
    dist = np.abs(v_shift) / half_width
    return in_length * gate(1.0 - dist, steepness)


def render_blend(terms, xg, yg, background=(0.05, 0.05, 0.08)):
    """terms: list of (cx, cy, rx, ry, theta, (r, g, b)). Returns an RGB
    array shaped like xg/yg, blending overlapping terms by their gate
    strength (a soft "whichever region you're most inside of" blend)."""
    return render_mixed_blend(terms, [], xg, yg, background)


def render_mixed_blend(ellipse_terms, leaf_terms, xg, yg, background=(0.05, 0.05, 0.08)):
    """Like render_blend, but blends ellipse terms (cx,cy,rx,ry,theta,color)
    and leaf terms (cx,cy,angle,length,width,curve,color) together."""
    total_w = np.full(xg.shape, 1e-3, dtype=float)
    accum = np.zeros(xg.shape + (3,), dtype=float)
    bg = np.asarray(background, dtype=float)
    accum += bg * total_w[..., None]
    for cx, cy, rx, ry, theta, color in ellipse_terms:
        w = ellipse_gate(xg, yg, cx, cy, rx, ry, theta)
        accum += w[..., None] * np.asarray(color, dtype=float)[None, None, :]
        total_w += w
    for cx, cy, angle, length, width, curve, color in leaf_terms:
        w = leaf_gate(xg, yg, cx, cy, angle, length, width, curve)
        accum += w[..., None] * np.asarray(color, dtype=float)[None, None, :]
        total_w += w
    return np.clip(accum / total_w[..., None], 0.0, 1.0)


def formula_text(terms, top_n=10):
    lines = [
        "color(x,y) = ( bg*eps + sum_k gate_k(x,y)*color_k ) / ( eps + sum_k gate_k(x,y) )",
        "gate_k(x,y) = sigmoid(40 * (1 - ((x-cx_k)cos(t_k)+(y-cy_k)sin(t_k))^2/rx_k^2"
        " - (-(x-cx_k)sin(t_k)+(y-cy_k)cos(t_k))^2/ry_k^2))",
        f"{len(terms)} terms; strongest {min(top_n, len(terms))} by size:",
    ]
    ranked = sorted(terms, key=lambda t: t[2] * t[3], reverse=True)[:top_n]
    for cx, cy, rx, ry, theta, color in ranked:
        r, g, b = (int(c * 255) for c in color)
        lines.append(
            f"    center=({cx:.3f},{cy:.3f}) axes=({rx:.3f},{ry:.3f}) "
            f"rot={theta:.3f} rgb=({r},{g},{b})"
        )
    if len(terms) > top_n:
        lines.append(f"    ... + {len(terms) - top_n} more terms")
    return "\n".join(lines)


def formula_text_mixed(ellipse_terms, leaf_terms, top_n=6):
    lines = [
        "color(x,y) = ( bg*eps + sum_k gate_k(x,y)*color_k ) / ( eps + sum_k gate_k(x,y) )",
        f"{len(ellipse_terms)} ellipse-gate terms (eyes, body) + "
        f"{len(leaf_terms)} leaf-gate terms (feathers):",
        "ellipse_gate(x,y) = sigmoid(40*(1 - u^2/rx^2 - v^2/ry^2))  [u,v = (x,y) in the",
        "  ellipse's rotated frame]",
        "leaf_gate(x,y) = taper(u/L)*sigmoid(60*(1 - |v - curve*(u/L)^2*L| / halfwidth(u)))",
        "  [u,v = (x,y) in the feather's rotated frame, u in [0,L] along its spine]",
    ]
    strongest_leaf = sorted(leaf_terms, key=lambda t: t[3] * t[4], reverse=True)[:top_n]
    for cx, cy, angle, length, width, curve, color in strongest_leaf:
        r, g, b = (int(c * 255) for c in color)
        lines.append(
            f"    feather root=({cx:.3f},{cy:.3f}) angle={angle:.3f} "
            f"len={length:.3f} width={width:.3f} curve={curve:.3f} rgb=({r},{g},{b})"
        )
    if len(leaf_terms) > top_n:
        lines.append(f"    ... + {len(leaf_terms) - top_n} more feathers")
    return "\n".join(lines)
