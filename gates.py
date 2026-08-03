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


def render_blend(terms, xg, yg, background=(0.05, 0.05, 0.08)):
    """terms: list of (cx, cy, rx, ry, theta, (r, g, b)). Returns an RGB
    array shaped like xg/yg, blending overlapping terms by their gate
    strength (a soft "whichever region you're most inside of" blend)."""
    total_w = np.full(xg.shape, 1e-3, dtype=float)
    accum = np.zeros(xg.shape + (3,), dtype=float)
    bg = np.asarray(background, dtype=float)
    accum += bg * total_w[..., None]
    for cx, cy, rx, ry, theta, color in terms:
        w = ellipse_gate(xg, yg, cx, cy, rx, ry, theta)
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
