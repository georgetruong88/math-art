"""Color palettes: map a normalized scalar field to an RGB image."""

import numpy as np

PALETTE_NAMES = ["inferno", "ocean", "neon", "sunset", "forest", "mono"]

# Each palette is a list of (stop, r, g, b) control points in [0, 1] / [0, 255],
# linearly interpolated between neighbors. "neon" is generated from sine
# waves instead since a smooth cyclic gradient looks better for it.
_GRADIENTS = {
    "inferno": [
        (0.00, 0, 0, 4),
        (0.25, 87, 16, 110),
        (0.50, 188, 55, 84),
        (0.75, 249, 142, 8),
        (1.00, 252, 255, 164),
    ],
    "ocean": [
        (0.00, 2, 4, 20),
        (0.35, 8, 51, 92),
        (0.65, 20, 130, 170),
        (0.85, 130, 220, 220),
        (1.00, 235, 255, 250),
    ],
    "sunset": [
        (0.00, 15, 5, 40),
        (0.30, 100, 20, 90),
        (0.55, 210, 60, 90),
        (0.80, 250, 150, 70),
        (1.00, 255, 230, 160),
    ],
    "forest": [
        (0.00, 4, 15, 10),
        (0.30, 10, 60, 35),
        (0.60, 60, 130, 40),
        (0.85, 170, 200, 60),
        (1.00, 245, 250, 200),
    ],
    "mono": [
        (0.00, 5, 5, 8),
        (1.00, 250, 250, 250),
    ],
}


def _gradient_lookup(name, t):
    stops = _GRADIENTS[name]
    t = np.clip(t, 0.0, 1.0)
    r = np.zeros_like(t)
    g = np.zeros_like(t)
    b = np.zeros_like(t)
    for (t0, r0, g0, b0), (t1, r1, g1, b1) in zip(stops[:-1], stops[1:]):
        span = max(t1 - t0, 1e-9)
        seg = (t >= t0) & (t <= t1)
        frac = np.clip((t[seg] - t0) / span, 0.0, 1.0)
        r[seg] = r0 + (r1 - r0) * frac
        g[seg] = g0 + (g1 - g0) * frac
        b[seg] = b0 + (b1 - b0) * frac
    return r, g, b


def _neon(t):
    r = 128 + 127 * np.sin(2 * np.pi * (t + 0.00))
    g = 128 + 127 * np.sin(2 * np.pi * (t + 0.33))
    b = 128 + 127 * np.sin(2 * np.pi * (t + 0.66))
    return r, g, b


def apply_palette(name, values, phase=0.0):
    """values: array in [0, 1] (any shape). Returns a uint8 array with an
    extra trailing channel axis of size 3. `phase` cyclically shifts the
    gradient for smooth color-cycling animation."""
    t = (np.asarray(values, dtype=float) + phase) % 1.0
    if name == "neon":
        r, g, b = _neon(t)
    else:
        r, g, b = _gradient_lookup(name, t)
    rgb = np.stack([r, g, b], axis=-1)
    return np.clip(rgb, 0, 255).astype(np.uint8)
