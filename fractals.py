"""Escape-time fractals: Mandelbrot, Julia, and a custom z-formula mode."""

import numpy as np

import safe_eval

PRESET_ORDER = ["mandelbrot", "julia"]

MANDELBROT_DEFAULT = {"zoom_log": 0.0, "center_x": -0.5, "center_y": 0.0, "power": 2.0, "max_iter": 120.0}
JULIA_DEFAULT = {
    "zoom_log": 0.0,
    "center_x": 0.0,
    "center_y": 0.0,
    "power": 2.0,
    "max_iter": 120.0,
    "c_re": -0.7,
    "c_im": 0.27015,
}
CUSTOM_DEFAULT = {
    "zoom_log": 0.0,
    "center_x": 0.0,
    "center_y": 0.0,
    "max_iter": 80.0,
    "c_re": -0.7,
    "c_im": 0.27015,
}

PARAM_ORDER_MANDELBROT = ["zoom_log", "center_x", "center_y", "power", "max_iter"]
PARAM_ORDER_JULIA = ["zoom_log", "center_x", "center_y", "power", "max_iter", "c_re", "c_im"]
PARAM_ORDER_CUSTOM = ["zoom_log", "center_x", "center_y", "max_iter", "c_re", "c_im"]

PARAM_STEP = {
    "zoom_log": 0.25,
    "center_x": 0.05,
    "center_y": 0.05,
    "power": 1.0,
    "max_iter": 10.0,
    "c_re": 0.01,
    "c_im": 0.01,
}
PARAM_RANGE = {
    "zoom_log": (-4.0, 40.0),
    "center_x": (-4.0, 4.0),
    "center_y": (-4.0, 4.0),
    "power": (2.0, 8.0),
    "max_iter": (20.0, 500.0),
    "c_re": (-2.0, 2.0),
    "c_im": (-2.0, 2.0),
}

# Narrower bounds used by "randomize" so a random roll is likely to land
# somewhere with visible structure, rather than deep in a flat region.
RANDOMIZE_RANGE = {
    "zoom_log": (-1.0, 6.0),
    "center_x": (-1.4, 1.0),
    "center_y": (-1.2, 1.2),
    "power": (2.0, 5.0),
    "max_iter": (60.0, 200.0),
    "c_re": (-1.0, 1.0),
    "c_im": (-1.0, 1.0),
}


def _grid(width, height, center_x, center_y, zoom_log):
    zoom = 2.0**zoom_log
    span_x = 3.0 / zoom
    span_y = span_x * height / width
    xs = np.linspace(center_x - span_x / 2, center_x + span_x / 2, width)
    ys = np.linspace(center_y - span_y / 2, center_y + span_y / 2, height)
    xg, yg = np.meshgrid(xs, ys)
    return xg + 1j * yg


def _escape_time(z0, c, max_iter, power=2):
    z = z0.copy()
    iter_count = np.zeros(z.shape, dtype=float)
    mask = np.ones(z.shape, dtype=bool)
    # z*z is ~2x faster than z**2.0 in numpy (integer-power squaring vs a
    # general complex pow through exp/log), and power==2 is the overwhelmingly
    # common case (classic Mandelbrot/Julia), so it's worth special-casing.
    use_square = power == 2
    for i in range(int(max_iter)):
        zm = z[mask]
        cm = c[mask] if isinstance(c, np.ndarray) else c
        with np.errstate(over="ignore", invalid="ignore"):
            zm = (zm * zm if use_square else zm**power) + cm
            escaped = np.abs(zm) > 4.0
        z[mask] = zm
        full_escaped = np.zeros(z.shape, dtype=bool)
        full_escaped[mask] = escaped
        iter_count[full_escaped] = i + 1
        mask &= ~full_escaped
        if not mask.any():
            break
    iter_count[mask] = max_iter
    return iter_count / max(max_iter, 1)


def render_mandelbrot(width, height, params):
    c = _grid(width, height, params["center_x"], params["center_y"], params["zoom_log"])
    z0 = np.zeros_like(c)
    return _escape_time(z0, c, params["max_iter"], params["power"])


def render_julia(width, height, params):
    z0 = _grid(width, height, params["center_x"], params["center_y"], params["zoom_log"])
    c = complex(params["c_re"], params["c_im"])
    return _escape_time(z0, c, params["max_iter"], params["power"])


def render_custom(width, height, z_expr, params):
    """Custom escape-time formula in terms of z and c. z starts at each
    pixel's grid coordinate (Julia-style); c is a tunable complex constant."""
    z0 = _grid(width, height, params["center_x"], params["center_y"], params["zoom_log"])
    c_val = complex(params["c_re"], params["c_im"])
    fn = safe_eval.compile_expr(z_expr, ("z", "c"))
    max_iter = int(params["max_iter"])

    z = z0.copy()
    iter_count = np.zeros(z.shape, dtype=float)
    mask = np.ones(z.shape, dtype=bool)
    for i in range(max_iter):
        zm = z[mask]  # single read of the still-active subset
        with np.errstate(over="ignore", invalid="ignore"):
            zm = fn(z=zm, c=c_val)
            escaped = ~np.isfinite(zm.real) | ~np.isfinite(zm.imag) | (np.abs(zm) > 4.0)
        z[mask] = zm  # single write back
        full_escaped = np.zeros(z.shape, dtype=bool)
        full_escaped[mask] = escaped
        iter_count[full_escaped] = i + 1
        mask &= ~full_escaped
        if not mask.any():
            break
    iter_count[mask] = max_iter
    return iter_count / max(max_iter, 1)
