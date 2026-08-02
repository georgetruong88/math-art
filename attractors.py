"""Chaotic point-cloud attractors: fixed formulas plus a custom 2D map."""

import numpy as np

import safe_eval

DEFAULT_N_POINTS = 40000
HQ_N_POINTS = 200000
TRANSIENT = 20

PRESETS = {
    "clifford": {
        "label": "Clifford Attractor",
        "x_expr": "sin(a*y) + c*cos(a*x)",
        "y_expr": "sin(b*x) + d*cos(b*y)",
        "params": {"a": -1.4, "b": 1.6, "c": 1.0, "d": 0.7},
        "param_order": ["a", "b", "c", "d"],
        "param_step": {"a": 0.05, "b": 0.05, "c": 0.05, "d": 0.05},
        "param_range": {
            "a": (-3.0, 3.0),
            "b": (-3.0, 3.0),
            "c": (-3.0, 3.0),
            "d": (-3.0, 3.0),
        },
        "animate": lambda p, T: {**p, "c": p["c"] + 0.15 * np.sin(0.1 * T)},
    },
    "dejong": {
        "label": "Peter de Jong Attractor",
        "x_expr": "sin(a*y) - cos(b*x)",
        "y_expr": "sin(c*x) - cos(d*y)",
        "params": {"a": 1.4, "b": -2.3, "c": 2.4, "d": -2.1},
        "param_order": ["a", "b", "c", "d"],
        "param_step": {"a": 0.05, "b": 0.05, "c": 0.05, "d": 0.05},
        "param_range": {
            "a": (-3.0, 3.0),
            "b": (-3.0, 3.0),
            "c": (-3.0, 3.0),
            "d": (-3.0, 3.0),
        },
        "animate": lambda p, T: {**p, "a": p["a"] + 0.15 * np.sin(0.12 * T)},
    },
}

PRESET_ORDER = ["clifford", "dejong", "lorenz"]

LORENZ_DEFAULT = {"sigma": 10.0, "rho": 28.0, "beta": 8.0 / 3.0, "dt": 0.008}
LORENZ_PARAM_ORDER = ["sigma", "rho", "beta", "dt"]
LORENZ_PARAM_STEP = {"sigma": 0.5, "rho": 0.5, "beta": 0.05, "dt": 0.001}
LORENZ_PARAM_RANGE = {
    "sigma": (0.5, 30.0),
    "rho": (0.5, 60.0),
    "beta": (0.2, 6.0),
    "dt": (0.001, 0.02),
}


def render_map(x_expr, y_expr, params, n_points=DEFAULT_N_POINTS, x0=0.1, y0=0.1):
    """Iterate x' = f(x, y), y' = g(x, y). Returns (x, y) arrays with the
    initial transient trimmed off."""
    var_names = ("x", "y") + tuple(params.keys())
    fn_x = safe_eval.compile_scalar_expr(x_expr, var_names)
    fn_y = safe_eval.compile_scalar_expr(y_expr, var_names)

    xs = np.empty(n_points)
    ys = np.empty(n_points)
    cx, cy = x0, y0
    for idx in range(n_points):
        try:
            nx = float(fn_x(x=cx, y=cy, **params))
            ny = float(fn_y(x=cx, y=cy, **params))
        except OverflowError:
            nx, ny = np.inf, np.inf
        xs[idx] = nx
        ys[idx] = ny
        cx, cy = nx, ny
        if not (np.isfinite(cx) and np.isfinite(cy)):
            cx, cy = x0, y0

    return xs[TRANSIENT:], ys[TRANSIENT:]


def render_preset(name, params, n_points=DEFAULT_N_POINTS, T=0.0, animate=False):
    preset = PRESETS[name]
    active_params = preset["animate"](params, T) if animate else params
    return render_map(preset["x_expr"], preset["y_expr"], active_params, n_points)


def render_lorenz(params, n_points=DEFAULT_N_POINTS):
    """Euler-integrate the Lorenz system and project (x, z) to 2D."""
    sigma, rho, beta, dt = (params["sigma"], params["rho"], params["beta"], params["dt"])
    xs = np.empty(n_points)
    zs = np.empty(n_points)
    x, y, z = 0.1, 0.0, 0.0
    for idx in range(n_points):
        dx = sigma * (y - x) * dt
        dy = (x * (rho - z) - y) * dt
        dz = (x * y - beta * z) * dt
        x, y, z = x + dx, y + dy, z + dz
        xs[idx] = x
        zs[idx] = z
    return xs[TRANSIENT:], zs[TRANSIENT:]
