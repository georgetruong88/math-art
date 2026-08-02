"""Parametric curve presets and custom x(t)/y(t) rendering."""

import numpy as np

import safe_eval

DEFAULT_N_POINTS = 6000

# Each preset is a small "formula family": x(t)/y(t) expressions written in
# terms of t, T (animation clock) and the preset's own named params, plus
# metadata the UI needs to expose sliders and an optional idle wobble.
PRESETS = {
    "lissajous": {
        "label": "Lissajous",
        "x": "scale*sin(a*t + delta)",
        "y": "scale*cos(b*t)",
        "t_range": (0.0, 2 * np.pi),
        "params": {"a": 3.0, "b": 2.0, "delta": np.pi / 2, "scale": 1.0},
        "param_order": ["a", "b", "delta", "scale"],
        "param_step": {"a": 0.1, "b": 0.1, "delta": 0.05, "scale": 0.05},
        "param_range": {
            "a": (0.5, 12.0),
            "b": (0.5, 12.0),
            "delta": (0.0, 2 * np.pi),
            "scale": (0.2, 1.0),
        },
        "animate": lambda p, T: {**p, "delta": p["delta"] + 0.3 * np.sin(0.25 * T)},
    },
    "rose": {
        "label": "Rose Curve",
        "x": "scale*cos(k*t)*cos(t)",
        "y": "scale*cos(k*t)*sin(t)",
        "t_range": (0.0, 2 * np.pi),
        "params": {"k": 4.0, "scale": 1.0},
        "param_order": ["k", "scale"],
        "param_step": {"k": 0.1, "scale": 0.05},
        "param_range": {"k": (0.5, 12.0), "scale": (0.2, 1.0)},
        "animate": lambda p, T: {**p, "k": p["k"] + 0.6 * np.sin(0.2 * T)},
    },
    "spirograph": {
        "label": "Spirograph",
        "x": "scale*((R-r)*cos(t) + d*cos((R-r)/r*t))",
        "y": "scale*((R-r)*sin(t) - d*sin((R-r)/r*t))",
        "t_range": (0.0, 60 * np.pi),
        "params": {"R": 5.0, "r": 3.0, "d": 5.0, "scale": 0.15},
        "param_order": ["R", "r", "d", "scale"],
        "param_step": {"R": 0.5, "r": 0.5, "d": 0.5, "scale": 0.01},
        "param_range": {
            "R": (1.0, 20.0),
            "r": (0.5, 15.0),
            "d": (0.5, 20.0),
            "scale": (0.02, 0.4),
        },
        "animate": lambda p, T: {**p, "d": p["d"] + 1.5 * np.sin(0.15 * T)},
    },
    "superformula": {
        "label": "Superformula",
        "x": "( (abs(cos(m*t/4)/a))**n2 + (abs(sin(m*t/4)/b))**n3 )**(-1/n1) * cos(t)",
        "y": "( (abs(cos(m*t/4)/a))**n2 + (abs(sin(m*t/4)/b))**n3 )**(-1/n1) * sin(t)",
        "t_range": (0.0, 2 * np.pi),
        "params": {"m": 6.0, "n1": 1.0, "n2": 1.0, "n3": 1.0, "a": 1.0, "b": 1.0},
        "param_order": ["m", "n1", "n2", "n3", "a", "b"],
        "param_step": {"m": 0.5, "n1": 0.1, "n2": 0.1, "n3": 0.1, "a": 0.05, "b": 0.05},
        "param_range": {
            "m": (0.0, 24.0),
            "n1": (0.1, 8.0),
            "n2": (0.1, 8.0),
            "n3": (0.1, 8.0),
            "a": (0.1, 3.0),
            "b": (0.1, 3.0),
        },
        "animate": lambda p, T: {**p, "m": p["m"] + 0.8 * np.sin(0.1 * T)},
    },
}

PRESET_ORDER = ["lissajous", "rose", "spirograph", "superformula"]


def render_curve(x_expr, y_expr, params, t_range, n_points=DEFAULT_N_POINTS, T=0.0):
    """Evaluate x(t)/y(t) over t_range. Returns (x, y) float arrays of
    shape (n_points,). Raises safe_eval.UnsafeExpression on bad input."""
    t = np.linspace(t_range[0], t_range[1], n_points)
    var_names = ("t", "T") + tuple(params.keys())
    fn_x = safe_eval.compile_expr(x_expr, var_names)
    fn_y = safe_eval.compile_expr(y_expr, var_names)
    x = np.broadcast_to(np.asarray(fn_x(t=t, T=T, **params), dtype=float), t.shape).copy()
    y = np.broadcast_to(np.asarray(fn_y(t=t, T=T, **params), dtype=float), t.shape).copy()
    return x, y


def render_preset(name, params, n_points=DEFAULT_N_POINTS, T=0.0, animate=False):
    preset = PRESETS[name]
    active_params = preset["animate"](params, T) if animate else params
    x, y = render_curve(preset["x"], preset["y"], active_params, preset["t_range"], n_points, T)
    return x, y
