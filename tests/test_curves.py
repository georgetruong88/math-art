import numpy as np
import pytest

import curves
import safe_eval


def test_render_curve_circle():
    x, y = curves.render_curve("cos(t)", "sin(t)", {}, (0, 2 * np.pi), n_points=8)
    np.testing.assert_allclose(x**2 + y**2, np.ones(8), atol=1e-8)


def test_render_curve_uses_params():
    x, y = curves.render_curve("scale*cos(t)", "scale*sin(t)", {"scale": 2.0}, (0, 2 * np.pi), n_points=4)
    np.testing.assert_allclose(np.hypot(x, y), 2.0, atol=1e-8)


def test_render_curve_broadcasts_constant_expression():
    x, y = curves.render_curve("5", "t", {}, (0, 1), n_points=5)
    assert x.shape == (5,)
    np.testing.assert_allclose(x, 5.0)


@pytest.mark.parametrize("name", curves.PRESET_ORDER)
def test_all_presets_render_and_animate(name):
    preset = curves.PRESETS[name]
    x, y = curves.render_preset(name, dict(preset["params"]), n_points=200, T=0.0, animate=False)
    assert x.shape == (200,) and y.shape == (200,)
    x2, y2 = curves.render_preset(name, dict(preset["params"]), n_points=200, T=2.0, animate=True)
    assert x2.shape == (200,) and y2.shape == (200,)


def test_preset_expressions_are_safe():
    for preset in curves.PRESETS.values():
        var_names = ("t", "T") + tuple(preset["params"].keys())
        safe_eval.compile_expr(preset["x"], var_names)
        safe_eval.compile_expr(preset["y"], var_names)
