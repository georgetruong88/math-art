import numpy as np
import pytest

import attractors


def test_render_map_bounded_clifford():
    preset = attractors.PRESETS["clifford"]
    x, y = attractors.render_map(preset["x_expr"], preset["y_expr"], preset["params"], n_points=2000)
    assert x.shape == y.shape == (2000 - attractors.TRANSIENT,)
    assert np.all(np.abs(x) < 10) and np.all(np.abs(y) < 10)


@pytest.mark.parametrize("name", attractors.PRESET_ORDER)
def test_all_named_presets_render(name):
    if name == "lorenz":
        x, y = attractors.render_lorenz(attractors.LORENZ_DEFAULT, n_points=500)
    else:
        preset = attractors.PRESETS[name]
        x, y = attractors.render_preset(name, dict(preset["params"]), n_points=500, T=1.0, animate=True)
    assert len(x) == len(y) > 0


def test_render_map_recovers_from_divergence():
    # Coefficients chosen to blow up immediately; the map should reset to the
    # seed rather than propagate inf/nan forever.
    x, y = attractors.render_map("x*1e300", "y*1e300", {}, n_points=50, x0=2.0, y0=2.0)
    assert len(x) == 50 - attractors.TRANSIENT


def test_lorenz_shape():
    x, z = attractors.render_lorenz(attractors.LORENZ_DEFAULT, n_points=1000)
    assert x.shape == z.shape == (1000 - attractors.TRANSIENT,)
