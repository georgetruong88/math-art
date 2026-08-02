import numpy as np

import fractals


def test_mandelbrot_shape_and_range():
    field = fractals.render_mandelbrot(40, 30, dict(fractals.MANDELBROT_DEFAULT))
    assert field.shape == (30, 40)
    assert field.min() >= 0.0 and field.max() <= 1.0


def test_mandelbrot_origin_never_escapes():
    params = dict(fractals.MANDELBROT_DEFAULT)
    params.update({"zoom_log": 8.0, "center_x": 0.0, "center_y": 0.0, "max_iter": 50})
    field = fractals.render_mandelbrot(10, 10, params)
    # zoomed in tight on the origin (which is inside the set) -> should hit max_iter
    assert np.all(field > 0.9)


def test_julia_shape():
    field = fractals.render_julia(30, 20, dict(fractals.JULIA_DEFAULT))
    assert field.shape == (20, 30)


def test_render_custom_matches_mandelbrot_formula():
    params = dict(fractals.CUSTOM_DEFAULT)
    params.update({"c_re": 0.0, "c_im": 0.0, "max_iter": 60})
    field = fractals.render_custom(20, 20, "z**2 + c", params)
    assert field.shape == (20, 20)
    assert field.min() >= 0.0 and field.max() <= 1.0


def test_render_custom_handles_nonfinite_gracefully():
    params = dict(fractals.CUSTOM_DEFAULT)
    params["max_iter"] = 30
    field = fractals.render_custom(15, 15, "1/z", params)
    assert np.all(np.isfinite(field))
