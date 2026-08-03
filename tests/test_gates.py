import numpy as np
import pytest

import gates


def test_gate_step_shape():
    assert gates.gate(np.array([-1.0]))[0] < 0.01
    assert gates.gate(np.array([1.0]))[0] > 0.99
    assert gates.gate(np.array([0.0]))[0] == pytest.approx(0.5)


def test_ellipse_gate_inside_vs_outside():
    x = np.array([0.5, 5.0])
    y = np.array([0.5, 5.0])
    g = gates.ellipse_gate(x, y, cx=0.5, cy=0.5, rx=0.2, ry=0.2)
    assert g[0] > 0.9  # center of the ellipse
    assert g[1] < 0.1  # far outside


def test_render_blend_shape_and_range():
    xs = np.linspace(0, 1, 20)
    ys = np.linspace(0, 1, 20)
    xg, yg = np.meshgrid(xs, ys)
    terms = [(0.5, 0.5, 0.2, 0.2, 0.0, (1.0, 0.0, 0.0))]
    img = gates.render_blend(terms, xg, yg)
    assert img.shape == (20, 20, 3)
    assert img.min() >= 0.0 and img.max() <= 1.0


def test_render_blend_colors_center_with_term_color():
    xs = np.linspace(0, 1, 21)
    ys = np.linspace(0, 1, 21)
    xg, yg = np.meshgrid(xs, ys)
    terms = [(0.5, 0.5, 0.15, 0.15, 0.0, (1.0, 0.0, 0.0))]
    img = gates.render_blend(terms, xg, yg, background=(0.0, 0.0, 0.0))
    center = img[10, 10]
    assert center[0] > 0.9 and center[1] < 0.1  # red-dominant at the blob center


def test_formula_text_mentions_term_count():
    terms = [(0.5, 0.5, 0.1, 0.1, 0.0, (0.2, 0.3, 0.4))]
    text = gates.formula_text(terms)
    assert "1 terms" in text or "gate_" in text
