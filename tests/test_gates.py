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


def test_leaf_gate_inside_vs_outside_spine():
    x = np.array([0.6, 0.5, 5.0])
    y = np.array([0.5, 5.0, 0.5])
    g = gates.leaf_gate(x, y, cx=0.5, cy=0.5, angle=0.0, length=0.3, width=0.1)
    assert g[0] > 0.9   # partway along the spine, well inside
    assert g[1] < 0.1   # perpendicular to the spine, far outside
    assert g[2] < 0.1   # far past the tip, outside


def test_leaf_gate_zero_before_root_and_past_tip():
    x = np.array([0.4, 0.9])  # well before the root, well past the tip
    y = np.array([0.5, 0.5])
    g = gates.leaf_gate(x, y, cx=0.5, cy=0.5, angle=0.0, length=0.3, width=0.1)
    assert g[0] < 0.1
    assert g[1] < 0.1


def test_leaf_gate_curve_bends_the_spine():
    # Straight ahead of a curved feather should fall outside its bent body
    # more than for a straight (curve=0) one - i.e. curving actually moves it.
    x = np.array([0.65])
    y = np.array([0.5])
    straight = gates.leaf_gate(x, y, 0.5, 0.5, 0.0, 0.3, 0.08, curve=0.0)
    curved = gates.leaf_gate(x, y, 0.5, 0.5, 0.0, 0.3, 0.08, curve=0.8)
    assert straight[0] != pytest.approx(curved[0])


def test_render_mixed_blend_combines_ellipses_and_leaves():
    xs = np.linspace(0, 1, 25)
    ys = np.linspace(0, 1, 25)
    xg, yg = np.meshgrid(xs, ys)
    ellipse_terms = [(0.2, 0.2, 0.1, 0.1, 0.0, (1.0, 0.0, 0.0))]
    leaf_terms = [(0.7, 0.7, 0.0, 0.2, 0.08, 0.0, (0.0, 0.0, 1.0))]
    img = gates.render_mixed_blend(ellipse_terms, leaf_terms, xg, yg)
    assert img.shape == (25, 25, 3)
    assert img.min() >= 0.0 and img.max() <= 1.0


def test_formula_text_mixed_mentions_both_shape_counts():
    ellipse_terms = [(0.5, 0.5, 0.1, 0.1, 0.0, (0.2, 0.3, 0.4))]
    leaf_terms = [(0.5, 0.5, 0.0, 0.2, 0.05, 0.1, (0.1, 0.2, 0.3))]
    text = gates.formula_text_mixed(ellipse_terms, leaf_terms)
    assert "1 ellipse-gate terms" in text
    assert "1 leaf-gate terms" in text
