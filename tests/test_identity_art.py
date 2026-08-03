import numpy as np
import pytest

import gates
import identity_art as ia


def _flatten_ellipse_terms(terms):
    """Both shapes build_terms can return, normalized to one flat list of
    ellipse-like (cx, cy, rx, ry, ...) tuples for generic assertions."""
    if isinstance(terms, dict):
        return terms["ellipse"]
    return terms


def _term_count(terms):
    if isinstance(terms, dict):
        return len(terms["ellipse"]) + len(terms["leaf"])
    return len(terms)


@pytest.mark.parametrize("name", ia.PRESET_ORDER)
def test_build_terms_shape(name):
    params = dict(ia.PRESETS[name]["params"])
    terms = ia.build_terms(name, params)
    assert _term_count(terms) > 0
    for cx, cy, rx, ry, *_ in _flatten_ellipse_terms(terms):
        assert rx > 0 and ry > 0


@pytest.mark.parametrize("name", ia.PRESET_ORDER)
def test_build_terms_renders_without_crashing(name):
    params = dict(ia.PRESETS[name]["params"])
    terms = ia.build_terms(name, params)
    xs = np.linspace(0, 1, 30)
    ys = np.linspace(0, 1, 30)
    xg, yg = np.meshgrid(xs, ys)
    if isinstance(terms, dict):
        img = gates.render_mixed_blend(terms["ellipse"], terms["leaf"], xg, yg)
    else:
        img = gates.render_blend(terms, xg, yg)
    assert img.shape == (30, 30, 3)
    assert img.min() >= 0.0 and img.max() <= 1.0


@pytest.mark.parametrize("name", ia.PRESET_ORDER)
def test_build_terms_animates_over_time(name):
    params = dict(ia.PRESETS[name]["params"])
    terms_t0 = ia.build_terms(name, params, T=0.0)
    terms_t1 = ia.build_terms(name, params, T=5.0)
    assert _term_count(terms_t0) == _term_count(terms_t1)
    flat0, flat1 = _flatten_ellipse_terms(terms_t0), _flatten_ellipse_terms(terms_t1)
    # animation rotates term placement, so at least one center should have moved
    moved = any(
        abs(a[0] - b[0]) > 1e-6 or abs(a[1] - b[1]) > 1e-6
        for a, b in zip(flat0, flat1)
    )
    assert moved


def test_more_petals_means_more_terms():
    few = ia.build_terms("sunflower", {**ia.PRESETS["sunflower"]["params"], "petals": 4.0})
    many = ia.build_terms("sunflower", {**ia.PRESETS["sunflower"]["params"], "petals": 20.0})
    assert len(many) > len(few)


def test_more_peacock_feathers_means_more_terms():
    few = ia.build_terms("peacock", {**ia.PRESETS["peacock"]["params"], "feathers": 6.0})
    many = ia.build_terms("peacock", {**ia.PRESETS["peacock"]["params"], "feathers": 30.0})
    assert _term_count(many) > _term_count(few)


def test_peacock_has_body_and_feathers():
    params = dict(ia.PRESETS["peacock"]["params"])
    terms = ia.build_terms("peacock", params)
    assert isinstance(terms, dict)
    assert len(terms["leaf"]) > 0
    assert len(terms["ellipse"]) > 0


@pytest.mark.parametrize("name", ia.PRESET_ORDER)
def test_formula_text_mentions_preset_label(name):
    params = dict(ia.PRESETS[name]["params"])
    text = ia.formula_text(name, params)
    assert ia.PRESETS[name]["label"] in text
