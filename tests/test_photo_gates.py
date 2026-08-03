import numpy as np
import pytest
from PIL import Image

import photo_gates as pg


@pytest.fixture()
def sample_image_path(tmp_path):
    arr = np.zeros((48, 48, 3), dtype=np.uint8)
    arr[:, :24, 0] = 220  # left half red-ish
    arr[:, 24:, 2] = 220  # right half blue-ish
    path = tmp_path / "sample.png"
    Image.fromarray(arr).save(path)
    return str(path)


def test_load_image_letterboxes_to_square(sample_image_path):
    arr = pg.load_image(sample_image_path, size=32)
    assert arr.shape == (32, 32, 3)
    assert arr.min() >= 0.0 and arr.max() <= 1.0


def test_load_image_missing_file_raises():
    with pytest.raises(Exception):
        pg.load_image("/nonexistent/path/nope.png")


def test_fit_terms_shape_and_columns(sample_image_path):
    arr = pg.load_image(sample_image_path, size=32)
    terms = pg.fit_terms(arr, max_terms=20)
    assert 0 < len(terms) <= 20
    for cx, cy, rx, ry, theta, color in terms:
        assert 0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0
        assert rx > 0 and ry > 0
        assert len(color) == 3


def test_fit_terms_separates_red_and_blue_regions(sample_image_path):
    arr = pg.load_image(sample_image_path, size=32)
    terms = pg.fit_terms(arr, max_terms=10)
    colors = np.array([c for *_, c in terms])
    assert colors[:, 0].max() > 0.5  # some region is red-dominant
    assert colors[:, 2].max() > 0.5  # some region is blue-dominant


def test_render_shape_and_range(sample_image_path):
    arr = pg.load_image(sample_image_path, size=32)
    terms = pg.fit_terms(arr, max_terms=30)
    img = pg.render(terms, 40, 30, num_terms=30)
    assert img.shape == (30, 40, 3)
    assert img.min() >= 0.0 and img.max() <= 1.0


def test_render_is_resolution_independent(sample_image_path):
    arr = pg.load_image(sample_image_path, size=32)
    terms = pg.fit_terms(arr, max_terms=15)
    small = pg.render(terms, 10, 10, 15)
    large = pg.render(terms, 100, 100, 15)
    assert small.shape == (10, 10, 3)
    assert large.shape == (100, 100, 3)


def test_formula_text_mentions_term_count(sample_image_path):
    arr = pg.load_image(sample_image_path, size=32)
    terms = pg.fit_terms(arr, max_terms=12)
    text = pg.formula_text(terms, num_terms=12, top_n=3)
    assert "12 terms" in text
