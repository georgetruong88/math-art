import numpy as np
import pytest
from PIL import Image

import photo_formula as pf


@pytest.fixture()
def sample_image_path(tmp_path):
    # A simple synthetic image with clear low-frequency structure (a gradient
    # plus a bright square) - enough for the DCT fit to have real content
    # without needing a real photo on disk.
    arr = np.zeros((64, 64, 3), dtype=np.uint8)
    for y in range(64):
        arr[y, :, 0] = int(255 * y / 63)
    arr[16:48, 16:48, 2] = 255
    path = tmp_path / "sample.png"
    Image.fromarray(arr).save(path)
    return str(path)


def test_load_image_letterboxes_to_square(sample_image_path):
    arr = pf.load_image(sample_image_path, size=32)
    assert arr.shape == (32, 32, 3)
    assert arr.min() >= 0.0 and arr.max() <= 1.0


def test_load_image_missing_file_raises():
    with pytest.raises(Exception):
        pf.load_image("/nonexistent/path/nope.png")


def test_fit_terms_shape_and_ordering(sample_image_path):
    arr = pf.load_image(sample_image_path, size=32)
    channels, src_hw = pf.fit_terms(arr, max_terms=100)
    assert src_hw == (32, 32)
    assert len(channels) == 3
    for terms in channels:
        assert len(terms) == 100
        mags = [abs(c) for _, _, c in terms]
        assert mags == sorted(mags, reverse=True)


def test_render_reconstructs_low_frequency_gradient(sample_image_path):
    arr = pf.load_image(sample_image_path, size=32)
    channels, src_hw = pf.fit_terms(arr, max_terms=1024)  # all terms -> near-exact
    out = pf.render(channels, src_hw, 32, 32, num_terms=1024)
    assert out.shape == (32, 32, 3)
    np.testing.assert_allclose(out, arr, atol=0.05)


def test_render_is_resolution_independent(sample_image_path):
    arr = pf.load_image(sample_image_path, size=32)
    channels, src_hw = pf.fit_terms(arr, max_terms=200)
    small = pf.render(channels, src_hw, 20, 20, num_terms=200)
    large = pf.render(channels, src_hw, 200, 200, num_terms=200)
    assert small.shape == (20, 20, 3)
    assert large.shape == (200, 200, 3)


def test_more_terms_reduce_reconstruction_error(sample_image_path):
    arr = pf.load_image(sample_image_path, size=32)
    channels, src_hw = pf.fit_terms(arr, max_terms=1024)
    err_few = np.abs(pf.render(channels, src_hw, 32, 32, 10) - arr).mean()
    err_many = np.abs(pf.render(channels, src_hw, 32, 32, 500) - arr).mean()
    assert err_many < err_few


def test_formula_text_mentions_term_count(sample_image_path):
    arr = pf.load_image(sample_image_path, size=32)
    channels, _ = pf.fit_terms(arr, max_terms=50)
    text = pf.formula_text(channels, num_terms=50, top_n=5)
    assert "sum of 50 cosine terms" in text
    assert "R(x,y)" in text and "G(x,y)" in text and "B(x,y)" in text
