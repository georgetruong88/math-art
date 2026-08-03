"""Represent a photo as an explicit truncated 2D cosine series.

This is the same family as Hamid Naderi Yeganeh's "identity function" art
(e.g. his peacock, where every pixel's RGB is one gigantic closed-form
formula) - but instead of hand-deriving one formula for one picture, this
fits ANY photo automatically: a 2D DCT is itself an explicit sum of
`coeff * cos(...) * cos(...)` terms that exactly reconstructs the image
when all terms are kept. Keeping only the top-magnitude terms gives a
genuinely equation-defined approximation - abstract and blocky with a
handful of terms, photographic with a few thousand.

Because the basis functions are literal continuous cosines (not a lookup
table), rendering is resolution-independent: the same fitted formula can be
evaluated at any output size.
"""

import numpy as np
from PIL import Image
from scipy.fft import dctn

MAX_TERMS = 8000
FIT_SIZE = 128  # working resolution for the fit; independent of render resolution.
# Detail finer than this (e.g. small UI text in a screenshot) is destroyed by
# the initial downsample before any DCT fitting even happens - a Nyquist
# limit, not something more kept terms can recover. This technique is suited
# to photos with smooth color regions (faces, landscapes, the peacock demo),
# not text-heavy screenshots or line art.


def load_image(path, size=FIT_SIZE):
    """Load a photo, letterboxed into a size x size square (no distortion)."""
    img = Image.open(path).convert("RGB")
    img = img.copy()
    img.thumbnail((size, size), Image.LANCZOS)
    canvas = Image.new("RGB", (size, size), (0, 0, 0))
    ox, oy = (size - img.width) // 2, (size - img.height) // 2
    canvas.paste(img, (ox, oy))
    return np.asarray(canvas, dtype=float) / 255.0  # (size, size, 3)


def fit_terms(arr, max_terms=MAX_TERMS):
    """Per-channel list of (v, u, coeff) - the (row-freq, col-freq, weight)
    of each kept cosine term - sorted by |coeff| descending, plus the (h, w)
    the basis functions are defined over."""
    h, w, _ = arr.shape
    channels = []
    for c in range(3):
        coeffs = dctn(arr[:, :, c], norm="ortho")
        flat_order = np.argsort(-np.abs(coeffs), axis=None)[:max_terms]
        vs, us = np.unravel_index(flat_order, coeffs.shape)
        terms = list(zip(vs.tolist(), us.tolist(), coeffs[vs, us].tolist()))
        channels.append(terms)
    return channels, (h, w)


def _cos_basis(indices, size, out_coords):
    """phi_k(x) for each k in `indices`, evaluated at continuous `out_coords`
    (the orthonormal inverse-DCT-II basis, extended to non-integer x)."""
    k = np.asarray(indices, dtype=float)[:, None]  # (T, 1)
    x = np.asarray(out_coords, dtype=float)[None, :]  # (1, N)
    scale = np.where(k == 0, np.sqrt(1.0 / size), np.sqrt(2.0 / size))
    return scale * np.cos(np.pi * (2 * x + 1) * k / (2 * size))  # (T, N)


def render(channels, src_hw, out_w, out_h, num_terms):
    """Evaluate the truncated formula (first `num_terms` per channel) at an
    arbitrary output resolution. Uses BLAS matmul, not a per-term loop."""
    h, w = src_hw
    out = np.zeros((out_h, out_w, 3), dtype=float)
    xs = np.linspace(0, w - 1, out_w)
    ys = np.linspace(0, h - 1, out_h)
    for c in range(3):
        terms = channels[c][:num_terms]
        if not terms:
            continue
        vs, us, coeffs = zip(*terms)
        coeffs = np.asarray(coeffs)
        phi_v = _cos_basis(vs, h, ys)  # (T, out_h)
        phi_u = _cos_basis(us, w, xs)  # (T, out_w)
        out[:, :, c] = (phi_v * coeffs[:, None]).T @ phi_u
    return np.clip(out, 0.0, 1.0)


def formula_text(channels, num_terms, top_n=12):
    """A human-readable rendering of the top terms, in the same spirit as
    the printed formulas in Yeganeh's identity-function pieces."""
    names = ["R", "G", "B"]
    lines = []
    for c, name in enumerate(names):
        terms = channels[c][:num_terms]
        lines.append(f"{name}(x,y) = sum of {len(terms)} cosine terms; strongest {min(top_n, len(terms))}:")
        for v, u, coeff in terms[:top_n]:
            lines.append(f"    {coeff:+.4f} * cos(pi(2x+1){u}/(2W)) * cos(pi(2y+1){v}/(2H))")
        if len(terms) > top_n:
            lines.append(f"    ... + {len(terms) - top_n} more terms")
    return "\n".join(lines)
