"""Reverse-engineer a photo into a sum of gated ellipse regions (see
gates.py) - an alternative to photo_formula.py's Fourier/DCT decomposition,
closer in spirit to Yeganeh's own compositional style: carve the picture
into regions, each an explicit soft-indicator term with its own color,
summed together into one continuous formula.
"""

import numpy as np
from PIL import Image

import gates

MAX_TERMS = 400
FIT_SIZE = 64


def load_image(path, size=FIT_SIZE):
    img = Image.open(path).convert("RGB")
    img = img.copy()
    img.thumbnail((size, size), Image.LANCZOS)
    canvas = Image.new("RGB", (size, size), (0, 0, 0))
    ox, oy = (size - img.width) // 2, (size - img.height) // 2
    canvas.paste(img, (ox, oy))
    return np.asarray(canvas, dtype=float) / 255.0


def _kmeans(features, k, iters=25, seed=0):
    rng = np.random.default_rng(seed)
    n = features.shape[0]
    k = min(k, n)
    idx = rng.choice(n, size=k, replace=False)
    centers = features[idx].copy()
    assign = np.zeros(n, dtype=int)
    for _ in range(iters):
        d2 = ((features[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
        new_assign = d2.argmin(axis=1)
        if np.array_equal(new_assign, assign):
            break
        assign = new_assign
        for c in range(k):
            mask = assign == c
            if mask.any():
                centers[c] = features[mask].mean(axis=0)
    return assign, centers


def fit_terms(arr, max_terms=MAX_TERMS, spatial_weight=1.0):
    """Segment the image into up to `max_terms` regions via k-means on
    (x, y, r, g, b), then fit a soft ellipse to each region's pixel spread.
    Coordinates are normalized to [0, 1]. Returns a term list sorted by
    region size (largest/background-like regions first)."""
    h, w, _ = arr.shape
    ys, xs = np.mgrid[0:h, 0:w]
    xs = xs / max(w - 1, 1)
    ys = ys / max(h - 1, 1)
    features = np.stack(
        [xs.ravel() * spatial_weight, ys.ravel() * spatial_weight,
         arr[:, :, 0].ravel(), arr[:, :, 1].ravel(), arr[:, :, 2].ravel()],
        axis=1,
    )
    assign, _ = _kmeans(features, max_terms)

    terms = []
    flat_xs, flat_ys = xs.ravel(), ys.ravel()
    flat_rgb = arr.reshape(-1, 3)
    for c in np.unique(assign):
        mask = assign == c
        px, py = flat_xs[mask], flat_ys[mask]
        color = tuple(flat_rgb[mask].mean(axis=0).tolist())
        cx, cy = px.mean(), py.mean()
        if len(px) < 3:
            rx = ry = 0.02
            theta = 0.0
        else:
            cov = np.cov(np.stack([px, py]))
            evals, evecs = np.linalg.eigh(cov)
            evals = np.clip(evals, 1e-6, None)
            rx, ry = 2.0 * np.sqrt(evals[1]), 2.0 * np.sqrt(evals[0])
            theta = float(np.arctan2(evecs[1, 1], evecs[0, 1]))
        terms.append((float(cx), float(cy), float(max(rx, 0.01)), float(max(ry, 0.01)),
                      theta, color, int(mask.sum())))

    terms.sort(key=lambda t: t[6], reverse=True)
    return [t[:6] for t in terms]


def render(terms, out_w, out_h, num_terms):
    xs = np.linspace(0.0, 1.0, out_w)
    ys = np.linspace(0.0, 1.0, out_h)
    xg, yg = np.meshgrid(xs, ys)
    return gates.render_blend(terms[:num_terms], xg, yg)


def formula_text(terms, num_terms, top_n=10):
    return gates.formula_text(terms[:num_terms], top_n=top_n)
