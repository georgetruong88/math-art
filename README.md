# Math Art Generator

Turn equations into generative art. A pygame + numpy desktop app, in the same
family as [guitar-player](../guitar-player) and [keyboard-piano](../keyboard-piano) —
every image is a real, live evaluation of the math you type or tweak, not a
canned asset.

![screenshot](screenshot.png)

Five engines. The first three each have a few curated presets plus a
free-form **Custom** slot where you type your own formula:

- **Curves** — parametric x(t)/y(t) plots: Lissajous, Rose, Spirograph,
  Superformula, or your own `x(t) =` / `y(t) =`. Custom mode is Desmos-style:
  type as many equations as you want and they all overlay on the same graph
  simultaneously, each in its own color — add, select, hide, and delete them
  independently (see Controls below).
- **Attractors** — chaotic point-cloud maps rendered as density images:
  Clifford, Peter de Jong, Lorenz, or your own 2D map `x' =` / `y' =`.
- **Fractals** — escape-time renders: Mandelbrot, Julia, or your own
  iteration formula `z =` in terms of `z` and `c`.
- **Photo** — give it a path to any photo and it reverse-engineers an
  explicit formula that reproduces it, in the same spirit as Hamid Naderi
  Yeganeh's hand-derived "identity function" art (e.g. his peacock, where
  every pixel's RGB is one giant closed-form formula) — except this fits
  *any* photo automatically instead of one hand-derived picture. Two fitting
  methods (`Tab` to switch): **DCT** (a truncated 2D cosine series — a sum of
  `coeff * cos(...) * cos(...)` terms, up to 8000 of them) and **Gates**
  (segments the photo into regions and represents each as an explicit
  soft-ellipse indicator function, closer to Yeganeh's own compositional
  style). Fewer terms/regions = abstract and painterly; more = photographic.

  Works best on **photos with smooth color regions** (faces, landscapes, the
  peacock demo) - both methods fit at a fixed working resolution before any
  term truncation happens, so fine detail like small UI text in a screenshot
  is destroyed by that initial downsample regardless of term count (a
  Nyquist-limit fact, not a quality slider). Don't expect readable text out
  of a terminal screenshot. Texture-heavy photos (smoke, fire, foliage) will
  still look painterly/grainy even at max terms - that's the technique's
  real character at a term budget far below "keep every coefficient," not a
  bug; push `num_terms` toward the max for the closest fit.
- **Identity** — the "engineer" side of the Photo engine's "reverse engineer":
  hand-crafted formulas built from gated shape primitives (`gates.py`),
  structured as an explicit nested sum over an index (Yeganeh's own peacock
  formula sums over a feather index and a ring index the same way). Presets:
  Sunflower, Starburst, Peacock (curved, tapered feathers with eye-spot rings
  and a vase-shaped body, built from a `leaf_gate` primitive rather than
  simple ellipses). Tunable petal/feather count, size, curve, and spread.

Custom formulas are parsed with Python's `ast` module and checked against a
whitelist of arithmetic, trig/log/exp functions, and your declared variables
before they're ever evaluated — no `eval` of arbitrary code.

## Controls

| Keys | Action |
|---|---|
| `1` `2` `3` `4` `5` | Switch engine: Curves / Attractors / Fractals / Photo / Identity |
| `Tab` / `Shift+Tab` | Cycle preset (the last slot in each engine is always Custom); in Photo, switches DCT ↔ Gates |
| `,` / `.` | Select which parameter to edit |
| `Left` / `Right` | Adjust the selected parameter (`Up`/`Down` = 10x step) |
| `R` | Randomize the current parameters |
| `E` | Edit the custom equation for the current engine / browse for a photo |
| `Enter` / `Esc` / `Tab` | (while editing) apply / cancel / next field |
| `C` | Cycle color palette |
| `Space` | Toggle animation (parameters drift, colors cycle) |
| `S` | Save the current piece to the gallery (PNG + its equation/params) |
| `X` | Export a PNG to `exports/` - for Photo/Identity, the actual formula is printed below the image itself, Yeganeh-style (both also write a `.formula.txt` alongside) |
| `G` | Browse the gallery (`Enter` load, `Delete` remove, `Esc` back) |
| `H` | Toggle the help overlay |
| `Q` / `Esc` | Quit |

**Curves → Custom only** (Desmos-style multi-equation overlay):

| Keys | Action |
|---|---|
| `N` | Add a new equation to the overlay |
| `Up` / `Down` | Select which equation in the list is active |
| `V` | Toggle the selected equation's visibility (hide without deleting) |
| `Delete` | Remove the selected equation |
| `E` | Edit the selected equation in place |

## Writing your own equations

- **Curves**: use `t` (parameter, 0 to 2π) and `T` (animation clock). Example:
  `x(t) = cos(t) + 0.3*cos(5*t)`, `y(t) = sin(t) + 0.3*sin(5*t)`.
- **Attractors**: use `x`, `y` (previous point) and sliders `p1`-`p4`.
  Example: `x' = sin(p1*y) + p3*cos(p1*x)`.
- **Fractals**: use `z` (current value, starts at the pixel's coordinate)
  and `c` (a tunable complex constant). Example: `z = z**3 + c`.
- **Photo**: press `E` for a native file-picker (falls back to a typeable
  path box if no display toolkit is available). Adjust `num_terms` afterward
  to trade abstraction for fidelity.

Available functions: `sin cos tan asin acos atan atan2 sinh cosh tanh exp
log log10 log2 sqrt abs sign floor ceil round min max hypot angle real imag
conj clip mod`, plus constants `pi e tau phi` (and `i`/`j` for the imaginary
unit in fractal formulas).

## Run

```sh
pip install pygame numpy scipy pillow
python3 main.py
```

## Test

```sh
pip install pytest
SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy python3 -m pytest
```
