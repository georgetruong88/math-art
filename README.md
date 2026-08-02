# Math Art Generator

Turn equations into generative art. A pygame + numpy desktop app, in the same
family as [guitar-player](../guitar-player) and [keyboard-piano](../keyboard-piano) —
every image is a real, live evaluation of the math you type or tweak, not a
canned asset.

![screenshot](screenshot.png)

Four engines. The first three each have a few curated presets plus a
free-form **Custom** slot where you type your own formula; the fourth turns
any photo into one:

- **Curves** — parametric x(t)/y(t) plots: Lissajous, Rose, Spirograph,
  Superformula, or your own `x(t) =` / `y(t) =`.
- **Attractors** — chaotic point-cloud maps rendered as density images:
  Clifford, Peter de Jong, Lorenz, or your own 2D map `x' =` / `y' =`.
- **Fractals** — escape-time renders: Mandelbrot, Julia, or your own
  iteration formula `z =` in terms of `z` and `c`.
- **Photo** — give it a path to any photo and it fits a truncated 2D cosine
  (DCT) series to it: the whole image becomes a sum of a few hundred explicit
  `coeff * cos(...) * cos(...)` terms, in the same spirit as Hamid Naderi
  Yeganeh's hand-derived "identity function" art (e.g. his peacock, where
  every pixel's RGB is one giant closed-form formula) — except this fits
  *any* photo automatically instead of one hand-derived picture. Fewer terms
  = abstract and painterly; more terms = photographic. `S`/`X` also write a
  `.formula.txt` next to the image with the actual equation.

Custom formulas are parsed with Python's `ast` module and checked against a
whitelist of arithmetic, trig/log/exp functions, and your declared variables
before they're ever evaluated — no `eval` of arbitrary code.

## Controls

| Keys | Action |
|---|---|
| `1` `2` `3` `4` | Switch engine: Curves / Attractors / Fractals / Photo |
| `Tab` / `Shift+Tab` | Cycle preset (the last slot in each engine is always Custom) |
| `,` / `.` | Select which parameter to edit |
| `Left` / `Right` | Adjust the selected parameter (`Up`/`Down` = 10x step) |
| `R` | Randomize the current parameters |
| `E` | Edit the custom equation for the current engine |
| `Enter` / `Esc` / `Tab` | (while editing) apply / cancel / next field |
| `C` | Cycle color palette |
| `Space` | Toggle animation (parameters drift, colors cycle) |
| `S` | Save the current piece to the gallery (PNG + its equation/params) |
| `X` | Export a PNG to `exports/` |
| `G` | Browse the gallery (`Enter` load, `Delete` remove, `Esc` back) |
| `H` | Toggle the help overlay |
| `Q` / `Esc` | Quit |

## Writing your own equations

- **Curves**: use `t` (parameter, 0 to 2π) and `T` (animation clock). Example:
  `x(t) = cos(t) + 0.3*cos(5*t)`, `y(t) = sin(t) + 0.3*sin(5*t)`.
- **Attractors**: use `x`, `y` (previous point) and sliders `p1`-`p4`.
  Example: `x' = sin(p1*y) + p3*cos(p1*x)`.
- **Fractals**: use `z` (current value, starts at the pixel's coordinate)
  and `c` (a tunable complex constant). Example: `z = z**3 + c`.
- **Photo**: press `E` and type a path to any image file on disk. Adjust the
  `num_terms` slider afterward to trade abstraction for fidelity.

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
