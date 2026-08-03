#!/usr/bin/env python3
"""Math Art Generator - turn equations into generative art.

Press H in the app for the full control overlay. Three engines (Curves,
Attractors, Fractals) each offer a few curated presets plus a free-form
"custom" slot where you type your own equation.
"""

import os
import time

# Disable IME hooking for this process only, before SDL/X11 init - an active
# ibus engine (e.g. Vietnamese Unikey/Telex) treats plain letters like
# r/s/x/f/j/a/e/o/w as compose keys and can silently swallow their KEYDOWN
# events before pygame ever sees them. setdefault() isn't enough here since
# XMODIFIERS is already set session-wide; it must be overridden directly.
os.environ["XMODIFIERS"] = "@im=none"
os.environ["SDL_IME_SHOW_UI"] = "0"

import numpy as np
import pygame

import attractors
import curves
import fractals
import gallery
import gates
import identity_art
import palette
import photo_formula
import photo_gates
import safe_eval
from textinput import TextInput

WINDOW_SIZE = (1000, 720)
CANVAS_RECT = pygame.Rect(0, 0, 1000, 720)
FPS = 60
RECOMPUTE_INTERVAL = 0.18  # throttle for expensive attractor/fractal structural updates
DIRTY_THROTTLE = 0.1  # max recompute rate for user-driven param changes (e.g. holding
                       # Right on Photo's num_terms at a high value shouldn't recompute
                       # on every single repeated keystroke - debounce to this cadence)
FRACTAL_LIVE_SIZE = (420, 300)
ATTRACTOR_LIVE_POINTS = attractors.DEFAULT_N_POINTS
HQ_SCALE = 1  # HQ fractal render matches canvas resolution (still much sharper than
              # the live preview, which is computed small and scaled up); a 2x
              # supersample was a multi-second stall on modest hardware for little gain.

ENGINES = ["curve", "attractor", "fractal", "photo", "identity"]
ENGINE_LABELS = {
    "curve": "Curves", "attractor": "Attractors", "fractal": "Fractals",
    "photo": "Photo", "identity": "Identity",
}

PHOTO_LIVE_SIZE = (360, 260)
IDENTITY_LIVE_SIZE = (360, 260)
PHOTO_DEFAULT_TERMS = 150.0
PHOTO_DEFAULT_REGIONS = 100.0
PHOTO_PARAM_STEP = {"num_terms": 10.0}
PHOTO_PARAM_RANGE = {"num_terms": (5.0, float(photo_formula.MAX_TERMS))}
PHOTO_GATES_PARAM_STEP = {"num_terms": 5.0}
PHOTO_GATES_PARAM_RANGE = {"num_terms": (3.0, float(photo_gates.MAX_TERMS))}

CURVE_CUSTOM_DEFAULT_EQUATIONS = [
    {"x_expr": "cos(t) + 0.3*cos(5*t)", "y_expr": "sin(t) + 0.3*sin(5*t)", "visible": True},
]
# Desmos's own default equation-color rotation (red, blue, green, purple, orange, teal, pink, gray).
DESMOS_COLORS = [
    (199, 68, 64), (45, 112, 179), (56, 140, 70), (96, 66, 166),
    (250, 126, 25), (23, 155, 156), (233, 68, 151), (140, 140, 140),
]
ATTRACTOR_CUSTOM_DEFAULTS = {
    "x_expr": "sin(p1*y) + p3*cos(p1*x)",
    "y_expr": "sin(p2*x) + p4*cos(p2*y)",
}
ATTRACTOR_CUSTOM_PARAMS = {"p1": 1.4, "p2": -2.3, "p3": 2.4, "p4": -2.1}
ATTRACTOR_CUSTOM_STEP = {"p1": 0.05, "p2": 0.05, "p3": 0.05, "p4": 0.05}
ATTRACTOR_CUSTOM_RANGE = {"p1": (-3.0, 3.0), "p2": (-3.0, 3.0), "p3": (-3.0, 3.0), "p4": (-3.0, 3.0)}
FRACTAL_CUSTOM_DEFAULTS = {"z_expr": "z**2 + c"}

HELP_TEXT = [
    "1/2/3/4/5 switch engine (Curve/Attr/Fractal/Photo/Identity)",
    "Tab/Shift+Tab   cycle preset (last = Custom)",
    ", / .     select parameter",
    "Left/Right    adjust param   (Up/Down = x10)",
    "R         randomize parameters",
    "E         edit custom equation / browse for a photo",
    "  (editing) Enter apply, Esc cancel, Tab next field",
    "-- Curves/Custom: overlay multiple equations --",
    "N         add a new equation to the overlay",
    "Up/Down   select which equation is active",
    "V         toggle selected equation's visibility",
    "Delete    remove the selected equation",
    "C         cycle color palette",
    "Space     toggle animation",
    "S / X     save to gallery / export PNG",
    "G / H     browse gallery / toggle this help",
    "Q or Esc  quit",
]


def clamp(value, lo, hi):
    return max(lo, min(hi, value))


class EngineState:
    def __init__(self, preset_list):
        self.preset_list = preset_list  # list of names, last one is "custom"
        self.preset_idx = 0
        self.selected_param = 0
        self.param_cache = {}  # preset name -> params dict, preserves tweaks

    @property
    def preset_name(self):
        return self.preset_list[self.preset_idx]

    @property
    def is_custom(self):
        return self.preset_name == "custom"

    def cycle_preset(self, direction):
        self.preset_idx = (self.preset_idx + direction) % len(self.preset_list)
        self.selected_param = 0


class App:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Math Art Generator")
        self.screen = pygame.display.set_mode(WINDOW_SIZE)
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("monospace", 15)
        self.font_bold = pygame.font.SysFont("monospace", 16, bold=True)

        self.engine_idx = 0
        self.states = {
            "curve": EngineState(curves.PRESET_ORDER + ["custom"]),
            "attractor": EngineState(attractors.PRESET_ORDER + ["custom"]),
            "fractal": EngineState(fractals.PRESET_ORDER + ["custom"]),
            "photo": EngineState(["dct", "gates"]),
            "identity": EngineState(identity_art.PRESET_ORDER),
        }
        self.custom_exprs = {
            # Curves/Custom holds a *list* of simultaneously-overlaid equations
            # (Desmos-style), not a single x/y pair - see cycle_curve_equation,
            # add_curve_equation, delete_curve_equation.
            "curve": {"equations": [dict(e) for e in CURVE_CUSTOM_DEFAULT_EQUATIONS], "selected": 0},
            "attractor": dict(ATTRACTOR_CUSTOM_DEFAULTS),
            "fractal": dict(FRACTAL_CUSTOM_DEFAULTS),
        }
        self._editing_eq_index = None  # None = new equation on submit; int = editing that index
        # "dct"/"gates" hold that method's fitted data (None until fitted), lazily
        # populated per-method so switching methods only pays the fit cost once.
        self.photo_state = {"path": None, "dct": None, "gates": None}

        self.palette_idx = 0
        self.anim_enabled = False
        self.anim_time = 0.0
        self.phase = 0.0

        self.dirty = True
        self.raw_cache = None
        self.rendered_surface = None
        self.last_structural_update = 0.0

        self.show_help = True
        self.editing = False
        self.edit_fields = []
        self.edit_focus = 0

        self.mode = "app"  # "app" or "gallery"
        self.gallery_entries = []
        self.gallery_idx = 0
        self.status_msg = ""
        self.status_until = 0.0

        self.running = True

    # ---------------------------------------------------------- engine/param config

    @property
    def engine(self):
        return ENGINES[self.engine_idx]

    @property
    def state(self):
        return self.states[self.engine]

    def current_param_config(self):
        """Returns (params_dict, param_order, param_step, param_range, animate_fn_or_none)."""
        engine = self.engine
        state = self.state
        name = state.preset_name

        if engine == "curve":
            if name == "custom":
                return {}, [], {}, {}, None
            preset = curves.PRESETS[name]
            params = state.param_cache.setdefault(name, dict(preset["params"]))
            return (params, preset["param_order"], preset["param_step"], preset["param_range"],
                    preset["animate"])

        if engine == "attractor":
            if name == "custom":
                params = state.param_cache.setdefault("custom", dict(ATTRACTOR_CUSTOM_PARAMS))
                return params, list(ATTRACTOR_CUSTOM_PARAMS.keys()), ATTRACTOR_CUSTOM_STEP, ATTRACTOR_CUSTOM_RANGE, None
            if name == "lorenz":
                params = state.param_cache.setdefault(name, dict(attractors.LORENZ_DEFAULT))
                return (params, attractors.LORENZ_PARAM_ORDER, attractors.LORENZ_PARAM_STEP,
                        attractors.LORENZ_PARAM_RANGE, None)
            preset = attractors.PRESETS[name]
            params = state.param_cache.setdefault(name, dict(preset["params"]))
            return (params, preset["param_order"], preset["param_step"], preset["param_range"],
                    preset["animate"])

        if engine == "fractal":
            if name == "custom":
                params = state.param_cache.setdefault("custom", dict(fractals.CUSTOM_DEFAULT))
                return params, fractals.PARAM_ORDER_CUSTOM, fractals.PARAM_STEP, fractals.PARAM_RANGE, None
            if name == "mandelbrot":
                params = state.param_cache.setdefault(name, dict(fractals.MANDELBROT_DEFAULT))
                return params, fractals.PARAM_ORDER_MANDELBROT, fractals.PARAM_STEP, fractals.PARAM_RANGE, None
            params = state.param_cache.setdefault(name, dict(fractals.JULIA_DEFAULT))
            return params, fractals.PARAM_ORDER_JULIA, fractals.PARAM_STEP, fractals.PARAM_RANGE, None

        if engine == "photo":
            if name == "gates":
                params = state.param_cache.setdefault(name, {"num_terms": PHOTO_DEFAULT_REGIONS})
                return params, ["num_terms"], PHOTO_GATES_PARAM_STEP, PHOTO_GATES_PARAM_RANGE, None
            params = state.param_cache.setdefault(name, {"num_terms": PHOTO_DEFAULT_TERMS})
            return params, ["num_terms"], PHOTO_PARAM_STEP, PHOTO_PARAM_RANGE, None

        if engine == "identity":
            preset = identity_art.PRESETS[name]
            params = state.param_cache.setdefault(name, dict(preset["params"]))
            return params, preset["param_order"], preset["param_step"], preset["param_range"], None

        raise AssertionError(engine)

    def mark_dirty(self):
        self.dirty = True

    # ---------------------------------------------------------------- interactions

    def switch_engine(self, idx):
        self.engine_idx = idx % len(ENGINES)
        self.editing = False
        self.mark_dirty()

    def cycle_preset(self, direction):
        self.state.cycle_preset(direction)
        self.editing = False
        if self.engine == "photo":
            self.ensure_photo_fit()
        self.mark_dirty()

    def cycle_param(self, direction):
        _, order, _, _, _ = self.current_param_config()
        if order:
            self.state.selected_param = (self.state.selected_param + direction) % len(order)

    def adjust_param(self, direction, big=False):
        params, order, step, rng, _ = self.current_param_config()
        if not order:
            return
        name = order[self.state.selected_param]
        delta = step.get(name, 0.1) * (10 if big else 1) * direction
        lo, hi = rng.get(name, (-1e9, 1e9))
        params[name] = clamp(params[name] + delta, lo, hi)
        self.mark_dirty()

    def randomize(self):
        params, order, _, rng, _ = self.current_param_config()
        if not order:
            return
        randomize_rng = fractals.RANDOMIZE_RANGE if self.engine == "fractal" else rng
        for name in order:
            lo, hi = randomize_rng.get(name, rng.get(name, (-1.0, 1.0)))
            params[name] = float(np.random.uniform(lo, hi))
        self.mark_dirty()

    def cycle_palette(self, direction=1):
        self.palette_idx = (self.palette_idx + direction) % len(palette.PALETTE_NAMES)
        self.mark_dirty()

    def toggle_animate(self):
        self.anim_enabled = not self.anim_enabled
        if self.anim_enabled:
            self.anim_time = 0.0

    def set_status(self, msg, seconds=2.5):
        self.status_msg = msg
        self.status_until = time.time() + seconds

    # ------------------------------------------------------------- custom editing

    def _browse_photo_dialog(self):
        """Native file-picker for the Photo engine. Returns True if it
        handled the request (picked a file, fitted it, or the user
        cancelled) - False means it couldn't even open a dialog, and the
        caller should fall back to manual path entry."""
        if os.environ.get("SDL_VIDEODRIVER") == "dummy":
            return False  # headless/test run (see tests/conftest.py) - never block on a real dialog
        try:
            import tkinter as tk
            from tkinter import filedialog
        except Exception:  # noqa: BLE001 - tkinter may simply not be installed
            return False
        try:
            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            initial_dir = os.path.dirname(self.photo_state.get("path") or "") or os.path.expanduser("~")
            path = filedialog.askopenfilename(
                title="Choose a photo",
                initialdir=initial_dir,
                filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.gif *.webp"), ("All files", "*.*")],
            )
            root.destroy()
        except Exception:  # noqa: BLE001 - e.g. no window system tkinter can attach to
            return False
        if not path:
            self.set_status("No file chosen")
            return True
        err = self.load_photo(path)
        if err:
            self.set_status(err, seconds=4)
        else:
            self.mark_dirty()
            self.set_status(f"Fitted {os.path.basename(path)}")
        return True

    def start_edit(self):
        engine = self.engine
        state = self.state
        if engine == "photo":
            if self._browse_photo_dialog():
                return
            box = TextInput("image path =", self.photo_state.get("path") or "", self.font)
            self.edit_fields = [("path", box)]
            self.edit_focus = 0
            box.start()
            self.editing = True
            return
        if engine == "curve":
            if not state.is_custom:
                state.preset_idx = state.preset_list.index("custom")
                state.selected_param = 0
            self._edit_curve_equation(new=False)
            return
        if not state.is_custom:
            state.preset_idx = state.preset_list.index("custom")
            state.selected_param = 0
        fields = {
            "attractor": [("x_expr", "x' ="), ("y_expr", "y' =")],
            "fractal": [("z_expr", "z =")],
        }[engine]
        self.edit_fields = []
        for key, label in fields:
            box = TextInput(label, self.custom_exprs[engine].get(key, ""), self.font)
            self.edit_fields.append((key, box))
        self.edit_focus = 0
        self.edit_fields[0][1].start()
        self.editing = True

    def _var_names_for(self, engine, key):
        if engine == "curve":
            return ("t", "T")
        if engine == "attractor":
            return ("x", "y", "p1", "p2", "p3", "p4")
        return ("z", "c")

    # ------------------------------------------------------- curve equation list

    def _edit_curve_equation(self, new):
        eqs = self.custom_exprs["curve"]["equations"]
        sel = self.custom_exprs["curve"]["selected"]
        if new or not eqs:
            initial_x, initial_y = "", ""
            self._editing_eq_index = None
        else:
            initial_x, initial_y = eqs[sel]["x_expr"], eqs[sel]["y_expr"]
            self._editing_eq_index = sel
        box_x = TextInput("x(t) =", initial_x, self.font)
        box_y = TextInput("y(t) =", initial_y, self.font)
        self.edit_fields = [("x_expr", box_x), ("y_expr", box_y)]
        self.edit_focus = 0
        box_x.start()
        self.editing = True

    def add_curve_equation(self):
        if self.engine != "curve":
            return
        state = self.state
        if not state.is_custom:
            state.preset_idx = state.preset_list.index("custom")
            state.selected_param = 0
        self._edit_curve_equation(new=True)

    def cycle_curve_equation(self, direction):
        eqs = self.custom_exprs["curve"]["equations"]
        if not eqs:
            return
        sel = self.custom_exprs["curve"]["selected"]
        self.custom_exprs["curve"]["selected"] = (sel + direction) % len(eqs)

    def delete_curve_equation(self):
        eqs = self.custom_exprs["curve"]["equations"]
        if not eqs:
            return
        sel = self.custom_exprs["curve"]["selected"]
        del eqs[sel]
        self.custom_exprs["curve"]["selected"] = min(sel, max(len(eqs) - 1, 0))
        self.mark_dirty()

    def toggle_curve_equation_visibility(self):
        eqs = self.custom_exprs["curve"]["equations"]
        if not eqs:
            return
        sel = self.custom_exprs["curve"]["selected"]
        eqs[sel]["visible"] = not eqs[sel].get("visible", True)
        self.mark_dirty()

    def _fit_photo_method(self, path, method):
        if method == "gates":
            arr = photo_gates.load_image(path)
            return {"terms": photo_gates.fit_terms(arr)}
        arr = photo_formula.load_image(path)
        channels, src_hw = photo_formula.fit_terms(arr)
        return {"channels": channels, "src_hw": src_hw}

    def load_photo(self, path, reset_terms=True):
        """Fit `path` using the current Photo preset (dct or gates). Returns
        an error string on failure, or None on success."""
        method = self.states["photo"].preset_name
        try:
            fitted = self._fit_photo_method(path, method)
        except Exception as exc:  # noqa: BLE001 - surfacing any load/decode error to the UI
            return f"couldn't load image: {exc}"
        self.photo_state = {"path": path, "dct": None, "gates": None}
        self.photo_state[method] = fitted
        if reset_terms:
            default = PHOTO_DEFAULT_REGIONS if method == "gates" else PHOTO_DEFAULT_TERMS
            self.states["photo"].param_cache[method] = {"num_terms": default}
        return None

    def ensure_photo_fit(self):
        """Lazily fit the current Photo preset's method if a photo is loaded
        but this particular method hasn't been fit yet (e.g. just switched
        from dct to gates on an already-loaded photo)."""
        method = self.states["photo"].preset_name
        path = self.photo_state.get("path")
        if not path or self.photo_state.get(method) is not None:
            return
        try:
            self.photo_state[method] = self._fit_photo_method(path, method)
        except Exception as exc:  # noqa: BLE001 - surfacing any fit error to the UI
            self.set_status(f"couldn't fit: {exc}", seconds=4)

    def submit_edit(self):
        engine = self.engine
        if engine == "photo":
            path = self.edit_fields[0][1].text.strip()
            err = self.load_photo(path)
            self.edit_fields[0][1].error = err
            if err:
                return
            self.editing = False
            self.edit_fields[0][1].stop()
            self.mark_dirty()
            self.set_status(f"Fitted {os.path.basename(path)}")
            return
        if engine == "curve":
            x_box, y_box = self.edit_fields[0][1], self.edit_fields[1][1]
            err_x = safe_eval.check_expr(x_box.text, ("t", "T"))
            err_y = safe_eval.check_expr(y_box.text, ("t", "T"))
            x_box.error, y_box.error = err_x, err_y
            if err_x or err_y:
                return
            eqs = self.custom_exprs["curve"]["equations"]
            new_eq = {"x_expr": x_box.text, "y_expr": y_box.text, "visible": True}
            if self._editing_eq_index is None:
                eqs.append(new_eq)
                self.custom_exprs["curve"]["selected"] = len(eqs) - 1
            else:
                eqs[self._editing_eq_index] = new_eq
            self.editing = False
            x_box.stop()
            y_box.stop()
            self.mark_dirty()
            self.set_status("Equation applied")
            return
        ok = True
        for key, box in self.edit_fields:
            err = safe_eval.check_expr(box.text, self._var_names_for(engine, key))
            box.error = err
            if err:
                ok = False
        if not ok:
            return
        for key, box in self.edit_fields:
            self.custom_exprs[engine][key] = box.text
        self.editing = False
        for _, box in self.edit_fields:
            box.stop()
        self.mark_dirty()
        self.set_status("Custom equation applied")

    def cancel_edit(self):
        for _, box in self.edit_fields:
            box.stop()
        self.editing = False

    def handle_edit_event(self, event):
        if event.type == pygame.KEYDOWN and event.key == pygame.K_TAB:
            self.edit_fields[self.edit_focus][1].stop()
            self.edit_focus = (self.edit_focus + 1) % len(self.edit_fields)
            self.edit_fields[self.edit_focus][1].start()
            return
        result = self.edit_fields[self.edit_focus][1].handle_event(event)
        if result == "submit":
            self.submit_edit()
        elif result == "cancel":
            self.cancel_edit()

    # ------------------------------------------------------------------- compute

    def _effective_T(self):
        return self.anim_time if self.anim_enabled else 0.0

    def compute_raw(self):
        engine = self.engine
        state = self.state
        name = state.preset_name
        params, _, _, _, animate_fn = self.current_param_config()
        T = self._effective_T()

        if engine == "curve":
            if name == "custom":
                series = []
                for eq in self.custom_exprs["curve"]["equations"]:
                    if not eq.get("visible", True):
                        continue
                    try:
                        x, y = curves.render_curve(eq["x_expr"], eq["y_expr"], {}, (0.0, 2 * np.pi), T=T)
                    except safe_eval.UnsafeExpression:
                        continue  # validated at submit time; stay defensive anyway
                    series.append((x, y))
                return {"kind": "curve_multi", "series": series}
            x, y = curves.render_preset(name, params, T=T, animate=self.anim_enabled)
            return {"kind": "curve", "x": x, "y": y}

        if engine == "attractor":
            if name == "custom":
                x_expr = self.custom_exprs["attractor"]["x_expr"]
                y_expr = self.custom_exprs["attractor"]["y_expr"]
                x, y = attractors.render_map(x_expr, y_expr, params, ATTRACTOR_LIVE_POINTS)
            elif name == "lorenz":
                x, y = attractors.render_lorenz(params, ATTRACTOR_LIVE_POINTS)
            else:
                x, y = attractors.render_preset(name, params, ATTRACTOR_LIVE_POINTS, T=T,
                                                 animate=self.anim_enabled)
            return {"kind": "points", "x": x, "y": y}

        if engine == "fractal":
            w, h = FRACTAL_LIVE_SIZE
            if name == "custom":
                z_expr = self.custom_exprs["fractal"]["z_expr"]
                field = fractals.render_custom(w, h, z_expr, params)
            elif name == "mandelbrot":
                field = fractals.render_mandelbrot(w, h, params)
            else:
                field = fractals.render_julia(w, h, params)
            return {"kind": "field", "field": field}

        if engine == "photo":
            data = self.photo_state.get(name)
            if data is None:
                return {"kind": "photo_empty"}
            w, h = PHOTO_LIVE_SIZE
            num_terms = int(params["num_terms"])
            if name == "gates":
                img = photo_gates.render(data["terms"], w, h, num_terms)
            else:
                img = photo_formula.render(data["channels"], data["src_hw"], w, h, num_terms)
            return {"kind": "photo", "img": img}

        if engine == "identity":
            terms = identity_art.build_terms(name, params, T=T)
            w, h = IDENTITY_LIVE_SIZE
            xg, yg = np.meshgrid(np.linspace(0.0, 1.0, w), np.linspace(0.0, 1.0, h))
            img = self._render_identity_terms(terms, xg, yg)
            return {"kind": "photo", "img": img}

        raise AssertionError(engine)

    def structural_animation_applies(self):
        _, _, _, _, animate_fn = self.current_param_config()
        return animate_fn is not None or self.engine in ("curve", "identity")

    # -------------------------------------------------------------------- draw

    def draw_from_raw(self, raw):
        pal = palette.PALETTE_NAMES[self.palette_idx]
        surface = pygame.Surface(CANVAS_RECT.size)
        surface.fill((8, 8, 14))

        if raw["kind"] == "curve":
            self._draw_curve(surface, raw["x"], raw["y"], pal)
        elif raw["kind"] == "curve_multi":
            self._draw_curve_multi(surface, raw["series"])
        elif raw["kind"] == "points":
            self._draw_points(surface, raw["x"], raw["y"], pal)
        elif raw["kind"] == "field":
            self._draw_field(surface, raw["field"], pal)
        elif raw["kind"] == "photo":
            self._draw_photo(surface, raw["img"])
        elif raw["kind"] == "photo_empty":
            msg = self.font.render("No image loaded -- press E and type a photo path", True, (150, 150, 170))
            surface.blit(msg, (surface.get_width() // 2 - msg.get_width() // 2, surface.get_height() // 2))
        return surface

    def _compute_fit(self, x, y, pad=0.08):
        w, h = CANVAS_RECT.size
        xmin, xmax = np.min(x), np.max(x)
        ymin, ymax = np.min(y), np.max(y)
        span = max(xmax - xmin, ymax - ymin, 1e-6)
        cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
        scale = (min(w, h) * (1 - 2 * pad)) / span
        return cx, cy, scale

    def _apply_fit(self, x, y, cx, cy, scale):
        w, h = CANVAS_RECT.size
        sx = w / 2 + (x - cx) * scale
        sy = h / 2 - (y - cy) * scale
        return sx, sy

    def _fit_to_canvas(self, x, y, pad=0.08):
        cx, cy, scale = self._compute_fit(x, y, pad)
        return self._apply_fit(x, y, cx, cy, scale)

    def _draw_curve(self, surface, x, y, pal):
        sx, sy = self._fit_to_canvas(x, y)
        n = len(sx)
        bands = 60
        band_size = max(n // bands, 2)
        for start in range(0, n - 1, band_size):
            end = min(start + band_size + 1, n)
            frac = start / n
            color = tuple(int(c) for c in palette.apply_palette(pal, np.array([frac]), self.phase)[0])
            pts = list(zip(sx[start:end], sy[start:end]))
            if len(pts) >= 2:
                pygame.draw.lines(surface, color, False, pts, 2)

    def _draw_curve_multi(self, surface, series):
        if not series:
            msg = self.font.render("No equations yet -- press N to add one", True, (150, 150, 170))
            surface.blit(msg, (surface.get_width() // 2 - msg.get_width() // 2, surface.get_height() // 2))
            return
        all_x = np.concatenate([s[0] for s in series])
        all_y = np.concatenate([s[1] for s in series])
        cx, cy, scale = self._compute_fit(all_x, all_y)
        for i, (x, y) in enumerate(series):
            sx, sy = self._apply_fit(x, y, cx, cy, scale)
            color = DESMOS_COLORS[i % len(DESMOS_COLORS)]
            pts = list(zip(sx, sy))
            if len(pts) >= 2:
                pygame.draw.lines(surface, color, False, pts, 2)

    def _draw_points(self, surface, x, y, pal):
        w, h = CANVAS_RECT.size
        sx, sy = self._fit_to_canvas(x, y)
        finite = np.isfinite(sx) & np.isfinite(sy)
        sx, sy = sx[finite], sy[finite]
        bins_x, bins_y = w // 2, h // 2
        hist, _, _ = np.histogram2d(sx, sy, bins=(bins_x, bins_y),
                                     range=[[0, w], [0, h]])
        hist = np.log1p(hist)
        maxv = hist.max()
        norm = hist / maxv if maxv > 0 else hist
        rgb = palette.apply_palette(pal, norm, self.phase)
        img = pygame.surfarray.make_surface(rgb)
        img = pygame.transform.smoothscale(img, (w, h))
        surface.blit(img, (0, 0))

    def _draw_field(self, surface, field, pal):
        w, h = CANVAS_RECT.size
        rgb = palette.apply_palette(pal, field, self.phase)
        rgb = rgb.transpose(1, 0, 2)  # (H,W,3) -> (W,H,3) for surfarray
        img = pygame.surfarray.make_surface(rgb)
        img = pygame.transform.smoothscale(img, (w, h))
        surface.blit(img, (0, 0))

    def _render_identity_terms(self, terms, xg, yg):
        """identity_art.build_terms returns either a flat ellipse-term list
        (sunflower/starburst) or a {"ellipse": [...], "leaf": [...]} dict
        (peacock, which needs curved feather shapes) - dispatch accordingly."""
        if isinstance(terms, dict):
            return gates.render_mixed_blend(terms["ellipse"], terms["leaf"], xg, yg)
        return gates.render_blend(terms, xg, yg)

    def _count_identity_terms(self, terms):
        if isinstance(terms, dict):
            return len(terms["ellipse"]) + len(terms["leaf"])
        return len(terms)

    def _draw_photo(self, surface, img):
        w, h = CANVAS_RECT.size
        rgb = (np.clip(img, 0.0, 1.0) * 255).astype(np.uint8).transpose(1, 0, 2)  # (H,W,3) -> (W,H,3)
        pg_img = pygame.surfarray.make_surface(rgb)
        pg_img = pygame.transform.smoothscale(pg_img, (w, h))
        surface.blit(pg_img, (0, 0))

    def render_high_quality(self):
        """Re-render the current piece at higher fidelity for saving/export."""
        engine = self.engine
        state = self.state
        name = state.preset_name
        params, _, _, _, _ = self.current_param_config()
        pal = palette.PALETTE_NAMES[self.palette_idx]
        w, h = CANVAS_RECT.size

        if engine == "curve":
            raw = self.compute_raw()
            surface = pygame.Surface((w, h))
            surface.fill((8, 8, 14))
            if raw["kind"] == "curve_multi":
                self._draw_curve_multi(surface, raw["series"])
            else:
                self._draw_curve(surface, raw["x"], raw["y"], pal)
            return surface

        if engine == "attractor":
            if name == "custom":
                x, y = attractors.render_map(self.custom_exprs["attractor"]["x_expr"],
                                              self.custom_exprs["attractor"]["y_expr"],
                                              params, attractors.HQ_N_POINTS)
            elif name == "lorenz":
                x, y = attractors.render_lorenz(params, attractors.HQ_N_POINTS)
            else:
                x, y = attractors.render_preset(name, params, attractors.HQ_N_POINTS,
                                                 T=self._effective_T(), animate=self.anim_enabled)
            surface = pygame.Surface((w, h))
            surface.fill((8, 8, 14))
            self._draw_points(surface, x, y, pal)
            return surface

        if engine == "photo":
            surface = pygame.Surface((w, h))
            surface.fill((8, 8, 14))
            data = self.photo_state.get(name)
            if data is not None:
                num_terms = int(params["num_terms"])
                if name == "gates":
                    img = photo_gates.render(data["terms"], w, h, num_terms)
                else:
                    img = photo_formula.render(data["channels"], data["src_hw"], w, h, num_terms)
                self._draw_photo(surface, img)
            return surface

        if engine == "identity":
            surface = pygame.Surface((w, h))
            surface.fill((8, 8, 14))
            terms = identity_art.build_terms(name, params, T=self._effective_T())
            xg, yg = np.meshgrid(np.linspace(0.0, 1.0, w), np.linspace(0.0, 1.0, h))
            img = self._render_identity_terms(terms, xg, yg)
            self._draw_photo(surface, img)
            return surface

        hw, hh = w * HQ_SCALE, h * HQ_SCALE
        hq_params = dict(params)
        hq_params["max_iter"] = min(params.get("max_iter", 120) * 1.5, 400)
        if name == "custom":
            field = fractals.render_custom(hw, hh, self.custom_exprs["fractal"]["z_expr"], hq_params)
        elif name == "mandelbrot":
            field = fractals.render_mandelbrot(hw, hh, hq_params)
        else:
            field = fractals.render_julia(hw, hh, hq_params)
        rgb = palette.apply_palette(pal, field, self.phase).transpose(1, 0, 2)
        img = pygame.surfarray.make_surface(rgb)
        return pygame.transform.smoothscale(img, (w, h))

    def current_metadata(self):
        engine = self.engine
        state = self.state
        name = state.preset_name
        params, _, _, _, _ = self.current_param_config()
        meta = {
            "engine": engine,
            "preset": name,
            "params": {k: float(v) for k, v in params.items()},
            "palette": palette.PALETTE_NAMES[self.palette_idx],
        }
        if state.is_custom:
            meta["custom_exprs"] = dict(self.custom_exprs[engine])
        if engine == "photo":
            meta["photo_path"] = self.photo_state.get("path")
        return meta

    # ------------------------------------------------------------------- HUD

    def _truncate_to_width(self, text, max_px):
        if self.font.size(text)[0] <= max_px:
            return text
        while text and self.font.size(text + "...")[0] > max_px:
            text = text[:-1]
        return text + "..." if text else "..."

    def draw_hud(self):
        state = self.state
        name = state.preset_name
        params, order, _, rng, _ = self.current_param_config()
        pal = palette.PALETTE_NAMES[self.palette_idx]

        is_curve_custom = self.engine == "curve" and name == "custom"
        if self.engine == "photo":
            path = self.photo_state.get("path")
            method = "DCT (cosine series)" if name == "dct" else "Gates (region fit)"
            img_label = os.path.basename(path) if path else "(no image loaded -- press E)"
            header = f"[Photo: {method}]  {img_label}   (Tab: switch method)"
        elif self.engine == "identity":
            total_terms = self._count_identity_terms(identity_art.build_terms(name, params))
            header = f"[Identity: {name}]  {total_terms} functions total"
        elif is_curve_custom:
            n = len(self.custom_exprs["curve"]["equations"])
            header = f"[Curves: Custom]  {n} total equation(s)"
        else:
            header = f"[{ENGINE_LABELS[self.engine]}]  preset: {name}   palette: {pal}"
        lines = [header + f"   {'ANIM' if self.anim_enabled else ''}"]
        swatch_lines = {}  # line index -> RGB color to draw a small swatch next to
        if is_curve_custom:
            eqs = self.custom_exprs["curve"]["equations"]
            sel = self.custom_exprs["curve"]["selected"]
            if not eqs:
                lines.append("  (no equations yet -- press N to add one)")
            for i, eq in enumerate(eqs):
                marker = ">" if i == sel else " "
                vis = "" if eq.get("visible", True) else "  (hidden)"
                lines.append(f" {marker} x={eq['x_expr']}  y={eq['y_expr']}{vis}")
                swatch_lines[len(lines) - 1] = DESMOS_COLORS[i % len(DESMOS_COLORS)]
        else:
            for i, pname in enumerate(order):
                marker = ">" if i == self.state.selected_param else " "
                if pname == "num_terms":
                    lo, hi = rng.get(pname, (0, 0))
                    value = f"{int(params[pname])}  (max {int(hi)})"
                else:
                    value = f"{params[pname]:.4f}"
                lines.append(f" {marker} {pname} = {value}")
            if not order:
                lines.append("  (no sliders in custom mode -- press E to edit the formula)")

        # HELP_TEXT is static, so its width is measured once here and used to
        # cap the params/equation panel below it can't grow - no matter how
        # long an equation or preset name gets - into the help panel's space.
        help_w = max(520, 20 + max(self.font.size(line)[0] for line in HELP_TEXT))
        max_panel_w = (WINDOW_SIZE[0] - help_w - 30) if self.show_help else (WINDOW_SIZE[0] - 20)

        text_indent = 22 if swatch_lines else 10
        lines = [self._truncate_to_width(line, max_panel_w - text_indent - 2) for line in lines]
        panel_h = 22 + 18 * len(lines)
        panel_w = max(360, min(max_panel_w, text_indent + 2 + max(self.font.size(line)[0] for line in lines)))
        panel = pygame.Surface((panel_w, panel_h), pygame.SRCALPHA)
        panel.fill((10, 10, 18, 190))
        for i, text in enumerate(lines):
            color = (255, 220, 140) if i == 0 else (220, 220, 230)
            surf = self.font.render(text, True, color)
            panel.blit(surf, (text_indent, 8 + 18 * i))
            if i in swatch_lines:
                pygame.draw.rect(panel, swatch_lines[i], pygame.Rect(8, 10 + 18 * i, 10, 10))
        self.screen.blit(panel, (10, 10))

        if self.show_help:
            help_h = 20 + 18 * len(HELP_TEXT)
            help_panel = pygame.Surface((help_w, help_h), pygame.SRCALPHA)
            help_panel.fill((10, 10, 18, 190))
            for i, text in enumerate(HELP_TEXT):
                surf = self.font.render(text, True, (200, 220, 255))
                help_panel.blit(surf, (10, 8 + 18 * i))
            self.screen.blit(help_panel, (WINDOW_SIZE[0] - help_w - 10, 10))

        if self.status_msg and time.time() < self.status_until:
            surf = self.font_bold.render(self.status_msg, True, (140, 255, 160))
            self.screen.blit(surf, (10, WINDOW_SIZE[1] - 30))

        if self.editing:
            edit_h = 70 * len(self.edit_fields) + 10
            edit_panel = pygame.Surface((560, edit_h), pygame.SRCALPHA)
            edit_panel.fill((5, 5, 10, 225))
            self.screen.blit(edit_panel, (WINDOW_SIZE[0] // 2 - 280, WINDOW_SIZE[1] // 2 - edit_h // 2))
            base_y = WINDOW_SIZE[1] // 2 - edit_h // 2 + 25
            for i, (_, box) in enumerate(self.edit_fields):
                box.draw(self.screen, (WINDOW_SIZE[0] // 2 - 260, base_y + i * 70))
            hint = self.font.render("Enter: apply     Tab: next field     Esc: cancel", True, (180, 180, 200))
            self.screen.blit(hint, (WINDOW_SIZE[0] // 2 - 260, base_y + 70 * len(self.edit_fields) - 15))

    # --------------------------------------------------------------- gallery UI

    def open_gallery(self):
        self.gallery_entries = gallery.list_gallery()
        self.gallery_idx = 0
        self.mode = "gallery"

    def load_gallery_entry(self, meta):
        engine = meta["engine"]
        self.engine_idx = ENGINES.index(engine)
        state = self.states[engine]
        preset = meta["preset"]
        if preset not in state.preset_list:
            return
        state.preset_idx = state.preset_list.index(preset)
        state.selected_param = 0
        if preset == "custom" and "custom_exprs" in meta:
            self.custom_exprs[engine].update(meta["custom_exprs"])
        state.param_cache[preset] = dict(meta.get("params", {}))
        if meta.get("palette") in palette.PALETTE_NAMES:
            self.palette_idx = palette.PALETTE_NAMES.index(meta["palette"])
        self.mode = "app"
        if engine == "photo" and meta.get("photo_path"):
            err = self.load_photo(meta["photo_path"], reset_terms=False)
            if err:
                self.set_status(err, seconds=4)
                return
        self.mark_dirty()
        self.set_status(f"Loaded {preset} from gallery")

    def draw_gallery(self):
        self.screen.fill((10, 10, 16))
        title = self.font_bold.render(
            f"Gallery ({len(self.gallery_entries)})  --  Up/Down select, Enter load, Del remove, Esc back",
            True, (220, 220, 240))
        self.screen.blit(title, (10, 10))

        if not self.gallery_entries:
            msg = self.font.render("No saved pieces yet -- press S in the app to save one.", True, (170, 170, 190))
            self.screen.blit(msg, (10, 50))
            return

        thumb_w, thumb_h = 220, 154
        cols = 4
        for i, meta in enumerate(self.gallery_entries):
            col, row = i % cols, i // cols
            x = 10 + col * (thumb_w + 12)
            y = 40 + row * (thumb_h + 34)
            rect = pygame.Rect(x, y, thumb_w, thumb_h)
            if os.path.exists(meta["png_path"]):
                try:
                    img = pygame.image.load(meta["png_path"])
                    img = pygame.transform.smoothscale(img, (thumb_w, thumb_h))
                    self.screen.blit(img, rect)
                except pygame.error:
                    pygame.draw.rect(self.screen, (40, 40, 50), rect)
            border = (255, 220, 120) if i == self.gallery_idx else (70, 70, 90)
            pygame.draw.rect(self.screen, border, rect, width=2)
            label = self.font.render(f"{meta['engine']}/{meta['preset']}", True, (200, 200, 220))
            self.screen.blit(label, (x, y + thumb_h + 2))

    def handle_gallery_event(self, event):
        if event.type != pygame.KEYDOWN:
            return
        cols = 4
        n = len(self.gallery_entries)
        if event.key == pygame.K_ESCAPE:
            self.mode = "app"
        elif event.key == pygame.K_RETURN and n:
            self.load_gallery_entry(self.gallery_entries[self.gallery_idx])
        elif event.key == pygame.K_DELETE and n:
            gallery.delete_entry(self.gallery_entries[self.gallery_idx])
            self.gallery_entries = gallery.list_gallery()
            self.gallery_idx = min(self.gallery_idx, max(len(self.gallery_entries) - 1, 0))
        elif n:
            if event.key in (pygame.K_RIGHT,):
                self.gallery_idx = (self.gallery_idx + 1) % n
            elif event.key in (pygame.K_LEFT,):
                self.gallery_idx = (self.gallery_idx - 1) % n
            elif event.key == pygame.K_DOWN:
                self.gallery_idx = min(self.gallery_idx + cols, n - 1)
            elif event.key == pygame.K_UP:
                self.gallery_idx = max(self.gallery_idx - cols, 0)

    # --------------------------------------------------------------- main loop

    def handle_app_event(self, event):
        if event.type != pygame.KEYDOWN:
            return
        key = event.key
        mods = pygame.key.get_mods()
        if key == pygame.K_1:
            self.switch_engine(0)
        elif key == pygame.K_2:
            self.switch_engine(1)
        elif key == pygame.K_3:
            self.switch_engine(2)
        elif key == pygame.K_4:
            self.switch_engine(3)
        elif key == pygame.K_5:
            self.switch_engine(4)
        elif key == pygame.K_TAB:
            self.cycle_preset(-1 if mods & pygame.KMOD_SHIFT else 1)
        elif key == pygame.K_COMMA:
            self.cycle_param(-1)
        elif key == pygame.K_PERIOD:
            self.cycle_param(1)
        elif key == pygame.K_LEFT:
            self.adjust_param(-1, big=bool(mods & pygame.KMOD_SHIFT))
        elif key == pygame.K_RIGHT:
            self.adjust_param(1, big=bool(mods & pygame.KMOD_SHIFT))
        elif key == pygame.K_UP:
            if self._curve_custom_has_equations():
                self.cycle_curve_equation(-1)
            else:
                self.adjust_param(1, big=True)
        elif key == pygame.K_DOWN:
            if self._curve_custom_has_equations():
                self.cycle_curve_equation(1)
            else:
                self.adjust_param(-1, big=True)
        elif key == pygame.K_r:
            self.randomize()
        elif key == pygame.K_e:
            self.start_edit()
        elif key == pygame.K_n:
            self.add_curve_equation()
        elif key == pygame.K_v:
            if self._curve_custom_has_equations():
                self.toggle_curve_equation_visibility()
        elif key == pygame.K_DELETE:
            if self._curve_custom_has_equations():
                self.delete_curve_equation()
        elif key == pygame.K_c:
            self.cycle_palette(1)
        elif key == pygame.K_SPACE:
            self.toggle_animate()
        elif key == pygame.K_s:
            self.save_current()
        elif key == pygame.K_x:
            self.export_current()
        elif key == pygame.K_g:
            self.open_gallery()
        elif key == pygame.K_h:
            self.show_help = not self.show_help
        elif key in (pygame.K_q, pygame.K_ESCAPE):
            self.running = False

    def _curve_custom_has_equations(self):
        return (self.engine == "curve" and self.state.is_custom
                and bool(self.custom_exprs["curve"]["equations"]))

    def _formula_caption(self):
        """(title, formula_text) for the current engine/preset's explicit
        formula, or None if this engine doesn't produce one (curves/
        attractors/fractals describe a formula the user typed, which
        doesn't need restating - Photo and Identity generate one)."""
        name = self.state.preset_name
        if self.engine == "photo":
            data = self.photo_state.get(name)
            if data is None:
                return None
            params, _, _, _, _ = self.current_param_config()
            num_terms = int(params["num_terms"])
            path = self.photo_state.get("path")
            method_label = "DCT cosine series" if name == "dct" else "gated ellipse regions"
            title = (f"{os.path.basename(path) if path else 'Photo'} - "
                     f"reconstructed via {method_label} ({num_terms} terms) - Math Art Generator")
            if name == "gates":
                text = photo_gates.formula_text(data["terms"], num_terms)
            else:
                text = photo_formula.formula_text(data["channels"], num_terms)
            return title, text
        if self.engine == "identity":
            params, _, _, _, _ = self.current_param_config()
            total = self._count_identity_terms(identity_art.build_terms(name, params))
            title = f"{identity_art.PRESETS[name]['label']} ({total} functions) - Math Art Generator"
            text = identity_art.formula_text(name, params)
            return title, text
        return None

    def _write_photo_formula(self, png_path):
        caption = self._formula_caption()
        if caption is None:
            return
        _, text = caption
        with open(os.path.splitext(png_path)[0] + ".formula.txt", "w") as f:
            f.write(text)

    def _wrap_text(self, text, font, max_width):
        lines = []
        for paragraph in text.split("\n"):
            if not paragraph:
                lines.append("")
                continue
            words = paragraph.split(" ")
            current = ""
            for word in words:
                trial = f"{current} {word}".strip()
                if font.size(trial)[0] <= max_width or not current:
                    current = trial
                else:
                    lines.append(current)
                    current = word
            lines.append(current)
        return lines

    def _compose_with_caption(self, artwork, title, formula_text):
        """Like Yeganeh's own pieces: the artwork on top, with its title and
        the actual generating formula printed below it in one image."""
        pad = 20
        title_font = pygame.font.SysFont("monospace", 18, bold=True)
        body_font = pygame.font.SysFont("monospace", 13)
        w = artwork.get_width()
        wrapped_title = self._wrap_text(title, title_font, w - 2 * pad)
        wrapped_body = self._wrap_text(formula_text, body_font, w - 2 * pad)
        title_h = title_font.get_linesize()
        body_h = body_font.get_linesize()
        caption_h = pad * 2 + len(wrapped_title) * title_h + 10 + len(wrapped_body) * body_h

        combined = pygame.Surface((w, artwork.get_height() + caption_h))
        combined.fill((250, 250, 248))
        combined.blit(artwork, (0, 0))

        y = artwork.get_height() + pad
        for line in wrapped_title:
            surf = title_font.render(line, True, (15, 15, 15))
            combined.blit(surf, (pad, y))
            y += title_h
        y += 10
        for line in wrapped_body:
            surf = body_font.render(line, True, (40, 40, 40))
            combined.blit(surf, (pad, y))
            y += body_h
        return combined

    def _show_rendering_status(self):
        """High term/iteration counts can take several seconds to render at
        full resolution - flip an immediate status frame first so a save/
        export doesn't look like the app just hung."""
        self.screen.fill((8, 8, 14))
        msg = self.font_bold.render("Rendering high-quality version...", True, (255, 220, 140))
        self.screen.blit(msg, (WINDOW_SIZE[0] // 2 - msg.get_width() // 2, WINDOW_SIZE[1] // 2))
        pygame.display.flip()

    def save_current(self):
        self._show_rendering_status()
        hq = self.render_high_quality()
        png_path, _ = gallery.save_to_gallery(hq, self.current_metadata())
        self._write_photo_formula(png_path)
        self.set_status("Saved to gallery")

    def export_current(self):
        self._show_rendering_status()
        hq = self.render_high_quality()
        caption = self._formula_caption()
        final = self._compose_with_caption(hq, *caption) if caption else hq
        path = gallery.export_image(final, prefix=f"{self.engine}-{self.state.preset_name}")
        self._write_photo_formula(path)
        self.set_status(f"Exported {os.path.basename(path)}")

    def step(self, dt):
        if self.anim_enabled:
            self.anim_time += dt
            self.phase = (self.phase + dt * 0.04) % 1.0

        need_redraw = False
        if self.dirty:
            now = time.time()
            if now - self.last_structural_update >= DIRTY_THROTTLE:
                self.raw_cache = self.compute_raw()
                self.last_structural_update = now
                self.dirty = False
                need_redraw = True
            # else: still dirty: debounced, will retry once the throttle window passes
        elif self.anim_enabled:
            if self.engine == "curve":
                self.raw_cache = self.compute_raw()
                need_redraw = True
            else:
                if (self.structural_animation_applies()
                        and time.time() - self.last_structural_update > RECOMPUTE_INTERVAL):
                    self.raw_cache = self.compute_raw()
                    self.last_structural_update = time.time()
                need_redraw = True

        if need_redraw and self.raw_cache is not None:
            self.rendered_surface = self.draw_from_raw(self.raw_cache)

    def run(self):
        while self.running:
            dt = self.clock.tick(FPS) / 1000.0
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False
                elif self.mode == "gallery":
                    self.handle_gallery_event(event)
                elif self.editing:
                    self.handle_edit_event(event)
                else:
                    self.handle_app_event(event)

            if self.mode == "app":
                self.step(dt)
                if self.rendered_surface is not None:
                    self.screen.blit(self.rendered_surface, (0, 0))
                else:
                    self.screen.fill((8, 8, 14))
                self.draw_hud()
            else:
                self.draw_gallery()

            pygame.display.flip()

        pygame.quit()


def main():
    App().run()


if __name__ == "__main__":
    main()
