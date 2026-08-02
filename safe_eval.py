"""Safe evaluator for user-typed math expressions.

Expressions are parsed with `ast` in "eval" mode (statements, imports, and
attribute/subscript access are rejected by construction) and then walked to
confirm every node is one of a small whitelist, every call target is a known
math function, and every free name is either a declared variable or a known
constant. Only after that does it get handed to `eval`, with `__builtins__`
stripped from the globals. This is what lets curve/attractor/fractal formulas
come straight from a text box without risking arbitrary code execution.
"""

import ast
import math

import numpy as np


class UnsafeExpression(ValueError):
    pass


_ALLOWED_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Call,
    ast.Name,
    ast.Constant,
    ast.Load,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.Mod,
    ast.FloorDiv,
    ast.USub,
    ast.UAdd,
)

_SAFE_FUNCS = {
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "asin": np.arcsin,
    "acos": np.arccos,
    "atan": np.arctan,
    "atan2": np.arctan2,
    "sinh": np.sinh,
    "cosh": np.cosh,
    "tanh": np.tanh,
    "exp": np.exp,
    "log": np.log,
    "log10": np.log10,
    "log2": np.log2,
    "sqrt": np.sqrt,
    "abs": np.abs,
    "sign": np.sign,
    "floor": np.floor,
    "ceil": np.ceil,
    "round": np.round,
    "min": np.minimum,
    "max": np.maximum,
    "hypot": np.hypot,
    "angle": np.angle,
    "real": np.real,
    "imag": np.imag,
    "conj": np.conjugate,
    "clip": np.clip,
    "mod": np.mod,
}

_SAFE_CONSTS = {
    "pi": np.pi,
    "e": np.e,
    "tau": 2.0 * np.pi,
    "phi": (1.0 + 5.0**0.5) / 2.0,
    "j": 1j,
    "i": 1j,
}

# Plain-float equivalents of _SAFE_FUNCS/_SAFE_CONSTS. Calling a numpy ufunc
# on a Python scalar carries ~10x the overhead of the equivalent `math` call
# (numpy has to box/unbox a 0-d array each time) - that overhead is invisible
# for one-shot vectorized curve/fractal evaluation, but attractors iterate a
# scalar map hundreds of thousands of times per render, where it dominates.
_SCALAR_FUNCS = {
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "atan2": math.atan2,
    "sinh": math.sinh,
    "cosh": math.cosh,
    "tanh": math.tanh,
    "exp": math.exp,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "sqrt": lambda x: math.sqrt(x) if x >= 0 else float("nan"),
    "abs": abs,
    "sign": lambda x: float((x > 0) - (x < 0)),
    "floor": math.floor,
    "ceil": math.ceil,
    "round": round,
    "min": min,
    "max": max,
    "hypot": math.hypot,
    "angle": lambda x: 0.0 if x >= 0 else math.pi,
    "real": lambda x: x,
    "imag": lambda x: 0.0,
    "conj": lambda x: x,
    "clip": lambda x, lo, hi: min(max(x, lo), hi),
    "mod": math.fmod,
}

_SCALAR_CONSTS = dict(_SAFE_CONSTS)
_SCALAR_CONSTS.update({"j": 0.0, "i": 0.0})  # complex constants aren't meaningful in real-scalar mode


def _validate(node, allowed_names):
    if not isinstance(node, _ALLOWED_NODES):
        raise UnsafeExpression(f"disallowed syntax: {type(node).__name__}")
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_FUNCS:
            name = getattr(node.func, "id", type(node.func).__name__)
            raise UnsafeExpression(f"unknown function: {name}")
        if node.keywords:
            raise UnsafeExpression("keyword arguments are not allowed")
        # Skip node.func itself (it's a validated function name, not a
        # variable) and only recurse into the call's arguments.
        for arg in node.args:
            _validate(arg, allowed_names)
        return
    if isinstance(node, ast.Name):
        if node.id not in allowed_names and node.id not in _SAFE_CONSTS:
            raise UnsafeExpression(f"unknown name: {node.id}")
    for child in ast.iter_child_nodes(node):
        _validate(child, allowed_names)


def compile_expr(expr_str, var_names):
    """Compile a math expression into a callable(**vars) -> ndarray/scalar.

    `var_names` lists the free variables the caller will supply (e.g.
    ("t",) for a parametric curve, ("z", "c") for a fractal formula).
    Raises UnsafeExpression on empty/invalid/disallowed input.
    """
    expr_str = (expr_str or "").strip()
    if not expr_str:
        raise UnsafeExpression("empty expression")
    try:
        tree = ast.parse(expr_str, mode="eval")
    except SyntaxError as exc:
        raise UnsafeExpression(f"syntax error: {exc.msg}") from exc

    allowed_names = set(var_names)
    _validate(tree, allowed_names)
    code = compile(tree, "<expr>", "eval")

    def evaluate(**kwargs):
        env = dict(_SAFE_CONSTS)
        env.update(_SAFE_FUNCS)
        for name in var_names:
            if name in kwargs:
                env[name] = kwargs[name]
        with np.errstate(all="ignore"):
            return eval(code, {"__builtins__": {}}, env)

    evaluate.source = expr_str
    return evaluate


def compile_scalar_expr(expr_str, var_names):
    """Like compile_expr, but evaluates with `math` instead of numpy for fast
    repeated scalar calls (e.g. iterating a chaotic map hundreds of
    thousands of times). Not suitable for complex or array inputs."""
    expr_str = (expr_str or "").strip()
    if not expr_str:
        raise UnsafeExpression("empty expression")
    try:
        tree = ast.parse(expr_str, mode="eval")
    except SyntaxError as exc:
        raise UnsafeExpression(f"syntax error: {exc.msg}") from exc

    allowed_names = set(var_names)
    _validate(tree, allowed_names)
    code = compile(tree, "<expr>", "eval")
    # Reused across calls (not per-call dict(base_env)) since attractor maps
    # call this thousands of times per render and the copy showed up as real
    # overhead; safe because iteration is single-threaded and sequential.
    env = dict(_SCALAR_CONSTS)
    env.update(_SCALAR_FUNCS)
    builtins_ns = {"__builtins__": {}}

    def evaluate(**kwargs):
        for name in var_names:
            if name in kwargs:
                env[name] = kwargs[name]
        return eval(code, builtins_ns, env)

    evaluate.source = expr_str
    return evaluate


def check_expr(expr_str, var_names):
    """Validate + do a smoke-test eval with dummy scalar inputs. Returns an
    error message string, or None if the expression looks usable."""
    try:
        fn = compile_expr(expr_str, var_names)
        dummy = {name: 0.3 for name in var_names}
        result = fn(**dummy)
        if not isinstance(result, (int, float, complex, np.ndarray, np.generic)):
            return f"expression did not produce a number (got {type(result).__name__})"
    except UnsafeExpression as exc:
        return str(exc)
    except Exception as exc:  # noqa: BLE001 - surfacing any eval-time error to the UI
        return f"error: {exc}"
    return None
