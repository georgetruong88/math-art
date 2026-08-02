import numpy as np
import pytest

import safe_eval


def test_basic_arithmetic():
    fn = safe_eval.compile_expr("sin(t) + 2*t", ("t",))
    assert fn(t=0.0) == pytest.approx(0.0)
    assert fn(t=np.pi / 2) == pytest.approx(1.0 + np.pi)


def test_vectorized_input():
    fn = safe_eval.compile_expr("t**2", ("t",))
    t = np.linspace(0, 3, 4)
    np.testing.assert_allclose(fn(t=t), [0, 1, 4, 9])


def test_constants_available():
    fn = safe_eval.compile_expr("pi + tau + e", ())
    assert fn() == pytest.approx(np.pi + 2 * np.pi + np.e)


def test_complex_support():
    fn = safe_eval.compile_expr("z**2 + c", ("z", "c"))
    result = fn(z=1 + 1j, c=0.5)
    assert result == pytest.approx((1 + 1j) ** 2 + 0.5)


@pytest.mark.parametrize(
    "expr",
    [
        "__import__('os').system('echo hi')",
        "open('/etc/passwd').read()",
        "(lambda: 1)()",
        "[x for x in range(3)]",
        "t.__class__",
        "exec('1')",
        "os.system('ls')",
    ],
)
def test_rejects_unsafe_expressions(expr):
    with pytest.raises(safe_eval.UnsafeExpression):
        safe_eval.compile_expr(expr, ("t", "os"))


def test_rejects_unknown_function():
    with pytest.raises(safe_eval.UnsafeExpression):
        safe_eval.compile_expr("eval(t)", ("t",))


def test_rejects_unknown_name():
    with pytest.raises(safe_eval.UnsafeExpression):
        safe_eval.compile_expr("t + secret", ("t",))


def test_rejects_empty_expression():
    with pytest.raises(safe_eval.UnsafeExpression):
        safe_eval.compile_expr("   ", ("t",))


def test_check_expr_reports_error_string():
    assert safe_eval.check_expr("sin(t)", ("t",)) is None
    assert safe_eval.check_expr("import os", ("t",)) is not None
    assert safe_eval.check_expr("", ("t",)) is not None
