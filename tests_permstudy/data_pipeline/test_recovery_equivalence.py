"""Synthetic safety holds: these assertions never establish answer correctness."""

import importlib

import pytest


def hold(problem, gold, candidate):
    try:
        module = importlib.import_module("permstudy.data_pipeline.recovery_equivalence")
    except ModuleNotFoundError:
        pytest.fail("contextual equivalence safety hold is not implemented")
    return module.equivalence_hold(problem, gold, candidate)


@pytest.mark.parametrize(
    "problem,gold,candidate,reason",
    [
        ("Choose: A) 9 B) 14 C) 19", "19", "C", "option_value_equivalence_hold"),
        (
            r"Choose A) 6 B) 16 C) 23 D) x+1 E) \sqrt{y}",
            r"\boxed{23}",
            r"\boxed{\text{C}}",
            "option_value_equivalence_hold",
        ),
        (
            r"Choose $\mathrm{(A)\ 9}\qquad\mathrm{(B)\ 14}\qquad\mathrm{(C)\ 19}$",
            r"\boxed{19}",
            r"\boxed{C}",
            "option_value_equivalence_hold",
        ),
        (
            r"Choose (A) $1/2$ (B) $\frac{7}{4}$ (C) $3$",
            "1.75",
            "B",
            "option_value_equivalence_hold",
        ),
        (
            r"Choose $\textbf{(A)}\ 6\qquad\textbf{(B)}\ 16\qquad\textbf{(C)}\ 23$",
            r"\boxed{23}",
            r"\boxed{C}",
            "option_value_equivalence_hold",
        ),
        (
            r"Choose A) 6 B) 16 C) 23 D) x+1 E) \sqrt{y}",
            "23",
            "C",
            "option_value_equivalence_hold",
        ),
        (
            r"Simplify the complex number (4+7i)/(2-i).",
            "-3+4i",
            r"-\frac{21}{7}+\frac{24}{6}i",
            "complex_literal_equivalence_hold",
        ),
        (
            r"Simplify the complex number, where i is the imaginary unit.",
            "i",
            "0+1i",
            "complex_literal_equivalence_hold",
        ),
        (
            r"Simplify $\frac{8+9i}{3-2i}$. Your answer should be of the form $a+bi$, "
            "where a and b are both real numbers and written as improper fractions if necessary.",
            "-5+6i",
            r"-\frac{30}{6}+\frac{42}{7}i",
            "complex_literal_equivalence_hold",
        ),
        (
            "Find the coordinates of the point of intersection of the two planar lines.",
            "(8,-11)",
            r"\begin{pmatrix}8\\-11\end{pmatrix}",
            "point_column_equivalence_hold",
        ),
        (
            "Find the point where the two lines intersect in the plane.",
            r"\begin{bmatrix}\frac{3}{2}\\-4\end{bmatrix}",
            "(1.5,-4)",
            "point_column_equivalence_hold",
        ),
        (
            r"A line is parameterized by $\begin{pmatrix}x\\y\end{pmatrix}="
            r"\begin{pmatrix}2\\5\end{pmatrix}+t\begin{pmatrix}1\\-3\end{pmatrix}$. "
            r"Another line is given similarly. Find the point where the lines intersect.",
            "(8,-11)",
            r"\begin{pmatrix}8\\-11\end{pmatrix}",
            "point_column_equivalence_hold",
        ),
    ],
)
def test_contextual_matches_are_diagnostic_holds(problem, gold, candidate, reason):
    assert hold(problem, gold, candidate) == reason


@pytest.mark.parametrize(
    "problem,gold,candidate",
    [
        ("Choose A) 1 B) 2 C) 7", "19", "C"),
        ("Choose A) 9 B) 14 C) 19 C) 19", "19", "C"),
        ("Choose A) x B) 16 C) 23 C) 23 D) y", "23", "C"),
        ("Choose A) x B) 16 C) 23 or 24 D) y", "23", "C"),
        ("Choose A) 9 C) 19 B) 14", "19", "C"),
        ("Choose A) 9 B) 14 C) 19 or 20", "19", "C"),
        ("Choose A) 9 B) 14 C) x", "19", "C"),
        ("Choose A) 9 B) 14 C) 19", "19", "2C"),
        ("Choose A) 9 B) 14 C) 19", "19", r"\text{2C}"),
        ("Choose A) 9 B) 14 C) 19", "19", r"\text{C}+1"),
        ("Choose A) 9 B) 14 C) 19", "19", "c"),
        ("No choices appear in this question.", "19", "C"),
        ("Simplify the complex number (4+7i)/(2-i).", "-3+4i", "-3+5i"),
        ("Let i be a real variable. Simplify.", "-3+4i", r"-\frac{21}{7}+4i"),
        ("Evaluate this expression.", "-3+4i", "-3+4i"),
        ("Simplify (8+9i)/(3-2i).", "-5+6i", r"-\frac{30}{6}+6i"),
        (
            "Write your answer in the form a+bi, where a and b are variables.",
            "-5+6i",
            r"-\frac{30}{6}+6i",
        ),
        ("Simplify this complex number.", "-3+4i", "-3+4i+0"),
        ("Simplify this complex number.", "-3+4i", r"-3+\frac{1}{0}i"),
        (
            "Find the coordinates of the intersection of two planar lines.",
            "(8,-11)",
            r"\begin{pmatrix}-11\\8\end{pmatrix}",
        ),
        (
            "Compute the matrix product.",
            "(8,-11)",
            r"\begin{pmatrix}8\\-11\end{pmatrix}",
        ),
        ("Find a point on the line.", "(8,-11)", r"\begin{pmatrix}8\\-11\end{pmatrix}"),
        (
            "Find the coordinates of the intersection of two lines.",
            "(8,-11)",
            r"\begin{pmatrix}8\\-11\end{pmatrix}",
        ),
        (
            "Find the point of intersection of two lines in three dimensions.",
            "(8,-11)",
            r"\begin{pmatrix}8\\-11\end{pmatrix}",
        ),
        (
            "Find the coordinates of the intersection of two planar lines.",
            "{8,-11}",
            r"\begin{pmatrix}8\\-11\end{pmatrix}",
        ),
        (
            "Find the coordinates of the intersection of two planar lines.",
            "(8,-11,2)",
            r"\begin{pmatrix}8\\-11\\2\end{pmatrix}",
        ),
        ("unknown text", "unknown text", "unknown text"),
        ("Choose A) 9 B) 14 C) 19", r"\boxed{19}\boxed{19}", "C"),
        ("Choose A) 9 B) 14 C) 19", "19", "C" * 513),
        ("Choose A) 9 B) 14 C) 19", "9" * 513, "C"),
        ("Simplify a complex number.", "__import__('os')", "i"),
    ],
)
def test_unsafe_or_unrecognized_forms_have_no_hold(problem, gold, candidate):
    assert hold(problem, gold, candidate) is None


@pytest.mark.parametrize(
    "args", [(None, "1", "A"), ("problem", 1, "A"), ("problem", "1", [])]
)
def test_nonstring_inputs_are_rejected(args):
    with pytest.raises(TypeError):
        hold(*args)
