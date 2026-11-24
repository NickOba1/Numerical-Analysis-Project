"""Tests for numlib.py — every expected answer comes from Lisbeth's examples.

Run with:  python test_numlib.py
Silence means every claim held. One AssertionError means something broke,
and the message says which claim.

Floats are never compared with ==. Single numbers use abs(a - b) < tol,
arrays use np.allclose. That is the course's recurring lesson, applied here
as the project's standard.
"""

import numpy as np
from numlib import (gauss_solve, is_diagonally_dominant, solution_is_good,
                    find_brackets, bisection, newton)


# ---------------------------------------------------------------
# Lisbeth's Example 1 (session 4). The answer is x = (1, -2, 3).
# ---------------------------------------------------------------
def test_gauss_example1():
    A = np.array([[ 4., -2.,  1.],
                  [-2.,  4., -2.],
                  [ 1., -2.,  4.]])
    b = np.array([11., -16., 17.])

    x = gauss_solve(A, b)

    assert x is not None, "gauss_solve returned None on a solvable system"
    assert np.allclose(x, [1., -2., 3.]), f"expected [1, -2, 3], got {x}"


# ---------------------------------------------------------------
# Her singular Example 2. det(A) is ~0, so there is no single answer.
# gauss_solve should warn and return None rather than a confident number.
# ---------------------------------------------------------------
def test_gauss_singular():
    A = np.array([[3., 2., 1.],
                  [2., 1., 1.],
                  [6., 2., 4.]])
    b = np.array([3., 0., 6.])

    x = gauss_solve(A, b)

    assert x is None, f"singular system should return None, got {x}"


# ---------------------------------------------------------------
# The allocation matrix from our own project data. Already in A form,
# so it must be solvable and the costs must exceed the direct costs.
# ---------------------------------------------------------------
def test_gauss_on_project_data():
    A = np.array([[ 1.00, -0.12, -0.08],
                  [-0.15,  1.00, -0.10],
                  [-0.06, -0.18,  1.00]])
    b = np.array([154920., 108400., 59100.])

    x = gauss_solve(A, b)

    assert x is not None, "the allocation system should be solvable"
    assert np.allclose(A @ x, b), "A @ x does not reproduce b"
    assert all(x > b), "every true cost must exceed its own direct cost"


# ---------------------------------------------------------------
# Her two matrices from session 6. B is A with its rows reordered.
# ---------------------------------------------------------------
def test_diagonal_dominance():
    A = np.array([[-2.,  4., -1.],
                  [ 1., -1.,  3.],
                  [ 4., -2.,  1.]])

    B = np.array([[ 4., -2.,  1.],
                  [-2.,  4., -1.],
                  [ 1., -1.,  3.]])

    assert is_diagonally_dominant(A) is False, "A is not diagonally dominant"
    assert is_diagonally_dominant(B) is True, "B is diagonally dominant"
    assert is_diagonally_dominant(np.eye(3)) is True, "the identity is dominant"


# ---------------------------------------------------------------
# Our own allocation matrix should be dominant by construction:
# the 1s on the diagonal beat the small negatives beside them.
# ---------------------------------------------------------------
def test_project_matrix_is_dominant():
    A = np.array([[ 1.00, -0.12, -0.08],
                  [-0.15,  1.00, -0.10],
                  [-0.06, -0.18,  1.00]])

    assert is_diagonally_dominant(A) is True, \
        "the allocation matrix should be diagonally dominant"


# ---------------------------------------------------------------
# Putting a solution back into the equations.
# ---------------------------------------------------------------
def test_solution_check():
    A = np.array([[ 2., -1.,  0.],
                  [-1.,  2., -1.],
                  [ 0., -1.,  1.]])
    b = np.array([1., 0., 0.])
    good = np.array([1., 1., 1.])
    bad = np.array([1., 1., 2.])

    assert solution_is_good(A, b, good) is True, "the correct answer was rejected"
    assert solution_is_good(A, b, bad) is False, "a wrong answer was accepted"


# ---------------------------------------------------------------
# The reason we never use == on floats. A @ good gives
# [1, 1.1e-16, -1.1e-16], not [1, 0, 0] exactly.
# ---------------------------------------------------------------
def test_exact_equality_would_fail():
    A = np.array([[ 2., -1.,  0.],
                  [-1.,  2., -1.],
                  [ 0., -1.,  1.]])
    b = np.array([1., 0., 0.])

    # The solution is exactly [1, 1, 1], and feeding that back in by hand gives
    # exactly [1, 0, 0] — whole numbers are stored exactly, so nothing drifts.
    # The drift appears once a SOLVER produces the answer: np.linalg.solve
    # returns [1, 1, 1] to sixteen places, and A @ that gives
    # [1, 1.1e-16, -1.1e-16]. That is the case worth pinning down.
    good = np.linalg.solve(A, b)

    assert not np.all(A @ good == b), \
        "if this passes, the float lesson no longer applies and the tolerance " \
        "in solution_is_good can be revisited"
    assert np.allclose(A @ good, b), "the tolerance check should accept it"


# ---------------------------------------------------------------
# Root finding, session 8. Root of f is 2.433538.
# Bisection takes 13 steps from (0, pi); Newton takes 3 from x0 = 2.
# ---------------------------------------------------------------
def f(x):
    return x - (2/3)*np.sin(x) - 2


def df(x):
    return 1 - (2/3)*np.cos(x)


def test_bisection():
    root, steps = bisection(f, 0.0, np.pi)

    assert abs(root - 2.433538) < 1e-4, f"expected root 2.433538, got {root}"
    assert steps == 13, f"expected 13 steps, got {steps}"


def test_bisection_step_count_is_predictable():
    """Each step halves the bracket, so the count is ceil(log2(width/eps))."""
    eps = 0.0005
    predicted = int(np.ceil(np.log2(np.pi / eps)))

    _, steps = bisection(f, 0.0, np.pi, eps)

    assert steps == predicted, f"predicted {predicted} steps, took {steps}"


def test_newton():
    root, steps = newton(f, df, 2.0)

    assert abs(root - 2.433538) < 1e-4, f"expected root 2.433538, got {root}"
    assert steps == 3, f"expected 3 steps, got {steps}"


def test_newton_agrees_with_bisection():
    """Two different methods, one root. They must land in the same place."""
    root_b, _ = bisection(f, 0.0, np.pi)
    root_n, _ = newton(f, df, 2.0)

    assert abs(root_b - root_n) < 1e-3, \
        f"bisection gave {root_b}, Newton gave {root_n}"


# ---------------------------------------------------------------
# Incremental search misses roots closer together than the step size.
# twin has roots at 2.07 and 2.23, which are 0.16 apart.
# ---------------------------------------------------------------
def twin(x):
    return (x - 2.07) * (x - 2.23)


def test_incremental_search_step_size():
    coarse = find_brackets(twin, 0, 5, 0.5)
    fine = find_brackets(twin, 0, 5, 0.1)

    assert len(coarse) == 0, \
        f"a step of 0.5 should step over both roots, found {len(coarse)}"
    assert len(fine) == 2, \
        f"a step of 0.1 should find both roots, found {len(fine)}"


def test_incremental_search_can_miss_a_root_on_a_step_boundary():
    """A step of 0.01 finds only ONE of twin's two roots.

    Not a bug in find_brackets. Walking in steps of 0.01 accumulates floating
    point error, and one boundary lands so close to the root at 2.07 that the
    function value there is effectively zero. The sign test asks whether the
    product of the two ends is NEGATIVE, and a product of zero is not, so the
    crossing goes unnoticed.

    Steps of 0.1 and 0.005 both find both roots. This test exists so nobody
    "fixes" it later without understanding it — it is a real property of the
    method and belongs in the report's limitations section.
    """
    assert len(find_brackets(twin, 0, 5, 0.01)) == 1, \
        "the 0.01 step-boundary case has changed — re-check this finding"
    assert len(find_brackets(twin, 0, 5, 0.005)) == 2, \
        "a step of 0.005 should still find both roots"


def test_incremental_search_finds_the_real_root():
    """f has one root near 2.4335, so a sweep of 0 to 5 should bracket it."""
    brackets = find_brackets(f, 0, 5, 0.5)

    assert len(brackets) == 1, f"expected 1 bracket, found {len(brackets)}"

    lo, hi = brackets[0]
    assert lo < 2.433538 < hi, f"the root is not inside ({lo}, {hi})"


# ---------------------------------------------------------------
# Run them all and report.
# ---------------------------------------------------------------
if __name__ == "__main__":
    tests = [(name, fn) for name, fn in list(globals().items())
             if name.startswith("test_")]

    failures = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  ok      {name}")
        except AssertionError as e:
            failures += 1
            print(f"  FAILED  {name}: {e}")

    print()
    if failures:
        print(f"{failures} of {len(tests)} tests failed")
    else:
        print(f"all {len(tests)} tests passed")
