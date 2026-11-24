"""Tests for numlib.py — every expected answer comes from Lisbeth's examples."""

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

    # call gauss_solve and store the answer in x
    # YOUR CODE HERE

    # assert that x is close to [1, -2, 3], with a message
    # hint: np.allclose(x, [1., -2., 3.])
    # YOUR CODE HERE


# ---------------------------------------------------------------
# Her singular Example 2. det(A) is ~0, so there is no single answer.
# gauss_solve should warn and return None.
# ---------------------------------------------------------------
def test_gauss_singular():
    A = np.array([[3., 2., 1.],
                  [2., 1., 1.],
                  [6., 2., 4.]])
    b = np.array([3., 0., 6.])

    # assert that gauss_solve returns None here
    # YOUR CODE HERE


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

    # assert A is NOT diagonally dominant
    # YOUR CODE HERE

    # assert B IS diagonally dominant
    # YOUR CODE HERE

    # assert the 3x3 identity is too (np.eye(3))
    # YOUR CODE HERE


# ---------------------------------------------------------------
# Putting a solution back into the equations.
# ---------------------------------------------------------------
def test_solution_check():
    A = np.array([[ 2., -1.,  0.],
                  [-1.,  2., -1.],
                  [ 0., -1.,  1.]])
    b = np.array([1., 0., 0.])
    good = np.array([1., 1., 1.])
    bad  = np.array([1., 1., 2.])

    # assert the good answer passes
    # YOUR CODE HERE

    # assert the bad answer fails
    # YOUR CODE HERE


# ---------------------------------------------------------------
# Root finding, session 8. Root of f is 2.433538.
# Bisection takes 13 steps from (0, pi); Newton takes 3 from x0 = 2.
# ---------------------------------------------------------------
def f(x):
    return x - (2/3)*np.sin(x) - 2

def df(x):
    return 1 - (2/3)*np.cos(x)


def test_bisection():
    # call bisection(f, 0.0, np.pi) — it returns TWO things
    # YOUR CODE HERE

    # assert the root is within 1e-4 of 2.433538
    # YOUR CODE HERE

    # assert it took 13 steps
    # YOUR CODE HERE


def test_newton():
    # call newton(f, df, 2.0) — also returns two things
    # YOUR CODE HERE

    # assert the root is within 1e-4 of 2.433538
    # YOUR CODE HERE

    # assert it took 3 steps
    # YOUR CODE HERE


# ---------------------------------------------------------------
# Incremental search misses roots closer together than the step size.
# ---------------------------------------------------------------
def twin(x):
    return (x - 2.07) * (x - 2.23)


def test_incremental_search_step_size():
    # assert a step of 0.5 finds ZERO brackets in twin between 0 and 5
    # hint: len(find_brackets(...)) == 0
    # YOUR CODE HERE

    # assert a step of 0.01 finds TWO
    # YOUR CODE HERE


# ---------------------------------------------------------------
# Run them all and report.
# ---------------------------------------------------------------
if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok  ", name)
    print("\nall tests passed")
