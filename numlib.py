"""numlib.py — our own numerical methods, written in sessions 4 to 8.

Everything in this project calls these. NumPy and SciPy are used only to check
them, never to produce an answer.

One rule runs through the whole file: never compare floating-point numbers with
==. Computers cannot store most decimals exactly, so a correct answer can come
out as 1.0000000000000002 and a true zero can come out as -8.88e-16. Every
comparison here uses a tolerance instead.
"""

import numpy as np


# =====================================================================
# Linear systems
# =====================================================================

def gauss_solve(A, b, tol=1e-10, show=False):
    """Solve A x = b by Gauss elimination with scaled partial pivoting.

    Returns the solution as a NumPy array, or None if the matrix is singular
    (has no single solution). Returning None rather than a number is the point:
    np.linalg.solve returns confident nonsense on a singular system.
    """
    # Glue b onto A as an extra column, so row operations hit the right-hand
    # side too and we cannot forget it. reshape(-1, 1) turns the flat b into a
    # tall single column; -1 means "work the number of rows out yourself".
    M = np.hstack([np.array(A, float), np.array(b, float).reshape(-1, 1)])
    n = len(M)

    # The biggest coefficient in each row, ignoring the b column. axis=1 means
    # "across each row". These are the scales that make the pivoting "scaled":
    # a row written in large units should not win on size alone.
    s = np.max(np.abs(M[:, :n]), axis=1)

    # ---- elimination phase: make the matrix upper triangular ----
    for k in range(n - 1):              # k = the pivot row, walking the diagonal

        # Which row at or below k has the biggest entry in column k, measured
        # against the size of its own row? argmax gives the POSITION of the
        # largest value, not the value. The slice starts at k, so add k back on.
        ratios = np.abs(M[k:, k]) / s[k:]
        p = np.argmax(ratios) + k

        if p != k:
            M[[k, p]] = M[[p, k]]      # swap the two rows
            s[[k, p]] = s[[p, k]]      # the scales travel with their rows
            if show:
                print(f"  step {k}: swapped rows {k} and {p}")

        for i in range(k + 1, n):       # i = each row below the pivot
            # The multiplier: how much bigger this row's entry is than the
            # pivot above it. Subtracting lam times the pivot row makes the
            # entry in column k exactly zero.
            lam = M[i, k] / M[k, k]
            M[i] = M[i] - lam * M[k]

    # ---- honesty check ----
    # The diagonal entries are what back substitution divides by. If one is
    # near zero, dividing by it produces a huge meaningless number. Note the
    # tolerance: == 0 would miss -8.88e-16 entirely.
    for i in range(n):
        if abs(M[i, i]) < tol:
            print(f"WARNING: pivot {i} is {M[i, i]:.2e} — matrix is singular")
            return None

    # ---- back substitution: solve from the bottom row upwards ----
    # The bottom row has only one unknown, so it can be solved outright. Then
    # the row above has only one left, and so on.
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):      # counts backwards: n-1 ... 1, 0
        known = M[i, i+1:n] @ x[i+1:n]  # the terms already solved
        x[i] = (M[i, n] - known) / M[i, i]

    return x


def is_diagonally_dominant(M):
    """True if every row's diagonal entry beats everything else in that row.

    When this holds, the equations are already in the best possible order and
    pivoting is unnecessary.
    """
    M = np.asarray(M, float)
    n = len(M)

    for i in range(n):
        diagonal = abs(M[i, i])
        # Total the whole row's absolute values, then take the diagonal back
        # off. Simpler than skipping it mid-sum and impossible to get wrong.
        others = np.sum(np.abs(M[i])) - diagonal

        # The rule is diagonal > others, so failure is "not greater", i.e.
        # less than OR EQUAL. A row where they are exactly equal is not
        # dominant, and < instead of <= would wrongly let it through.
        if diagonal <= others:
            return False

    return True


def solution_is_good(A, b, x, tol=1e-10):
    """True if x really solves A x = b.

    Puts the answer back into the equations. A @ x should reproduce b.
    """
    A = np.asarray(A, float)
    b = np.asarray(b, float)
    x = np.asarray(x, float)

    # The residual: how far each equation misses by. abs because misses go both
    # ways, max because if the worst one is tiny they all are.
    worst = np.max(np.abs(A @ x - b))
    return bool(worst < tol)


# =====================================================================
# Root finding — where does a function cross zero?
# =====================================================================

def changes_sign(func, a, b):
    """True if func has opposite signs at a and b.

    Two numbers have opposite signs exactly when their product is negative.
    One multiplication instead of a pile of if statements.
    """
    return bool(func(a) * func(b) < 0)


def find_brackets(func, lo, hi, dx):
    """Walk from lo to hi in steps of dx, collecting sign changes.

    Each pair returned is two x values with a root somewhere between them.

    Limitation worth knowing: this only finds roots further apart than dx.
    Two roots inside one step are both stepped over silently, and a double
    root like (x-2)**2 touches zero without crossing, so no step size finds it.
    """
    brackets = []
    x = lo
    while x < hi:
        if changes_sign(func, x, x + dx):
            brackets.append((x, x + dx))
        x = x + dx          # the step forward — without this the loop never ends
    return brackets


def bisection(func, x1, x2, eps=0.0005):
    """Find a root of func between x1 and x2 by halving the bracket.

    Returns (root, number of steps). Slow, but the step count is predictable
    before you run it — ceil(log2(starting width / eps)) — and given a valid
    bracket it always converges. No other method here offers that.
    """
    steps = 0

    while abs(x2 - x1) > eps:           # the bracket's width
        x3 = (x1 + x2) / 2              # the midpoint

        # Which half still contains the root? Same sign test as above.
        if func(x2) * func(x3) < 0:
            x1 = x3                     # root is in the upper half
        else:
            x2 = x3                     # root is in the lower half

        steps += 1

    return (x1 + x2) / 2, steps


def newton(func, dfunc, x0, eps=0.0005, max_steps=50):
    """Find a root of func starting from x0, using its derivative.

    Returns (root, number of steps). Typically 3 or 4 steps against bisection's
    13, but it needs the derivative and it can shoot far outside a sensible
    range or cycle forever. max_steps is a hard cap for exactly that reason.
    """
    x = x0

    for steps in range(1, max_steps + 1):
        # The tangent at x has height func(x) and slope dfunc(x). A line with
        # that slope reaches zero after a horizontal distance of height/slope.
        x_new = x - func(x) / dfunc(x)

        # Converged when a step barely moves. Note this measures how much the
        # guess CHANGED — Newton has no bracket whose width it could measure.
        if abs(x_new - x) < eps:
            return x_new, steps

        x = x_new

    return x, max_steps


# =====================================================================
# Investment appraisal
# =====================================================================

def npv(r, years, flows):
    """Net present value of a set of cash flows at discount rate r.

    A flow arriving in year t is worth flow / (1+r)**t today. Year 0 is
    undiscounted because (1+r)**0 is 1, which is correct — money paid today is
    worth its face value.
    """
    total = 0.0
    for t, c in zip(years, flows):
        total = total + c / (1 + r)**t
    return total


def dnpv(r, years, flows):
    """Derivative of npv with respect to r. Newton's method needs this.

    Each term of the NPV is C * (1+r)**-t. Differentiating with respect to r
    by the power rule brings the -t down in front and reduces the exponent by
    one, giving -t * C * (1+r)**-(t+1).
    """
    total = 0.0
    for t, c in zip(years, flows):
        total = total + (-t) * c / (1 + r)**(t + 1)
    return total
