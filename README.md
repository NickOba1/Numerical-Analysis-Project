# Brief 6 — Investment Appraisal

A company is deciding whether to buy a €250,000 machine. Before that decision can
be made, three circular department costs have to be untangled, the investment's
rate of return has to be found, and the risk of a loss has to be estimated.

## The six steps

| Step | What it produces | Method | Owner |
| --- | --- | --- | --- |
| 0 | `numlib.py` — the shared toolbox | — | A |
| 1 | True cost of Maintenance, IT and Quality | Systems of equations, Gauss elimination | A |
| 2 | Effect of a 1% error in one department on the others | Same solver, re-run | A |
| 3 | The IRR — the rate where NPV = 0 | Incremental search, then bisection and Newton | B |
| 4 | Bisection vs Newton: iteration counts | Comparing the methods | B |
| 5 | Probability the machine loses money | Simulation (Monte Carlo) | C |

## Order of work

Step 0  (A)  ──┬──> Step 1 (A) ──> Step 2 (A)
               │
               └──> Step 3 (B) ──┬──> Step 4 (B)
                                 │
                                 └──> Step 5 (C)

Everything waits on step 0, so the toolbox gets built first, together, on day one.
C starts on the report structure and figure style while waiting for step 3.

## What each person hands over

- **A** — a working `numlib.py`; the three true costs with verification output;
  a table of what a 1% nudge did to each department.
- **B** — `npv(r, cashflows)` and `dnpv(r, cashflows)`; a plot of NPV against r;
  the IRR; two iteration counts side by side.
- **C** — the probability of loss; a histogram with the zero line marked; a
  consistent set of figures across all three sections.

## Code review

| Person | Reviews |
| --- | --- |
| A | B's steps 3 and 4 |
| B | writes `test_numlib.py` against Lisbeth's known answers |
| C | A's steps 1 and 2 |

Nothing counts as done until one other person has read it.

## The rule

Answers come from **our own functions** in `numlib.py`. NumPy and SciPy are used
only to check them. Using `np.linalg.solve` for the real work would get the right
numbers and miss the point of the course.

## Layout

numlib.py          our solvers (Gauss, bisection, Newton, checks)
test_numlib.py     each function against a known answer
data/              the four CSVs
step1_2_costs.ipynb    department costs + sensitivity
step3_4_irr.ipynb      NPV, IRR, method comparison
step5_risk.ipynb       simulation
report/            write-up and figures

## Working rules

- Real logic goes in `.py` files; notebooks stay thin. Notebooks are the worst
  file format for merging.
- Never compare floats with `==`. Use `abs(a - b) < tol` or `np.allclose`.
- Seed the random number generator so results reproduce.
- Agree on day one whether the overhead figures are percentages or fractions, and
  whether a row means work *given* or work *received*. Getting this backwards
  produces plausible wrong answers.

Milestone 2 due session 12.
