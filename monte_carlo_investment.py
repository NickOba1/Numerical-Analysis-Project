# =====================================================================
# Monte Carlo simulation: probability that a 250,000 EUR machine loses money
# Each "# %%" line starts a new cell (works in VS Code / Spyder; in Jupyter
# just paste each block into its own cell).
# =====================================================================

# %% Step 0: imports and chart style (Step 10 of your list)
import numpy as np                      # numbers, arrays, random numbers
import pandas as pd                     # reading CSV files into tables
import matplotlib.pyplot as plt         # drawing charts
from matplotlib.ticker import FuncFormatter  # lets us write axis numbers as euros

# ---- SHARED TEAM CHART STYLE: paste this block at the top of any notebook ----
plt.rcParams.update({
    "figure.figsize": (9, 5.5),         # width, height in inches
    "figure.dpi": 110,                  # sharpness on screen
    "savefig.dpi": 200,                 # sharpness when saved to a file
    "savefig.bbox": "tight",            # no cut-off labels in saved files
    "font.family": "DejaVu Sans",       # font that ships with matplotlib
    "font.size": 11,                    # normal text
    "axes.titlesize": 14,               # chart title
    "axes.titleweight": "bold",
    "axes.labelsize": 12,               # axis labels
    "xtick.labelsize": 10,              # numbers on the axes
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "axes.grid": True,                  # grid on...
    "grid.color": "#D0D0D0",            # ...in light grey...
    "grid.linestyle": "--",             # ...dashed...
    "grid.linewidth": 0.6,              # ...and thin
    "axes.spines.top": False,           # remove the box around the chart
    "axes.spines.right": False,
    "axes.prop_cycle": plt.cycler(color=[
        "#0072B2",   # blue   - main data
        "#D55E00",   # orange - loss / warning / highlight
        "#009E73",   # green  - second series
        "#CC79A7",   # pink
        "#F0E442",   # yellow
        "#56B4E9",   # light blue
    ]),
})
BLUE, ORANGE, GREEN = "#0072B2", "#D55E00", "#009E73"
euro = FuncFormatter(lambda x, pos: f"{x:,.0f}")   # 120000 -> "120,000"
# ---- end of shared style block ----

# %% Step 1: load the uncertainty CSV
df = pd.read_csv("data/6_investment_uncertainty.csv")   # read file into a table
print(df)                                               # show the table
print()
print("Check: std_dev / expected =", (df["std_dev_eur"] / df["expected_saving_eur"]).round(3).unique())

# Pull the columns out as plain NumPy arrays (easier to do maths on)
years    = df["year"].to_numpy()                  # [1, 2, ..., 8]
means    = df["expected_saving_eur"].to_numpy()   # expected saving each year
std_devs = df["std_dev_eur"].to_numpy()           # spread of each year's saving

PRICE = 250_000   # the purchase price: FIXED, not random (year 0)
R     = 0.08      # discount rate: AN ASSUMPTION WE ARE MAKING

# %% Step 3: random number generator with a fixed seed
rng = np.random.default_rng(42)   # same seed -> same "random" numbers every run

# %% NPV function (simple version; swap for Nicolas's numlib npv(r, years, flows) later)
def npv(r, years, flows):
    """Net present value: each cash flow divided by (1+r)^year, then summed."""
    years = np.asarray(years, dtype=float)
    flows = np.asarray(flows, dtype=float)
    return np.sum(flows / (1 + r) ** years)

# %% Step 4: ONE simulated run, step by step
print("NOTE: discount rate r = 8% is an ASSUMPTION we are making, not a given.\n")

one_run = rng.normal(loc=means, scale=std_devs)   # 8 random savings, one per year

table = pd.DataFrame({
    "year": years,
    "expected_eur": means,
    "simulated_eur": one_run.round(0),
    "difference_eur": (one_run - means).round(0),
})
print(table.to_string(index=False))

flows_one = np.concatenate(([-PRICE], one_run))   # year 0 = -250,000, then 8 savings
years_one = np.concatenate(([0], years))          # matching years: 0, 1, ..., 8
npv_one = npv(R, years_one, flows_one)
npv_expected = npv(R, years_one, np.concatenate(([-PRICE], means)))
print(f"\nNPV of this one simulated run : {npv_one:>12,.0f} EUR")
print(f"NPV if savings = expectations : {npv_expected:>12,.0f} EUR")

# %% Step 5: 10,000 runs
N_RUNS = 10_000
results = np.empty(N_RUNS)                        # empty box for 10,000 NPVs
years_all = np.concatenate(([0], years))          # years 0..8, same every run
for i in range(N_RUNS):
    savings = rng.normal(loc=means, scale=std_devs)    # draw 8 savings
    flows = np.concatenate(([-PRICE], savings))        # add fixed year-0 price
    results[i] = npv(R, years_all, flows)              # store this run's NPV

# %% Steps 6 and 7: probability of loss and summary numbers
is_loss = results < 0                 # array of True/False, one per run
n_losses = is_loss.sum()              # True counts as 1 -> number of losing runs
p_loss = np.mean(is_loss)             # average of 1s and 0s = fraction of losses
print(f"Runs with NPV < 0     : {n_losses} out of {N_RUNS:,}")
print(f"Probability of loss   : {p_loss:.4%}")
print(f"Mean NPV              : {results.mean():>12,.0f} EUR")
print(f"Median NPV            : {np.median(results):>12,.0f} EUR")
print(f"Std dev of NPV        : {results.std(ddof=1):>12,.0f} EUR")
print(f"5th percentile        : {np.percentile(results, 5):>12,.0f} EUR")
print(f"95th percentile       : {np.percentile(results, 95):>12,.0f} EUR")
print(f"Lowest / highest run  : {results.min():,.0f} / {results.max():,.0f} EUR")

# %% Step 8: histogram with a line at zero
fig, ax = plt.subplots()
ax.hist(results, bins=60, color=BLUE, edgecolor="white", alpha=0.9)
ax.axvline(0, color=ORANGE, linewidth=2.5, label="Break-even (NPV = 0)")
ax.axvline(results.mean(), color="black", linestyle=":", linewidth=1.8,
           label=f"Mean NPV = {results.mean():,.0f} EUR")
left = min(results.min(), 0) - 15_000             # make sure zero is visible
ax.set_xlim(left, results.max() + 15_000)
ax.text(0.02, 0.92, "Left of the orange line = loss", transform=ax.transAxes, color=ORANGE)
ax.xaxis.set_major_formatter(euro)
ax.set_xlabel("Net present value (EUR, discounted at 8%)")
ax.set_ylabel("Number of simulation runs")
ax.set_title(f"NPV across {N_RUNS:,} simulated runs")
ax.legend()
fig.savefig("fig_histogram.png")

# %% Step 9: convergence plots
run_numbers = np.arange(1, N_RUNS + 1)
running_p = np.cumsum(is_loss) / run_numbers          # loss fraction after k runs
running_mean = np.cumsum(results) / run_numbers       # mean NPV after k runs
checkpoints = np.arange(100, N_RUNS + 1, 100)         # 100, 200, ..., 10,000

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
ax1.plot(checkpoints, running_p[checkpoints - 1] * 100, color=BLUE)
ax1.set_xlabel("Number of simulation runs")
ax1.set_ylabel("Estimated probability of loss (%)")
ax1.set_title("Convergence: probability of loss")
ax2.plot(checkpoints, running_mean[checkpoints - 1], color=GREEN)
ax2.axhline(results.mean(), color="black", linestyle=":", label="Final mean (10,000 runs)")
ax2.yaxis.set_major_formatter(euro)
ax2.set_xlabel("Number of simulation runs")
ax2.set_ylabel("Estimated mean NPV (EUR)")
ax2.set_title("Convergence: mean NPV")
ax2.legend()
fig.tight_layout()
fig.savefig("fig_convergence.png")

# %% Extra (optional): what if the eight years are NOT independent?
# Here one shared "good/bad luck" number z moves ALL eight years together.
z = rng.standard_normal(N_RUNS)                              # one z per run
corr_results = np.array([
    npv(R, years_all, np.concatenate(([-PRICE], means + zi * std_devs))) for zi in z
])
print(f"\nSensitivity (years perfectly correlated): P(loss) = {np.mean(corr_results < 0):.2%}, "
      f"5th pct = {np.percentile(corr_results, 5):,.0f} EUR")
