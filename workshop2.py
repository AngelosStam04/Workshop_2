
import pandas as pd
import polars as pl
import numpy as np
import matplotlib.pyplot as plt

from evaluation import calc_key_figures, plot_key_figures

# Load data
prices = pd.read_csv("example_prices.csv", index_col=0, parse_dates=True)
prices.index.name = "AsOfDate"

# Data preprocessing
ret = prices.diff()
vol = ret.rolling(100).std()
norm_ret = ret / vol.shift(1)

to_pl = lambda df: pl.from_pandas(df.reset_index())
prices_pl = to_pl(prices)

# Evaluation functions
SPLIT = "2015-01-01"

def score(pos, period="train"):
    pos = pos[pos.index < SPLIT] if period == "train" else pos[pos.index >= SPLIT]
    return calc_key_figures(to_pl(pos), prices_pl)["adjusted_sharpe"]

def sweep(strategy, rows, cols, period="train"):
    return pd.DataFrame({
        c: [score(strategy(r, c), period) for r in rows]
        for c in cols
    }, index=rows)

# Strategy 1: Mean Reversion
def mean_reversion(lookback, smooth):
    signal = -norm_ret.rolling(lookback).mean()
    signal = signal.rolling(smooth).mean()
    return (signal / vol.shift(1)).replace([np.inf, -np.inf], np.nan).fillna(0)

# Parameter sweep
lookbacks = [1, 2, 5, 10, 20, 50, 100, 200]
smooths = [1, 5, 10, 20]

grid = sweep(mean_reversion, lookbacks, smooths)

print("Training results:")
print(grid.round(2))

# Select best parameters
best_lookback, best_smooth = grid.stack().idxmax()
positions = mean_reversion(best_lookback, best_smooth)

# Evaluate strategy
print("Best lookback:", best_lookback)
print("Best smooth:", best_smooth)
print("Train score:", score(positions, "train"))
print("Test score:", score(positions, "test"))

# Plot and save results
fig = plot_key_figures(to_pl(positions), prices_pl)
fig.savefig("results.png", dpi=150)

print("Results saved to results.png")

# Display results
img = plt.imread("results.png")
plt.figure(figsize=(16, 10))
plt.imshow(img)
plt.axis("off")
plt.tight_layout()
plt.show()

