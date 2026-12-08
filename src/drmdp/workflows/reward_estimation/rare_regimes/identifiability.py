"""Phase 0: least-squares fits on window sums when a configuration is rare.

Structures (plan `agents/plans/2026-12-04-rare-regime-lunar-lander-mdps.md`):
- S1, level shift: d in {3, 5}, d = 3 except with probability p.
- S2, mutual exclusion: (z_L, z_R) in {(1,0), (0,1)}, both on with probability p.

Each structure adds an intercept and three Gaussian columns. Per-step rows are
i.i.d.; windows of length k sum features and rewards. The fit is
`optsol.solve_least_squares` once `optsol.matrix_factors_rank` reports every
column present (the `factors` check).

Run: `python -m drmdp.workflows.reward_estimation.rare_regimes.identifiability OUT_DIR`.
Writes `phase0.csv` and `phase0.png` into OUT_DIR.
"""

import itertools
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from drmdp import optsol

PROBS = (0.0, 1e-4, 1e-3, 1e-2, 1e-1)
WINDOWS = (1, 3, 5, 9, 15)
STEPS = (500, 2_000, 10_000, 50_000)
NOISE_STDS = (0.0, 1.0)
SEEDS = tuple(range(10))
NUM_CONTINUOUS = 3
WEIGHTS = {
    "S1": np.array([1.0, 0.5, 0.7, -0.4, 0.2]),  # intercept, d, x1..x3
    "S2": np.array([-1.0, 1.5, 1.2, 0.7, -0.4, 0.2]),  # intercept, zL, zR, x
}


def sample_rows(structure: str, num: int, prob: float, rng: np.random.Generator):
    """Per-step features and a boolean mask of rare rows."""
    rare = rng.random(num) < prob
    cont = rng.normal(size=(num, NUM_CONTINUOUS))
    ones = np.ones((num, 1))
    if structure == "S1":
        level = np.where(rare, 5.0, 3.0)[:, None]
        return np.hstack([ones, level, cont]), rare
    left = rng.random(num) < 0.5
    z_left = np.where(rare | left, 1.0, 0.0)[:, None]
    z_right = np.where(rare | ~left, 1.0, 0.0)[:, None]
    return np.hstack([ones, z_left, z_right, cont]), rare


def window_sums(matrix: np.ndarray, rewards: np.ndarray, length: int):
    num = (len(rewards) // length) * length
    shape = (num // length, length)
    summed = matrix[:num].reshape(*shape, matrix.shape[1]).sum(axis=1)
    return summed, rewards[:num].reshape(shape).sum(axis=1)


def run_cell(structure, prob, length, steps, noise_std, seed):
    rng = np.random.default_rng(seed)
    weights = WEIGHTS[structure]
    matrix, rare = sample_rows(structure, steps, prob, rng)
    rewards = matrix @ weights + rng.normal(scale=noise_std, size=steps)
    x_win, y_win = window_sums(matrix, rewards, length)
    factors_pass = optsol.matrix_factors_rank(x_win) == x_win.shape[1]
    rank = optsol.matrix_numerical_rank(x_win)
    fit = optsol.solve_least_squares(x_win, y_win) if factors_pass else None
    eval_rng = np.random.default_rng(10_000 + seed)
    eval_common, _ = sample_rows(structure, 2_000, 0.0, eval_rng)
    eval_rare, _ = sample_rows(structure, 2_000, 1.0, eval_rng)

    def rmse(rows):
        if fit is None:
            return np.nan
        return float(np.sqrt(np.mean((rows @ fit - rows @ weights) ** 2)))

    rare_windows = int(np.sum(rare[: len(y_win) * length].reshape(-1, length).any(1)))
    return {
        "structure": structure,
        "prob": prob,
        "window": length,
        "steps": steps,
        "noise_std": noise_std,
        "seed": seed,
        "factors_pass": factors_pass,
        "rank": rank,
        "num_cols": x_win.shape[1],
        "rare_windows": rare_windows,
        "rmse_common": rmse(eval_common),
        "rmse_rare": rmse(eval_rare),
    }


def main(out_dir: pathlib.Path) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    grid = itertools.product(("S1", "S2"), PROBS, WINDOWS, STEPS, NOISE_STDS, SEEDS)
    frame = pd.DataFrame([run_cell(*cell) for cell in grid])
    frame.to_csv(out_dir / "phase0.csv", index=False)
    plot(frame, out_dir / "phase0.png")
    return frame


def plot(frame: pd.DataFrame, path: pathlib.Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharey="row")
    for col, structure in enumerate(("S1", "S2")):
        for row, noise in enumerate(NOISE_STDS):
            axis = axes[row, col]
            sub = frame[(frame.structure == structure) & (frame.noise_std == noise)]
            for prob in PROBS:
                cur = (
                    sub[(sub.prob == prob) & (sub.window == 5)]
                    .groupby("steps")
                    .rmse_rare.mean()
                )
                axis.plot(cur.index, cur.values, marker="o", label=f"p={prob:g}")
            axis.set_xscale("log")
            axis.set_yscale("symlog", linthresh=1e-3)
            axis.set_title(f"{structure}, noise std {noise:g}, k=5")
            axis.set_xlabel("steps N")
            axis.set_ylabel("RMSE on rare rows")
    axes[0, 0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=110)


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]))
