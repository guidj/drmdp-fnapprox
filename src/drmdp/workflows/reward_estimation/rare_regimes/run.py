"""
Local runner for reward estimation in the rare-regime MDPs.

Each cell drives two wrapper stacks over the same transition stream (same
seeds, a behaviour policy that ignores rewards):

- LEAST (`least-lfa`): one-shot least squares after the `factors` check.
  A recorder before it keeps every emitted window, from which the
  full-information arm refits on all windows at each checkpoint.
- BLADE-TD NIG (`blade-td-nig`): Bayesian estimate updated on the exponential
  schedule, with a normal-inverse-gamma error model.

Reward error is the RMSE of predicted against clean per-step rewards on fixed
evaluation samples of common and rare transitions.

Usage:
    python -m drmdp.workflows.reward_estimation.rare_regimes.run \
        --output-dir DIR --num-runs 3 [--envs RareRing-Arc-v0 ...]

Without `--envs`, runs family A. Family B (LunarLander) environments are
listed in `exps.ENVS`.
"""

import argparse
import dataclasses
import logging
import multiprocessing
import pathlib
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import gymnasium as gym
import numpy as np
import pandas as pd

from drmdp import constants, optsol, oracle, rewardeval, rewardfeat, rewdelay
from drmdp.envs import gympg, lunar_lander_regimes, rare_regimes
from drmdp.workflows.reward_estimation.rare_regimes import exps

EVAL_SAMPLES = 2_000
EVAL_SEED = 12_345
ARM_LEAST = "least-lfa"
ARM_BLADE = "blade-td-nig"
ARM_FULL = "full-information"

EvalSet = tuple[np.ndarray, np.ndarray]


class GaussianRewardNoise(gym.RewardWrapper):
    """Adds zero-mean Gaussian noise to every training reward."""

    def __init__(self, env: gym.Env, std: float, seed: int):
        super().__init__(env)
        self.std = std
        self._rng = np.random.default_rng(seed)

    def reward(self, reward):
        if self.std == 0.0:
            return reward
        return reward + self._rng.normal(scale=self.std)


class WindowRecorder(gym.Wrapper):
    """
    Keeps every emitted window: summed features, aggregate reward and the
    number of rare steps in it. Follows the delay wrapper's boundary rule: a
    window open at truncation is discarded, one open at termination is emitted.
    """

    def __init__(
        self,
        env: gym.Env,
        feats_fn: rewardfeat.TransitionFeatureFn,
        is_rare: Callable[[np.ndarray], bool],
    ):
        super().__init__(env)
        self.feats_fn = feats_fn
        self.is_rare = is_rare
        self.rows: list[np.ndarray] = []
        self.rewards: list[float] = []
        self.rare_counts: list[int] = []
        self._observation: Any = None
        self._acc: np.ndarray | None = None
        self._rare = 0

    def reset(self, *, seed=None, options=None):
        observation, info = super().reset(seed=seed, options=options)
        self._observation, self._acc, self._rare = observation, None, 0
        return observation, info

    def step(self, action):
        observation, reward, term, trunc, info = super().step(action)
        transition = rewardfeat.Transition(
            self._observation, int(action), observation, term, trunc, info
        )
        feats = self.feats_fn(transition)
        self._acc = feats if self._acc is None else self._acc + feats
        self._rare += int(self.is_rare(np.asarray(self._observation)))
        if reward is not None:
            self.rows.append(self._acc)
            self.rewards.append(float(reward))
            self.rare_counts.append(self._rare)
            self._acc, self._rare = None, 0
        self._observation = observation
        return observation, reward, term, trunc, info


def run_cell(cell: exps.Cell) -> list[Mapping[str, Any]]:
    least_stack = _stack(cell, ARM_LEAST)
    blade_stack = _stack(cell, ARM_BLADE)
    recorder = _find(least_stack, WindowRecorder)
    least = _find(least_stack, rewdelay.LeastLfaGenerativeRewardWrapper)
    blade = _find(blade_stack, rewdelay.BayesLeastLfaGenerativeRewardWrapper)
    is_rare = recorder.is_rare
    eval_common, eval_rare = _evaluation_sets(cell)
    task_oracle = oracle.task_oracle(cell.env_name, least_stack)
    rng = np.random.default_rng(cell.seed)

    observation, _ = least_stack.reset(seed=cell.seed)
    blade_stack.reset(seed=cell.seed)
    first_rare_step: int | None = None
    first_fit: dict[str, int | None] = {ARM_LEAST: None, ARM_BLADE: None}
    rare_windows_at_fit: dict[str, int | None] = {
        ARM_LEAST: None,
        ARM_BLADE: None,
    }
    records: list[Mapping[str, Any]] = []
    checkpoints = set(exps.CHECKPOINTS)
    for step in range(1, exps.TOTAL_STEPS + 1):
        if rng.random() < cell.exploration_rate:
            action = int(rng.integers(least_stack.action_space.n))
        else:
            action = task_oracle.action(observation)
        if first_rare_step is None and is_rare(np.asarray(observation)):
            first_rare_step = step
        observation, _, term, trunc, _ = least_stack.step(action)
        blade_observation, _, b_term, b_trunc, _ = blade_stack.step(action)
        if not np.allclose(observation, blade_observation) or (term, trunc) != (
            b_term,
            b_trunc,
        ):
            raise RuntimeError("estimator stacks diverged")
        rare_windows = int(np.sum(np.array(recorder.rare_counts) > 0))
        for arm, weights in ((ARM_LEAST, least.weights), (ARM_BLADE, _blade(blade))):
            if first_fit[arm] is None and weights is not None:
                first_fit[arm] = step
                rare_windows_at_fit[arm] = rare_windows
        if term or trunc:
            observation, _ = least_stack.reset()
            blade_stack.reset()
        if step in checkpoints:
            full = _full_information_fit(recorder)
            full_rank = bool(recorder.rows) and optsol.matrix_numerical_rank(
                np.array(recorder.rows)
            ) == len(recorder.rows[0])
            for arm, weights in (
                (ARM_LEAST, least.weights),
                (ARM_BLADE, _blade(blade)),
                (ARM_FULL, full),
            ):
                records.append(
                    {
                        **dataclasses.asdict(cell),
                        "difficulty_value": float(cell.difficulty_value),
                        "arm": arm,
                        "step": step,
                        "has_estimate": weights is not None,
                        "rmse_common": _rmse(weights, *eval_common),
                        "rmse_rare": _rmse(weights, *eval_rare),
                        "windows": len(recorder.rewards),
                        "full_rank": full_rank,
                        "rare_windows": rare_windows,
                        "first_rare_step": first_rare_step,
                        "first_fit_step": first_fit.get(arm),
                        "rare_windows_at_fit": rare_windows_at_fit.get(arm),
                        "blade_updates": blade.posterior_updates,
                    }
                )
    return records


def main(argv: Sequence[str] | None = None) -> pd.DataFrame:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--num-runs", type=int, default=3)
    parser.add_argument("--envs", nargs="*", default=None)
    parser.add_argument("--processes", type=int, default=None)
    args = parser.parse_args(argv)
    logging.getLogger().setLevel(logging.WARNING)
    output_dir = pathlib.Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    grid = exps.cells(args.num_runs, args.envs)
    with multiprocessing.Pool(args.processes) as pool:
        results = pool.map(run_cell, grid, chunksize=4)
    frame = pd.DataFrame([row for rows in results for row in rows])
    frame.to_csv(output_dir / "estimation.csv", index=False)
    return frame


def _stack(cell: exps.Cell, arm: str) -> gym.Env:
    env = gympg.make(cell.env_name, **cell.env_args())
    feats_fn = _feats_fn(cell, env)
    is_rare = _rare_label(env)
    env = GaussianRewardNoise(
        env, std=cell.noise_std_multiplier * exps.REFERENCE_STD, seed=cell.seed
    )
    env = rewdelay.DelayedRewardWrapper(env, rewdelay.FixedDelay(cell.window))
    if arm == ARM_LEAST:
        env = WindowRecorder(env, feats_fn, is_rare)
        return rewdelay.LeastLfaGenerativeRewardWrapper(
            env,
            feats_fn=feats_fn,
            attempt_estimation_episode=exps.ATTEMPT_ESTIMATION_EPISODE,
            estimation_buffer_mult=constants.DEFAULT_ESTIMATION_BUFFER_MULT,
            estimation_check=rewdelay.ESTIMATION_CHECK_FACTORS,
            rng_seed=cell.seed,
        )
    return rewdelay.BayesLeastLfaGenerativeRewardWrapper(
        env,
        feats_fn=feats_fn,
        mode=rewdelay.WindowedTaskSchedule.EXPONENTIAL,
        init_attempt_estimation_episode=exps.ATTEMPT_ESTIMATION_EPISODE,
        estimation_buffer_mult=constants.DEFAULT_ESTIMATION_BUFFER_MULT,
        estimation_check=rewdelay.ESTIMATION_CHECK_FACTORS,
        error_variance=rewdelay.ERROR_VARIANCE_NIG,
        rng_seed=cell.seed,
    )


def _find(env: gym.Env, wrapper_type: type) -> Any:
    probe: Any = env
    while probe is not None:
        if isinstance(probe, wrapper_type):
            return probe
        probe = getattr(probe, "env", None)
    raise ValueError(f"no {wrapper_type.__name__} in the stack")


def _blade(wrapper: rewdelay.BayesLeastLfaGenerativeRewardWrapper) -> Any:
    posterior = wrapper.mv_normal_rewards
    return None if posterior is None else np.asarray(posterior.mean)


def _full_information_fit(recorder: WindowRecorder) -> np.ndarray | None:
    if not recorder.rows:
        return None
    matrix = np.array(recorder.rows)
    if optsol.matrix_factors_rank(matrix) < matrix.shape[1]:
        return None
    return optsol.solve_least_squares(matrix, np.array(recorder.rewards))


def _feats_fn(cell: exps.Cell, env: gym.Env) -> rewardfeat.TransitionFeatureFn:
    return rewardfeat.transition_feature_fn(
        env, {"name": cell.config.features, "args": {}}
    )


def _rare_label(env: gym.Env) -> Callable[[np.ndarray], bool]:
    """`is_rare` of the environment (family A) or regime wrapper (family B)."""
    base = env.unwrapped
    if isinstance(base, rare_regimes.RareRegimeEnv):
        return base.is_rare
    regime: lunar_lander_regimes.RegimeWrapper = _find(
        env, lunar_lander_regimes.RegimeWrapper
    )
    return regime.is_rare


def _evaluation_sets(cell: exps.Cell) -> tuple[EvalSet, EvalSet]:
    """Common and rare (design, clean reward) evaluation sets of a cell."""
    env = gympg.make(cell.env_name, **cell.env_args())
    return rewardeval.rare_regime_evaluation_sets(
        env,
        feats_fn=_feats_fn(cell, env),
        task_oracle=oracle.task_oracle(cell.env_name, env),
        exploration_rate=cell.exploration_rate,
        num_samples=EVAL_SAMPLES,
        seed=EVAL_SEED,
    )


def _rmse(weights: np.ndarray | None, design: np.ndarray, truth: np.ndarray) -> float:
    if weights is None:
        return float("nan")
    return float(np.sqrt(np.mean((design @ weights - truth) ** 2)))


if __name__ == "__main__":
    main()
