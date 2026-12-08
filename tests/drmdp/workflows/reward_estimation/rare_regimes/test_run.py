import math

import numpy as np
import pytest

from drmdp import rewardfeat, rewdelay
from drmdp.envs import gympg, rare_regimes
from drmdp.workflows.reward_estimation.rare_regimes import exps, run


class TestWindowRecorder:
    def test_truncated_partial_window_is_discarded(self):
        recorder = _recorder("RareRing-Arc-v0", window=3, max_episode_steps=5)
        recorder.reset(seed=0)
        for _ in range(5):
            recorder.step(rare_regimes.STAY)
        # five steps: one window of three emitted, two steps truncated
        assert len(recorder.rows) == 1
        recorder.reset()
        assert recorder._acc is None

    def test_terminated_partial_window_is_emitted(self):
        recorder = _recorder("RareRing-Late-v0", window=50, max_episode_steps=200)
        observation, _ = recorder.reset(seed=0)
        base = recorder.unwrapped
        terminated = False
        steps = 0
        while not terminated:
            observation, _, terminated, _, _ = recorder.step(
                base.optimal_action(observation)
            )
            steps += 1
        assert steps < 50
        assert len(recorder.rows) == 1
        np.testing.assert_allclose(recorder.rows[0][0], steps)

    def test_window_sums_match_aggregate_rewards(self):
        recorder = _recorder("RareJunction-v0", window=4, max_episode_steps=100)
        recorder.reset(seed=0)
        rng = np.random.default_rng(0)
        for _ in range(100):
            recorder.step(int(rng.integers(rare_regimes.NUM_ACTIONS)))
        weights = recorder.unwrapped.weights
        np.testing.assert_allclose(
            np.array(recorder.rows) @ weights, recorder.rewards, atol=1e-9
        )


class TestRunCell:
    def test_least_fit_before_rare_windows_is_biased_only_on_rare(self, monkeypatch):
        monkeypatch.setattr(exps, "TOTAL_STEPS", 2_000)
        monkeypatch.setattr(exps, "CHECKPOINTS", (2_000,))
        cell = exps.Cell(
            env_name="RareRing-Arc-v0",
            difficulty_param="arc_center",
            difficulty_level=2,
            difficulty_value=math.pi,
            window=5,
            noise_std_multiplier=0.0,
            seed=0,
        )
        records = {row["arm"]: row for row in run.run_cell(cell)}
        least = records[run.ARM_LEAST]
        assert least["has_estimate"]
        assert least["rare_windows_at_fit"] == 0
        assert least["rmse_common"] == pytest.approx(0.0, abs=1e-8)
        assert least["rmse_rare"] > 0.5

    def test_cells_cover_grid(self):
        grid = exps.cells(num_runs=2, env_names=["RareJunction-v0"])
        assert len(grid) == 3 * len(exps.WINDOW_LENGTHS) * 2 * 2
        assert {cell.difficulty_level for cell in grid} == {0, 1, 2}


def _recorder(env_name, window, max_episode_steps):
    env = gympg.make(env_name, max_episode_steps=max_episode_steps)
    feats_fn = rewardfeat.transition_feature_fn(
        env, {"name": "rare-regime-reward-features", "args": {}}
    )
    is_rare = env.unwrapped.is_rare
    env = rewdelay.DelayedRewardWrapper(env, rewdelay.FixedDelay(window))
    return run.WindowRecorder(env, feats_fn, is_rare)
