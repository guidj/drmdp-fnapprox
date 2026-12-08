import numpy as np
import pytest

from drmdp import optsol, oracle, rewardfeat
from drmdp.envs import gympg, lunar_lander, lunar_lander_regimes

ENV_NAMES = (
    "LunarLander-Storm-v0",
    "LunarLander-Zones-v0",
    "LunarLander-LateBeacon-v0",
)


class TestRewardLinearity:
    @pytest.mark.parametrize("env_name", ENV_NAMES)
    def test_full_information_fit_reproduces_rewards(self, env_name):
        env = gympg.make(
            env_name, prob=0.05, band_center=0.0, onset=50, max_episode_steps=300
        )
        rows, rewards = _rollout(env, env_name, steps=3000, seed=0)
        matrix = np.array(rows)
        weights = optsol.solve_least_squares(matrix, np.array(rewards))
        # observations are float32, so the reward is linear up to that precision
        np.testing.assert_allclose(matrix @ weights, rewards, atol=1e-3)

    @pytest.mark.parametrize("env_name", ENV_NAMES)
    def test_regime_block_weights_are_recovered(self, env_name):
        env = gympg.make(
            env_name, prob=0.05, band_center=0.0, onset=50, max_episode_steps=300
        )
        rows, rewards = _rollout(env, env_name, steps=3000, seed=0)
        matrix = np.array(rows)
        if optsol.matrix_numerical_rank(matrix) < matrix.shape[1] - 1:
            pytest.skip("rollout left more than the landing column unidentified")
        weights = optsol.solve_least_squares(matrix, np.array(rewards))
        regime = _regime(env)
        size = regime.weights.size
        np.testing.assert_allclose(weights[-size:], regime.weights, atol=1e-3)


class TestCommonOnlyRegimeBlock:
    def test_storm_block_is_multiple_of_action_columns_when_calm(self):
        env = gympg.make("LunarLander-Storm-v0", prob=0.0)
        rows, _ = _rollout(env, "LunarLander-Storm-v0", steps=400, seed=1)
        matrix = np.array(rows)
        action_columns = matrix[:, 2 * lunar_lander.REWARD_BLOCK_SIZE :][:, :4]
        np.testing.assert_allclose(matrix[:, -2], 3.0 * action_columns.sum(axis=1))
        np.testing.assert_allclose(
            matrix[:, -1], 3.0 * action_columns[:, lunar_lander_regimes.MAIN_ENGINE]
        )

    def test_zone_columns_sum_to_nonterminal_flag_outside_overlap(self):
        # a band beyond the horizontal bound of the observation is never entered
        env = gympg.make("LunarLander-Zones-v0", band_center=5.0, band_width=0.05)
        rows, _ = _rollout(env, "LunarLander-Zones-v0", steps=400, seed=2)
        matrix = np.array(rows)
        action_columns = matrix[:, 2 * lunar_lander.REWARD_BLOCK_SIZE :][:, :4]
        np.testing.assert_allclose(
            matrix[:, -2] + matrix[:, -1], action_columns.sum(axis=1)
        )


class TestCommonConfigurationReward:
    @pytest.mark.parametrize(
        "variant,kwargs",
        [("storm", {"prob": 0.0}), ("late-beacon", {"onset": 10_000})],
    )
    def test_common_configuration_keeps_base_reward(self, variant, kwargs):
        env = lunar_lander_regimes.make(variant, **kwargs)
        base = gympg.make("LunarLander-v3")
        env.reset(seed=4)
        base.reset(seed=4)
        rng = np.random.default_rng(4)
        for _ in range(100):
            action = int(rng.integers(4))
            _, reward, term, trunc, _ = env.step(action)
            _, base_reward, *_ = base.step(action)
            assert reward == pytest.approx(base_reward)
            if term or trunc:
                break


class TestStormRegime:
    def test_storm_fraction_matches_renewal_rate(self):
        env = lunar_lander_regimes.make("storm", prob=0.02, duration=10)
        regime = _regime(env)
        regime.reset(seed=0)
        rare = 0
        steps = 20_000
        for _ in range(steps):
            regime._advance(None)
            rare += int(regime._regime[0] == lunar_lander_regimes.RARE_LEVEL)
        expected = 10 / (1 / 0.02 + 10)
        assert abs(rare / steps - expected) < 0.03

    def test_storm_switches_wind_on_and_reset_clears_it(self):
        env = lunar_lander_regimes.make("storm", prob=1.0, duration=5)
        env.reset(seed=0)
        observation, *_ = env.step(0)
        assert observation[-1] == lunar_lander_regimes.RARE_LEVEL
        assert env.unwrapped.enable_wind
        observation, _ = env.reset(seed=1)
        assert observation[-1] == lunar_lander_regimes.COMMON_LEVEL
        assert not env.unwrapped.enable_wind


class TestZoneGeometry:
    @pytest.mark.parametrize(
        "position,expected",
        [(0.5, (1.0, 1.0)), (-0.3, (1.0, 0.0)), (0.3, (0.0, 1.0)), (0.7, (0.0, 1.0))],
    )
    def test_indicators_by_position(self, position, expected):
        env = lunar_lander_regimes.make("zones", band_center=0.5, band_width=0.2)
        regime = _regime(env)
        observation = np.zeros(lunar_lander.OBSERVATION_SIZE)
        observation[lunar_lander.RAW_OBSERVATION_OFFSET] = position
        regime._set_zones(observation)
        np.testing.assert_allclose(regime._regime, expected)


class TestOracle:
    @pytest.mark.parametrize("env_name", ENV_NAMES)
    def test_heuristic_oracle_reads_raw_block(self, env_name):
        env = gympg.make(env_name)
        task_oracle = oracle.task_oracle(env_name, env)
        observation, _ = env.reset(seed=0)
        assert task_oracle.action(observation) in range(env.action_space.n)


def _regime(env):
    probe = env
    while not isinstance(probe, lunar_lander_regimes.RegimeWrapper):
        probe = probe.env
    return probe


def _rollout(env, env_name, steps, seed):
    feats_fn = rewardfeat.transition_feature_fn(
        env, {"name": "lunar-lander-regime-reward-features", "args": {}}
    )
    task_oracle = oracle.task_oracle(env_name, env)
    rng = np.random.default_rng(seed)
    observation, _ = env.reset(seed=seed)
    rows, rewards = [], []
    for _ in range(steps):
        if rng.random() < 0.2:
            action = int(rng.integers(env.action_space.n))
        else:
            action = task_oracle.action(observation)
        next_observation, reward, term, trunc, info = env.step(action)
        rows.append(
            feats_fn(
                rewardfeat.Transition(
                    observation, action, next_observation, term, trunc, info
                )
            )
        )
        rewards.append(reward)
        observation = next_observation
        if term or trunc:
            observation, _ = env.reset()
    return rows, rewards


class TestLateBeacon:
    def test_block_equals_main_engine_column_before_onset(self):
        env = gympg.make("LunarLander-LateBeacon-v0", onset=10_000)
        rows, _ = _rollout(env, "LunarLander-LateBeacon-v0", steps=300, seed=3)
        matrix = np.array(rows)
        main_column = matrix[
            :, 2 * lunar_lander.REWARD_BLOCK_SIZE + lunar_lander_regimes.MAIN_ENGINE
        ]
        np.testing.assert_array_equal(matrix[:, -1], main_column)

    def test_level_rises_at_onset_and_resets(self):
        env = gympg.make("LunarLander-LateBeacon-v0", onset=3, beta=1.0)
        observation, _ = env.reset(seed=0)
        levels = [float(observation[-1])]
        for _ in range(4):
            observation, *_ = env.step(0)
            levels.append(float(observation[-1]))
        assert levels == [1.0, 1.0, 1.0, 2.0, 2.0]
        observation, _ = env.reset(seed=1)
        assert observation[-1] == 1.0
