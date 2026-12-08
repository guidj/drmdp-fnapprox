import math

import numpy as np
import pytest

from drmdp import optsol, oracle, rewardfeat
from drmdp.envs import gympg, rare_regimes

ENV_NAMES = (
    "RareRing-Arc-v0",
    "RareRing-Switch-v0",
    "RareRing-Late-v0",
    "RareJunction-v0",
)


class TestRewardLinearity:
    @pytest.mark.parametrize("env_name", ENV_NAMES)
    def test_reward_equals_features_dot_weights(self, env_name):
        env = gympg.make(env_name)
        feats_fn = _feats_fn(env)
        weights = env.unwrapped.weights
        for transition, reward in _uniform_rollout(env, steps=500, seed=1):
            np.testing.assert_allclose(
                feats_fn(transition) @ weights, reward, atol=1e-9
            )

    @pytest.mark.parametrize("env_name", ENV_NAMES)
    def test_full_information_least_squares_recovers_weights(self, env_name):
        env = gympg.make(env_name, max_episode_steps=50)
        feats_fn = _feats_fn(env)
        rows, rewards = [], []
        for transition, reward in _uniform_rollout(env, steps=4000, seed=2):
            rows.append(feats_fn(transition))
            rewards.append(reward)
        matrix = np.array(rows)
        if optsol.matrix_numerical_rank(matrix) < matrix.shape[1]:
            pytest.skip("rollout did not reach the rare configuration")
        weights = optsol.solve_least_squares(matrix, np.array(rewards))
        np.testing.assert_allclose(weights, env.unwrapped.weights, atol=1e-6)


class TestCommonOnlyData:
    @pytest.mark.parametrize("env_name", ENV_NAMES)
    def test_factors_pass_while_rank_deficient(self, env_name):
        env = gympg.make(env_name).unwrapped
        rng = np.random.default_rng(0)
        observations, actions = env.evaluation_transitions(500, rare=False, rng=rng)
        matrix = np.array(
            [
                env.reward_features(obs, int(act))
                for obs, act in zip(observations, actions)
            ]
        )
        assert optsol.matrix_factors_rank(matrix) == matrix.shape[1]
        assert optsol.matrix_numerical_rank(matrix) == matrix.shape[1] - 1

    @pytest.mark.parametrize("env_name", ENV_NAMES)
    def test_min_norm_fit_is_exact_on_common_and_biased_on_rare(self, env_name):
        env = gympg.make(env_name).unwrapped
        rng = np.random.default_rng(3)
        common = _design(env, *env.evaluation_transitions(500, rare=False, rng=rng))
        rare = _design(env, *env.evaluation_transitions(500, rare=True, rng=rng))
        fit = optsol.solve_least_squares(common, common @ env.weights)
        np.testing.assert_allclose(common @ fit, common @ env.weights, atol=1e-8)
        assert np.sqrt(np.mean((rare @ fit - rare @ env.weights) ** 2)) > 0.1


class TestRareLabel:
    @pytest.mark.parametrize("env_name", ENV_NAMES)
    def test_evaluation_transitions_match_rare_label(self, env_name):
        env = gympg.make(env_name).unwrapped
        rng = np.random.default_rng(4)
        for rare in (False, True):
            observations, _ = env.evaluation_transitions(200, rare=rare, rng=rng)
            assert all(env.is_rare(obs) == rare for obs in observations)

    def test_junction_both_indicators_only_inside_band(self):
        env = rare_regimes.JunctionEnv(band_width=0.2)
        assert env.is_rare(env._observation_at(0.05))
        assert not env.is_rare(env._observation_at(0.15))
        assert not env.is_rare(env._observation_at(-0.15))


class TestFirstPassage:
    def test_ring_arc_first_visit_time_grows_with_arc_distance(self):
        near = _mean_first_rare_step(
            rare_regimes.RingArcEnv(arc_center=math.pi / 3), seeds=range(30)
        )
        far = _mean_first_rare_step(
            rare_regimes.RingArcEnv(arc_center=math.pi), seeds=range(30)
        )
        assert near < far

    def test_switching_ring_rare_fraction_matches_switch_rate(self):
        env = rare_regimes.SwitchingRingEnv(prob=0.02, duration=10)
        env.reset(seed=5)
        rare = 0
        steps = 50_000
        for _ in range(steps):
            observation, *_ = env.step(rare_regimes.STAY)
            rare += env.is_rare(observation)
        # renewal: one switch per (1/p + duration) steps, rare for `duration`
        expected = 10 / (1 / 0.02 + 10)
        assert abs(rare / steps - expected) < 0.03


class TestEpisodeBoundaries:
    def test_late_onset_regime_resets_with_episode(self):
        env = rare_regimes.LateOnsetRingEnv(onset=3, target_center=math.pi)
        observation, _ = env.reset(seed=0)
        for _ in range(5):
            observation, *_ = env.step(rare_regimes.STAY)
        assert env.is_rare(observation)
        observation, _ = env.reset()
        assert not env.is_rare(observation)

    def test_late_onset_terminates_in_target(self):
        env = rare_regimes.LateOnsetRingEnv(onset=100)
        observation, _ = env.reset(seed=0)
        terminated = False
        for _ in range(100):
            observation, _, terminated, _, _ = env.step(env.optimal_action(observation))
            if terminated:
                break
        assert terminated

    def test_ring_arc_regime_resets_to_start_level(self):
        env = rare_regimes.RingArcEnv(arc_center=0.0)
        observation, _ = env.reset(seed=0)
        assert env.is_rare(observation)
        env = rare_regimes.RingArcEnv(arc_center=math.pi)
        observation, _ = env.reset(seed=0)
        assert not env.is_rare(observation)


class TestOptimalPolicy:
    def test_ring_arc_optimal_policy_reaches_and_stays_in_arc(self):
        env = rare_regimes.RingArcEnv()
        observation, _ = env.reset(seed=0)
        visits = 0
        for _ in range(200):
            observation, *_ = env.step(env.optimal_action(observation))
            visits += env.is_rare(observation)
        assert visits > 150

    def test_junction_optimal_policy_reaches_and_stays_in_band(self):
        env = rare_regimes.JunctionEnv()
        observation, _ = env.reset(seed=1)
        visits = 0
        for _ in range(200):
            observation, *_ = env.step(env.optimal_action(observation))
            visits += env.is_rare(observation)
        assert visits > 150

    @pytest.mark.parametrize("env_name", ENV_NAMES)
    def test_task_oracle_resolves_to_environment_policy(self, env_name):
        env = gympg.make(env_name)
        task_oracle = oracle.task_oracle(env_name, env)
        observation, _ = env.reset(seed=0)
        assert task_oracle.action(observation) == env.unwrapped.optimal_action(
            observation
        )


class TestRewardFeatureBuilder:
    def test_rejects_other_environments(self):
        env = gympg.make("MountainCar-v0")
        with pytest.raises(TypeError):
            _feats_fn(env)


def _feats_fn(env):
    return rewardfeat.transition_feature_fn(
        env, {"name": "rare-regime-reward-features", "args": {}}
    )


def _design(env, observations, actions):
    return np.array(
        [env.reward_features(obs, int(act)) for obs, act in zip(observations, actions)]
    )


def _uniform_rollout(env, steps, seed):
    rng = np.random.default_rng(seed)
    observation, _ = env.reset(seed=seed)
    for _ in range(steps):
        action = int(rng.integers(rare_regimes.NUM_ACTIONS))
        next_observation, reward, terminated, truncated, info = env.step(action)
        yield (
            rewardfeat.Transition(
                observation, action, next_observation, terminated, truncated, info
            ),
            reward,
        )
        observation = next_observation
        if terminated or truncated:
            observation, _ = env.reset()


def _mean_first_rare_step(env, seeds, cap=5000):
    times = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        observation, _ = env.reset(seed=seed)
        step = cap
        for idx in range(cap):
            if env.is_rare(observation):
                step = idx
                break
            observation, *_ = env.step(int(rng.integers(rare_regimes.NUM_ACTIONS)))
        times.append(step)
    return float(np.mean(times))
