"""Measures estimated per-step rewards against rewards from the clean proxy.

Environments that explicitly provide a deterministic transition model are
enumerated over nonterminal state-action pairs. A TimeLimit wrapper is
permitted: the table metric describes the underlying MDP, not the time-limit
horizon. Other wrappers and environments are sampled with a random policy
on the clean proxy, retaining each realized successor, termination flag,
and reward from the same step. Sampling resets at episode ends.

Feature computation reuses the estimator's transition-feature function.
Proxy rewards include shaping but exclude training reward noise.

`rare_regime_evaluation_sets` builds separate common and rare evaluation sets
for the rare-regime environments (`envs.rare_regimes`,
`envs.lunar_lander_regimes`), whose rare configuration a random-policy sample
would seldom contain.
"""

import dataclasses
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import gymnasium as gym
import numpy as np

from drmdp import metrics, oracle, rewardfeat
from drmdp.envs import lunar_lander_regimes, models, rare_regimes

DEFAULT_NUM_SAMPLES = 10_000
RARE_REGIME_NUM_SAMPLES = 2_000
RARE_REGIME_SEED = 12_345
# uniform-action rate of the LunarLander rollout behind the regime sets; the
# heuristic lander rarely lands at higher rates
RARE_REGIME_LUNAR_EXPLORATION_RATE = 0.1


def true_reward_error_fn(
    proxy_env: gym.Env,
    feats_fn: rewardfeat.TransitionFeatureFn,
    intercept: bool = False,
    num_samples: int = DEFAULT_NUM_SAMPLES,
    seed: int | None = None,
) -> Callable[[np.ndarray], Mapping[str, Any]]:
    """Returns a callable scoring estimator weights against proxy rewards.

    Declared deterministic models score every nonterminal state-action pair,
    caching the feature matrix. Other environments draw `num_samples`
    random-policy steps per call. With a seed, calls draw the same samples
    so differences between measurements reflect the weights.
    """
    enumerate_model = supports_discrete_enumeration(proxy_env)
    discrete_cache: tuple[np.ndarray, np.ndarray] | None = None
    regime_cache: Any = None

    def measure(weights: np.ndarray) -> Mapping[str, Any]:
        nonlocal discrete_cache, regime_cache
        if enumerate_model:
            if discrete_cache is None:
                discrete_cache = discrete_state_action_rewards(
                    proxy_env=proxy_env, feats_fn=feats_fn, intercept=intercept
                )
            features, true_rewards = discrete_cache
        else:
            features, true_rewards = random_policy_rewards(
                proxy_env=proxy_env,
                feats_fn=feats_fn,
                intercept=intercept,
                num_samples=num_samples,
                seed=seed,
            )
        predicted = np.dot(features, weights)
        record: dict[str, Any] = {
            "rmse": metrics.rmse(v_pred=predicted, v_true=true_rewards, axis=0),
            "num_samples": len(true_rewards),
        }
        if is_rare_regime(proxy_env):
            if regime_cache is None:
                regime_cache = _regime_sets_with_intercept(
                    proxy_env, feats_fn, intercept
                )
            for label, (design, truth) in zip(("common", "rare"), regime_cache):
                record[f"rmse_{label}"] = metrics.rmse(
                    v_pred=np.dot(design, weights), v_true=truth, axis=0
                )
        return record

    return measure


def is_rare_regime(env: gym.Env) -> bool:
    """Whether `env` is a rare-regime environment with common and rare sets."""
    if isinstance(env.unwrapped, rare_regimes.RareRegimeEnv):
        return True
    probe: Any = env
    while probe is not None:
        if isinstance(probe, lunar_lander_regimes.RegimeWrapper):
            return True
        probe = getattr(probe, "env", None)
    return False


def rare_regime_evaluation_sets(
    env: gym.Env,
    feats_fn: rewardfeat.TransitionFeatureFn,
    task_oracle: Any,
    exploration_rate: float,
    num_samples: int,
    seed: int,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """
    Common and rare `(design, clean reward)` sets of a rare-regime environment.

    A `rare_regimes.RareRegimeEnv` samples each set directly from its state
    space. A LunarLander regime environment runs one behaviour rollout
    (`task_oracle` with uniform actions at `exploration_rate`) from `seed`;
    the rare set reuses each common transition with the regime entries of
    the rare configuration, and its reward is the clean reward with the
    regime term recomputed. The rare set thus evaluates the reward function
    on rare rows under the physics of the common configuration.
    """
    base = env.unwrapped
    if isinstance(base, rare_regimes.RareRegimeEnv):
        return _sampled_regime_sets(base, num_samples, seed)
    probe: Any = env
    while not isinstance(probe, lunar_lander_regimes.RegimeWrapper):
        probe = getattr(probe, "env", None)
        if probe is None:
            raise TypeError("environment is not a rare-regime environment")
    return _rollout_regime_sets(
        env, probe, feats_fn, task_oracle, exploration_rate, num_samples, seed
    )


def discrete_state_action_rewards(
    proxy_env: gym.Env,
    feats_fn: rewardfeat.TransitionFeatureFn,
    intercept: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Enumerates deterministic, nonterminal state-action pairs.

    Rows are state-major in ascending state ID order, then action-minor.
    Terminal states come from environment metadata, not self-loop inference.
    The table contains no info or time-limit truncation flags. Features that
    require an info event raise rather than assigning a missing event zero.

    Wrappers that may change rewards, actions, or observations must use
    sampling unless their model is supported explicitly.
    """
    model = _discrete_model(proxy_env)
    if model is None:
        raise ValueError("Enumeration requires a declared transition model")
    features: list[np.ndarray] = []
    true_rewards: list[float] = []
    for state_id in sorted(model.transition):
        if state_id in model.terminal_state_ids:
            continue
        obs = model.observations[state_id]
        for action, entries in sorted(model.transition[state_id].items()):
            _, next_state_id, reward, terminated = _deterministic_outcome(entries)
            next_obs = model.observations[next_state_id]
            features.append(
                step_features(
                    feats_fn=feats_fn,
                    obs=obs,
                    action=action,
                    next_obs=next_obs,
                    terminated=bool(terminated),
                    intercept=intercept,
                )
            )
            true_rewards.append(float(reward))
    if not features:
        raise ValueError("Transition model has no nonterminal state-action pairs")
    return np.stack(features), np.array(true_rewards)


def random_policy_rewards(
    proxy_env: gym.Env,
    feats_fn: rewardfeat.TransitionFeatureFn,
    intercept: bool = False,
    num_samples: int = DEFAULT_NUM_SAMPLES,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Samples features and rewards together, resetting at episode ends."""
    if num_samples < 1:
        raise ValueError("num_samples must be positive")
    if seed is not None:
        proxy_env.action_space.seed(seed)
        obs, _ = proxy_env.reset(seed=seed)
    else:
        obs, _ = proxy_env.reset()
    features: list[np.ndarray] = []
    true_rewards: list[float] = []
    for _ in range(num_samples):
        action = proxy_env.action_space.sample()
        next_obs, reward, term, trunc, info = proxy_env.step(action)
        features.append(
            step_features(
                feats_fn=feats_fn,
                obs=obs,
                action=action,
                next_obs=next_obs,
                terminated=term,
                truncated=trunc,
                info=info,
                intercept=intercept,
            )
        )
        true_rewards.append(float(reward))
        obs = next_obs
        if term or trunc:
            obs, _ = proxy_env.reset()
    return np.stack(features), np.array(true_rewards)


def step_features(
    feats_fn: rewardfeat.TransitionFeatureFn,
    obs: np.ndarray,
    action: int,
    next_obs: np.ndarray,
    terminated: bool = False,
    truncated: bool = False,
    info: Mapping[str, Any] | None = None,
    intercept: bool = False,
) -> np.ndarray:
    """Computes the estimator's features, including its intercept if enabled."""
    transition = rewardfeat.Transition(
        observation=obs,
        action=action,
        next_observation=next_obs,
        terminated=terminated,
        truncated=truncated,
        info=info if info is not None else {},
    )
    features = np.asarray(feats_fn(transition), dtype=np.float64)
    if features.shape != (feats_fn.feature_dim,):
        raise ValueError(f"Reward features returned shape {features.shape}")
    if intercept:
        features = np.concatenate([features, np.array([1.0])])
    return features


def supports_discrete_enumeration(env: gym.Env) -> bool:
    """Whether the proxy explicitly provides a deterministic transition model."""
    model = _discrete_model(env)
    if model is None:
        return False
    try:
        for actions in model.transition.values():
            for entries in actions.values():
                _deterministic_outcome(entries)
    except ValueError:
        return False
    return True


def _discrete_model(env: gym.Env) -> models.DiscreteTransitionModel | None:
    # A time limit changes the horizon, not the underlying MDP transitions.
    while (
        isinstance(env, gym.wrappers.TimeLimit) and type(env) is gym.wrappers.TimeLimit
    ):
        env = env.env
    # Forwarded or inherited providers may describe different runtime semantics.
    if "discrete_transition_model" not in vars(type(env)):
        return None
    if isinstance(env, models.DiscreteTransitionModelProvider):
        return env.discrete_transition_model()
    return None


def _deterministic_outcome(
    entries: Sequence[tuple[float, int, float, bool]],
) -> tuple[float, int, float, bool]:
    realized = [entry for entry in entries if entry[0] != 0.0]
    if len(realized) != 1 or realized[0][0] != 1.0:
        raise ValueError("Enumeration requires deterministic transition outcomes")
    return realized[0]


def _sampled_regime_sets(
    env: rare_regimes.RareRegimeEnv, num_samples: int, seed: int
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    sets = []
    for rare in (False, True):
        observations, actions = env.evaluation_transitions(num_samples, rare, rng)
        design = np.array(
            [
                env.reward_features(obs, int(act))
                for obs, act in zip(observations, actions)
            ]
        )
        sets.append((design, design @ env.weights))
    return sets[0], sets[1]


def _rollout_regime_sets(
    env: gym.Env,
    regime: lunar_lander_regimes.RegimeWrapper,
    feats_fn: rewardfeat.TransitionFeatureFn,
    task_oracle: Any,
    exploration_rate: float,
    num_samples: int,
    seed: int,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    rare_entries = np.asarray(regime.rare_regime, dtype=np.float32)
    common_rows: list[np.ndarray] = []
    rare_rows: list[np.ndarray] = []
    common_truth: list[float] = []
    rare_truth: list[float] = []
    observation, _ = env.reset(seed=seed)
    while len(common_rows) < num_samples:
        if rng.random() < exploration_rate:
            action = int(rng.integers(env.action_space.n))
        else:
            action = int(task_oracle.action(observation))
        next_observation, reward, term, trunc, info = env.step(action)
        if not regime.is_rare(np.asarray(observation)):
            transition = rewardfeat.Transition(
                observation, action, next_observation, term, trunc, info
            )
            row = feats_fn(transition)
            rare_observation = np.array(observation, dtype=np.float32)
            rare_observation[-rare_entries.size :] = rare_entries
            rare_row = feats_fn(
                dataclasses.replace(transition, observation=rare_observation)
            )
            block_change = (rare_row - row)[-regime.weights.size :] @ regime.weights
            common_rows.append(row)
            common_truth.append(float(reward))
            rare_rows.append(rare_row)
            rare_truth.append(float(reward) + float(block_change))
        observation = next_observation
        if term or trunc:
            observation, _ = env.reset()
    return (
        (np.array(common_rows), np.array(common_truth)),
        (np.array(rare_rows), np.array(rare_truth)),
    )


def _regime_sets_with_intercept(
    env: gym.Env, feats_fn: rewardfeat.TransitionFeatureFn, intercept: bool
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    sets = rare_regime_evaluation_sets(
        env,
        feats_fn=feats_fn,
        task_oracle=oracle.LunarLanderHeuristicOracle(env),
        exploration_rate=RARE_REGIME_LUNAR_EXPLORATION_RATE,
        num_samples=RARE_REGIME_NUM_SAMPLES,
        seed=RARE_REGIME_SEED,
    )
    if not intercept:
        return sets
    common, rare = (
        (np.concatenate([design, np.ones((len(design), 1))], axis=1), truth)
        for design, truth in sets
    )
    return common, rare
