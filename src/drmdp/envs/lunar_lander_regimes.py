r"""
LunarLander-v3 variants with a rare reward regime (family B).

Both wrappers sit on `lunar_lander.LunarLanderRewardObs`, append regime
entries to its observation, and add a regime term to the reward. The term is
linear in a two-column regime block, gated by the nonterminal flag like the
fuel columns of `rewardfeat.LunarLanderRewardFeatures`, so the per-step reward
stays linear in the concatenated features.

- `StormRegimeWrapper` (V1, level shift): a storm starts with probability
  `prob` per step and lasts `duration` steps. During a storm the regime level
  is $m = 5$ and wind is on; otherwise $m = 3$. The block is
  $(1-\tau)(m,\ m\,1[\text{main}])$. On calm data both columns are multiples of
  the action indicators, so the matrix passes the `factors` check while rank
  deficient. The reward subtracts the term at $m = 3$, so calm steps keep the
  base reward and a storm adds the term at $m = 5$ minus that at $m = 3$.
- `ZoneOverlapWrapper` (V2, mutual exclusion): with band
  $B = [c - \delta/2, c + \delta/2]$ on the horizontal position $x$,
  $z_L = 1[x < 0 \lor x \in B]$ and $z_R = 1[x \ge 0 \lor x \in B]$. Outside
  the band exactly one indicator is on; inside it both are. The block is
  $(1-\tau)(z_L, z_R)$, whose columns sum to the nonterminal flag outside the
  band. The reward subtracts the mean zone weight on nonterminal steps, so
  remaining airborne earns little outside the band. Each indicator is on in
  ordinary flight on its side of the start, so
  a band visit changes the rank of the buffered matrix without adding a
  column. Zones that meet only at the band would leave one indicator off
  until the lander crosses the band, and the `factors` check would defer
  the fit instead of letting it be biased.

- `LateBeaconWrapper` (V3, late onset): a fuel-price level $b$ is 1 before
  episode step $T$ and $1 + \beta$ from it on. The block is
  $(1-\tau)\, b\, 1[\text{main}]$. Before the onset it equals the
  main-engine column of the base features exactly, so early-only data pass
  the `factors` check while rank deficient. The reward subtracts the term at
  $b = 1$, so the cost applies only from the onset. A block proportional to a
  continuous column (for example the distance to the pad) is collinear only
  up to floating-point rounding; the least-squares solver then keeps a
  singular value near zero and the fit amplifies reward noise.

The regime is read from the observation the action is taken in.
"""

from typing import Any

import gymnasium as gym
import numpy as np

from drmdp.envs import lunar_lander

COMMON_LEVEL = 3.0
RARE_LEVEL = 5.0
MAIN_ENGINE = 2
REGIME_BLOCK_SIZE = 2
REGIME_INFO_KEY = "regime_rare"


class RegimeWrapper(gym.Wrapper):
    """Shared step logic: regime block, reward term, rare label."""

    regime_size: int
    # regime entries of the rare configuration
    rare_regime: tuple[float, ...]
    # regime entries of the common configuration, when there is a single one;
    # the reward then subtracts the regime term evaluated there, so the
    # common configuration keeps the base LunarLander reward
    common_regime: tuple[float, ...] | None = None

    def __init__(self, env: gym.Env, weights: tuple[float, float]):
        super().__init__(env)
        self.weights = np.asarray(weights, dtype=np.float64)
        base = env.observation_space
        self.observation_space = gym.spaces.Box(
            low=np.concatenate([base.low, np.zeros(self.regime_size, np.float32)]),
            high=np.concatenate(
                [base.high, np.full(self.regime_size, 5.0, np.float32)]
            ),
            dtype=np.float32,
        )
        self._regime = np.zeros(self.regime_size, dtype=np.float32)
        self._rng = np.random.default_rng()

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        observation, info = self.env.reset(seed=seed, options=options)
        self._reset_regime(observation)
        return self._augment(observation), info

    def step(self, action):
        current = self._augment_current()
        observation, reward, term, trunc, info = self.env.step(action)
        block = self.regime_block(current, int(action), bool(term))
        reward = float(reward) + float(block @ self.weights)
        reward -= self._common_term(current, int(action), bool(term))
        info = {**info, REGIME_INFO_KEY: self.is_rare(current)}
        self._advance(observation)
        return self._augment(observation), reward, term, trunc, info

    def regime_block(
        self, observation: np.ndarray, action: int, terminated: bool
    ) -> np.ndarray:
        raise NotImplementedError

    def is_rare(self, observation: np.ndarray) -> bool:
        raise NotImplementedError

    def _common_term(self, observation: np.ndarray, action: int, terminated: bool):
        """
        Regime term at the common configuration. It is a multiple of the
        action indicators of the base features, so subtracting it keeps the
        reward linear in the existing columns.
        """
        if self.common_regime is None:
            return 0.0
        common = np.array(observation, dtype=np.float64)
        common[-self.regime_size :] = self.common_regime
        return float(self.regime_block(common, action, terminated) @ self.weights)

    def _augment(self, observation: Any) -> np.ndarray:
        self._last = np.asarray(observation, dtype=np.float32)
        return np.concatenate([self._last, self._regime]).astype(np.float32)

    def _augment_current(self) -> np.ndarray:
        return np.concatenate([self._last, self._regime])

    def _reset_regime(self, observation: Any) -> None:
        raise NotImplementedError

    def _advance(self, observation: Any) -> None:
        raise NotImplementedError


class StormRegimeWrapper(RegimeWrapper):
    """V1: storms with wind and a level shift in the regime feature."""

    regime_size = 1
    rare_regime = (RARE_LEVEL,)
    common_regime = (COMMON_LEVEL,)

    def __init__(
        self,
        env: gym.Env,
        prob: float = 0.003,
        duration: int = 60,
        wind_power: float = 15.0,
        turbulence_power: float = 1.5,
        weights: tuple[float, float] = (-1.0, -1.0),
    ):
        super().__init__(env, weights)
        self.prob = prob
        self.duration = duration
        self.wind_power = wind_power
        self.turbulence_power = turbulence_power
        self._remaining = 0

    def regime_block(self, observation, action, terminated):
        level = float(observation[-1])
        gate = 0.0 if terminated else 1.0
        return gate * np.array([level, level * float(action == MAIN_ENGINE)])

    def is_rare(self, observation):
        return bool(observation[-1] == RARE_LEVEL)

    def _reset_regime(self, observation):
        self._remaining = 0
        self._set_level()

    def _advance(self, observation):
        if self._remaining > 0:
            self._remaining -= 1
        elif self._rng.random() < self.prob:
            self._remaining = self.duration
        self._set_level()

    def _set_level(self) -> None:
        storm = self._remaining > 0
        self._regime = np.array([RARE_LEVEL if storm else COMMON_LEVEL], np.float32)
        lander = self.env.unwrapped
        lander.enable_wind = storm
        lander.wind_power = self.wind_power
        lander.turbulence_power = self.turbulence_power
        if not hasattr(lander, "wind_idx"):
            # set by `reset` only when wind is enabled at construction
            lander.wind_idx = int(self._rng.integers(-9999, 9999))
            lander.torque_idx = int(self._rng.integers(-9999, 9999))


class ZoneOverlapWrapper(RegimeWrapper):
    """V2: left and right zones that overlap in a band above the pad."""

    regime_size = 2
    rare_regime = (1.0, 1.0)

    def __init__(
        self,
        env: gym.Env,
        band_width: float = 0.1,
        band_center: float = 0.5,
        weights: tuple[float, float] = (0.6, 0.4),
    ):
        super().__init__(env, weights)
        self.band_width = band_width
        self.band_center = band_center

    def regime_block(self, observation, action, terminated):
        gate = 0.0 if terminated else 1.0
        return gate * np.asarray(observation[-2:], dtype=np.float64)

    def _common_term(self, observation, action, terminated):
        # outside the band exactly one zone is on; subtracting the mean zone
        # weight on nonterminal steps (a multiple of the action indicators)
        # leaves a per-step term of half the weight difference there
        gate = 0.0 if terminated else 1.0
        return gate * float(np.mean(self.weights))

    def is_rare(self, observation):
        return bool(observation[-2] == 1.0 and observation[-1] == 1.0)

    def _reset_regime(self, observation):
        self._set_zones(observation)

    def _advance(self, observation):
        self._set_zones(observation)

    def _set_zones(self, observation) -> None:
        position = float(np.asarray(observation)[lunar_lander.RAW_OBSERVATION_OFFSET])
        in_band = abs(position - self.band_center) <= self.band_width / 2
        self._regime = np.array(
            [float(position < 0.0 or in_band), float(position >= 0.0 or in_band)],
            dtype=np.float32,
        )


class LateBeaconWrapper(RegimeWrapper):
    """V3: a main-engine cost whose scale rises at episode step `onset`."""

    regime_size = 1

    def __init__(
        self,
        env: gym.Env,
        onset: int = 300,
        beta: float = 1.0,
        weights: tuple[float, ...] = (-2.0,),
    ):
        self.rare_regime = (1.0 + beta,)
        self.common_regime = (1.0,)
        super().__init__(env, weights)  # type: ignore[arg-type]
        self.onset = onset
        self.beta = beta
        self._time = 0

    def regime_block(self, observation, action, terminated):
        gate = 0.0 if terminated else 1.0
        main = float(action == MAIN_ENGINE)
        return np.array([gate * float(observation[-1]) * main])

    def is_rare(self, observation):
        return bool(observation[-1] != 1.0)

    def _reset_regime(self, observation):
        self._time = 0
        self._set_level()

    def _advance(self, observation):
        self._time += 1
        self._set_level()

    def _set_level(self) -> None:
        level = 1.0 + self.beta if self._time >= self.onset else 1.0
        self._regime = np.array([level], dtype=np.float32)


def make(variant: str, **kwargs) -> gym.Env:
    """LunarLander with the reward observation and a regime wrapper."""
    env = gym.make(
        "LunarLander-v3",
        max_episode_steps=kwargs.get(
            "max_episode_steps", lunar_lander.DEFAULT_MAX_EPISODE_STEPS
        ),
        enable_wind=False,
        render_mode=None,
    )
    env = lunar_lander.LunarLanderAwakeInfoWrapper(env)
    env = lunar_lander.LunarLanderRewardObs(env)
    if variant == "storm":
        storm_args = ("prob", "duration", "wind_power", "turbulence_power", "weights")
        return StormRegimeWrapper(
            env, **{key: kwargs[key] for key in storm_args if key in kwargs}
        )
    if variant == "zones":
        zone_args = ("band_width", "band_center", "weights")
        return ZoneOverlapWrapper(
            env, **{key: kwargs[key] for key in zone_args if key in kwargs}
        )
    if variant == "late-beacon":
        beacon_args = ("onset", "beta", "weights")
        return LateBeaconWrapper(
            env, **{key: kwargs[key] for key in beacon_args if key in kwargs}
        )
    raise ValueError(f"unknown LunarLander regime variant {variant!r}")
