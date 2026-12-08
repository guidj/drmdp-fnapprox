r"""
MDPs in which a reward-relevant configuration is rare or appears late.

Each environment has a continuous observation, three discrete actions and a
reward that is linear in `reward_features(observation, action)`:

$$r(s, a) = \phi(s, a)^\top w.$$

The rare configuration moves $\phi$ off the subspace spanned by the common
configurations without introducing a column that is otherwise zero. A
least-squares fit on window sums without rare transitions therefore passes
the `factors` estimation check, and its minimum-norm solution is exact on
common transitions and biased on rare ones.

- `RingArcEnv` (A1, level shift): a regime level $d$ is 3 on the ring and 5
  inside an arc opposite the start.
- `JunctionEnv` (A2, mutual exclusion): two corridor indicators are both on
  only inside a junction band.
- `LateOnsetRingEnv` (A3, temporal rarity): $d$ switches from 3 to 5 at
  episode step $T$; reaching a target arc terminates the episode.
- `SwitchingRingEnv` (A4): $d$ switches to 5 with probability $p$ per step,
  independent of position, for a fixed number of steps.

Every environment provides `optimal_action`, the greedy policy of the true
reward, and `evaluation_transitions`, which samples common and rare
(observation, action) pairs for measuring reward error.
"""

import abc
import math
from collections.abc import Sequence
from typing import Any

import gymnasium as gym
import numpy as np

COMMON_LEVEL = 3.0
RARE_LEVEL = 5.0
NUM_ACTIONS = 3

# ring actions
CLOCKWISE = 0
COUNTER_CLOCKWISE = 1
STAY = 2

# junction actions
LEFT = 0
RIGHT = 1

_RING_DP_CELLS = 360
_DP_GAMMA = 0.99
_DP_SWEEPS = 3000


class RareRegimeEnv(gym.Env, abc.ABC):
    """Shared interface: linear reward and the rare-configuration label."""

    action_space = gym.spaces.Discrete(NUM_ACTIONS)

    def __init__(self, weights: Sequence[float]):
        self.weights = np.asarray(weights, dtype=np.float64)
        self._rng = np.random.default_rng()

    @property
    def feature_dim(self) -> int:
        return int(self.weights.size)

    @abc.abstractmethod
    def reward_features(self, observation: np.ndarray, action: int) -> np.ndarray:
        """$\\phi(s, a)$; the reward is its dot product with `weights`."""

    @abc.abstractmethod
    def is_rare(self, observation: np.ndarray) -> bool:
        """Whether `observation` is in the rare configuration."""

    @abc.abstractmethod
    def optimal_action(self, observation: np.ndarray) -> int:
        """Greedy action of the true reward."""

    @abc.abstractmethod
    def evaluation_transitions(
        self, num: int, rare: bool, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        """`num` observations and actions, all rare or all common."""

    def action(self, observation: Any) -> int:
        """Task-oracle interface (`oracle.TaskOracle`)."""
        return self.optimal_action(np.asarray(observation))

    def reward(self, observation: np.ndarray, action: int) -> float:
        return float(self.reward_features(observation, action) @ self.weights)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        return self._reset_state(), {}

    @abc.abstractmethod
    def _reset_state(self) -> np.ndarray: ...


class _RingEnv(RareRegimeEnv):
    r"""
    Angle $\theta$ on a circle, moved by $\pm\Delta$ plus uniform noise.

    Observation: $(\cos\theta, \sin\theta, d)$. Features: intercept, $d$, and
    $(\cos\theta, \sin\theta)$ for each moving action, so the reward varies
    with position and action.
    """

    DEFAULT_WEIGHTS = (-2.0, 0.5, 0.2, 0.1, -0.1, -0.2)

    def __init__(
        self,
        num_cells: int = 24,
        noise: float = 0.03,
        weights: Sequence[float] = DEFAULT_WEIGHTS,
    ):
        super().__init__(weights)
        self.step_size = 2.0 * math.pi / num_cells
        self.noise = noise
        self.observation_space = gym.spaces.Box(
            low=np.array([-1.0, -1.0, COMMON_LEVEL], dtype=np.float32),
            high=np.array([1.0, 1.0, RARE_LEVEL], dtype=np.float32),
        )
        self.theta = 0.0
        self.level = COMMON_LEVEL

    def reward_features(self, observation: np.ndarray, action: int) -> np.ndarray:
        cos, sin, level = (float(value) for value in observation)
        clockwise = float(action == CLOCKWISE)
        counter = float(action == COUNTER_CLOCKWISE)
        return np.array(
            [1.0, level, clockwise * cos, clockwise * sin, counter * cos, counter * sin]
        )

    def is_rare(self, observation: np.ndarray) -> bool:
        return bool(observation[2] == RARE_LEVEL)

    def step(self, action: int):
        observation = self._observation()
        reward = self.reward(observation, int(action))
        self.theta = self._move(self.theta, int(action))
        terminated = self._advance()
        return self._observation(), reward, terminated, False, {}

    def _move(self, theta: float, action: int) -> float:
        direction = {CLOCKWISE: -1.0, COUNTER_CLOCKWISE: 1.0, STAY: 0.0}[action]
        jitter = self._rng.uniform(-self.noise, self.noise) if direction else 0.0
        return (theta + direction * self.step_size + jitter) % (2.0 * math.pi)

    def _observation(self) -> np.ndarray:
        return np.array(
            [math.cos(self.theta), math.sin(self.theta), self.level], dtype=np.float32
        )

    def _theta_of(self, observation: np.ndarray) -> float:
        return math.atan2(float(observation[1]), float(observation[0])) % (
            2.0 * math.pi
        )

    def _random_ring_transitions(
        self, num: int, level: float, rng: np.random.Generator, arc=None
    ) -> tuple[np.ndarray, np.ndarray]:
        if arc is None:
            thetas = rng.uniform(0, 2 * math.pi, num)
        else:
            thetas = rng.uniform(arc[0], arc[1], num) % (2 * math.pi)
        observations = np.stack(
            [np.cos(thetas), np.sin(thetas), np.full(num, level)], axis=1
        )
        return observations, rng.integers(NUM_ACTIONS, size=num)

    @abc.abstractmethod
    def _advance(self) -> bool:
        """Updates the regime after a move; returns whether to terminate."""


class RingArcEnv(_RingEnv):
    """A1: $d = 5$ inside an arc of width `arc_width` centred opposite the start."""

    def __init__(
        self,
        arc_width: float = 0.5,
        arc_center: float = math.pi,
        num_cells: int = 24,
        noise: float = 0.03,
        weights: Sequence[float] = _RingEnv.DEFAULT_WEIGHTS,
    ):
        super().__init__(num_cells=num_cells, noise=noise, weights=weights)
        self.arc = (arc_center - arc_width / 2.0, arc_center + arc_width / 2.0)
        self._greedy = _ring_greedy_actions(self, self._level_at)

    def optimal_action(self, observation: np.ndarray) -> int:
        cell = int(self._theta_of(observation) / (2 * math.pi) * _RING_DP_CELLS)
        return int(self._greedy[cell % _RING_DP_CELLS])

    def evaluation_transitions(self, num, rare, rng):
        if rare:
            return self._random_ring_transitions(num, RARE_LEVEL, rng, arc=self.arc)
        observations, actions = self._random_ring_transitions(num, COMMON_LEVEL, rng)
        keep = np.array(
            [
                self._level_at(self._theta_of(obs)) == COMMON_LEVEL
                for obs in observations
            ]
        )
        return observations[keep], actions[keep]

    def _level_at(self, theta: float) -> float:
        return RARE_LEVEL if self.arc[0] <= theta <= self.arc[1] else COMMON_LEVEL

    def _reset_state(self) -> np.ndarray:
        self.theta = 0.0
        self.level = self._level_at(self.theta)
        return self._observation()

    def _advance(self) -> bool:
        self.level = self._level_at(self.theta)
        return False


class SwitchingRingEnv(_RingEnv):
    """A4: $d = 5$ for `duration` steps after a switch with probability `prob`."""

    def __init__(
        self,
        prob: float = 0.01,
        duration: int = 10,
        num_cells: int = 24,
        noise: float = 0.03,
        weights: Sequence[float] = _RingEnv.DEFAULT_WEIGHTS,
    ):
        super().__init__(num_cells=num_cells, noise=noise, weights=weights)
        self.prob = prob
        self.duration = duration
        self._remaining = 0
        self._greedy = _ring_greedy_actions(self, lambda theta: COMMON_LEVEL)

    def optimal_action(self, observation: np.ndarray) -> int:
        cell = int(self._theta_of(observation) / (2 * math.pi) * _RING_DP_CELLS)
        return int(self._greedy[cell % _RING_DP_CELLS])

    def evaluation_transitions(self, num, rare, rng):
        level = RARE_LEVEL if rare else COMMON_LEVEL
        return self._random_ring_transitions(num, level, rng)

    def _reset_state(self) -> np.ndarray:
        self.theta, self._remaining, self.level = 0.0, 0, COMMON_LEVEL
        return self._observation()

    def _advance(self) -> bool:
        if self._remaining > 0:
            self._remaining -= 1
        elif self._rng.random() < self.prob:
            self._remaining = self.duration
        self.level = RARE_LEVEL if self._remaining > 0 else COMMON_LEVEL
        return False


class LateOnsetRingEnv(_RingEnv):
    """
    A3: $d$ is 3 before episode step `onset` and 5 from it on.

    Reaching the target arc terminates the episode. The episode step is not
    observed. Weights default to a per-step cost, so the optimal policy heads
    to the target along the shorter direction.
    """

    DEFAULT_WEIGHTS = (-1.0, 0.1, 0.05, 0.02, -0.02, -0.05)

    def __init__(
        self,
        onset: int = 20,
        target_width: float = 0.5,
        target_center: float = math.pi,
        num_cells: int = 24,
        noise: float = 0.03,
        weights: Sequence[float] = DEFAULT_WEIGHTS,
    ):
        super().__init__(num_cells=num_cells, noise=noise, weights=weights)
        self.onset = onset
        self.target = (
            target_center - target_width / 2,
            target_center + target_width / 2,
        )
        self.target_center = target_center
        self._time = 0

    def optimal_action(self, observation: np.ndarray) -> int:
        theta = self._theta_of(observation)
        offset = (self.target_center - theta + math.pi) % (2 * math.pi) - math.pi
        return COUNTER_CLOCKWISE if offset >= 0 else CLOCKWISE

    def evaluation_transitions(self, num, rare, rng):
        level = RARE_LEVEL if rare else COMMON_LEVEL
        return self._random_ring_transitions(num, level, rng)

    def _reset_state(self) -> np.ndarray:
        self.theta, self._time = 0.0, 0
        self.level = COMMON_LEVEL if self.onset > 0 else RARE_LEVEL
        return self._observation()

    def _advance(self) -> bool:
        self._time += 1
        self.level = RARE_LEVEL if self._time >= self.onset else COMMON_LEVEL
        return bool(self.target[0] <= self.theta <= self.target[1])


class JunctionEnv(RareRegimeEnv):
    r"""
    A2: position $x \in [-1, 1]$ on a line with two corridor indicators.

    $z_L = 1[x < \delta/2]$ and $z_R = 1[x > -\delta/2]$ are both on only in
    the junction band $|x| < \delta/2$. Observation: $(x, z_L, z_R)$.
    Features: intercept, $z_L$, $z_R$, and $x$ for each moving action.
    Episodes start near either end with equal probability.
    """

    DEFAULT_WEIGHTS = (-1.0, 1.5, 1.2, 0.3, -0.3)

    def __init__(
        self,
        band_width: float = 0.16,
        start_offset: float = 0.9,
        step_size: float = 0.06,
        noise: float = 0.01,
        weights: Sequence[float] = DEFAULT_WEIGHTS,
    ):
        super().__init__(weights)
        self.band_width = band_width
        self.start_offset = start_offset
        self.step_size = step_size
        self.noise = noise
        self.observation_space = gym.spaces.Box(
            low=np.array([-1.0, 0.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
        )
        self.position = -start_offset

    def reward_features(self, observation: np.ndarray, action: int) -> np.ndarray:
        position, left, right = (float(value) for value in observation)
        return np.array(
            [
                1.0,
                left,
                right,
                position * float(action == LEFT),
                position * float(action == RIGHT),
            ]
        )

    def is_rare(self, observation: np.ndarray) -> bool:
        return bool(observation[1] == 1.0 and observation[2] == 1.0)

    def optimal_action(self, observation: np.ndarray) -> int:
        position = float(observation[0])
        if self.is_rare(observation):
            return STAY
        return RIGHT if position < 0 else LEFT

    def evaluation_transitions(self, num, rare, rng):
        half = self.band_width / 2
        if rare:
            positions = rng.uniform(-half, half, num)
        else:
            sides = rng.choice([-1.0, 1.0], num)
            positions = sides * rng.uniform(half + 1e-6, 1.0, num)
        observations = np.stack([self._observation_at(pos) for pos in positions])
        return observations, rng.integers(NUM_ACTIONS, size=num)

    def step(self, action: int):
        observation = self._observation_at(self.position)
        reward = self.reward(observation, int(action))
        direction = {LEFT: -1.0, RIGHT: 1.0, STAY: 0.0}[int(action)]
        jitter = self._rng.normal(0, self.noise) if direction else 0.0
        self.position = float(
            np.clip(self.position + direction * self.step_size + jitter, -1.0, 1.0)
        )
        return self._observation_at(self.position), reward, False, False, {}

    def _observation_at(self, position: float) -> np.ndarray:
        half = self.band_width / 2
        return np.array(
            [position, float(position < half), float(position > -half)],
            dtype=np.float32,
        )

    def _reset_state(self) -> np.ndarray:
        side = -1.0 if self._rng.random() < 0.5 else 1.0
        self.position = side * self.start_offset
        return self._observation_at(self.position)


def _ring_greedy_actions(env: _RingEnv, level_at) -> np.ndarray:
    """Greedy actions of discounted value iteration on noise-free ring cells."""
    thetas = np.arange(_RING_DP_CELLS) * 2 * math.pi / _RING_DP_CELLS
    shift = round(env.step_size / (2 * math.pi) * _RING_DP_CELLS)
    rewards = np.array(
        [
            [
                env.reward(
                    np.array([math.cos(theta), math.sin(theta), level_at(theta)]),
                    action,
                )
                for action in range(NUM_ACTIONS)
            ]
            for theta in thetas
        ]
    )
    cells = np.arange(_RING_DP_CELLS)
    successors = np.stack(
        [(cells - shift) % _RING_DP_CELLS, (cells + shift) % _RING_DP_CELLS, cells],
        axis=1,
    )
    values = np.zeros(_RING_DP_CELLS)
    for _ in range(_DP_SWEEPS):
        updated = (rewards + _DP_GAMMA * values[successors]).max(axis=1)
        if np.max(np.abs(updated - values)) < 1e-9:
            values = updated
            break
        values = updated
    return np.argmax(rewards + _DP_GAMMA * values[successors], axis=1)
