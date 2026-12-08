"""
Experiment grid for reward estimation in the rare-regime MDPs.

Plan: `agents/plans/2026-12-04-rare-regime-lunar-lander-mdps.md`, Phase 2.
One cell per (environment, difficulty level, window length, noise multiplier,
seed). Each cell runs every estimator on the same transition stream.
"""

import dataclasses
import itertools
from collections.abc import Mapping, Sequence
from typing import Any

from drmdp.workflows import rare_regimes

WINDOW_LENGTHS: Sequence[int] = (1, 3, 5, 9, 15)
NOISE_STD_MULTIPLIERS: Sequence[float] = (0.0, 1.0)
REFERENCE_STD = 1.0
TOTAL_STEPS = 20_000
CHECKPOINTS: Sequence[int] = (500, 1_000, 2_000, 5_000, 10_000, 20_000)
ATTEMPT_ESTIMATION_EPISODE = 10

FAMILY_A_FEATURES = rare_regimes.FAMILY_A_FEATURES
FAMILY_B_FEATURES = rare_regimes.FAMILY_B_FEATURES
EnvConfig = rare_regimes.EnvConfig
ENVS = rare_regimes.ENVS
FAMILY_A = rare_regimes.FAMILY_A


@dataclasses.dataclass(frozen=True)
class Cell:
    env_name: str
    difficulty_param: str
    difficulty_level: int
    difficulty_value: Any
    window: int
    noise_std_multiplier: float
    seed: int

    @property
    def config(self) -> EnvConfig:
        return ENVS[self.env_name]

    @property
    def exploration_rate(self) -> float:
        return self.config.exploration_rate

    def env_args(self) -> Mapping[str, Any]:
        return {
            **self.config.fixed_args,
            self.difficulty_param: self.difficulty_value,
            "max_episode_steps": self.config.max_episode_steps,
        }


def cells(num_runs: int, env_names: Sequence[str] | None = None) -> Sequence[Cell]:
    names = env_names or FAMILY_A
    out = []
    for env_name in names:
        config = ENVS[env_name]
        for (level, value), window, noise, seed in itertools.product(
            enumerate(config.levels),
            WINDOW_LENGTHS,
            NOISE_STD_MULTIPLIERS,
            range(num_runs),
        ):
            out.append(
                Cell(
                    env_name,
                    config.difficulty_param,
                    level,
                    value,
                    window,
                    noise,
                    seed,
                )
            )
    return tuple(out)
