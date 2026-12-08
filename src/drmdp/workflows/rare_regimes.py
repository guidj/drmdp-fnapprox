"""
Rare-regime environments shared by the estimation campaigns.

Each entry gives the difficulty parameter with levels from easiest to
hardest, fixed constructor arguments, the probability of a uniform action
(the task oracle acts otherwise), the episode-step limit, and the reward
feature builder. Used by `reward_estimation.rare_regimes` (local runner) and
`reward_estimation.encodings` (Ray estimation workflow).
"""

import dataclasses
import math
from collections.abc import Mapping, Sequence
from typing import Any

FAMILY_A_FEATURES = "rare-regime-reward-features"
FAMILY_B_FEATURES = "lunar-lander-regime-reward-features"


@dataclasses.dataclass(frozen=True)
class EnvConfig:
    """
    Difficulty parameter with levels from easiest to hardest, fixed
    constructor arguments, the probability of a uniform action (the task
    oracle acts otherwise), and the reward-feature builder.
    """

    difficulty_param: str
    levels: Sequence[Any]
    fixed_args: Mapping[str, Any]
    exploration_rate: float
    max_episode_steps: int
    features: str


ENVS: Mapping[str, EnvConfig] = {
    "RareRing-Arc-v0": EnvConfig(
        "arc_center",
        (math.pi / 3, 2 * math.pi / 3, math.pi),
        {"arc_width": 0.3, "num_cells": 72},
        1.0,
        200,
        FAMILY_A_FEATURES,
    ),
    "RareJunction-v0": EnvConfig(
        "start_offset",
        (0.3, 0.45, 0.6),
        {"band_width": 0.16, "step_size": 0.02},
        1.0,
        200,
        FAMILY_A_FEATURES,
    ),
    # under uniform actions most episodes outlast the onset, so no fit would
    # precede late steps; a goal-directed policy ends most episodes before it
    "RareRing-Late-v0": EnvConfig(
        "onset",
        (20, 40, 60),
        {"target_center": math.pi / 2, "num_cells": 24},
        0.7,
        200,
        FAMILY_A_FEATURES,
    ),
    "RareRing-Switch-v0": EnvConfig(
        "prob",
        (1e-2, 1e-3, 1e-4),
        {"duration": 10, "num_cells": 24},
        1.0,
        200,
        FAMILY_A_FEATURES,
    ),
    # the landing column must appear before the `factors` check passes; at a
    # higher uniform-action rate the heuristic lander rarely lands
    "LunarLander-Storm-v0": EnvConfig(
        "prob",
        (1e-3, 3e-4, 1e-4),
        {"duration": 60, "wind_power": 15.0},
        0.1,
        1000,
        FAMILY_B_FEATURES,
    ),
    "LunarLander-Zones-v0": EnvConfig(
        "band_center",
        (0.3, 0.5, 0.7),
        {"band_width": 0.1},
        0.1,
        1000,
        FAMILY_B_FEATURES,
    ),
    "LunarLander-LateBeacon-v0": EnvConfig(
        "onset",
        (300, 450, 600),
        {"beta": 1.0},
        0.1,
        1000,
        FAMILY_B_FEATURES,
    ),
}
FAMILY_A: Sequence[str] = (
    "RareRing-Arc-v0",
    "RareJunction-v0",
    "RareRing-Late-v0",
    "RareRing-Switch-v0",
)
