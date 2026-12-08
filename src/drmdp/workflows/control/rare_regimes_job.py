"""
Ray job: control check on the rare-regime MDPs (plan Phase 3).

Runs `task.policy_control` for the full-reward reference (no delay), LEAST
(`least-lfa`, `factors` check) and BLADE-TD NIG (`blade-td-nig`), learner
discount 0.99, no reward noise, with the problem specs of the control
campaign's illustration family. One Ray task per (environment, level, arm,
delay, run). A batch selects environments, difficulty levels, window lengths
and the episode budget.

Submission to a Ray cluster, for example:

    ray job submit --address=$CLUSTER_URI --no-wait -- \
        python src/drmdp/workflows/control/rare_regimes_job.py \
        --batch a1 --num-runs 10 --output-dir OUTPUT_DIR
"""

import argparse
import dataclasses
import itertools
import logging
import os
from collections.abc import Mapping, Sequence
from typing import Any

import ray

from drmdp import core, task
from drmdp.workflows import rare_regimes, raytasks
from drmdp.workflows.control import exps

logger = logging.getLogger(__name__)

GAMMA = 0.99

FAMILY_A_FEATS: Sequence[Mapping[str, Any]] = (
    {
        "name": "splice-tile-observation-action-ft",
        "args": {"tiling_dim": 8, "num_tilings": 8, "hash_dim": 1024},
    },
)
FAMILY_B_FEATS: Sequence[Mapping[str, Any]] = (
    {
        "name": "splice-tile-observation-action-ft",
        "args": {
            "tiling_dim": exps.LUNAR_LANDER_TILING_DIM,
            "num_tilings": exps.LUNAR_LANDER_NUM_TILINGS,
            "hash_dim": exps.LUNAR_LANDER_HASH_DIM,
        },
    },
)


@dataclasses.dataclass(frozen=True)
class Batch:
    env_names: Sequence[str]
    levels: Sequence[int]
    delays: Sequence[int]
    episodes: int
    log_episode_frequency: int


BATCHES: Mapping[str, Batch] = {
    # A2 at both levels and both window lengths
    "a2": Batch(("RareJunction-v0",), (0, 2), (5, 15), 300, 10),
    # A1 hardest level, longer budget for the far arc
    "a1-long": Batch(("RareRing-Arc-v0",), (2,), (5,), 3000, 50),
    # V3 hardest level at the control campaign's LunarLander budget
    "v3-long": Batch(("LunarLander-LateBeacon-v0",), (2,), (5,), 4000, 200),
    # plan Phase 3 grid (two levels, two delays) for the remaining variants
    "a1": Batch(("RareRing-Arc-v0",), (0, 2), (5, 15), 300, 10),
    "a3a4": Batch(("RareRing-Late-v0", "RareRing-Switch-v0"), (0, 2), (5, 15), 300, 10),
    # A2 per level, for replication counts that differ by level
    "a2-l0": Batch(("RareJunction-v0",), (0,), (5, 15), 300, 10),
    "a2-l2": Batch(("RareJunction-v0",), (2,), (5, 15), 300, 10),
    "lunar": Batch(
        ("LunarLander-Storm-v0", "LunarLander-Zones-v0", "LunarLander-LateBeacon-v0"),
        (0, 2),
        (5, 15),
        4000,
        200,
    ),
}


@dataclasses.dataclass(frozen=True)
class Args:
    batch: str
    num_runs: int
    output_dir: str
    run_offset: int
    cluster_uri: str | None


def create_tasks(
    batch: Batch, num_runs: int, output_dir: str, run_offset: int = 0
) -> Sequence[core.ExperimentInstance]:
    """
    Instances for runs `run_offset` to `run_offset + num_runs - 1`. The run
    index is the instance ID, which seeds the run, so an offset adds runs
    with seeds disjoint from earlier submissions.
    """
    instances = []
    for env_name, level in itertools.product(batch.env_names, batch.levels):
        config = rare_regimes.ENVS[env_name]
        family_a = config.features == rare_regimes.FAMILY_A_FEATURES
        feats_spec = list(FAMILY_A_FEATS if family_a else FAMILY_B_FEATS)
        env_args = {
            **config.fixed_args,
            config.difficulty_param: config.levels[level],
            "max_episode_steps": config.max_episode_steps,
        }
        for arm, delay, spec in _problem_specs(
            env_name, env_args, feats_spec, config.features, batch.delays
        ):
            exp_id = f"{env_name}-L{level}-{arm}-d{delay}"
            for run in range(run_offset, run_offset + num_runs):
                instances.append(
                    core.ExperimentInstance(
                        exp_id=exp_id,
                        instance_id=run,
                        experiment=core.Experiment(
                            env_spec=core.EnvSpec(
                                name=env_name,
                                args=env_args,
                                feats_spec=feats_spec,
                                metadata={
                                    "level": level,
                                    "arm": arm,
                                    "delay": delay,
                                },
                            ),
                            problem_spec=core.ProblemSpec(**spec),
                            epochs=1,
                        ),
                        run_config=core.RunConfig(
                            num_runs=num_runs,
                            episodes_per_run=batch.episodes,
                            log_episode_frequency=batch.log_episode_frequency,
                            use_seed=True,
                            output_dir=os.path.join(output_dir, exp_id, f"run_{run}"),
                        ),
                        context=None,
                        export_model=False,
                    )
                )
    return tuple(instances)


@ray.remote
def run_experiment(instance: core.ExperimentInstance) -> str:
    task_id = f"{instance.exp_id}/{instance.instance_id}"
    task.policy_control(instance)
    return task_id


def main(args: Args) -> None:
    instances = create_tasks(
        BATCHES[args.batch], args.num_runs, args.output_dir, args.run_offset
    )
    with ray.init(args.cluster_uri) as context:
        logger.info("Ray Context: %s; submitting %d tasks", context, len(instances))
        refs = [run_experiment.remote(instance) for instance in instances]
        raytasks.wait_till_completion(refs, name="rare-regime-control")


def parse_args() -> Args:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", required=True, choices=tuple(BATCHES))
    parser.add_argument("--num-runs", type=int, required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--cluster-uri", default=None)
    parser.add_argument("--run-offset", type=int, default=0)
    known, _ = parser.parse_known_args()
    return Args(**vars(known))


def _problem_specs(
    env_name: str,
    env_args: Mapping[str, Any],
    feats_spec: Sequence[Mapping[str, Any]],
    transition_feats_name: str,
    delays: Sequence[int],
) -> Sequence[tuple[str, int | None, Mapping[str, Any]]]:
    """Full reward (no delay), LEAST and BLADE-TD NIG at `delays`."""
    learning_rate_config, _ = exps.derived_learning_rate_config(
        env_name=env_name, env_args=env_args, feats_specs=[feats_spec], rule="dim"
    )
    selected = []
    for spec in exps._illustration_problem_specs(
        learning_rate_config, [{"name": transition_feats_name, "args": {}}]
    ):
        mapper = spec["reward_mapper"]["name"]
        delay = (spec["delay_config"] or {}).get("args", {}).get("delay")
        if spec["gamma"] != GAMMA:
            continue
        if (
            mapper == "identity"
            and delay is None
            and spec["policy_type"] == "markovian"
        ):
            selected.append(("full-reward", None, spec))
        elif mapper in ("least-lfa", "blade-td-nig") and delay in delays:
            selected.append((mapper, delay, spec))
    return tuple(selected)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main(parse_args())
