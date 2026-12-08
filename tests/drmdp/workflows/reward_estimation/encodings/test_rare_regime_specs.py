import pytest

from drmdp.workflows import rare_regimes
from drmdp.workflows.reward_estimation.encodings import exps, job


class TestRareRegimeExperimentSpecs:
    def test_one_spec_per_env_level_and_noise(self):
        specs = exps.rare_regime_experiment_specs()
        keys = {
            (
                spec["name"],
                spec["metadata"]["difficulty_level"],
                spec["metadata"]["noise_std_multiplier"],
            )
            for spec in specs
        }
        expected = sum(len(config.levels) for config in rare_regimes.ENVS.values())
        assert len(keys) == len(specs) == expected * len(exps.NOISE_STD_MULTIPLIERS)

    def test_difficulty_value_and_behaviour_follow_env_table(self):
        for spec in exps.rare_regime_experiment_specs():
            config = rare_regimes.ENVS[spec["name"]]
            level = spec["metadata"]["difficulty_level"]
            assert spec["args"][config.difficulty_param] == config.levels[level]
            assert {problem["epsilon"] for problem in spec["problem_specs"]} == {
                config.exploration_rate
            }

    def test_windows_are_fixed_and_checks_use_factors(self):
        spec = exps.rare_regime_experiment_specs()[0]
        windows = set()
        for problem in spec["problem_specs"]:
            delay = problem["delay_config"]["args"]
            assert delay["min_delay"] == delay["max_delay"]
            windows.add(delay["min_delay"])
            mapper_args = problem["reward_mapper"]["args"]
            assert mapper_args["estimation_check"] == "factors"
        assert windows == set(exps.RARE_REGIME_WINDOW_LENGTHS)


class TestCreateTasksFamily:
    def test_rare_regime_family_has_distinct_cells(self, tmp_path):
        instances = job.create_tasks(
            num_runs=1,
            output_dir=str(tmp_path),
            task_prefix="t",
            log_episode_frequency=10,
            use_seed=True,
            family=job.FAMILY_RARE_REGIMES,
        )
        assert len({instance.exp_id for instance in instances}) == len(instances)

    def test_unknown_family_raises(self, tmp_path):
        with pytest.raises(ValueError):
            job.create_tasks(
                num_runs=1,
                output_dir=str(tmp_path),
                task_prefix="t",
                log_episode_frequency=10,
                use_seed=True,
                family="unknown",
            )
