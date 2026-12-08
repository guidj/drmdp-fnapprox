from drmdp.workflows.control import rare_regimes_job


class TestCreateTasks:
    def test_one_instance_per_level_arm_delay_and_run(self):
        batch = rare_regimes_job.BATCHES["a1"]
        instances = rare_regimes_job.create_tasks(batch, num_runs=2, output_dir="out")
        # full reward (no delay) plus LEAST and BLADE-TD at each window length
        arms_per_level = 1 + 2 * len(batch.delays)
        assert len(instances) == len(batch.levels) * arms_per_level * 2
        exp_ids = {instance.exp_id for instance in instances}
        assert len(exp_ids) == len(batch.levels) * arms_per_level
        assert any(exp_id.endswith("full-reward-dNone") for exp_id in exp_ids)

    def test_run_offset_gives_disjoint_run_indices(self):
        batch = rare_regimes_job.BATCHES["a2-l0"]
        base = rare_regimes_job.create_tasks(batch, num_runs=3, output_dir="out")
        extra = rare_regimes_job.create_tasks(
            batch, num_runs=3, output_dir="out", run_offset=3
        )
        assert {instance.instance_id for instance in base} == {0, 1, 2}
        assert {instance.instance_id for instance in extra} == {3, 4, 5}
        assert all(
            instance.run_config.output_dir.endswith(f"run_{instance.instance_id}")
            for instance in extra
        )

    def test_environment_args_carry_the_difficulty_level(self):
        batch = rare_regimes_job.BATCHES["a2"]
        instances = rare_regimes_job.create_tasks(batch, num_runs=1, output_dir="out")
        levels = {instance.experiment.env_spec.metadata["level"] for instance in instances}
        assert levels == set(batch.levels)
        for instance in instances:
            assert instance.experiment.env_spec.args["max_episode_steps"] > 0
