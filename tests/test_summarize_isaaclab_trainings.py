"""학습 기록의 표와 그림을 바르게 만드는지, 여기에서 만든 실행 기록으로 확인한다. 서버의 기록이 없어도 된다."""

from pathlib import Path

import isaaclab_runs
import pytest
import summarize_isaaclab_trainings as look

ITERATIONS = look.COMPARED_ITERATION_COUNT
FULL_SUCCESS_ITERATION = 100


def make_run(
    physics: str, environment_count: int, seed: int, kind: str = isaaclab_runs.TRAINING_RUN
) -> isaaclab_runs.IsaacLabRun:
    """성공률이 100번째 반복까지 일정하게 올라서 1이 되고, 반복 1회가 0.5초인 실행 기록을 만든다."""
    iterations = []
    for iteration_number in range(ITERATIONS):
        success_rate = min(1.0, (iteration_number + 1) / FULL_SUCCESS_ITERATION)
        iterations.append(
            isaaclab_runs.TrainingIteration(
                iteration_number=iteration_number,
                steps_per_second=1000.0 * environment_count,
                collection_time_s=0.4,
                learning_time_s=0.1,
                iteration_duration_s=0.5,
                mean_episode_length=360.0 - 350.0 * success_rate + seed,
                learning_rate=0.001,
                mean_policy_standard_deviation=1.0 - 0.8 * success_rate,
                success_rate=success_rate,
            )
        )
    return isaaclab_runs.IsaacLabRun(
        name=f"{kind}_{physics}_{environment_count}_{seed}",
        kind=kind,
        physics=physics,
        environment_count=environment_count,
        requested_iteration_count=ITERATIONS,
        seed=seed,
        exit_code=0,
        duration_s=200,
        max_gpu_memory_mib=500,
        median_gpu_utilization_percent=80.0,
        iterations=iterations,
    )


def test_times_and_steps_grow_with_iterations() -> None:
    run = make_run(isaaclab_runs.PHYSICS_NEWTON, 64, 1)
    assert look.compute_times_at_iterations_s(run)[:3] == pytest.approx([0.5, 1.0, 1.5])
    assert look.compute_steps_at_iterations(run)[:3] == pytest.approx([64 * 24, 2 * 64 * 24, 3 * 64 * 24])


def test_groups_contain_finished_trainings_in_seed_order() -> None:
    unfinished_run = make_run(isaaclab_runs.PHYSICS_NEWTON, 64, 9)
    unfinished_run.iterations = unfinished_run.iterations[:10]
    failed_run = make_run(isaaclab_runs.PHYSICS_NEWTON, 64, 8)
    failed_run.exit_code = 1
    runs = [
        make_run(isaaclab_runs.PHYSICS_NEWTON, 64, 2),
        make_run(isaaclab_runs.PHYSICS_NEWTON, 64, 1),
        make_run(isaaclab_runs.PHYSICS_NEWTON, 64, 3, kind=isaaclab_runs.SPEED_RUN),
        unfinished_run,
        failed_run,
    ]
    groups = look.group_finished_trainings(runs)
    assert list(groups) == [(isaaclab_runs.PHYSICS_NEWTON, 64, ITERATIONS)]
    assert [run.seed for run in groups[(isaaclab_runs.PHYSICS_NEWTON, 64, ITERATIONS)]] == [1, 2]


def test_environment_count_comparison_is_sorted_and_uses_one_physics_engine() -> None:
    runs = [
        make_run(isaaclab_runs.PHYSICS_NEWTON, 4096, 1),
        make_run(isaaclab_runs.PHYSICS_NEWTON, 64, 1),
        make_run(isaaclab_runs.PHYSICS_NEWTON, 1024, 1),
        make_run(isaaclab_runs.PHYSICS_PHYSX, 256, 1),
    ]
    compared_groups = look.select_environment_count_comparison(look.group_finished_trainings(runs))
    assert [group.label for group in compared_groups] == ["64 environments", "1,024 environments", "4,096 environments"]


def test_physics_comparison_starts_with_newton() -> None:
    runs = [
        make_run(isaaclab_runs.PHYSICS_PHYSX, 4096, 1),
        make_run(isaaclab_runs.PHYSICS_NEWTON, 4096, 1),
        make_run(isaaclab_runs.PHYSICS_PHYSX, 64, 1),
    ]
    compared_groups = look.select_physics_comparison(look.group_finished_trainings(runs))
    assert [group.label for group in compared_groups] == ["Newton (MuJoCo Warp)", "PhysX (ovphysx)"]
    only_newton = look.select_physics_comparison(look.group_finished_trainings(runs[1:2]))
    assert [group.label for group in only_newton] == ["Newton (MuJoCo Warp)"]


def test_median_min_and_max_are_computed_per_iteration() -> None:
    curves = [[1.0, 5.0], [2.0, 4.0], [9.0, 0.0]]
    assert look.compute_median_curve(curves) == pytest.approx([2.0, 4.0])
    assert look.compute_min_curve(curves) == pytest.approx([1.0, 0.0])
    assert look.compute_max_curve(curves) == pytest.approx([9.0, 5.0])


def test_median_and_range_are_formatted() -> None:
    assert look.format_median_and_range([], 1) == "-"
    assert look.format_median_and_range([3000.0, 1000.0, 2000.0], 0) == "2,000(1,000~3,000)"
    assert look.format_median_and_range([1.25, 1.75], 2) == "1.50(1.25~1.75)"


def test_speed_runs_need_more_than_one_iteration() -> None:
    short_run = make_run(isaaclab_runs.PHYSICS_NEWTON, 64, 1, kind=isaaclab_runs.SPEED_RUN)
    short_run.iterations = short_run.iterations[:1]
    runs = [
        short_run,
        make_run(isaaclab_runs.PHYSICS_NEWTON, 256, 1, kind=isaaclab_runs.SPEED_RUN),
        make_run(isaaclab_runs.PHYSICS_NEWTON, 256, 1),
    ]
    assert [run.environment_count for run in look.select_speed_runs(runs)] == [256]


def test_first_success_is_where_rate_passes_threshold() -> None:
    run = make_run(isaaclab_runs.PHYSICS_NEWTON, 64, 1)
    assert look.describe_first_success(run) == ("98", f"{99 * 64 * 24:,}", "49.5")


def test_figures_are_written(tmp_path: Path) -> None:
    runs = []
    for environment_count in (64, 4096):
        runs.append(make_run(isaaclab_runs.PHYSICS_NEWTON, environment_count, 1, kind=isaaclab_runs.SPEED_RUN))
        for seed in (1, 2, 3):
            runs.append(make_run(isaaclab_runs.PHYSICS_NEWTON, environment_count, seed))
    groups = look.group_finished_trainings(runs)
    key = (isaaclab_runs.PHYSICS_NEWTON, 64, ITERATIONS)
    look.save_speed_figure(runs, tmp_path / "speed.png")
    look.save_group_figure(key, groups[key], tmp_path / "group.png")
    look.save_comparison_figure(look.select_environment_count_comparison(groups), "title", tmp_path / "side.png")
    for name in ("speed.png", "group.png", "side.png"):
        assert (tmp_path / name).stat().st_size > 0


def test_table_order_is_kind_physics_environments_and_seed(tmp_path: Path) -> None:
    runs = [
        make_run(isaaclab_runs.PHYSICS_PHYSX, 4096, 1),
        make_run(isaaclab_runs.PHYSICS_NEWTON, 4096, 2),
        make_run(isaaclab_runs.PHYSICS_NEWTON, 4096, 1),
        make_run(isaaclab_runs.PHYSICS_NEWTON, 64, 1),
        make_run(isaaclab_runs.PHYSICS_NEWTON, 1024, 1, kind=isaaclab_runs.SPEED_RUN),
        make_run(isaaclab_runs.PHYSICS_NEWTON, 64, 1, kind=isaaclab_runs.SPEED_RUN),
    ]
    look.print_and_save_table(runs, tmp_path / "table.csv")
    lines = (tmp_path / "table.csv").read_text(encoding="utf-8").splitlines()
    names = [line.split(",")[0] for line in lines[1:]]
    assert names == [
        "speed_newton_mjwarp_64_1",
        "speed_newton_mjwarp_1024_1",
        "train_newton_mjwarp_64_1",
        "train_newton_mjwarp_4096_1",
        "train_newton_mjwarp_4096_2",
        "train_ovphysx_4096_1",
    ]


def test_median_times_exclude_first_iteration() -> None:
    run = make_run(isaaclab_runs.PHYSICS_NEWTON, 64, 1, kind=isaaclab_runs.SPEED_RUN)
    run.iterations[0].collection_time_s = 9.0
    run.iterations[0].learning_time_s = 9.0
    assert look.compute_median_collection_and_learning_times_s(run) == pytest.approx((0.4, 0.1))


def test_recent_mean_uses_values_up_to_iteration() -> None:
    values = [float(iteration_number) for iteration_number in range(1, 201)]
    assert look.compute_recent_mean(values, 100) == pytest.approx(75.5)
    assert look.compute_recent_mean(values, 200) == pytest.approx(175.5)
    assert look.compute_recent_mean(values, 10) == pytest.approx(5.5)


def test_step_and_threshold_indices_are_found() -> None:
    steps_by_iteration = [100.0, 200.0, 300.0, 400.0]
    assert look.find_nearest_step_index(steps_by_iteration, 260.0) == 2
    assert look.find_nearest_step_index(steps_by_iteration, 10000.0) == 3
    assert look.find_first_index_at_or_above([0.1, 0.4, 0.6, 0.9], 0.5) == 2
    assert look.find_first_index_at_or_above([0.1, 0.4], 0.5) is None
    assert look.find_max_index([0.1, 0.7, 0.7, 0.2]) == 1


def test_groups_are_compared_at_min_step_count(
    capsys: pytest.CaptureFixture[str],
) -> None:
    small_group = look.ComparedGroup(label="64 environments", runs=[make_run(isaaclab_runs.PHYSICS_NEWTON, 64, 1)])
    large_group = look.ComparedGroup(label="256 environments", runs=[make_run(isaaclab_runs.PHYSICS_NEWTON, 256, 1)])
    look.print_success_rates_at_same_steps([small_group, large_group])
    printed_text = capsys.readouterr().out
    # 환경 64개로 300번 반복하면 460,800스텝이다. 환경 256개는 75번째 반복(화면의 번호 74)에서 스텝 수가 같고, 그때의
    # 성공률은 0.75다. 성공률은 50번째 반복(번호 49)에서 절반이 된다.
    assert "460,800스텝에서 비교한다" in printed_text
    assert "  64 environments | 299 | 460,800 | 1.0000 | 1.0000(99) | 49 | 76,800" in printed_text
    assert "  256 environments | 74 | 460,800 | 0.7500 | 1.0000(99) | 49 | 307,200" in printed_text


def test_learning_rate_and_standard_deviation_are_printed(capsys: pytest.CaptureFixture[str]) -> None:
    runs = [make_run(isaaclab_runs.PHYSICS_NEWTON, 64, 1), make_run(isaaclab_runs.PHYSICS_NEWTON, 64, 2)]
    look.print_learning_rates_and_standard_deviations(look.group_finished_trainings(runs))
    printed_text = capsys.readouterr().out
    # 여기에서 만든 기록은 학습률이 항상 0.001이고, 표준편차가 1.0에서 0.2까지 내려간다.
    assert "  newton_mjwarp_64_envs_300_iterations | 0.001000(0) | 0.001000 | 0.200(0.200~0.200)" in printed_text
