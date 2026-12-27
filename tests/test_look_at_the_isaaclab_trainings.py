"""look_at_the_isaaclab_trainings.py의 테스트. 서버의 기록 없이, 실행을 여기에서 만들어 넣는다."""

from pathlib import Path

import isaaclab_runs
import look_at_the_isaaclab_trainings as look
import pytest

ITERATIONS = look.ITERATIONS_OF_THE_GROUPS_SIDE_BY_SIDE
ITERATION_WHERE_THE_SHARE_REACHES_ONE = 100


def made_run(
    physics: str, environments: int, seed: int, kind: str = isaaclab_runs.KIND_OF_RUN_TRAINING
) -> isaaclab_runs.RunOfIsaacLab:
    """성공의 몫이 100번째 반복까지 곧게 올라 1이 되고, 반복 하나가 0.5초인 실행."""
    iterations = []
    for number in range(ITERATIONS):
        share = min(1.0, (number + 1) / ITERATION_WHERE_THE_SHARE_REACHES_ONE)
        iterations.append(
            isaaclab_runs.IterationOfATraining(
                number=number,
                steps_per_second=1000.0 * environments,
                seconds_of_collection=0.4,
                seconds_of_learning=0.1,
                seconds_of_the_iteration=0.5,
                mean_episode_length=360.0 - 350.0 * share + seed,
                learning_rate=0.001,
                mean_policy_std=1.0 - 0.8 * share,
                share_ended_by_success=share,
            )
        )
    return isaaclab_runs.RunOfIsaacLab(
        name=f"{kind}_{physics}_{environments}_{seed}",
        kind=kind,
        physics=physics,
        environments=environments,
        iterations_asked=ITERATIONS,
        seed=seed,
        exit_code=0,
        seconds=200,
        most_gpu_memory_mib=500,
        middle_gpu_utilization_percent=80.0,
        iterations=iterations,
    )


def test_the_seconds_and_the_steps_grow_with_the_iterations() -> None:
    run = made_run(isaaclab_runs.PHYSICS_NEWTON, 64, 1)
    assert look.seconds_at_the_iterations(run)[:3] == pytest.approx([0.5, 1.0, 1.5])
    assert look.steps_at_the_iterations(run)[:3] == pytest.approx([64 * 24, 2 * 64 * 24, 3 * 64 * 24])


def test_the_groups_hold_the_finished_trainings_in_the_order_of_the_seeds() -> None:
    not_finished = made_run(isaaclab_runs.PHYSICS_NEWTON, 64, 9)
    not_finished.iterations = not_finished.iterations[:10]
    stopped = made_run(isaaclab_runs.PHYSICS_NEWTON, 64, 8)
    stopped.exit_code = 1
    runs = [
        made_run(isaaclab_runs.PHYSICS_NEWTON, 64, 2),
        made_run(isaaclab_runs.PHYSICS_NEWTON, 64, 1),
        made_run(isaaclab_runs.PHYSICS_NEWTON, 64, 3, kind=isaaclab_runs.KIND_OF_RUN_SPEED),
        not_finished,
        stopped,
    ]
    groups = look.groups_of_the_trainings(runs)
    assert list(groups) == [(isaaclab_runs.PHYSICS_NEWTON, 64, ITERATIONS)]
    assert [run.seed for run in groups[(isaaclab_runs.PHYSICS_NEWTON, 64, ITERATIONS)]] == [1, 2]


def test_the_groups_that_differ_in_environments_come_from_the_fewest_and_leave_out_the_other_physics() -> None:
    runs = [
        made_run(isaaclab_runs.PHYSICS_NEWTON, 4096, 1),
        made_run(isaaclab_runs.PHYSICS_NEWTON, 64, 1),
        made_run(isaaclab_runs.PHYSICS_NEWTON, 1024, 1),
        made_run(isaaclab_runs.PHYSICS_PHYSX, 256, 1),
    ]
    side_by_side = look.groups_that_differ_in_environments(look.groups_of_the_trainings(runs))
    assert [group.label for group in side_by_side] == ["64 environments", "1,024 environments", "4,096 environments"]


def test_the_groups_that_differ_in_physics_put_newton_first() -> None:
    runs = [
        made_run(isaaclab_runs.PHYSICS_PHYSX, 4096, 1),
        made_run(isaaclab_runs.PHYSICS_NEWTON, 4096, 1),
        made_run(isaaclab_runs.PHYSICS_PHYSX, 64, 1),
    ]
    side_by_side = look.groups_that_differ_in_physics(look.groups_of_the_trainings(runs))
    assert [group.label for group in side_by_side] == ["Newton (MuJoCo Warp)", "PhysX (ovphysx)"]
    only_newton = look.groups_that_differ_in_physics(look.groups_of_the_trainings(runs[1:2]))
    assert [group.label for group in only_newton] == ["Newton (MuJoCo Warp)"]


def test_the_middle_the_lowest_and_the_highest_are_taken_at_each_iteration() -> None:
    curves = [[1.0, 5.0], [2.0, 4.0], [9.0, 0.0]]
    assert look.middle_of_the_runs(curves) == pytest.approx([2.0, 4.0])
    assert look.lowest_of_the_runs(curves) == pytest.approx([1.0, 0.0])
    assert look.highest_of_the_runs(curves) == pytest.approx([9.0, 5.0])


def test_the_words_of_the_middle_and_the_range() -> None:
    assert look.words_of_the_middle_and_the_range([], 1) == "-"
    assert look.words_of_the_middle_and_the_range([3000.0, 1000.0, 2000.0], 0) == "2,000(1,000~3,000)"
    assert look.words_of_the_middle_and_the_range([1.25, 1.75], 2) == "1.50(1.25~1.75)"


def test_the_runs_that_measured_the_speed_need_more_than_one_iteration() -> None:
    short = made_run(isaaclab_runs.PHYSICS_NEWTON, 64, 1, kind=isaaclab_runs.KIND_OF_RUN_SPEED)
    short.iterations = short.iterations[:1]
    runs = [
        short,
        made_run(isaaclab_runs.PHYSICS_NEWTON, 256, 1, kind=isaaclab_runs.KIND_OF_RUN_SPEED),
        made_run(isaaclab_runs.PHYSICS_NEWTON, 256, 1),
    ]
    assert [run.environments for run in look.runs_that_measured_the_speed(runs)] == [256]


def test_the_first_success_of_a_made_run_is_where_the_share_passes_the_line() -> None:
    run = made_run(isaaclab_runs.PHYSICS_NEWTON, 64, 1)
    assert look.words_of_the_first_success(run) == ("98", f"{99 * 64 * 24:,}", "49.5")


def test_the_pictures_are_written(tmp_path: Path) -> None:
    runs = []
    for environments in (64, 4096):
        runs.append(made_run(isaaclab_runs.PHYSICS_NEWTON, environments, 1, kind=isaaclab_runs.KIND_OF_RUN_SPEED))
        for seed in (1, 2, 3):
            runs.append(made_run(isaaclab_runs.PHYSICS_NEWTON, environments, seed))
    groups = look.groups_of_the_trainings(runs)
    key = (isaaclab_runs.PHYSICS_NEWTON, 64, ITERATIONS)
    look.save_the_picture_of_the_speed(runs, tmp_path / "speed.png")
    look.save_the_picture_of_a_group(key, groups[key], tmp_path / "group.png")
    look.save_the_picture_side_by_side(look.groups_that_differ_in_environments(groups), "title", tmp_path / "side.png")
    for name in ("speed.png", "group.png", "side.png"):
        assert (tmp_path / name).stat().st_size > 0


def test_the_table_puts_the_runs_in_the_order_of_kind_physics_environments_and_seed(tmp_path: Path) -> None:
    runs = [
        made_run(isaaclab_runs.PHYSICS_PHYSX, 4096, 1),
        made_run(isaaclab_runs.PHYSICS_NEWTON, 4096, 2),
        made_run(isaaclab_runs.PHYSICS_NEWTON, 4096, 1),
        made_run(isaaclab_runs.PHYSICS_NEWTON, 64, 1),
        made_run(isaaclab_runs.PHYSICS_NEWTON, 1024, 1, kind=isaaclab_runs.KIND_OF_RUN_SPEED),
        made_run(isaaclab_runs.PHYSICS_NEWTON, 64, 1, kind=isaaclab_runs.KIND_OF_RUN_SPEED),
    ]
    look.print_and_save_the_table(runs, tmp_path / "table.csv")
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


def test_the_middle_seconds_of_collection_and_learning_leave_out_the_first_iteration() -> None:
    run = made_run(isaaclab_runs.PHYSICS_NEWTON, 64, 1, kind=isaaclab_runs.KIND_OF_RUN_SPEED)
    run.iterations[0].seconds_of_collection = 9.0
    run.iterations[0].seconds_of_learning = 9.0
    assert look.middle_seconds_of_collection_and_learning(run) == pytest.approx((0.4, 0.1))


def test_the_mean_of_the_last_iterations_looks_only_at_the_values_until_that_iteration() -> None:
    values = [float(number) for number in range(1, 201)]
    assert look.mean_of_the_last_iterations_until(values, 100) == pytest.approx(75.5)
    assert look.mean_of_the_last_iterations_until(values, 200) == pytest.approx(175.5)
    assert look.mean_of_the_last_iterations_until(values, 10) == pytest.approx(5.5)


def test_the_place_nearest_to_the_steps_and_the_first_place_at_or_above_a_line() -> None:
    steps = [100.0, 200.0, 300.0, 400.0]
    assert look.place_nearest_to_the_steps(steps, 260.0) == 2
    assert look.place_nearest_to_the_steps(steps, 10000.0) == 3
    assert look.first_place_at_or_above([0.1, 0.4, 0.6, 0.9], 0.5) == 2
    assert look.first_place_at_or_above([0.1, 0.4], 0.5) is None
    assert look.place_of_the_highest([0.1, 0.7, 0.7, 0.2]) == 1


def test_the_groups_are_compared_where_the_group_with_the_fewest_steps_ended(
    capsys: pytest.CaptureFixture[str],
) -> None:
    few = look.GroupSideBySide(label="64 environments", runs=[made_run(isaaclab_runs.PHYSICS_NEWTON, 64, 1)])
    many = look.GroupSideBySide(label="256 environments", runs=[made_run(isaaclab_runs.PHYSICS_NEWTON, 256, 1)])
    look.print_the_shares_at_the_same_steps([few, many])
    screen = capsys.readouterr().out
    # 환경 64개의 300번은 460,800스텝이다. 환경 256개는 75번째 반복(화면의 번호 74)이 같은 스텝이고,
    # 만든 실행의 성공 몫은 그때 0.75다. 절반은 50번째 반복(번호 49)에서 넘는다.
    assert "460,800스텝에서 견준다" in screen
    assert "  64 environments | 299 | 460,800 | 1.0000 | 1.0000(99) | 49 | 76,800" in screen
    assert "  256 environments | 74 | 460,800 | 0.7500 | 1.0000(99) | 49 | 307,200" in screen


def test_the_learning_rate_and_the_std_of_each_group_are_printed(capsys: pytest.CaptureFixture[str]) -> None:
    runs = [made_run(isaaclab_runs.PHYSICS_NEWTON, 64, 1), made_run(isaaclab_runs.PHYSICS_NEWTON, 64, 2)]
    look.print_the_learning_rates_and_the_stds(look.groups_of_the_trainings(runs))
    screen = capsys.readouterr().out
    # 만든 실행은 학습률이 늘 0.001이고, 표준편차가 1.0에서 0.2까지 내려간다.
    assert "  newton_mjwarp_64_envs_300_iterations | 0.001000(0) | 0.001000 | 0.200(0.200~0.200)" in screen
