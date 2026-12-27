"""isaaclab_runs.py의 테스트. 서버의 기록 없이, 화면의 글을 여기에 써 두고 읽는다."""

from pathlib import Path

import isaaclab_runs
import pytest

BOLD_ON = "\x1b[1m"
BOLD_OFF = "\x1b[0m"
SCREEN_OF_TWO_ITERATIONS = f"""
Module newton load on device 'cuda:0' took 1.00 ms  (cached)
################################################################################
{BOLD_ON}                           Learning iteration 0/2                            {BOLD_OFF}

                            Total steps: 1536
                       Steps per second: 41
                        Collection time: 0.924s
                          Learning time: 0.266s
                            Mean reward: 0.16
                    Mean episode length: 3.00
            Episode_Termination/success: 0.0273
           Episode_Termination/time_out: 0.0176
         Metrics/ee_pose/position_error: 0.0039
--------------------------------------------------------------------------------
                         Iteration time: 1.19s
                           Time elapsed: 0:00:01
                                    ETA: 0:00:01
################################################################################
{BOLD_ON}                           Learning iteration 1/2                            {BOLD_OFF}

                            Total steps: 3072
                       Steps per second: 6914
                        Collection time: 0.115s
                          Learning time: 0.048s
                            Mean reward: 0.02
                    Mean episode length: 22.45
                          Learning rate: 0.003375
                        Mean policy std: 1.004
            Episode_Termination/success: 0.9950
           Episode_Termination/time_out: 0.0050
--------------------------------------------------------------------------------
                         Iteration time: 0.16s
                           Time elapsed: 0:00:01
                                    ETA: 0:00:00
"""
COMMAND = (
    "uv run isaaclab train --rl_library rsl_rl --task Isaac-Reach-SO101-MDP2"
    " --num_envs 64 --max_iterations 2 --seed 7 physics=newton_mjwarp"
)
COMMAND_WITH_PHYSX = COMMAND.replace("uv run", "uv run --extra ovphysx").replace("newton_mjwarp", "ovphysx")
GPU_READINGS = "2026/12/25 15:08:12.169, 0 MiB, 0 %\n2026/12/25 15:08:14.171, 589 MiB, 97 %\n"
FINISHED = "exit_code 0 seconds 117 log_folder logs/rsl_rl/reach_so101/2026-12-25_15-08-17/\n"


def folder_of_a_run(folder_of_the_runs: Path, name: str, command: str) -> Path:
    folder = folder_of_the_runs / name
    folder.mkdir()
    (folder / "command.txt").write_text(command, encoding="utf-8")
    (folder / "console.txt").write_text(SCREEN_OF_TWO_ITERATIONS, encoding="utf-8")
    (folder / "gpu.csv").write_text(GPU_READINGS, encoding="utf-8")
    (folder / "finished.txt").write_text(FINISHED, encoding="utf-8")
    return folder


def test_the_screen_gives_the_values_of_each_iteration() -> None:
    iterations = isaaclab_runs.iterations_on_the_screen(SCREEN_OF_TWO_ITERATIONS)
    assert [iteration.number for iteration in iterations] == [0, 1]
    assert iterations[0].steps_per_second == pytest.approx(41.0)
    assert iterations[0].seconds_of_collection == pytest.approx(0.924)
    assert iterations[0].seconds_of_the_iteration == pytest.approx(1.19)
    assert iterations[1].mean_episode_length == pytest.approx(22.45)
    assert iterations[1].share_ended_by_success == pytest.approx(0.9950)
    assert iterations[1].share_ended_by_time_out == pytest.approx(0.0050)
    assert iterations[1].learning_rate == pytest.approx(0.003375)
    assert iterations[1].mean_policy_std == pytest.approx(1.004)
    assert iterations[0].learning_rate == pytest.approx(0.0)


def test_lines_before_the_first_iteration_are_left_out() -> None:
    iterations = isaaclab_runs.iterations_on_the_screen("Steps per second: 5\nMean reward: 1.0\n")
    assert iterations == []


def test_the_run_is_read_from_its_four_files(tmp_path: Path) -> None:
    run = isaaclab_runs.read_the_run(folder_of_a_run(tmp_path, "train_envs_64_iterations_2_seed_7", COMMAND))
    assert run.kind == isaaclab_runs.KIND_OF_RUN_TRAINING
    assert run.physics == isaaclab_runs.PHYSICS_NEWTON
    assert (run.environments, run.iterations_asked, run.seed) == (64, 2, 7)
    assert (run.exit_code, run.seconds, run.most_gpu_memory_mib) == (0, 117, 589)
    assert run.middle_gpu_utilization_percent == pytest.approx(97.0)
    assert len(run.iterations) == len(isaaclab_runs.iterations_on_the_screen(SCREEN_OF_TWO_ITERATIONS))


def test_the_physics_is_read_from_the_command(tmp_path: Path) -> None:
    folder = folder_of_a_run(tmp_path, "train_physx_envs_64_iterations_2_seed_7", COMMAND_WITH_PHYSX)
    assert isaaclab_runs.read_the_run(folder).physics == isaaclab_runs.PHYSICS_PHYSX


def test_folders_that_are_not_runs_are_left_out(tmp_path: Path) -> None:
    folder_of_a_run(tmp_path, "speed_64_envs", COMMAND)
    folder_of_a_run(tmp_path, "check_64_envs_2_iterations", COMMAND)
    (tmp_path / "video").mkdir()
    (tmp_path / "train_not_finished").mkdir()
    names = [run.name for run in isaaclab_runs.read_the_runs(tmp_path)]
    assert names == ["check_64_envs_2_iterations", "speed_64_envs"]


def test_the_steady_speed_leaves_out_the_first_iteration(tmp_path: Path) -> None:
    run = isaaclab_runs.read_the_run(folder_of_a_run(tmp_path, "speed_64_envs", COMMAND))
    assert isaaclab_runs.steady_steps_per_second(run) == pytest.approx(6914.0)


def test_the_first_iteration_with_success_and_the_time_and_steps_until_it(tmp_path: Path) -> None:
    run = isaaclab_runs.read_the_run(folder_of_a_run(tmp_path, "train_envs_64_iterations_2_seed_7", COMMAND))
    assert isaaclab_runs.first_iteration_with_success(run, 0.99) == 1
    assert isaaclab_runs.first_iteration_with_success(run, 0.999) is None
    assert isaaclab_runs.seconds_until_the_iteration(run, 1) == pytest.approx(1.35)
    assert isaaclab_runs.steps_until_the_iteration(run, 1) == 2 * 64 * 24


def test_the_middle_of_an_even_number_of_values_is_between_the_two_middle_ones() -> None:
    assert isaaclab_runs.middle_of([3.0, 1.0, 2.0]) == pytest.approx(2.0)
    assert isaaclab_runs.middle_of([4.0, 1.0, 2.0, 3.0]) == pytest.approx(2.5)


def test_the_gpu_utilization_is_the_middle_of_the_readings_with_the_most_memory() -> None:
    readings = (
        "2026/12/25 15:08:12.169, 0 MiB, 0 %\n"
        "2026/12/25 15:08:14.171, 300 MiB, 99 %\n"
        "2026/12/25 15:08:16.171, 589 MiB, 90 %\n"
        "2026/12/25 15:08:18.171, 589 MiB, 70 %\n"
        "2026/12/25 15:08:20.171, 589 MiB, 80 %\n"
        "2026/12/25 15:08:22.171, 0 MiB, 0 %\n"
    )
    assert isaaclab_runs.middle_gpu_utilization_in_the_file(readings) == pytest.approx(80.0)


def test_the_gpu_utilization_of_an_empty_file_is_zero() -> None:
    assert isaaclab_runs.middle_gpu_utilization_in_the_file("") == pytest.approx(0.0)
