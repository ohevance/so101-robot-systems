"""Isaac Lab의 실행 기록을 바르게 읽는지, 여기에 적어 둔 화면의 글로 확인한다. 서버의 기록이 없어도 된다."""

from pathlib import Path

import isaaclab_runs
import pytest

BOLD_ON = "\x1b[1m"
BOLD_OFF = "\x1b[0m"
TWO_ITERATIONS_CONSOLE_TEXT = f"""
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
PHYSX_COMMAND = COMMAND.replace("uv run", "uv run --extra ovphysx").replace("newton_mjwarp", "ovphysx")
GPU_LOG_TEXT = "2026/12/25 15:08:12.169, 0 MiB, 0 %\n2026/12/25 15:08:14.171, 589 MiB, 97 %\n"
FINISHED_TEXT = "exit_code 0 seconds 117 log_folder logs/rsl_rl/reach_so101/2026-12-25_15-08-17/\n"


def make_run_directory(runs_directory: Path, name: str, command: str) -> Path:
    run_directory = runs_directory / name
    run_directory.mkdir()
    (run_directory / "command.txt").write_text(command, encoding="utf-8")
    (run_directory / "console.txt").write_text(TWO_ITERATIONS_CONSOLE_TEXT, encoding="utf-8")
    (run_directory / "gpu.csv").write_text(GPU_LOG_TEXT, encoding="utf-8")
    (run_directory / "finished.txt").write_text(FINISHED_TEXT, encoding="utf-8")
    return run_directory


def test_iteration_values_are_parsed() -> None:
    iterations = isaaclab_runs.parse_iterations(TWO_ITERATIONS_CONSOLE_TEXT)
    assert [iteration.iteration_number for iteration in iterations] == [0, 1]
    assert iterations[0].steps_per_second == pytest.approx(41.0)
    assert iterations[0].collection_time_s == pytest.approx(0.924)
    assert iterations[0].iteration_duration_s == pytest.approx(1.19)
    assert iterations[1].mean_episode_length == pytest.approx(22.45)
    assert iterations[1].success_rate == pytest.approx(0.9950)
    assert iterations[1].time_out_rate == pytest.approx(0.0050)
    assert iterations[1].learning_rate == pytest.approx(0.003375)
    assert iterations[1].mean_policy_standard_deviation == pytest.approx(1.004)
    assert iterations[0].learning_rate == pytest.approx(0.0)


def test_lines_before_first_iteration_are_ignored() -> None:
    iterations = isaaclab_runs.parse_iterations("Steps per second: 5\nMean reward: 1.0\n")
    assert iterations == []


def test_run_is_read_from_four_files(tmp_path: Path) -> None:
    run = isaaclab_runs.read_run(make_run_directory(tmp_path, "train_envs_64_iterations_2_seed_7", COMMAND))
    assert run.kind == isaaclab_runs.TRAINING_RUN
    assert run.physics == isaaclab_runs.PHYSICS_NEWTON
    assert (run.environment_count, run.requested_iteration_count, run.seed) == (64, 2, 7)
    assert (run.exit_code, run.duration_s, run.max_gpu_memory_mib) == (0, 117, 589)
    assert run.median_gpu_utilization_percent == pytest.approx(97.0)
    assert len(run.iterations) == len(isaaclab_runs.parse_iterations(TWO_ITERATIONS_CONSOLE_TEXT))


def test_physics_engine_is_read_from_command(tmp_path: Path) -> None:
    run_directory = make_run_directory(tmp_path, "train_physx_envs_64_iterations_2_seed_7", PHYSX_COMMAND)
    assert isaaclab_runs.read_run(run_directory).physics == isaaclab_runs.PHYSICS_PHYSX


def test_other_directories_are_ignored(tmp_path: Path) -> None:
    make_run_directory(tmp_path, "speed_64_envs", COMMAND)
    make_run_directory(tmp_path, "check_64_envs_2_iterations", COMMAND)
    (tmp_path / "video").mkdir()
    (tmp_path / "train_not_finished").mkdir()
    names = [run.name for run in isaaclab_runs.read_runs(tmp_path)]
    assert names == ["check_64_envs_2_iterations", "speed_64_envs"]


def test_steady_speed_excludes_first_iteration(tmp_path: Path) -> None:
    run = isaaclab_runs.read_run(make_run_directory(tmp_path, "speed_64_envs", COMMAND))
    assert isaaclab_runs.compute_steady_steps_per_second(run) == pytest.approx(6914.0)


def test_first_success_iteration_time_and_steps(tmp_path: Path) -> None:
    run = isaaclab_runs.read_run(make_run_directory(tmp_path, "train_envs_64_iterations_2_seed_7", COMMAND))
    assert isaaclab_runs.find_first_successful_iteration(run, 0.99) == 1
    assert isaaclab_runs.find_first_successful_iteration(run, 0.999) is None
    assert isaaclab_runs.compute_time_to_iteration_s(run, 1) == pytest.approx(1.35)
    assert isaaclab_runs.compute_steps_to_iteration(run, 1) == 2 * 64 * 24


def test_median_of_even_count_is_between_middle_values() -> None:
    assert isaaclab_runs.compute_median([3.0, 1.0, 2.0]) == pytest.approx(2.0)
    assert isaaclab_runs.compute_median([4.0, 1.0, 2.0, 3.0]) == pytest.approx(2.5)


def test_gpu_utilization_uses_readings_at_max_memory() -> None:
    gpu_log_text = (
        "2026/12/25 15:08:12.169, 0 MiB, 0 %\n"
        "2026/12/25 15:08:14.171, 300 MiB, 99 %\n"
        "2026/12/25 15:08:16.171, 589 MiB, 90 %\n"
        "2026/12/25 15:08:18.171, 589 MiB, 70 %\n"
        "2026/12/25 15:08:20.171, 589 MiB, 80 %\n"
        "2026/12/25 15:08:22.171, 0 MiB, 0 %\n"
    )
    assert isaaclab_runs.compute_median_gpu_utilization_percent(gpu_log_text) == pytest.approx(80.0)


def test_gpu_utilization_of_empty_log_is_zero() -> None:
    assert isaaclab_runs.compute_median_gpu_utilization_percent("") == pytest.approx(0.0)
