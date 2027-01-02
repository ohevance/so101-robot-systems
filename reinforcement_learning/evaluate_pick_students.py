"""카메라 이미지를 보고 움직이는 student들을 과제 환경에서 300번씩 평가해, 같은 에피소드를 실행한 teacher와 비교한다.

합격 기준(측정하기 전에 정했다): student의 성공률이 teacher보다 10%p 넘게 낮지 않다.

  1. students.csv: 정책마다 한 줄(teacher가 첫 줄). student_trials.csv: 에피소드마다 한 줄.
  2. 카메라를 가리고(두 이미지를 모두 검은색으로 바꾸고) 50번 더 실행한다. 카메라를 정말 쓰는 student이면 이때는
     실패해야 한다.
  3. students.png: 카메라마다의 성공률과, 라운드마다의 변화.

실행: MUJOCO_GL=egl python evaluate_pick_students.py --teacher <teacher 정책 폴더>
      --directory <student 폴더들이 있는 폴더> --output-directory <폴더> [--workers 4]
"""

import argparse
import csv
import multiprocessing
import multiprocessing.pool
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as pyplot
import numpy
from evaluate_pick_policies import save_rows
from so101_pick_policy import (
    EPISODES_PER_POSITION,
    EpisodeResult,
    PolicyInTheTableEnvironment,
    TrialToRun,
    compute_success_rate,
    compute_success_rates_by_position,
    trials_of_the_evaluation,
)
from so101_student_policy import (
    BOTH_CAMERAS,
    STUDENT_FILE_NAME,
    TOP_CAMERA_ONLY,
    WRIST_CAMERA_ONLY,
    load_the_student,
)
from train_pick_student import LOG_FILE_NAME, HelperProcess, load_student_from_weights, start_worker

MAX_SUCCESS_RATE_LOSS = 0.10
COVERED_CAMERA_EPISODES_PER_POSITION = 10
EPISODE_CHUNK_SIZE = 5
TEACHER_NAME = "teacher"
PERCENT = 100.0
CAMERA_COLORS = {BOTH_CAMERAS: "#257de0", WRIST_CAMERA_ONLY: "#f47230", TOP_CAMERA_ONLY: "#1b9e77"}
CAMERA_LABELS = {
    BOTH_CAMERAS: "both cameras",
    WRIST_CAMERA_ONLY: "wrist camera only",
    TOP_CAMERA_ONLY: "top camera only",
}
INK = "#191919"
GRAY = "#dddddd"
FIGURE_SIZE_INCHES = (10.0, 4.4)
DOTS_PER_INCH = 160


@dataclass(frozen=True)
class WorkerTask:
    """작업 프로세스에 주는 에피소드 하나. student의 파일이 없으면 teacher가 움직인다."""

    episode: TrialToRun
    student_file: Path | None = None
    cameras_are_covered: bool = False


@dataclass(frozen=True)
class StudentSummary:
    """표의 한 줄. teacher의 줄에서는 카메라 열이 비어 있다."""

    name: str
    cameras: str
    seed: int | None
    samples: int | None
    training_time_s: float | None
    success_rate: float
    min_position_success_rate: float
    median_success_time_s: float | None
    covered_camera_success_rate: float | None
    is_passing: bool | None


def run_task(job: WorkerTask) -> EpisodeResult:
    environment = HelperProcess.environment
    if job.student_file is None:
        runner: PolicyInTheTableEnvironment = environment.runner
        return runner.run(job.episode)
    student = load_student_from_weights(job.student_file)
    return environment.run(student, job.episode, cameras_are_covered=job.cameras_are_covered)


def compute_median_duration_s(results: list[EpisodeResult]) -> float | None:
    durations_s = [result.duration_s for result in results if result.is_success]
    if len(durations_s) == 0:
        return None
    return float(numpy.median(durations_s))


def is_close_to_teacher(student_success_rate: float, teacher_success_rate: float) -> bool:
    """10%p까지 낮은 것은 통과다. 소수점 아래의 계산 오차로 판정이 달라지지 않게 아주 작은 여유를 둔다."""
    min_difference = 1e-9
    return student_success_rate >= teacher_success_rate - MAX_SUCCESS_RATE_LOSS - min_difference


def print_results(summary: StudentSummary, results: list[EpisodeResult]) -> None:
    success_count = sum(result.is_success for result in results)
    text = f"[{summary.name}] 성공 {success_count} / {len(results)} ({summary.success_rate * PERCENT:.1f}%)"
    if summary.is_passing is not None:
        judgment = "기준에 못 미침"
        if summary.is_passing:
            judgment = "통과"
        text += f": {judgment} | 카메라를 가리면 {summary.covered_camera_success_rate * PERCENT:.0f}%"
    print(text)
    position_texts = []
    for position_number, fraction in compute_success_rates_by_position(results).items():
        position_texts.append(f"{position_number}번 {fraction * PERCENT:.0f}%")
    print("  위치마다: " + ", ".join(position_texts))
    outcomes = Counter(result.outcome for result in results)
    print(
        "  끝난 단계: "
        + ", ".join(f"{progress} {episode_count}" for progress, episode_count in outcomes.most_common()),
        flush=True,
    )


def evaluate_teacher(
    pool: multiprocessing.pool.Pool, episodes: list[TrialToRun]
) -> tuple[StudentSummary, list[EpisodeResult]]:
    tasks = [WorkerTask(episode) for episode in episodes]
    results = pool.map(run_task, tasks, chunksize=EPISODE_CHUNK_SIZE)
    summary = StudentSummary(
        name=TEACHER_NAME,
        cameras="",
        seed=None,
        samples=None,
        training_time_s=None,
        success_rate=compute_success_rate(results),
        min_position_success_rate=min(compute_success_rates_by_position(results).values()),
        median_success_time_s=compute_median_duration_s(results),
        covered_camera_success_rate=None,
        is_passing=None,
    )
    return summary, results


def evaluate_student(
    pool: multiprocessing.pool.Pool, path: Path, episodes: list[TrialToRun], teacher_success_rate: float
) -> tuple[StudentSummary, list[EpisodeResult]]:
    student, metadata = load_the_student(path)
    tasks = [WorkerTask(episode, path) for episode in episodes]
    results = pool.map(run_task, tasks, chunksize=EPISODE_CHUNK_SIZE)
    covered_camera_episodes = trials_of_the_evaluation(COVERED_CAMERA_EPISODES_PER_POSITION)
    covered_camera_tasks = [WorkerTask(episode, path, cameras_are_covered=True) for episode in covered_camera_episodes]
    covered_camera_results = pool.map(run_task, covered_camera_tasks, chunksize=1)
    fraction = compute_success_rate(results)
    summary = StudentSummary(
        name=path.parent.name,
        cameras=student.cameras,
        seed=int(metadata["seed"]),
        samples=int(metadata["samples"]),
        training_time_s=float(metadata["training_time_s"]),
        success_rate=fraction,
        min_position_success_rate=min(compute_success_rates_by_position(results).values()),
        median_success_time_s=compute_median_duration_s(results),
        covered_camera_success_rate=compute_success_rate(covered_camera_results),
        is_passing=is_close_to_teacher(fraction, teacher_success_rate),
    )
    return summary, results


def read_round_curve(directory: Path) -> tuple[list[int], list[float]]:
    rounds = []
    success_percentages = []
    with (directory / LOG_FILE_NAME).open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            rounds.append(int(row["round"]))
            success_percentages.append(float(row["evaluation_success_rate"]) * PERCENT)
    return rounds, success_percentages


def draw_student_results(directory: Path, summaries: list[StudentSummary], path: Path) -> None:
    """왼쪽은 300번 평가의 성공률, 오른쪽은 라운드마다의 변화. summaries의 첫 줄은 teacher다."""
    teacher = summaries[0]
    students = summaries[1:]
    figure, (results_panel, rounds_panel) = pyplot.subplots(1, 2, figsize=FIGURE_SIZE_INCHES)
    for index, student in enumerate(students):
        percent = student.success_rate * PERCENT
        results_panel.barh(index, percent, height=0.62, color=CAMERA_COLORS[student.cameras])
        results_panel.annotate(f"{percent:.1f}", (2.0, index), va="center", ha="left", color="white")
    results_panel.set_yticks(range(len(students)), [student.name.replace("_", " ") for student in students])
    results_panel.invert_yaxis()
    teacher_success_rate = teacher.success_rate * PERCENT
    criterion = teacher_success_rate - MAX_SUCCESS_RATE_LOSS * PERCENT
    results_panel.axvline(teacher_success_rate, color=INK, linewidth=1.2)
    results_panel.axvline(criterion, color=INK, linewidth=1.0, linestyle="--")
    results_panel.set_title(
        f"teacher {teacher_success_rate:.1f} (solid), criterion {criterion:.1f} (dashed)", fontsize=9
    )
    results_panel.set_xlim(0.0, 102.0)
    results_panel.set_xlabel("success rate in 300 episodes (%)")

    legend_names = set()
    for student in students:
        label = "_nolegend_"
        if student.cameras not in legend_names:
            label = CAMERA_LABELS[student.cameras]
            legend_names.add(student.cameras)
        rounds, success_percentages = read_round_curve(directory / student.name)
        color = CAMERA_COLORS[student.cameras]
        rounds_panel.plot(
            rounds, success_percentages, color=color, linewidth=1.5, marker="o", markersize=4, label=label
        )
        rounds_panel.set_xticks(rounds)
    rounds_panel.set_ylim(-2.0, 102.0)
    rounds_panel.set_xlabel("training round")
    rounds_panel.set_ylabel("success rate in 50 episodes (%)")
    rounds_panel.legend(frameon=False, fontsize=9)
    for panel in (results_panel, rounds_panel):
        panel.grid(visible=True, color=GRAY, linewidth=0.6)
        panel.set_axisbelow(True)
        for side in ("top", "right"):
            panel.spines[side].set_visible(False)
    figure.tight_layout()
    figure.savefig(path, dpi=DOTS_PER_INCH)
    pyplot.close(figure)
    print(f"[이미지] 저장: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="카메라 이미지를 보고 움직이는 student들을 teacher와 비교한다.")
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True, help="student 폴더들이 있는 폴더")
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    arguments = parser.parse_args()
    arguments.output_directory.mkdir(parents=True, exist_ok=True)
    student_files = sorted(arguments.directory.glob(f"*/{STUDENT_FILE_NAME}"))
    if len(student_files) == 0:
        raise SystemExit(f"student가 없습니다: {arguments.directory}/*/{STUDENT_FILE_NAME}")
    print(
        f"[기준] 측정하기 전에 정한 것: teacher보다 {MAX_SUCCESS_RATE_LOSS * PERCENT:.0f}%p 넘게 낮지 않음",
        flush=True,
    )
    episodes = trials_of_the_evaluation(EPISODES_PER_POSITION)
    summaries = []
    episode_rows = []
    context = multiprocessing.get_context("spawn")
    with context.Pool(arguments.workers, start_worker, (arguments.teacher,)) as pool:
        teacher, results = evaluate_teacher(pool, episodes)
        evaluated = [(teacher, results)]
        print_results(teacher, results)
        for path in student_files:
            summary, results = evaluate_student(pool, path, episodes, teacher.success_rate)
            print_results(summary, results)
            evaluated.append((summary, results))
    for summary, results in evaluated:
        summaries.append(summary)
        for result in results:
            episode_rows.append({"policy": summary.name} | asdict(result))
    save_rows([asdict(summary) for summary in summaries], arguments.output_directory / "students.csv")
    save_rows(episode_rows, arguments.output_directory / "student_trials.csv")
    draw_student_results(arguments.directory, summaries, arguments.output_directory / "students.png")


if __name__ == "__main__":
    main()
