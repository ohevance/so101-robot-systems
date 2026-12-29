"""카메라를 보는 student들을 과제 환경에서 300번씩 평가해, 같은 시도를 한 teacher와 견준다.

재기 전에 정한 기준: student의 성공 비율이 teacher보다 10%p 넘게 낮지 않다.

  1. students.csv: 정책마다 한 줄(teacher가 첫 줄). student_trials.csv: 시도마다 한 줄.
  2. 카메라를 가리고(두 그림을 모두 검정으로) 50번 더 돌린다. 카메라를 정말 쓰는 student면 이때는 못해야 한다.
  3. students.png: 카메라마다의 성공 비율과, 회마다의 흐름.

실행: MUJOCO_GL=egl python look_at_the_students_of_the_pick_task.py --teacher <teacher 정책 폴더>
      --folder <student 폴더들이 든 폴더> --output-folder <폴더> [--workers 4]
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
from look_at_the_pick_policies import save_the_rows
from so101_pick_policy import (
    TRIALS_ON_EACH_PLACE,
    PolicyInTheTableEnvironment,
    ResultOfATrial,
    TrialToRun,
    share_of_successes,
    shares_of_successes_by_place,
    trials_of_the_evaluation,
)
from so101_student_policy import (
    BOTH_CAMERAS,
    NAME_OF_THE_STUDENT_FILE,
    ONLY_THE_TOP_CAMERA,
    ONLY_THE_WRIST_CAMERA,
    load_the_student,
)
from train_the_student_of_the_pick_task import NAME_OF_THE_LOG, HelperProcess, start_the_helper, student_from

LARGEST_LOSS_AGAINST_THE_TEACHER = 0.10
TRIALS_ON_EACH_PLACE_WITH_COVERED_CAMERAS = 10
TRIALS_HANDED_OUT_AT_ONCE = 5
NAME_OF_THE_TEACHER = "teacher"
PERCENT = 100.0
COLORS_OF_THE_CAMERAS = {BOTH_CAMERAS: "#257de0", ONLY_THE_WRIST_CAMERA: "#f47230", ONLY_THE_TOP_CAMERA: "#1b9e77"}
NAMES_OF_THE_CAMERAS = {
    BOTH_CAMERAS: "both cameras",
    ONLY_THE_WRIST_CAMERA: "wrist camera only",
    ONLY_THE_TOP_CAMERA: "top camera only",
}
INK = "#191919"
GRAY = "#dddddd"
SIZE_OF_THE_FIGURE_IN_INCHES = (10.0, 4.4)
DOTS_PER_INCH = 160


@dataclass(frozen=True)
class WorkOfAHelper:
    """일꾼에게 주는 시도 하나. student의 파일이 없으면 teacher가 돌린다."""

    trial: TrialToRun
    file_of_the_student: Path | None = None
    cameras_are_covered: bool = False


@dataclass(frozen=True)
class SummaryOfAStudent:
    """표의 한 줄. teacher의 줄에서는 카메라의 칸이 비어 있다."""

    name: str
    cameras: str
    seed: int | None
    samples: int | None
    seconds_of_the_training: float | None
    share_of_successes: float
    lowest_share_of_a_place: float
    median_seconds_of_a_success: float | None
    share_with_covered_cameras: float | None
    passes: bool | None


def run_the_work(work: WorkOfAHelper) -> ResultOfATrial:
    environment = HelperProcess.environment
    if work.file_of_the_student is None:
        runner: PolicyInTheTableEnvironment = environment.runner
        return runner.run(work.trial)
    student = student_from(work.file_of_the_student)
    return environment.run(student, work.trial, cameras_are_covered=work.cameras_are_covered)


def median_seconds(results: list[ResultOfATrial]) -> float | None:
    seconds = [result.seconds for result in results if result.is_success]
    if len(seconds) == 0:
        return None
    return float(numpy.median(seconds))


def is_close_to_the_teacher(share_of_the_student: float, share_of_the_teacher: float) -> bool:
    """10%p까지 낮은 것은 통과다. 소수의 끝자리 때문에 갈리지 않게 아주 작은 여유를 둔다."""
    smallest_difference = 1e-9
    return share_of_the_student >= share_of_the_teacher - LARGEST_LOSS_AGAINST_THE_TEACHER - smallest_difference


def print_the_results(summary: SummaryOfAStudent, results: list[ResultOfATrial]) -> None:
    number_of_successes = sum(result.is_success for result in results)
    words = (
        f"[{summary.name}] 성공 {number_of_successes} / {len(results)} ({summary.share_of_successes * PERCENT:.1f}%)"
    )
    if summary.passes is not None:
        judgment = "떨어짐"
        if summary.passes:
            judgment = "통과"
        words += f": {judgment} | 카메라를 가리면 {summary.share_with_covered_cameras * PERCENT:.0f}%"
    print(words)
    words_of_the_places = []
    for number_of_the_place, share in shares_of_successes_by_place(results).items():
        words_of_the_places.append(f"{number_of_the_place}번 {share * PERCENT:.0f}%")
    print("  자리마다: " + ", ".join(words_of_the_places))
    ends = Counter(result.how_far for result in results)
    print("  어디까지: " + ", ".join(f"{how_far} {number}" for how_far, number in ends.most_common()), flush=True)


def look_at_the_teacher(
    pool: multiprocessing.pool.Pool, trials: list[TrialToRun]
) -> tuple[SummaryOfAStudent, list[ResultOfATrial]]:
    work = [WorkOfAHelper(trial) for trial in trials]
    results = pool.map(run_the_work, work, chunksize=TRIALS_HANDED_OUT_AT_ONCE)
    summary = SummaryOfAStudent(
        name=NAME_OF_THE_TEACHER,
        cameras="",
        seed=None,
        samples=None,
        seconds_of_the_training=None,
        share_of_successes=share_of_successes(results),
        lowest_share_of_a_place=min(shares_of_successes_by_place(results).values()),
        median_seconds_of_a_success=median_seconds(results),
        share_with_covered_cameras=None,
        passes=None,
    )
    return summary, results


def look_at_a_student(
    pool: multiprocessing.pool.Pool, path: Path, trials: list[TrialToRun], share_of_the_teacher: float
) -> tuple[SummaryOfAStudent, list[ResultOfATrial]]:
    student, facts = load_the_student(path)
    work = [WorkOfAHelper(trial, path) for trial in trials]
    results = pool.map(run_the_work, work, chunksize=TRIALS_HANDED_OUT_AT_ONCE)
    fewer_trials = trials_of_the_evaluation(TRIALS_ON_EACH_PLACE_WITH_COVERED_CAMERAS)
    work_with_covered_cameras = [WorkOfAHelper(trial, path, cameras_are_covered=True) for trial in fewer_trials]
    results_with_covered_cameras = pool.map(run_the_work, work_with_covered_cameras, chunksize=1)
    share = share_of_successes(results)
    summary = SummaryOfAStudent(
        name=path.parent.name,
        cameras=student.cameras,
        seed=int(facts["seed"]),
        samples=int(facts["samples"]),
        seconds_of_the_training=float(facts["seconds"]),
        share_of_successes=share,
        lowest_share_of_a_place=min(shares_of_successes_by_place(results).values()),
        median_seconds_of_a_success=median_seconds(results),
        share_with_covered_cameras=share_of_successes(results_with_covered_cameras),
        passes=is_close_to_the_teacher(share, share_of_the_teacher),
    )
    return summary, results


def curve_of_the_rounds(folder: Path) -> tuple[list[int], list[float]]:
    rounds = []
    percents = []
    with (folder / NAME_OF_THE_LOG).open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            rounds.append(int(row["round"]))
            percents.append(float(row["share_of_successes_in_the_evaluation"]) * PERCENT)
    return rounds, percents


def draw_the_students(folder: Path, summaries: list[SummaryOfAStudent], path: Path) -> None:
    """왼쪽은 300번 평가의 성공 비율, 오른쪽은 회마다의 흐름. summaries의 첫 줄은 teacher다."""
    teacher = summaries[0]
    students = summaries[1:]
    figure, (panel_of_the_results, panel_of_the_rounds) = pyplot.subplots(1, 2, figsize=SIZE_OF_THE_FIGURE_IN_INCHES)
    for index, student in enumerate(students):
        percent = student.share_of_successes * PERCENT
        panel_of_the_results.barh(index, percent, height=0.62, color=COLORS_OF_THE_CAMERAS[student.cameras])
        panel_of_the_results.annotate(f"{percent:.1f}", (2.0, index), va="center", ha="left", color="white")
    panel_of_the_results.set_yticks(range(len(students)), [student.name.replace("_", " ") for student in students])
    panel_of_the_results.invert_yaxis()
    share_of_the_teacher = teacher.share_of_successes * PERCENT
    criterion = share_of_the_teacher - LARGEST_LOSS_AGAINST_THE_TEACHER * PERCENT
    panel_of_the_results.axvline(share_of_the_teacher, color=INK, linewidth=1.2)
    panel_of_the_results.axvline(criterion, color=INK, linewidth=1.0, linestyle="--")
    panel_of_the_results.set_title(
        f"teacher {share_of_the_teacher:.1f} (solid), criterion {criterion:.1f} (dashed)", fontsize=9
    )
    panel_of_the_results.set_xlim(0.0, 102.0)
    panel_of_the_results.set_xlabel("success in 300 trials (%)")

    names_in_the_legend = set()
    for student in students:
        label = "_nolegend_"
        if student.cameras not in names_in_the_legend:
            label = NAMES_OF_THE_CAMERAS[student.cameras]
            names_in_the_legend.add(student.cameras)
        rounds, percents = curve_of_the_rounds(folder / student.name)
        color = COLORS_OF_THE_CAMERAS[student.cameras]
        panel_of_the_rounds.plot(rounds, percents, color=color, linewidth=1.5, marker="o", markersize=4, label=label)
        panel_of_the_rounds.set_xticks(rounds)
    panel_of_the_rounds.set_ylim(-2.0, 102.0)
    panel_of_the_rounds.set_xlabel("round of teaching")
    panel_of_the_rounds.set_ylabel("success in 50 trials (%)")
    panel_of_the_rounds.legend(frameon=False, fontsize=9)
    for panel in (panel_of_the_results, panel_of_the_rounds):
        panel.grid(visible=True, color=GRAY, linewidth=0.6)
        panel.set_axisbelow(True)
        for side in ("top", "right"):
            panel.spines[side].set_visible(False)
    figure.tight_layout()
    figure.savefig(path, dpi=DOTS_PER_INCH)
    pyplot.close(figure)
    print(f"[그림] 저장: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="카메라를 보는 student들을 teacher와 견준다.")
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--folder", type=Path, required=True, help="student 폴더들이 든 폴더")
    parser.add_argument("--output-folder", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    arguments = parser.parse_args()
    arguments.output_folder.mkdir(parents=True, exist_ok=True)
    files_of_the_students = sorted(arguments.folder.glob(f"*/{NAME_OF_THE_STUDENT_FILE}"))
    if len(files_of_the_students) == 0:
        raise SystemExit(f"student가 없습니다: {arguments.folder}/*/{NAME_OF_THE_STUDENT_FILE}")
    print(
        f"[기준] 재기 전에 정한 것: teacher보다 {LARGEST_LOSS_AGAINST_THE_TEACHER * PERCENT:.0f}%p 넘게 낮지 않음",
        flush=True,
    )
    trials = trials_of_the_evaluation(TRIALS_ON_EACH_PLACE)
    summaries = []
    rows_of_the_trials = []
    context = multiprocessing.get_context("spawn")
    with context.Pool(arguments.workers, start_the_helper, (arguments.teacher,)) as pool:
        teacher, results = look_at_the_teacher(pool, trials)
        looked_at = [(teacher, results)]
        print_the_results(teacher, results)
        for path in files_of_the_students:
            summary, results = look_at_a_student(pool, path, trials, teacher.share_of_successes)
            print_the_results(summary, results)
            looked_at.append((summary, results))
    for summary, results in looked_at:
        summaries.append(summary)
        for result in results:
            rows_of_the_trials.append({"policy": summary.name} | asdict(result))
    save_the_rows([asdict(summary) for summary in summaries], arguments.output_folder / "students.csv")
    save_the_rows(rows_of_the_trials, arguments.output_folder / "student_trials.csv")
    draw_the_students(arguments.folder, summaries, arguments.output_folder / "students.png")


if __name__ == "__main__":
    main()
