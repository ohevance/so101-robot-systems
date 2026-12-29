"""남긴 시도를 영상으로 다시 그린다. 기록에는 그림이 없고 스텝마다의 qpos가 있어, 그것으로 장면을 다시 놓고 그린다.

사용
  MUJOCO_GL=egl python look_at_the_recorded_attempts.py --folder <시도를 남긴 폴더> --output-folder <그림을 둘 폴더>
  MUJOCO_GL=egl python look_at_the_recorded_attempts.py --folder <폴더> --output-folder <폴더> --attempts 3 7

--attempts를 주지 않으면 자리마다 처음 성공한 시도 하나씩을 고른다(많아야 다섯 개).
영상 한 장은 세 방향(조종하는 사람의 자리, 위쪽 카메라, 손목 카메라)의 그림과 아래 띠의 글 두 줄이다.
첫 줄은 시도와 그 스텝의 명령, 둘째 줄은 시간과 판정이다. 띠의 글꼴에는 한글이 없어 영어로 적는다.
화면 없이 그린다. 그리는 방식은 환경 변수 MUJOCO_GL(egl, osmesa, glfw)로 고른다.
"""

import argparse
from pathlib import Path

import mujoco
from camera_of_the_operator import camera_of_the_operator
from look_at_the_table_environment import VideoOfTheJudgment, yes_or_no
from recorded_attempts import OUTCOME_SUCCESS, AttemptReadFromAFile, files_of_the_attempts, load_the_attempt
from so101_table_environment import CONTROL_STEPS_PER_SECOND, So101TableEnvironment, build_the_model_of_the_environment

NAME_OF_THE_VIDEO = "recorded_attempts.mp4"
SECONDS_TO_HOLD_THE_END_OF_AN_ATTEMPT = 1
NAMES_OF_THE_COMMAND_VALUES = ("forward", "left", "upward", "turn", "grip")


def parsed_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="남긴 시도를 영상으로 다시 그린다.")
    parser.add_argument("--folder", type=Path, required=True, help="시도를 남긴 폴더")
    parser.add_argument("--output-folder", type=Path, required=True, help="영상과 그림을 둘 폴더")
    parser.add_argument("--attempts", type=int, nargs="*", default=[], help="그릴 시도의 번호들")
    return parser.parse_args()


def first_success_of_each_place(attempts: list[AttemptReadFromAFile]) -> list[AttemptReadFromAFile]:
    """자리마다 처음 성공한 시도 하나씩을 자리 번호의 순서로 돌려준다."""
    chosen: dict[int, AttemptReadFromAFile] = {}
    for attempt in attempts:
        place = int(attempt.facts["number_of_the_place"])
        if attempt.facts["outcome"] == OUTCOME_SUCCESS and place not in chosen:
            chosen[place] = attempt
    return [chosen[place] for place in sorted(chosen)]


def attempts_to_draw(folder: Path, numbers_asked_for: list[int]) -> list[AttemptReadFromAFile]:
    attempts = [load_the_attempt(file) for file in files_of_the_attempts(folder)]
    if len(numbers_asked_for) == 0:
        return first_success_of_each_place(attempts)
    return [attempt for attempt in attempts if int(attempt.facts["number_of_the_attempt"]) in numbers_asked_for]


def line_of_the_attempt(attempt: AttemptReadFromAFile, index_of_the_step: int) -> str:
    """띠의 첫 줄: 어느 시도인지와 그 스텝의 명령 다섯 값."""
    command = attempt.arrays["commands"][index_of_the_step]
    words_of_the_command = []
    for name, value in zip(NAMES_OF_THE_COMMAND_VALUES, command, strict=True):
        words_of_the_command.append(f"{name} {int(value):+d}")
    return (
        f"attempt {attempt.facts['number_of_the_attempt']}    place {attempt.facts['number_of_the_place']}    "
        f"operator: {attempt.facts['operator']}    result: {attempt.facts['outcome']}    "
        f"command: {'  '.join(words_of_the_command)}"
    )


def line_of_the_judgment_at(attempt: AttemptReadFromAFile, index_of_the_step: int) -> str:
    """띠의 둘째 줄: 시도의 시간과 판정의 세 조건, 그리고 그 결론."""
    is_between_the_walls = bool(attempt.arrays["is_between_the_walls"][index_of_the_step])
    is_below_the_rim = bool(attempt.arrays["is_below_the_rim"][index_of_the_step])
    is_released_by_the_arm = bool(attempt.arrays["is_released_by_the_arm"][index_of_the_step])
    is_in_the_box = is_between_the_walls and is_below_the_rim and is_released_by_the_arm
    seconds_of_the_trial = (index_of_the_step + 1) / CONTROL_STEPS_PER_SECOND
    return (
        f"t = {seconds_of_the_trial:5.2f} s    "
        f"between the walls: {yes_or_no(value=is_between_the_walls)}    "
        f"below the rim: {yes_or_no(value=is_below_the_rim)}    "
        f"released: {yes_or_no(value=is_released_by_the_arm)}    "
        f"IN THE BOX: {yes_or_no(value=is_in_the_box)}"
    )


def draw_one_attempt(
    attempt: AttemptReadFromAFile, environment: So101TableEnvironment, video: VideoOfTheJudgment, output_folder: Path
) -> None:
    """시도 하나의 스텝들을 차례로 그려 영상에 더하고, 마지막 장을 그림으로도 남긴다."""
    for index_of_the_step in range(attempt.number_of_steps()):
        environment.data.qpos[:] = attempt.arrays["positions"][index_of_the_step]
        environment.data.qvel[:] = attempt.arrays["velocities"][index_of_the_step]
        mujoco.mj_forward(environment.model, environment.data)
        video.add_a_frame(
            environment,
            line_of_the_attempt(attempt, index_of_the_step),
            line_of_the_judgment_at(attempt, index_of_the_step),
        )
    video.hold_the_last_frame_for(SECONDS_TO_HOLD_THE_END_OF_AN_ATTEMPT)
    number_of_the_attempt = int(attempt.facts["number_of_the_attempt"])
    video.save_the_last_frame_as(output_folder / f"end_of_attempt_{number_of_the_attempt:04d}.png")


def main() -> None:
    arguments = parsed_arguments()
    arguments.output_folder.mkdir(parents=True, exist_ok=True)
    attempts = attempts_to_draw(arguments.folder, arguments.attempts)
    if len(attempts) == 0:
        print("[영상] 그릴 시도가 없습니다.")
        return
    numbers = [int(attempt.facts["number_of_the_attempt"]) for attempt in attempts]
    print(f"[영상] 그릴 시도: {numbers}")

    model = build_the_model_of_the_environment()
    environment = So101TableEnvironment(model)
    video = VideoOfTheJudgment(arguments.output_folder / NAME_OF_THE_VIDEO, camera_of_the_operator(model))
    for attempt in attempts:
        draw_one_attempt(attempt, environment, video, arguments.output_folder)
    video.close()
    environment.close()


if __name__ == "__main__":
    main()
