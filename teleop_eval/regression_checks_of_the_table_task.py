"""과제 환경(블록을 집어 상자에 넣기)의 회귀 시험 두 묶음.

기준은 정해 둔 동작의 조종자가 남긴 시도들이다(baseline_of_the_simulation 폴더). 자리마다 하나씩 있다.

  다시 돌리기: 남긴 행동을 스텝마다 그대로 줬을 때 qpos와 qvel, 끝난 방식, 스텝 수가 남긴 것과 같은가.
      로봇 모델, 장면, 환경의 한 스텝, 자동 판정이 바뀌면 여기서 달라진다.
  새로 조종하기: 같은 조종자가 키를 눌러 처음부터 다시 했을 때 같은 명령과 행동이 나오고 같은 스텝에 끝나는가.
      키의 배치, 손의 명령, 역기구학, 조종의 설정이 바뀌면 여기서 달라진다.

고친 것이 결과를 바꾸려는 것이었다면 기준을 새로 남기고, 그 이유를 PR에 적는다.
"""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy
from recorded_attempts import AttemptReadFromAFile, files_of_the_attempts, load_the_attempt
from replay_the_recorded_attempts import outcome_expected_from_the_replay, replay_of
from result_of_a_regression_check import ResultOfARegressionCheck
from scripted_operator_of_the_table_task import ScriptedOperator, what_the_operator_sees
from so101_hand_follower import So101HandFollower
from so101_table_environment import So101TableEnvironment
from teleoperation_of_the_table_task import AttemptOfTheTableTask

FOLDER_OF_THE_BASELINE = Path(__file__).resolve().parent / "baseline_of_the_simulation"
GROUP_OF_THE_REPLAYS = "다시 돌리기"
GROUP_OF_THE_NEW_ATTEMPTS = "새로 조종하기"
NAME_OF_THE_SCRIPTED_OPERATOR = "script"
NUMBER_OF_AN_ATTEMPT_THAT_IS_NOT_SAVED = 1
CLOCK_THAT_IS_NOT_READ = 0.0


@dataclass(frozen=True)
class TolerancesOfTheTableTask:
    """허용하는 가장 큰 차이. 같은 PC에서는 차이가 0이고, 허용 값은 PC가 달라 생기는 차이만 지나가게 둔다.

    정한 근거(2026-12-26에 잰 값):
      - 팔의 시작 각도나 블록의 시작 위치에 float64의 가장 작은 차이를 넣으면 한 시도 동안 qpos가 1.3e-9,
        qvel이 1.1e-7까지 달라졌다.
      - 모든 행동에 float32의 가장 작은 차이(6e-8)를 넣으면 qpos가 8.9e-7, qvel이 6.0e-5까지 달라졌다.
      - 모터의 이득이나 중력을 0.1% 바꾸면 qpos가 7.0e-4, qvel이 3.3e-2 넘게 달라졌고, 새로 조종한 행동은
        4.8e-6 넘게 달라졌다.
    허용 값은 앞의 두 줄의 값보다 크고 셋째 줄의 값보다 작게 뒀다.
    """

    positions: float = 1e-6
    velocities: float = 1e-4
    actions: float = 1e-6


def attempts_of_the_baseline(folder: Path = FOLDER_OF_THE_BASELINE) -> list[AttemptReadFromAFile]:
    """기준으로 남겨 둔 시도들을 번호 순서로 읽는다."""
    attempts = []
    for file in files_of_the_attempts(folder):
        attempts.append(load_the_attempt(file))
    return attempts


def words_of_the_ending(outcome: str, number_of_steps: int) -> str:
    return f"{outcome}, {number_of_steps}스텝"


def check_of_the_replay_of(
    attempt: AttemptReadFromAFile, environment: So101TableEnvironment, tolerances: TolerancesOfTheTableTask
) -> ResultOfARegressionCheck:
    """남긴 행동을 그대로 다시 줘서, 상태와 끝난 방식이 남긴 것과 같은지 본다."""
    result = replay_of(attempt, environment)
    outcome_expected = outcome_expected_from_the_replay(attempt)
    same_ending = (
        result.outcome_of_the_replay == outcome_expected
        and result.number_of_steps_replayed == attempt.number_of_steps()
    )
    states_are_close = (
        result.largest_difference_of_the_positions <= tolerances.positions
        and result.largest_difference_of_the_velocities <= tolerances.velocities
    )
    return ResultOfARegressionCheck(
        group=GROUP_OF_THE_REPLAYS,
        subject=f"자리 {int(attempt.facts['number_of_the_place'])}",
        baseline=words_of_the_ending(outcome_expected, attempt.number_of_steps()),
        now=(
            f"{words_of_the_ending(result.outcome_of_the_replay, result.number_of_steps_replayed)}, "
            f"qpos의 차이 {result.largest_difference_of_the_positions:.1e}, "
            f"qvel의 차이 {result.largest_difference_of_the_velocities:.1e}"
        ),
        has_passed=same_ending and states_are_close,
    )


def attempt_made_again_by_the_scripted_operator(
    number_of_the_place: int, environment: So101TableEnvironment, follower: So101HandFollower
) -> AttemptOfTheTableTask:
    """정해 둔 동작의 조종자가 키를 눌러 시도 하나를 처음부터 끝까지 한다. 파일로 남기지는 않는다."""
    attempt = AttemptOfTheTableTask(
        environment,
        follower,
        number_of_the_attempt=NUMBER_OF_AN_ATTEMPT_THAT_IS_NOT_SAVED,
        number_of_the_place=number_of_the_place,
        name_of_the_operator=NAME_OF_THE_SCRIPTED_OPERATOR,
    )
    attempt.begin()
    operator = ScriptedOperator(number_of_the_place, follower.settings)
    while not attempt.is_over():
        keys = operator.keys_for(what_the_operator_sees(attempt))
        attempt.step_with(
            keys.keys_held, space_was_pressed=keys.space_was_pressed, seconds_on_the_clock=CLOCK_THAT_IS_NOT_READ
        )
    return attempt


def largest_difference_between(first: numpy.ndarray, second: numpy.ndarray) -> float:
    """두 배열의 가장 큰 차이. 모양이 다르면 견줄 수 없으므로 무한대를 돌려준다."""
    if first.shape != second.shape:
        return math.inf
    if first.size == 0:
        return 0.0
    return float(numpy.max(numpy.abs(first.astype(numpy.float64) - second.astype(numpy.float64))))


def check_of_a_new_attempt_like(
    attempt_of_the_baseline: AttemptReadFromAFile,
    environment: So101TableEnvironment,
    follower: So101HandFollower,
    tolerances: TolerancesOfTheTableTask,
) -> ResultOfARegressionCheck:
    """조종의 길(키 → 손의 명령 → 관절 목표 → 환경)을 처음부터 다시 돌려, 남긴 시도와 같은지 본다."""
    number_of_the_place = int(attempt_of_the_baseline.facts["number_of_the_place"])
    new_attempt = attempt_made_again_by_the_scripted_operator(number_of_the_place, environment, follower)
    new_arrays = new_attempt.record.arrays()
    difference_of_the_actions = largest_difference_between(
        new_arrays["actions"], attempt_of_the_baseline.arrays["actions"]
    )
    difference_of_the_commands = largest_difference_between(
        new_arrays["commands"], attempt_of_the_baseline.arrays["commands"]
    )
    same_ending = (
        new_attempt.outcome == str(attempt_of_the_baseline.facts["outcome"])
        and new_attempt.record.number_of_steps() == attempt_of_the_baseline.number_of_steps()
    )
    same_commands = difference_of_the_commands == 0.0
    actions_are_close = difference_of_the_actions <= tolerances.actions
    return ResultOfARegressionCheck(
        group=GROUP_OF_THE_NEW_ATTEMPTS,
        subject=f"자리 {number_of_the_place}",
        baseline=words_of_the_ending(
            str(attempt_of_the_baseline.facts["outcome"]), attempt_of_the_baseline.number_of_steps()
        ),
        now=(
            f"{words_of_the_ending(new_attempt.outcome, new_attempt.record.number_of_steps())}, "
            f"명령의 차이 {difference_of_the_commands:.0f}, 행동의 차이 {difference_of_the_actions:.1e}"
        ),
        has_passed=same_ending and same_commands and actions_are_close,
    )


def checks_of_the_table_task(
    attempts: list[AttemptReadFromAFile],
    environment: So101TableEnvironment,
    follower: So101HandFollower,
    tolerances: TolerancesOfTheTableTask,
) -> list[ResultOfARegressionCheck]:
    """기준의 시도마다 다시 돌리기와 새로 조종하기를 한다."""
    results = []
    for attempt in attempts:
        results.append(check_of_the_replay_of(attempt, environment, tolerances))
    for attempt in attempts:
        results.append(check_of_a_new_attempt_like(attempt, environment, follower, tolerances))
    return results
