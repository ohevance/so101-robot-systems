"""남긴 시도를 처음부터 다시 돌려, 같은 행동이 같은 결과를 내는지 확인한다.

사용: python replay_the_recorded_attempts.py --folder <시도를 남긴 폴더> [--tolerance 0]

시도마다 환경을 그 자리의 시작 상태에 놓고, 남긴 행동을 스텝마다 그대로 준다.
그리고 스텝마다의 qpos와 qvel을 남긴 값과 견줘 가장 큰 차이를 찍고, 끝난 방식(성공, 시간 초과)이 같은지 본다.

같은 PC, 같은 MuJoCo에서는 차이가 0이어야 한다. MuJoCo의 계산은 같은 입력에 같은 값을 낸다.
다른 PC에서 다시 돌릴 때는 CPU가 달라 생기는 아주 작은 차이를 허용하도록 --tolerance를 줄 수 있다(기본은 0이다).
차이가 허용 값을 넘거나 끝난 방식이 다른 시도가 하나라도 있으면 종료 코드 1로 끝난다.
"""

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy
from recorded_attempts import (
    OUTCOME_SUCCESS,
    OUTCOME_TIME_OVER,
    AttemptReadFromAFile,
    files_of_the_attempts,
    load_the_attempt,
)
from so101_table_environment import (
    KEY_OF_THE_PLACE_IN_THE_OPTIONS,
    So101TableEnvironment,
    build_the_model_of_the_environment,
)

EXIT_CODE_WHEN_A_REPLAY_DIFFERS = 1
OUTCOME_OF_A_REPLAY_THAT_DID_NOT_END = "not_over"


@dataclass(frozen=True)
class ResultOfAReplay:
    """다시 돌린 시도 하나의 결과: 가장 큰 차이와, 다시 돌렸을 때 끝난 방식."""

    largest_difference_of_the_positions: float
    largest_difference_of_the_velocities: float
    outcome_of_the_replay: str
    number_of_steps_replayed: int


def parsed_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="남긴 시도를 다시 돌려 같은 결과가 나오는지 확인한다.")
    parser.add_argument("--folder", type=Path, required=True, help="시도를 남긴 폴더")
    parser.add_argument("--tolerance", type=float, default=0.0, help="qpos와 qvel에서 허용할 가장 큰 차이")
    return parser.parse_args()


def replay_of(attempt: AttemptReadFromAFile, environment: So101TableEnvironment) -> ResultOfAReplay:
    """시도 하나를 다시 돌린다. 환경이 끝났다고 하면 거기서 멈춘다."""
    environment.reset(options={KEY_OF_THE_PLACE_IN_THE_OPTIONS: int(attempt.facts["number_of_the_place"])})
    largest_difference_of_the_positions = 0.0
    largest_difference_of_the_velocities = 0.0
    outcome_of_the_replay = OUTCOME_OF_A_REPLAY_THAT_DID_NOT_END
    number_of_steps_replayed = 0
    for index_of_the_step in range(attempt.number_of_steps()):
        _, _, terminated, truncated, _ = environment.step(attempt.arrays["actions"][index_of_the_step])
        number_of_steps_replayed += 1
        difference_of_the_positions = numpy.abs(environment.data.qpos - attempt.arrays["positions"][index_of_the_step])
        difference_of_the_velocities = numpy.abs(
            environment.data.qvel - attempt.arrays["velocities"][index_of_the_step]
        )
        largest_difference_of_the_positions = max(
            largest_difference_of_the_positions, float(numpy.max(difference_of_the_positions))
        )
        largest_difference_of_the_velocities = max(
            largest_difference_of_the_velocities, float(numpy.max(difference_of_the_velocities))
        )
        if terminated:
            outcome_of_the_replay = OUTCOME_SUCCESS
            break
        if truncated:
            outcome_of_the_replay = OUTCOME_TIME_OVER
            break
    return ResultOfAReplay(
        largest_difference_of_the_positions=largest_difference_of_the_positions,
        largest_difference_of_the_velocities=largest_difference_of_the_velocities,
        outcome_of_the_replay=outcome_of_the_replay,
        number_of_steps_replayed=number_of_steps_replayed,
    )


def outcome_expected_from_the_replay(attempt: AttemptReadFromAFile) -> str:
    """남긴 결과대로라면 다시 돌렸을 때 어떻게 끝나야 하는가. 버렸거나 멈춘 시도는 끝나지 않은 채로 남아야 한다."""
    outcome = str(attempt.facts["outcome"])
    if outcome in (OUTCOME_SUCCESS, OUTCOME_TIME_OVER):
        return outcome
    return OUTCOME_OF_A_REPLAY_THAT_DID_NOT_END


def replay_is_the_same(attempt: AttemptReadFromAFile, result: ResultOfAReplay, tolerance: float) -> bool:
    """차이가 허용 값 안이고, 스텝 수와 끝난 방식이 남긴 것과 같은가."""
    differences_are_small = (
        result.largest_difference_of_the_positions <= tolerance
        and result.largest_difference_of_the_velocities <= tolerance
    )
    same_number_of_steps = result.number_of_steps_replayed == attempt.number_of_steps()
    same_outcome = result.outcome_of_the_replay == outcome_expected_from_the_replay(attempt)
    return differences_are_small and same_number_of_steps and same_outcome


def main() -> None:
    arguments = parsed_arguments()
    environment = So101TableEnvironment(build_the_model_of_the_environment())
    files = files_of_the_attempts(arguments.folder)
    print(f"[다시 돌리기] 폴더 {arguments.folder}: 시도 {len(files)}개, 허용하는 차이 {arguments.tolerance:g}")
    print("시도  자리  남긴 결과    스텝   qpos의 가장 큰 차이  qvel의 가장 큰 차이  다시 돌린 결과  같은가")
    number_of_different_attempts = 0
    for file in files:
        attempt = load_the_attempt(file)
        result = replay_of(attempt, environment)
        word = "같음"
        if not replay_is_the_same(attempt, result, arguments.tolerance):
            word = "다름"
            number_of_different_attempts += 1
        print(
            f"{int(attempt.facts['number_of_the_attempt']):4d}  {int(attempt.facts['number_of_the_place']):4d}  "
            f"{attempt.facts['outcome']!s:10s}  {attempt.number_of_steps():5d}  "
            f"{result.largest_difference_of_the_positions:19.3e}  {result.largest_difference_of_the_velocities:19.3e}  "
            f"{result.outcome_of_the_replay:14s}  {word}"
        )
    print(f"[다시 돌리기] 시도 {len(files)}개 가운데 다른 것 {number_of_different_attempts}개")
    if number_of_different_attempts > 0:
        sys.exit(EXIT_CODE_WHEN_A_REPLAY_DIFFERS)


if __name__ == "__main__":
    main()
