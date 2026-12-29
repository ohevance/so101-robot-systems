"""조종해서 남긴 시도들의 기록을 검사한다: 빠진 스텝, 시간, 세션의 무결성.

사용: python check_the_recorded_attempts.py --folder <시도를 남긴 폴더>

검사하는 것
 세션(폴더 전체)
  1. attempts.csv의 줄과 attempt_*.npz 파일이 하나씩 짝이 맞고, 번호가 1부터 빠짐없이 이어진다.
  2. 표에 적힌 자리, 결과, 스텝 수가 파일의 값과 같다.
  3. 시도의 자리가 세션의 규칙대로다. 성공한 수가 0이면 1번, 1이면 2번, ..., 5면 다시 1번이다.
 시도(파일 하나)
  4. 스텝마다 남긴 배열들의 길이가 모두 같다(빠진 스텝이 없다).
  5. 숫자에 NaN이나 무한대가 없다. 행동은 -1에서 1 사이, 명령은 -1, 0, 1이다.
  6. 시뮬레이션 시간이 스텝마다 1/30초씩 늘었다.
  7. 실제 시간이 거꾸로 가지 않았다.
  8. 시작 상태가 그 자리의 시작 상태와 같다(환경을 새로 놓아 견준다).
  9. 결과가 판정과 맞는다. 성공이면 마지막 30스텝(1초) 동안 블록이 상자 안에 있었고, 그 앞에서 끝났어야 할 일이 없다.
     시간 초과이면 1,200스텝(40초)이고 마지막 1초가 성공의 조건이 아니다. 버렸거나 멈춘 시도는 1,200스텝보다 짧다.
 실제 시간(통과와 실패로 보지 않고 값을 적는다)
  10. 한 스텝에 걸린 실제 시간의 가운데 값, 99번째 백분위, 가장 긴 값과, 50ms(1/30초의 1.5배)를 넘은 스텝의 수.
      시뮬레이션은 실제 시간보다 느리게 돌아도 기록이 틀리지 않는다. 조종하는 사람에게 느리게 보일 뿐이다.

검사에 걸린 것이 하나라도 있으면 종료 코드 1로 끝난다.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy
from recorded_attempts import (
    NAMES_OF_THE_ARRAYS_OF_EVERY_STEP,
    OUTCOME_GIVEN_UP,
    OUTCOME_STOPPED,
    OUTCOME_SUCCESS,
    OUTCOME_TIME_OVER,
    OUTCOMES,
    AttemptReadFromAFile,
    files_of_the_attempts,
    lines_of_the_table,
    load_the_attempt,
    name_of_the_file_of_attempt,
)
from so101_table_environment import (
    CONTROL_STEPS_OF_ONE_TRIAL,
    CONTROL_STEPS_PER_SECOND,
    CONTROL_STEPS_THE_BLOCK_MUST_STAY_IN_THE_BOX,
    HIGHEST_ACTION,
    KEY_OF_THE_PLACE_IN_THE_OPTIONS,
    LOWEST_ACTION,
    So101TableEnvironment,
    build_the_model_of_the_environment,
)
from so101_table_scene import places_of_the_block

SECONDS_OF_ONE_CONTROL_STEP = 1.0 / CONTROL_STEPS_PER_SECOND
LARGEST_DIFFERENCE_OF_THE_SIMULATION_TIME = 1e-9
VALUES_A_COMMAND_MAY_HAVE = (-1, 0, 1)
# 한 스텝의 실제 시간이 1/30초의 이 배수를 넘으면 "늦은 스텝"으로 센다.
TIMES_THE_STEP_THAT_COUNTS_AS_LATE = 1.5
PERCENTILE_OF_THE_SLOW_STEPS = 99
MILLISECONDS_PER_SECOND = 1000.0
EXIT_CODE_WHEN_A_CHECK_FAILS = 1
NAME_OF_THE_FACTS_OF_THE_SESSION = "session.json"


def parsed_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="조종해서 남긴 시도들의 기록을 검사한다.")
    parser.add_argument("--folder", type=Path, required=True, help="시도를 남긴 폴더")
    return parser.parse_args()


def block_was_in_the_box(attempt: AttemptReadFromAFile) -> numpy.ndarray:
    """스텝마다 판정의 세 조건이 모두 참이었는지."""
    arrays = attempt.arrays
    return arrays["is_between_the_walls"] & arrays["is_below_the_rim"] & arrays["is_released_by_the_arm"]


def longest_run_in_the_box(in_the_box: numpy.ndarray) -> int:
    """블록이 상자 안에 이어서 있은 가장 긴 스텝 수."""
    longest = 0
    run_now = 0
    for value in in_the_box:
        if value:
            run_now += 1
        else:
            run_now = 0
        longest = max(longest, run_now)
    return longest


def problems_of_the_lengths(attempt: AttemptReadFromAFile) -> list[str]:
    """검사 4: 스텝마다 남긴 배열들의 길이."""
    problems = []
    number_of_steps = attempt.number_of_steps()
    for name in NAMES_OF_THE_ARRAYS_OF_EVERY_STEP:
        length = len(attempt.arrays[name])
        if length != number_of_steps:
            problems.append(f"{name}의 길이가 {length}입니다(스텝 수는 {number_of_steps})")
    return problems


def problems_of_the_values(attempt: AttemptReadFromAFile) -> list[str]:
    """검사 5: 유한한 값인지, 행동과 명령이 범위 안인지."""
    problems = []
    for name in ("targets_of_the_joints", "actions", "positions", "velocities", "observations"):
        if not numpy.all(numpy.isfinite(attempt.arrays[name])):
            problems.append(f"{name}에 유한하지 않은 값이 있습니다")
    actions = attempt.arrays["actions"]
    if actions.size > 0 and (float(actions.min()) < LOWEST_ACTION or float(actions.max()) > HIGHEST_ACTION):
        problems.append(f"행동이 {LOWEST_ACTION}에서 {HIGHEST_ACTION} 사이를 벗어납니다")
    if not numpy.all(numpy.isin(attempt.arrays["commands"], VALUES_A_COMMAND_MAY_HAVE)):
        problems.append("명령에 -1, 0, 1이 아닌 값이 있습니다")
    return problems


def problems_of_the_times(attempt: AttemptReadFromAFile) -> list[str]:
    """검사 6, 7: 시뮬레이션 시간은 1/30초씩 늘고, 실제 시간은 거꾸로 가지 않는다."""
    problems = []
    number_of_steps = attempt.number_of_steps()
    expected = SECONDS_OF_ONE_CONTROL_STEP * numpy.arange(1, number_of_steps + 1)
    simulation = attempt.arrays["seconds_of_the_simulation"]
    if number_of_steps > 0:
        largest_difference = float(numpy.max(numpy.abs(simulation - expected)))
        if largest_difference > LARGEST_DIFFERENCE_OF_THE_SIMULATION_TIME:
            problems.append(f"시뮬레이션 시간이 1/30초씩 늘지 않았습니다(가장 큰 차이 {largest_difference:.3e}초)")
    clock = attempt.arrays["seconds_on_the_clock"]
    if number_of_steps > 1 and float(numpy.min(numpy.diff(clock))) < 0.0:
        problems.append("실제 시간이 거꾸로 간 스텝이 있습니다")
    return problems


def problems_of_the_start(attempt: AttemptReadFromAFile, environment: So101TableEnvironment) -> list[str]:
    """검사 8: 시작 상태가 그 자리의 시작 상태와 같은가."""
    number_of_the_place = int(attempt.facts["number_of_the_place"])
    if number_of_the_place not in places_of_the_block():
        return [f"자리 번호가 {number_of_the_place}입니다"]
    environment.reset(options={KEY_OF_THE_PLACE_IN_THE_OPTIONS: number_of_the_place})
    problems = []
    if not numpy.array_equal(attempt.arrays["start_positions"], environment.data.qpos):
        problems.append("시작할 때의 qpos가 그 자리의 시작 상태와 다릅니다")
    if not numpy.array_equal(attempt.arrays["start_velocities"], environment.data.qvel):
        problems.append("시작할 때의 qvel이 그 자리의 시작 상태와 다릅니다")
    return problems


def problems_of_the_outcome(attempt: AttemptReadFromAFile) -> list[str]:
    """검사 9: 결과가 판정과 맞는가."""
    outcome = str(attempt.facts["outcome"])
    if outcome not in OUTCOMES:
        return [f"결과가 '{outcome}'입니다"]
    number_of_steps = attempt.number_of_steps()
    in_the_box = block_was_in_the_box(attempt)
    steps_needed = CONTROL_STEPS_THE_BLOCK_MUST_STAY_IN_THE_BOX
    last_second_was_in_the_box = number_of_steps >= steps_needed and bool(numpy.all(in_the_box[-steps_needed:]))
    # 성공으로 끝나는 스텝보다 앞에서 이미 1초를 채웠다면, 환경이 그때 끝냈어야 한다.
    should_have_ended_earlier = longest_run_in_the_box(in_the_box[:-1]) >= steps_needed

    problems = []
    if should_have_ended_earlier:
        problems.append("끝나기 전에 이미 블록이 상자 안에 1초 동안 있었습니다")
    if number_of_steps > CONTROL_STEPS_OF_ONE_TRIAL:
        problems.append(f"스텝이 {number_of_steps}개입니다(상한 {CONTROL_STEPS_OF_ONE_TRIAL})")
    if outcome == OUTCOME_SUCCESS and not last_second_was_in_the_box:
        problems.append("결과는 성공인데 마지막 1초 동안 블록이 상자 안에 있지 않았습니다")
    if outcome != OUTCOME_SUCCESS and last_second_was_in_the_box:
        problems.append(f"결과는 {outcome}인데 마지막 1초 동안 블록이 상자 안에 있었습니다")
    if outcome == OUTCOME_TIME_OVER and number_of_steps != CONTROL_STEPS_OF_ONE_TRIAL:
        problems.append(f"결과는 시간 초과인데 스텝이 {number_of_steps}개입니다")
    if outcome in (OUTCOME_GIVEN_UP, OUTCOME_STOPPED) and number_of_steps >= CONTROL_STEPS_OF_ONE_TRIAL:
        problems.append(f"결과는 {outcome}인데 스텝이 {number_of_steps}개입니다")
    return problems


def problems_of_one_attempt(attempt: AttemptReadFromAFile, environment: So101TableEnvironment) -> list[str]:
    """시도 하나의 검사 4~9에 걸린 것들."""
    problems = problems_of_the_lengths(attempt)
    if len(problems) > 0:
        # 길이가 맞지 않으면 나머지 검사는 뜻이 없다.
        return problems
    problems += problems_of_the_values(attempt)
    problems += problems_of_the_times(attempt)
    problems += problems_of_the_start(attempt, environment)
    problems += problems_of_the_outcome(attempt)
    return problems


def problems_of_the_pairs(folder: Path, lines: list[dict[str, str]], files: list[Path]) -> list[str]:
    """검사 1: 표의 줄과 파일이 하나씩 짝이 맞고 번호가 1부터 이어지는가."""
    problems = []
    names_in_the_table = [line["file"] for line in lines]
    names_in_the_folder = [file.name for file in files]
    expected_names = [name_of_the_file_of_attempt(number) for number in range(1, len(lines) + 1)]
    if names_in_the_table != expected_names:
        problems.append(f"표의 파일 이름이 1번부터 차례로 이어지지 않습니다: {names_in_the_table}")
    for name in names_in_the_table:
        if not (folder / name).exists():
            problems.append(f"표에는 있는데 파일이 없습니다: {name}")
    for name in names_in_the_folder:
        if name not in names_in_the_table:
            problems.append(f"파일은 있는데 표에 없습니다: {name}")
    return problems


def problems_of_one_line(line: dict[str, str], attempt: AttemptReadFromAFile) -> list[str]:
    """검사 2: 표의 한 줄이 파일의 값과 같은가."""
    problems = []
    pairs = (
        ("number_of_the_attempt", str(attempt.facts["number_of_the_attempt"])),
        ("number_of_the_place", str(attempt.facts["number_of_the_place"])),
        ("outcome", str(attempt.facts["outcome"])),
        ("number_of_steps", str(attempt.number_of_steps())),
    )
    for column, value_in_the_file in pairs:
        if line[column] != value_in_the_file:
            problems.append(f"표의 {column}은 {line[column]}인데 파일은 {value_in_the_file}입니다")
    return problems


def problems_of_the_places(attempts: list[AttemptReadFromAFile]) -> list[str]:
    """검사 3: 시도의 자리가 "성공한 수로 자리를 정한다"는 규칙대로인가."""
    problems = []
    numbers_of_the_places = sorted(places_of_the_block())
    number_of_successes = 0
    for attempt in attempts:
        expected_place = numbers_of_the_places[number_of_successes % len(numbers_of_the_places)]
        place = int(attempt.facts["number_of_the_place"])
        if place != expected_place:
            number = attempt.facts["number_of_the_attempt"]
            problems.append(f"시도 {number}의 자리가 {place}입니다(규칙대로면 {expected_place})")
        if attempt.facts["outcome"] == OUTCOME_SUCCESS:
            number_of_successes += 1
    return problems


def session_ran_in_a_window(folder: Path) -> bool:
    """session.json에 창을 띄워 돌았다고 적혀 있는가. 파일이 없으면 창을 띄운 것으로 본다."""
    file = folder / NAME_OF_THE_FACTS_OF_THE_SESSION
    if not file.exists():
        return True
    facts = json.loads(file.read_text(encoding="utf-8"))
    return bool(facts.get("with_a_window", True))


def print_the_real_time_of(attempts: list[AttemptReadFromAFile], *, ran_in_a_window: bool) -> None:
    """검사 10: 한 스텝에 걸린 실제 시간을 적는다."""
    if not ran_in_a_window:
        print("[실제 시간] 창 없이 돈 세션입니다. 실제 시간에 맞추지 않고 계산이 되는 만큼 빨리 돌았습니다.")
    seconds_of_the_steps = []
    for attempt in attempts:
        clock = attempt.arrays["seconds_on_the_clock"]
        if len(clock) > 1:
            seconds_of_the_steps.append(numpy.diff(clock))
    if len(seconds_of_the_steps) == 0:
        print("[실제 시간] 잴 스텝이 없습니다.")
        return
    every_step = numpy.concatenate(seconds_of_the_steps)
    limit_of_a_late_step = TIMES_THE_STEP_THAT_COUNTS_AS_LATE * SECONDS_OF_ONE_CONTROL_STEP
    number_of_late_steps = int(numpy.sum(every_step > limit_of_a_late_step))
    median = float(numpy.median(every_step))
    print(f"[실제 시간] 스텝 {len(every_step)}개(시도마다 첫 스텝은 빼고 셈)")
    print(
        f"  한 스텝에 걸린 시간: 가운데 값 {MILLISECONDS_PER_SECOND * median:.2f}ms, "
        f"{PERCENTILE_OF_THE_SLOW_STEPS}번째 백분위 "
        f"{MILLISECONDS_PER_SECOND * float(numpy.percentile(every_step, PERCENTILE_OF_THE_SLOW_STEPS)):.2f}ms, "
        f"가장 긴 값 {MILLISECONDS_PER_SECOND * float(numpy.max(every_step)):.2f}ms "
        f"(맞춰야 하는 값은 {MILLISECONDS_PER_SECOND * SECONDS_OF_ONE_CONTROL_STEP:.2f}ms)"
    )
    print(
        f"  {MILLISECONDS_PER_SECOND * limit_of_a_late_step:.0f}ms를 넘은 스텝: {number_of_late_steps}개 "
        f"({100.0 * number_of_late_steps / len(every_step):.2f}%)"
    )
    print(f"  실제 시간에 견준 시뮬레이션의 빠르기: {SECONDS_OF_ONE_CONTROL_STEP / median:.2f}배")


def print_the_table_of(attempts: list[AttemptReadFromAFile], problems_by_file: dict[str, list[str]]) -> None:
    print("시도  자리  결과        스텝   시간(초)  검사")
    for attempt in attempts:
        problems = problems_by_file[attempt.file.name]
        word = "통과"
        if len(problems) > 0:
            word = f"걸림 {len(problems)}개"
        seconds_of_the_trial = attempt.number_of_steps() / CONTROL_STEPS_PER_SECOND
        print(
            f"{int(attempt.facts['number_of_the_attempt']):4d}  {int(attempt.facts['number_of_the_place']):4d}  "
            f"{attempt.facts['outcome']!s:10s}  {attempt.number_of_steps():5d}  {seconds_of_the_trial:8.2f}  {word}"
        )
        for problem in problems:
            print(f"        - {problem}")


def main() -> None:
    arguments = parsed_arguments()
    lines = lines_of_the_table(arguments.folder)
    files = files_of_the_attempts(arguments.folder)
    print(f"[검사] 폴더 {arguments.folder}: 표의 줄 {len(lines)}개, 시도 파일 {len(files)}개")

    problems_of_the_session = problems_of_the_pairs(arguments.folder, lines, files)
    environment = So101TableEnvironment(build_the_model_of_the_environment())
    attempts = [load_the_attempt(file) for file in files]
    problems_by_file: dict[str, list[str]] = {}
    for attempt in attempts:
        problems_by_file[attempt.file.name] = problems_of_one_attempt(attempt, environment)
    lines_by_file = {line["file"]: line for line in lines}
    for attempt in attempts:
        if attempt.file.name in lines_by_file:
            problems_by_file[attempt.file.name] += problems_of_one_line(lines_by_file[attempt.file.name], attempt)
    problems_of_the_session += problems_of_the_places(attempts)

    print_the_table_of(attempts, problems_by_file)
    print_the_real_time_of(attempts, ran_in_a_window=session_ran_in_a_window(arguments.folder))

    number_of_successes = sum(attempt.facts["outcome"] == OUTCOME_SUCCESS for attempt in attempts)
    number_of_problems = len(problems_of_the_session) + sum(len(problems) for problems in problems_by_file.values())
    for problem in problems_of_the_session:
        print(f"[세션] 걸림: {problem}")
    print(f"[검사] 시도 {len(attempts)}개(성공 {number_of_successes}개), 검사에 걸린 것 {number_of_problems}개")
    if number_of_problems > 0:
        sys.exit(EXIT_CODE_WHEN_A_CHECK_FAILS)


if __name__ == "__main__":
    main()
