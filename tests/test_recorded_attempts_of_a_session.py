"""세션(시도를 이어 돌리기), 기록의 파일, 검사, 다시 돌리기의 테스트.

정해 둔 동작의 조종자로 짧은 세션을 만들어 쓴다.
"""

import shutil
from pathlib import Path

import mujoco
import numpy
import pytest
from check_the_recorded_attempts import (
    problems_of_one_attempt,
    problems_of_one_line,
    problems_of_the_pairs,
    problems_of_the_places,
)
from hand_command_from_keys import KEY_W
from recorded_attempts import (
    KEY_OF_THE_FACTS,
    NAME_OF_THE_TABLE_OF_ATTEMPTS,
    OUTCOME_GIVEN_UP,
    OUTCOME_SUCCESS,
    AttemptReadFromAFile,
    files_of_the_attempts,
    lines_of_the_table,
    load_the_attempt,
    name_of_the_file_of_attempt,
)
from replay_the_recorded_attempts import OUTCOME_OF_A_REPLAY_THAT_DID_NOT_END, replay_is_the_same, replay_of
from scripted_operator_of_the_table_task import ScriptedOperator, what_the_operator_sees
from session_of_attempts import SessionOfAttempts
from so101_hand_follower import SettingsOfTheHandFollower, So101HandFollower
from so101_table_environment import So101TableEnvironment, build_the_model_of_the_environment
from teleoperation_of_the_table_task import AttemptOfTheTableTask

STEPS_BEFORE_GIVING_UP = 40


@pytest.fixture(scope="module")
def model() -> mujoco.MjModel:
    return build_the_model_of_the_environment()


def new_session(model: mujoco.MjModel, folder: Path, number_of_successes_wanted: int) -> SessionOfAttempts:
    return SessionOfAttempts(
        So101TableEnvironment(model),
        So101HandFollower(model, SettingsOfTheHandFollower()),
        folder,
        name_of_the_operator="script",
        number_of_successes_wanted=number_of_successes_wanted,
        most_attempts=10,
    )


def run_with_the_scripted_operator(attempt: AttemptOfTheTableTask, most_steps: int) -> None:
    operator = ScriptedOperator(attempt.number_of_the_place, attempt.follower.settings)
    while not attempt.is_over() and attempt.record.number_of_steps() < most_steps:
        keys = operator.keys_for(what_the_operator_sees(attempt))
        clock = 0.01 * attempt.record.number_of_steps()
        attempt.step_with(keys.keys_held, space_was_pressed=keys.space_was_pressed, seconds_on_the_clock=clock)


@pytest.fixture(scope="module")
def folder_of_a_session(model: mujoco.MjModel, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """시도 셋을 남긴 세션: 1번 자리 성공, 2번 자리에서 버림, 2번 자리 성공."""
    folder = tmp_path_factory.mktemp("session")
    session = new_session(model, folder, 2)
    first = session.begin_the_next_attempt()
    run_with_the_scripted_operator(first, 100000)
    session.close_the_attempt(first)
    second = session.begin_the_next_attempt()
    run_with_the_scripted_operator(second, STEPS_BEFORE_GIVING_UP)
    second.give_up()
    session.close_the_attempt(second)
    third = session.begin_the_next_attempt()
    run_with_the_scripted_operator(third, 100000)
    session.close_the_attempt(third)
    assert session.is_complete()
    return folder


def copy_of(folder: Path, tmp_path: Path) -> Path:
    copied = tmp_path / "copy"
    shutil.copytree(folder, copied)
    return copied


def attempt_with_changed_arrays(attempt: AttemptReadFromAFile, **changed: numpy.ndarray) -> AttemptReadFromAFile:
    arrays = dict(attempt.arrays)
    arrays.update(changed)
    return AttemptReadFromAFile(file=attempt.file, facts=dict(attempt.facts), arrays=arrays)


def test_the_place_follows_the_number_of_successes(model: mujoco.MjModel, tmp_path: Path) -> None:
    session = new_session(model, tmp_path, 7)
    places = []
    for number_of_successes in range(7):
        session.number_of_successes = number_of_successes
        places.append(session.place_of_the_next_attempt())
    assert places == [1, 2, 3, 4, 5, 1, 2]


def test_an_attempt_that_never_started_is_not_saved(model: mujoco.MjModel, tmp_path: Path) -> None:
    session = new_session(model, tmp_path, 1)
    attempt = session.begin_the_next_attempt()
    attempt.give_up()
    assert session.close_the_attempt(attempt) is None
    assert session.number_of_attempts_saved == 0
    assert files_of_the_attempts(tmp_path) == []
    assert not (tmp_path / NAME_OF_THE_TABLE_OF_ATTEMPTS).exists()


def test_a_session_ends_at_the_limit_of_attempts_even_without_a_success(model: mujoco.MjModel, tmp_path: Path) -> None:
    session = SessionOfAttempts(
        So101TableEnvironment(model),
        So101HandFollower(model, SettingsOfTheHandFollower()),
        tmp_path,
        name_of_the_operator="script",
        number_of_successes_wanted=5,
        most_attempts=2,
    )
    for _ in range(2):
        assert not session.is_complete()
        attempt = session.begin_the_next_attempt()
        attempt.step_with(frozenset({KEY_W}), space_was_pressed=False, seconds_on_the_clock=0.0)
        attempt.give_up()
        session.close_the_attempt(attempt)
    assert session.is_complete()
    assert session.number_of_successes == 0


def test_the_session_leaves_one_file_and_one_line_for_each_attempt(folder_of_a_session: Path) -> None:
    files = files_of_the_attempts(folder_of_a_session)
    lines = lines_of_the_table(folder_of_a_session)
    assert [file.name for file in files] == [name_of_the_file_of_attempt(number) for number in (1, 2, 3)]
    assert [line["outcome"] for line in lines] == [OUTCOME_SUCCESS, OUTCOME_GIVEN_UP, OUTCOME_SUCCESS]
    assert [line["number_of_the_place"] for line in lines] == ["1", "2", "2"]
    assert lines[1]["number_of_steps"] == str(STEPS_BEFORE_GIVING_UP)


def test_a_file_read_back_holds_what_was_recorded(folder_of_a_session: Path) -> None:
    attempt = load_the_attempt(folder_of_a_session / name_of_the_file_of_attempt(1))
    assert attempt.facts["outcome"] == OUTCOME_SUCCESS
    assert attempt.facts["number_of_the_place"] == 1
    assert attempt.arrays["actions"].dtype == numpy.float32
    assert attempt.arrays["positions"].dtype == numpy.float64
    assert attempt.arrays["commands"].shape == (attempt.number_of_steps(), 5)
    assert attempt.arrays["seconds_on_the_clock"][3] == pytest.approx(0.03)


def test_the_checks_pass_on_a_session_as_it_was_recorded(model: mujoco.MjModel, folder_of_a_session: Path) -> None:
    environment = So101TableEnvironment(model)
    files = files_of_the_attempts(folder_of_a_session)
    lines = lines_of_the_table(folder_of_a_session)
    attempts = [load_the_attempt(file) for file in files]
    assert problems_of_the_pairs(folder_of_a_session, lines, files) == []
    assert problems_of_the_places(attempts) == []
    for line, attempt in zip(lines, attempts, strict=True):
        assert problems_of_one_attempt(attempt, environment) == []
        assert problems_of_one_line(line, attempt) == []


def test_a_missing_step_is_found(model: mujoco.MjModel, folder_of_a_session: Path) -> None:
    attempt = load_the_attempt(folder_of_a_session / name_of_the_file_of_attempt(1))
    broken = attempt_with_changed_arrays(attempt, actions=attempt.arrays["actions"][:-1])
    problems = problems_of_one_attempt(broken, So101TableEnvironment(model))
    assert len(problems) == 1
    assert "actions" in problems[0]


def test_a_gap_in_the_simulation_time_is_found(model: mujoco.MjModel, folder_of_a_session: Path) -> None:
    attempt = load_the_attempt(folder_of_a_session / name_of_the_file_of_attempt(1))
    seconds = attempt.arrays["seconds_of_the_simulation"].copy()
    seconds[50:] += 1.0 / 30.0
    broken = attempt_with_changed_arrays(attempt, seconds_of_the_simulation=seconds)
    problems = problems_of_one_attempt(broken, So101TableEnvironment(model))
    assert any("시뮬레이션 시간" in problem for problem in problems)


def test_a_clock_that_goes_back_and_a_value_that_is_not_finite_are_found(
    model: mujoco.MjModel, folder_of_a_session: Path
) -> None:
    attempt = load_the_attempt(folder_of_a_session / name_of_the_file_of_attempt(1))
    clock = attempt.arrays["seconds_on_the_clock"].copy()
    clock[10] = clock[8]
    positions = attempt.arrays["positions"].copy()
    positions[5, 0] = numpy.nan
    broken = attempt_with_changed_arrays(attempt, seconds_on_the_clock=clock, positions=positions)
    problems = problems_of_one_attempt(broken, So101TableEnvironment(model))
    assert any("거꾸로" in problem for problem in problems)
    assert any("positions" in problem for problem in problems)


def test_an_outcome_that_does_not_match_the_judgment_is_found(model: mujoco.MjModel, folder_of_a_session: Path) -> None:
    given_up = load_the_attempt(folder_of_a_session / name_of_the_file_of_attempt(2))
    facts = dict(given_up.facts)
    facts["outcome"] = OUTCOME_SUCCESS
    wrong = AttemptReadFromAFile(file=given_up.file, facts=facts, arrays=given_up.arrays)
    problems = problems_of_one_attempt(wrong, So101TableEnvironment(model))
    assert any("성공인데" in problem for problem in problems)


def test_a_start_that_is_not_the_start_of_the_place_is_found(model: mujoco.MjModel, folder_of_a_session: Path) -> None:
    attempt = load_the_attempt(folder_of_a_session / name_of_the_file_of_attempt(1))
    start = attempt.arrays["start_positions"].copy()
    start[0] += 0.01
    broken = attempt_with_changed_arrays(attempt, start_positions=start)
    problems = problems_of_one_attempt(broken, So101TableEnvironment(model))
    assert any("qpos" in problem for problem in problems)


def test_a_file_without_a_line_and_a_line_without_a_file_are_found(folder_of_a_session: Path, tmp_path: Path) -> None:
    folder = copy_of(folder_of_a_session, tmp_path)
    (folder / name_of_the_file_of_attempt(3)).rename(folder / name_of_the_file_of_attempt(9))
    problems = problems_of_the_pairs(folder, lines_of_the_table(folder), files_of_the_attempts(folder))
    assert any("파일이 없습니다" in problem for problem in problems)
    assert any("표에 없습니다" in problem for problem in problems)


def test_a_place_that_breaks_the_rule_of_the_session_is_found(folder_of_a_session: Path) -> None:
    attempts = [load_the_attempt(file) for file in files_of_the_attempts(folder_of_a_session)]
    facts = dict(attempts[2].facts)
    facts["number_of_the_place"] = 4
    attempts[2] = AttemptReadFromAFile(file=attempts[2].file, facts=facts, arrays=attempts[2].arrays)
    problems = problems_of_the_places(attempts)
    assert len(problems) == 1


def test_a_replay_gives_exactly_what_was_recorded(model: mujoco.MjModel, folder_of_a_session: Path) -> None:
    environment = So101TableEnvironment(model)
    for file in files_of_the_attempts(folder_of_a_session):
        attempt = load_the_attempt(file)
        result = replay_of(attempt, environment)
        assert result.largest_difference_of_the_positions == 0.0
        assert result.largest_difference_of_the_velocities == 0.0
        assert result.number_of_steps_replayed == attempt.number_of_steps()
        assert replay_is_the_same(attempt, result, 0.0)
    given_up = load_the_attempt(folder_of_a_session / name_of_the_file_of_attempt(2))
    assert replay_of(given_up, environment).outcome_of_the_replay == OUTCOME_OF_A_REPLAY_THAT_DID_NOT_END


def test_a_replay_of_changed_actions_is_not_the_same(model: mujoco.MjModel, folder_of_a_session: Path) -> None:
    attempt = load_the_attempt(folder_of_a_session / name_of_the_file_of_attempt(1))
    actions = attempt.arrays["actions"].copy()
    actions[20:, 0] += 0.05
    changed = attempt_with_changed_arrays(attempt, actions=actions)
    result = replay_of(changed, So101TableEnvironment(model))
    assert result.largest_difference_of_the_positions > 1e-4
    assert not replay_is_the_same(changed, result, 0.0)


def test_the_facts_are_kept_as_text_without_pickled_objects(folder_of_a_session: Path) -> None:
    with numpy.load(folder_of_a_session / name_of_the_file_of_attempt(1), allow_pickle=False) as contents:
        assert KEY_OF_THE_FACTS in contents.files
        assert str(contents[KEY_OF_THE_FACTS]).startswith("{")
