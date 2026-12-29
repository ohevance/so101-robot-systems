"""시도를 이어서 돌리는 세션: 다음 시도의 자리를 정하고, 끝난 시도를 파일과 표에 남기고, 언제 끝낼지를 정한다.

블록 자리는 1번에서 5번까지 차례로 돈다. 성공해야 다음 자리로 넘어간다. 실패하거나 버린 시도는 같은 자리에서 다시 한다.
그래서 성공한 시도가 25개면 자리마다 5개씩이다(실제 팔로 모을 때와 같은 배치다).
한 스텝이라도 진행한 시도는 결과와 상관없이 모두 파일로 남긴다.
"""

from pathlib import Path

from recorded_attempts import (
    OUTCOME_GIVEN_UP,
    OUTCOME_STOPPED,
    OUTCOME_SUCCESS,
    OUTCOME_TIME_OVER,
    add_a_line_to_the_table,
    line_of_the_table_for,
    save_the_record,
)
from so101_hand_follower import So101HandFollower
from so101_table_environment import CONTROL_STEPS_PER_SECOND, So101TableEnvironment
from so101_table_scene import places_of_the_block
from teleoperation_of_the_table_task import AttemptOfTheTableTask

WORDS_OF_THE_OUTCOMES_IN_KOREAN = {
    OUTCOME_SUCCESS: "성공",
    OUTCOME_TIME_OVER: "시간 초과",
    OUTCOME_GIVEN_UP: "버림",
    OUTCOME_STOPPED: "도중에 멈춤",
}


class SessionOfAttempts:
    """세션 하나. 성공한 시도가 바라는 수가 되거나, 시도의 수가 상한에 이르면 끝난다."""

    def __init__(
        self,
        environment: So101TableEnvironment,
        follower: So101HandFollower,
        folder: Path,
        *,
        name_of_the_operator: str,
        number_of_successes_wanted: int,
        most_attempts: int,
    ) -> None:
        self.environment = environment
        self.follower = follower
        self.folder = folder
        self.name_of_the_operator = name_of_the_operator
        self.number_of_successes_wanted = number_of_successes_wanted
        self.most_attempts = most_attempts
        self.numbers_of_the_places = sorted(places_of_the_block())
        self.number_of_attempts_saved = 0
        self.number_of_successes = 0
        self.outcomes_so_far: list[str] = []

    def place_of_the_next_attempt(self) -> int:
        """지금까지 성공한 수로 다음 자리를 정한다. 성공 0개면 1번, 1개면 2번, ..., 5개면 다시 1번이다."""
        return self.numbers_of_the_places[self.number_of_successes % len(self.numbers_of_the_places)]

    def is_complete(self) -> bool:
        enough_successes = self.number_of_successes >= self.number_of_successes_wanted
        too_many_attempts = self.number_of_attempts_saved >= self.most_attempts
        return enough_successes or too_many_attempts

    def begin_the_next_attempt(self) -> AttemptOfTheTableTask:
        """다음 시도를 만들어 시작 자세에 놓는다. 번호는 지금까지 남긴 시도의 수에 1을 더한 것이다."""
        attempt = AttemptOfTheTableTask(
            self.environment,
            self.follower,
            number_of_the_attempt=self.number_of_attempts_saved + 1,
            number_of_the_place=self.place_of_the_next_attempt(),
            name_of_the_operator=self.name_of_the_operator,
        )
        attempt.begin()
        return attempt

    def close_the_attempt(self, attempt: AttemptOfTheTableTask) -> Path | None:
        """끝난 시도를 파일과 표에 남긴다. 한 스텝도 가지 않은 시도는 남기지 않고 None을 돌려준다."""
        if attempt.record.number_of_steps() == 0:
            return None
        file = save_the_record(attempt.record, self.folder)
        add_a_line_to_the_table(self.folder, line_of_the_table_for(attempt.record, file))
        self.number_of_attempts_saved += 1
        self.outcomes_so_far.append(attempt.outcome)
        if attempt.outcome == OUTCOME_SUCCESS:
            self.number_of_successes += 1
        return file


def line_of_the_result_of(attempt: AttemptOfTheTableTask, session: SessionOfAttempts) -> str:
    """끝난 시도 하나를 화면에 알리는 한 줄."""
    seconds_of_the_trial = attempt.record.number_of_steps() / CONTROL_STEPS_PER_SECOND
    return (
        f"[시도 {attempt.number_of_the_attempt}] 자리 {attempt.number_of_the_place}: "
        f"{WORDS_OF_THE_OUTCOMES_IN_KOREAN[attempt.outcome]}, {seconds_of_the_trial:.1f}초 | "
        f"성공 {session.number_of_successes}/{session.number_of_successes_wanted}"
    )
