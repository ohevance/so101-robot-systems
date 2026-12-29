"""길잡이를 켠 조종 창의 영상에 넣을 설명을 정한다: 아래 띠의 글과 색, 앞뒤 설명 화면의 줄.

영상을 만드는 쪽(make_the_video_of_the_guide_in_the_window.py)이 장면마다 지금의 상태를 넘기면, 여기서 띠에 적을 글과
색을 정한다. 파랑은 하는 중, 초록은 정상, 빨강은 문제다. 마지막 화면의 숫자는 남긴 시도의 기록에서 읽는다.

창의 글은 MuJoCo의 글꼴이라 영어다. 그래서 영상에는 같은 내용을 한글로 한 번 더 적는다.
이 파일은 창이나 MuJoCo를 쓰지 않는다.
"""

from dataclasses import dataclass

from explained_video import BLUE, GREEN, LESS_DARK, RED, RowOfACard
from guide_of_the_operator import KEYS_THAT_TURN_THE_GRIPPER, AdviceOfTheGuide
from hand_command_from_keys import (
    KEY_A,
    KEY_ARROW_DOWN,
    KEY_ARROW_LEFT,
    KEY_ARROW_RIGHT,
    KEY_ARROW_UP,
    KEY_D,
    KEY_S,
    KEY_SPACE,
    KEY_W,
)
from recorded_attempts import OUTCOME_SUCCESS, OUTCOME_TIME_OVER, AttemptReadFromAFile

HEADING_OF_THE_VIDEO = "키보드 조종의 창과 길잡이: 블록을 집어 상자에 넣기"
HEADING_OF_THE_RESULT = "결과: 키보드 조종의 창과 길잡이"

# 영상에 적는 키의 이름. 적는 순서도 이 순서다.
NAMES_OF_THE_KEYS_ON_THE_VIDEO = {
    KEY_SPACE: "Space",
    KEY_ARROW_UP: "↑",
    KEY_ARROW_DOWN: "↓",
    KEY_ARROW_LEFT: "←",
    KEY_ARROW_RIGHT: "→",
    KEY_W: "W",
    KEY_S: "S",
    KEY_A: "A",
    KEY_D: "D",
}
WORDS_WHEN_NO_KEY_IS_PRESSED = "없음"

# 정해 둔 동작의 조종자(scripted_operator_of_the_table_task.py)가 단계에 붙인 이름과 그 한글.
WORDS_OF_THE_STAGES_IN_KOREAN = {
    "go above the block": "블록 위로 가기",
    "go down to the block": "블록으로 내려가기",
    "close the gripper": "그리퍼 닫기",
    "lift the block": "블록 들어 올리기",
    "go above the box": "상자 위로 가기",
    "open the gripper": "그리퍼 열기",
    "leave the box": "상자에서 물러나기",
}

WORDS_WHEN_THE_ATTEMPT_SUCCEEDED = "정상: 성공. 블록이 상자 안에 1초 동안 있었음"
WORDS_WHEN_THE_TIME_IS_OVER = "문제: 40초 안에 넣지 못함"
WORDS_WHEN_THE_ATTEMPT_WAS_CUT_SHORT = "문제: 시도가 도중에 끝남"
WORDS_BEFORE_THE_FIRST_KEY = "기다림: 첫 키를 누르면 시도가 시작됨"
WORDS_WHEN_THE_BLOCK_IS_IN_THE_BOX = "정상: 블록이 상자 안에 있음. 1초 동안 있으면 성공"
WORDS_WHEN_ALL_STAGES_ARE_DONE = "하는 중: 일곱 단계를 마침. 판정을 기다림"
WORDS_WHEN_THE_GUIDE_FINISHES_ALONE = "키를 놓음. 길잡이가 마저 맞추는 중"

KEY_OF_THE_STEPS_WHERE_THE_GUIDE_TURNED_THE_JAWS = "steps_where_the_guide_turned_the_jaws"
KEY_OF_THE_STEPS_WHERE_THE_GUIDE_MOVED_THE_HAND = "steps_where_the_guide_moved_the_hand"


@dataclass(frozen=True)
class MomentOfTheCollection:
    """영상의 한 장면에서 띠가 알아야 하는 것."""

    number_of_the_place: int
    # 시도가 끝나 결과를 보여 주는 중인가, 그리고 그 결과(끝나지 않았으면 빈 글).
    is_showing_the_result: bool
    outcome: str
    attempt_has_started: bool
    # 판정의 세 조건(벽 사이, 벽 윗면보다 낮음, 팔이 놓음)이 모두 참인가.
    block_is_in_the_box: bool
    advice: AdviceOfTheGuide
    # 이번 스텝에 사람의 모형이 누른 키들(누르고 있는 키와, 이번에 누른 Space).
    keys_of_the_person: frozenset[str]


@dataclass(frozen=True)
class WordsOnTheBand:
    """아래 띠에 적는 것: 색을 채운 칸의 글과 색, 그 아래 줄의 글."""

    state: str
    color: tuple[int, int, int]
    keys: str


def words_of_the_keys(keys: frozenset[str]) -> str:
    """키들을 영상에 적는 이름으로, 정해 둔 순서대로 띄어 적은 글. 하나도 없으면 '없음'이다."""
    names = []
    for key, name in NAMES_OF_THE_KEYS_ON_THE_VIDEO.items():
        if key in keys:
            names.append(name)
    if len(names) == 0:
        return WORDS_WHEN_NO_KEY_IS_PRESSED
    return " ".join(names)


def guide_moves_the_hand_alone(moment: MomentOfTheCollection) -> bool:
    """사람의 모형은 키를 모두 놓았고, 길잡이가 손을 옮기는 키를 누르고 있는가(턱만 돌리는 것은 세지 않는다)."""
    keys_of_the_guide_that_move_the_hand = moment.advice.keys_from_the_guide - KEYS_THAT_TURN_THE_GRIPPER
    return len(moment.keys_of_the_person) == 0 and len(keys_of_the_guide_that_move_the_hand) > 0


def state_and_color_of_a_result(outcome: str) -> tuple[str, tuple[int, int, int]]:
    """끝난 시도의 결과를 띠의 글과 색으로 옮긴다."""
    if outcome == OUTCOME_SUCCESS:
        return WORDS_WHEN_THE_ATTEMPT_SUCCEEDED, GREEN
    if outcome == OUTCOME_TIME_OVER:
        return WORDS_WHEN_THE_TIME_IS_OVER, RED
    return WORDS_WHEN_THE_ATTEMPT_WAS_CUT_SHORT, RED


def state_and_color_of(moment: MomentOfTheCollection) -> tuple[str, tuple[int, int, int]]:
    """이 장면의 상태를 적은 글과 그 색. 파랑은 하는 중, 초록은 정상, 빨강은 문제다."""
    if moment.is_showing_the_result:
        return state_and_color_of_a_result(moment.outcome)
    if not moment.attempt_has_started:
        return WORDS_BEFORE_THE_FIRST_KEY, BLUE
    if moment.block_is_in_the_box:
        return WORDS_WHEN_THE_BLOCK_IS_IN_THE_BOX, GREEN
    advice = moment.advice
    if advice.has_finished:
        return WORDS_WHEN_ALL_STAGES_ARE_DONE, BLUE
    name_of_the_stage = WORDS_OF_THE_STAGES_IN_KOREAN[advice.name_of_the_stage]
    words = f"하는 중({advice.number_of_the_stage}/{advice.number_of_stages}단계): {name_of_the_stage}"
    if guide_moves_the_hand_alone(moment):
        words = f"{words} · {WORDS_WHEN_THE_GUIDE_FINISHES_ALONE}"
    return words, BLUE


def words_on_the_band(moment: MomentOfTheCollection) -> WordsOnTheBand:
    """이 장면의 아래 띠에 적을 것."""
    state, color = state_and_color_of(moment)
    keys_of_the_guide: frozenset[str] = frozenset()
    keys_of_the_person: frozenset[str] = frozenset()
    if not moment.is_showing_the_result:
        keys_of_the_guide = moment.advice.keys_from_the_guide
        keys_of_the_person = moment.keys_of_the_person
    keys = (
        f"블록 자리 {moment.number_of_the_place}번(다섯 곳 가운데)   |   "
        f"사람의 모형이 누르는 키: {words_of_the_keys(keys_of_the_person)}   |   "
        f"길잡이가 대신 누르는 키: {words_of_the_keys(keys_of_the_guide)}"
    )
    return WordsOnTheBand(state=state, color=color, keys=keys)


def rows_of_the_first_card() -> list[RowOfACard]:
    """첫 화면의 줄들: 무엇을 하는 영상인지, 길잡이가 하는 일, 정상과 문제의 모습, 볼 곳."""
    return [
        RowOfACard(
            "무엇", LESS_DARK, "키보드로 SO-101을 조종하는 창입니다. 키는 길잡이를 따르는 사람의 모형이 누릅니다."
        ),
        RowOfACard(
            "길잡이",
            BLUE,
            "왼쪽 아래 글이 누를 키와 남은 거리(cm)를 알려 주고, 1.5cm 안에서 키를 놓으면 마저 맞춥니다.",
        ),
        RowOfACard("정상이면", GREEN, "블록을 집어 상자에 넣고, 1초 뒤 아래 띠가 초록(성공)이 됨"),
        RowOfACard("문제이면", RED, "블록을 놓치거나 40초 안에 넣지 못해 아래 띠가 빨강이 됨"),
        RowOfACard("볼 곳", LESS_DARK, "노란 공(손이 갈 자리)과 아래 띠의 단계와 키"),
    ]


@dataclass(frozen=True)
class SummaryOfTheAttempts:
    """남긴 시도들에서 센 것. 마지막 화면에 적는다."""

    number_of_attempts: int
    number_of_successes: int
    shortest_seconds_of_a_success: float
    longest_seconds_of_a_success: float
    fewest_steps_the_guide_turned_the_jaws: int
    most_steps_the_guide_turned_the_jaws: int
    fewest_steps_the_guide_moved_the_hand: int
    most_steps_the_guide_moved_the_hand: int


def summary_of(attempts: list[AttemptReadFromAFile]) -> SummaryOfTheAttempts:
    """시도의 기록들에서 성공한 수, 성공한 시도의 시간, 길잡이가 키를 대신 누른 스텝의 수를 센다."""
    seconds_of_the_successes = []
    steps_the_guide_turned_the_jaws = []
    steps_the_guide_moved_the_hand = []
    for attempt in attempts:
        steps_the_guide_turned_the_jaws.append(len(attempt.facts[KEY_OF_THE_STEPS_WHERE_THE_GUIDE_TURNED_THE_JAWS]))
        steps_the_guide_moved_the_hand.append(len(attempt.facts[KEY_OF_THE_STEPS_WHERE_THE_GUIDE_MOVED_THE_HAND]))
        if attempt.facts["outcome"] == OUTCOME_SUCCESS:
            seconds = attempt.number_of_steps() / float(attempt.facts["control_steps_per_second"])
            seconds_of_the_successes.append(seconds)
    return SummaryOfTheAttempts(
        number_of_attempts=len(attempts),
        number_of_successes=len(seconds_of_the_successes),
        shortest_seconds_of_a_success=min(seconds_of_the_successes, default=0.0),
        longest_seconds_of_a_success=max(seconds_of_the_successes, default=0.0),
        fewest_steps_the_guide_turned_the_jaws=min(steps_the_guide_turned_the_jaws, default=0),
        most_steps_the_guide_turned_the_jaws=max(steps_the_guide_turned_the_jaws, default=0),
        fewest_steps_the_guide_moved_the_hand=min(steps_the_guide_moved_the_hand, default=0),
        most_steps_the_guide_moved_the_hand=max(steps_the_guide_moved_the_hand, default=0),
    )


def words_of_a_range_of_counts(fewest: int, most: int) -> str:
    """가장 적은 수와 가장 많은 수를 '14~20'처럼 적는다. 둘이 같으면 하나만 적는다."""
    if fewest == most:
        return f"{fewest}"
    return f"{fewest}~{most}"


def words_of_a_range_of_seconds(shortest: float, longest: float) -> str:
    """가장 짧은 시간과 가장 긴 시간을 '8.5~11.1'처럼 적는다. 적은 글이 같으면 하나만 적는다."""
    words_of_the_shortest = f"{shortest:.1f}"
    words_of_the_longest = f"{longest:.1f}"
    if words_of_the_shortest == words_of_the_longest:
        return words_of_the_shortest
    return f"{words_of_the_shortest}~{words_of_the_longest}"


def row_of_the_successes(summary: SummaryOfTheAttempts, number_of_successes_wanted: int) -> RowOfACard:
    """마지막 화면의 첫 줄: 바란 만큼 성공했으면 초록, 아니면 빨강."""
    words = f"시도 {summary.number_of_attempts}번 가운데 {summary.number_of_successes}번 블록을 상자에 넣었습니다."
    if summary.number_of_successes > 0:
        seconds = words_of_a_range_of_seconds(
            summary.shortest_seconds_of_a_success, summary.longest_seconds_of_a_success
        )
        words += f" 걸린 시간은 {seconds}초입니다."
    if summary.number_of_successes >= number_of_successes_wanted:
        return RowOfACard("정상", GREEN, words)
    return RowOfACard("문제", RED, words)


def row_of_the_guide(summary: SummaryOfTheAttempts) -> RowOfACard:
    """마지막 화면의 길잡이의 줄: 길잡이가 키를 대신 누른 스텝의 수."""
    turns = words_of_a_range_of_counts(
        summary.fewest_steps_the_guide_turned_the_jaws, summary.most_steps_the_guide_turned_the_jaws
    )
    moves = words_of_a_range_of_counts(
        summary.fewest_steps_the_guide_moved_the_hand, summary.most_steps_the_guide_moved_the_hand
    )
    words = f"길잡이가 키를 대신 누른 스텝은 시도마다 턱 돌리기 {turns}개, 손 옮기기 {moves}개입니다."
    return RowOfACard("길잡이", BLUE, words)


def row_of_the_records(*, records_are_sound: bool) -> RowOfACard:
    """마지막 화면의 기록의 줄: 남긴 시도가 검사와 다시 돌리기를 통과했는지."""
    if records_are_sound:
        return RowOfACard("기록", GREEN, "남긴 시도는 검사에 걸린 것이 없고, 다시 돌린 값이 남긴 값과 같습니다.")
    return RowOfACard("기록", RED, "남긴 시도의 검사나 다시 돌리기에 걸린 것이 있습니다. 화면의 글을 봅니다.")


def rows_of_the_last_card(
    summary: SummaryOfTheAttempts, *, number_of_successes_wanted: int, records_are_sound: bool
) -> list[RowOfACard]:
    """마지막 화면의 줄들: 성공한 수와 시간, 길잡이가 한 일, 기록의 검사, 아직 없는 것."""
    return [
        row_of_the_successes(summary, number_of_successes_wanted),
        row_of_the_guide(summary),
        row_of_the_records(records_are_sound=records_are_sound),
        RowOfACard("남은 것", LESS_DARK, "키는 사람의 모형이 눌렀습니다. 사람이 조종한 기록은 아직 없습니다."),
    ]
