"""길잡이를 따르는 사람의 모형. 창과 길잡이를 사람 없이 돌려 볼 때 키보드 앞의 사람을 대신한다.

모형이 하는 일은 길잡이의 글을 보고 누르는 사람과 같다.
  - 길잡이가 알려 준 방향의 키를 누르고 있다가, 그 방향으로 남은 거리가 놓는 거리(1cm) 안에 들면 놓는다.
    길잡이가 마저 맞추는 거리(1.5cm)보다 안쪽이라, 놓은 뒤의 남은 거리는 길잡이가 맡는다.
  - 턱을 돌리는 키(A, D)는 누르지 않는다. 길잡이가 돌린다.
  - Space는 길잡이가 누르라고 할 때 한 번 누르고, 다음 스텝에는 기다린다. Space는 누를 때마다 그리퍼가 가려는 쪽이
    바뀌므로, 스텝마다 누르면 열렸다 닫혔다를 되풀이한다.

이 모형으로 남긴 시도는 사람이 조종한 기록이 아니다. 창과 길잡이가 처음부터 끝까지 도는지를 보는 데에만 쓴다.
이 파일은 창이나 MuJoCo를 쓰지 않는다.
"""

from guide_of_the_operator import KEYS_OF_THE_THREE_DIRECTIONS, AdviceOfTheGuide
from hand_command_from_keys import KEY_SPACE

# 남은 거리가 이 값 안에 들면 사람의 모형은 그 방향의 키를 놓는다. 길잡이가 마저 맞추는 거리(1.5cm)보다 작아야 한다.
DISTANCE_AT_WHICH_THE_PERSON_LETS_GO = 0.01


def keys_the_person_holds_for(advice: AdviceOfTheGuide) -> frozenset[str]:
    """이번 스텝에 사람의 모형이 누르고 있는 키: 남은 거리가 놓는 거리보다 먼 방향의 키."""
    keys = set()
    for (key_of_the_positive_side, key_of_the_negative_side), distance in zip(
        KEYS_OF_THE_THREE_DIRECTIONS, advice.distance_still_to_go, strict=True
    ):
        if distance > DISTANCE_AT_WHICH_THE_PERSON_LETS_GO:
            keys.add(key_of_the_positive_side)
        elif distance < -DISTANCE_AT_WHICH_THE_PERSON_LETS_GO:
            keys.add(key_of_the_negative_side)
    return frozenset(keys)


class PersonWhoFollowsTheGuide:
    """사람의 모형이 기억하는 것은 하나다: 바로 앞 스텝에 Space를 눌렀는지."""

    def __init__(self) -> None:
        self.pressed_space_in_the_last_step = False

    def presses_for(self, advice: AdviceOfTheGuide) -> list[str]:
        """이번 스텝에 새로 누르는 키. Space뿐이고, 길잡이가 누르라고 할 때 한 번 누른 뒤 한 스텝을 기다린다."""
        if advice.space_is_to_be_pressed and not self.pressed_space_in_the_last_step:
            self.pressed_space_in_the_last_step = True
            return [KEY_SPACE]
        self.pressed_space_in_the_last_step = False
        return []
