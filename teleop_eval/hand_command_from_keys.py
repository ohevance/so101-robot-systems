"""누르고 있는 키들을 손의 명령 하나로 바꾼다.

조종하는 사람은 그리퍼(손)를 앞뒤, 좌우, 위아래로 옮기고, 그리퍼를 돌리고, 열고 닫는다.
명령은 방향만 담는다(-1, 0, 1). 얼마나 빨리 움직일지는 명령을 받는 쪽(so101_hand_follower.py)이 정한다.

키의 배치
  화살표 ↑ ↓ ← →    손을 앞, 뒤, 왼쪽, 오른쪽으로 옮긴다. LeRobot의 키보드 조종(KeyboardEndEffectorTeleop)과
                    robosuite의 키보드 장치가 모두 화살표를 수평 이동에 쓴다.
  W, S              손을 위, 아래로 옮긴다. 오른손은 화살표(수평), 왼손은 높이를 맡도록 나눈 것이다.
                    robosuite의 키( ; 은 위, . 은 아래)도 같은 일을 한다.
  A, D              그리퍼를 위에서 볼 때 시계 반대 방향, 시계 방향으로 돌린다.
                    robosuite의 키(P는 시계 반대 방향, O는 시계 방향)도 같은 일을 한다.
  Space             그리퍼를 연다. 한 번 더 누르면 닫는다. 누를 때마다 바뀐다(robosuite와 같다).

LeRobot은 위아래에 Shift를, 그리퍼에 Ctrl을 쓴다. 여기서는 쓰지 않았다.
Windows는 Shift를 다섯 번 이어 누르면 고정 키를 켜는 창을 띄우는데, 높이를 조금씩 맞출 때 그렇게 누르게 되기 때문이다.

이 파일은 창이나 MuJoCo를 쓰지 않는다. 키는 이름(문자열)으로 다룬다. 창은 받은 키를 이 이름으로 바꿔서 넘긴다.
"""

from dataclasses import dataclass

KEY_ARROW_UP = "arrow_up"
KEY_ARROW_DOWN = "arrow_down"
KEY_ARROW_LEFT = "arrow_left"
KEY_ARROW_RIGHT = "arrow_right"
KEY_W = "w"
KEY_S = "s"
KEY_A = "a"
KEY_D = "d"
KEY_SEMICOLON = "semicolon"
KEY_PERIOD = "period"
KEY_P = "p"
KEY_O = "o"
KEY_SPACE = "space"
KEY_ENTER = "enter"
KEY_BACKSPACE = "backspace"
KEY_ESCAPE = "escape"

KEYS_THAT_MOVE_THE_HAND_FORWARD = frozenset({KEY_ARROW_UP})
KEYS_THAT_MOVE_THE_HAND_BACK = frozenset({KEY_ARROW_DOWN})
KEYS_THAT_MOVE_THE_HAND_LEFT = frozenset({KEY_ARROW_LEFT})
KEYS_THAT_MOVE_THE_HAND_RIGHT = frozenset({KEY_ARROW_RIGHT})
KEYS_THAT_MOVE_THE_HAND_UP = frozenset({KEY_W, KEY_SEMICOLON})
KEYS_THAT_MOVE_THE_HAND_DOWN = frozenset({KEY_S, KEY_PERIOD})
KEYS_THAT_TURN_THE_GRIPPER_COUNTERCLOCKWISE = frozenset({KEY_A, KEY_P})
KEYS_THAT_TURN_THE_GRIPPER_CLOCKWISE = frozenset({KEY_D, KEY_O})

KEYS_THAT_GIVE_A_COMMAND = (
    KEYS_THAT_MOVE_THE_HAND_FORWARD
    | KEYS_THAT_MOVE_THE_HAND_BACK
    | KEYS_THAT_MOVE_THE_HAND_LEFT
    | KEYS_THAT_MOVE_THE_HAND_RIGHT
    | KEYS_THAT_MOVE_THE_HAND_UP
    | KEYS_THAT_MOVE_THE_HAND_DOWN
    | KEYS_THAT_TURN_THE_GRIPPER_COUNTERCLOCKWISE
    | KEYS_THAT_TURN_THE_GRIPPER_CLOCKWISE
    | frozenset({KEY_SPACE})
)

TOWARD_THE_POSITIVE_SIDE = 1
TOWARD_THE_NEGATIVE_SIDE = -1
NO_DIRECTION = 0

GRIPPER_OPENS = 1
GRIPPER_CLOSES = -1
GRIPPER_STAYS = 0


@dataclass(frozen=True)
class HandCommand:
    """손의 명령 하나. 값은 모두 -1, 0, 1 가운데 하나다."""

    # 1이면 앞(팔의 x), -1이면 뒤.
    forward: int = NO_DIRECTION
    # 1이면 왼쪽(팔의 y), -1이면 오른쪽.
    left: int = NO_DIRECTION
    # 1이면 위(z), -1이면 아래.
    upward: int = NO_DIRECTION
    # 1이면 위에서 볼 때 시계 반대 방향, -1이면 시계 방향.
    turn: int = NO_DIRECTION
    # 1이면 그리퍼를 여는 쪽, -1이면 닫는 쪽, 0이면 그대로.
    grip: int = GRIPPER_STAYS

    def moves_anything(self) -> bool:
        """이 명령이 손이나 그리퍼를 움직이는가."""
        directions = (self.forward, self.left, self.upward, self.turn, self.grip)
        return any(direction != NO_DIRECTION for direction in directions)

    def as_five_numbers(self) -> tuple[int, int, int, int, int]:
        """기록에 남길 때 쓰는 순서: 앞, 왼쪽, 위, 돌리기, 그리퍼."""
        return (self.forward, self.left, self.upward, self.turn, self.grip)


class GripperSwitch:
    """Space를 누를 때마다 그리퍼가 가려는 쪽을 바꾼다. 처음 누르면 연다."""

    def __init__(self) -> None:
        self.direction = GRIPPER_STAYS

    def press(self) -> None:
        """Space를 한 번 눌렀다. 열려던 중이면 닫는 쪽으로, 그 밖에는 여는 쪽으로 바꾼다."""
        if self.direction == GRIPPER_OPENS:
            self.direction = GRIPPER_CLOSES
        else:
            self.direction = GRIPPER_OPENS

    def forget(self) -> None:
        """새 시도를 시작할 때 부른다. Space를 누르기 전의 상태로 돌린다."""
        self.direction = GRIPPER_STAYS


def direction_from_two_sets_of_keys(
    keys_held: frozenset[str], keys_of_the_positive_side: frozenset[str], keys_of_the_negative_side: frozenset[str]
) -> int:
    """양쪽 키 가운데 한쪽만 눌려 있으면 그쪽(1 또는 -1), 둘 다 눌렸거나 둘 다 아니면 0."""
    positive_side_is_held = len(keys_held & keys_of_the_positive_side) > 0
    negative_side_is_held = len(keys_held & keys_of_the_negative_side) > 0
    if positive_side_is_held and not negative_side_is_held:
        return TOWARD_THE_POSITIVE_SIDE
    if negative_side_is_held and not positive_side_is_held:
        return TOWARD_THE_NEGATIVE_SIDE
    return NO_DIRECTION


def hand_command_from(keys_held: frozenset[str], direction_of_the_gripper: int) -> HandCommand:
    """누르고 있는 키들과 그리퍼가 가려는 쪽(GripperSwitch.direction)으로 명령 하나를 만든다."""
    return HandCommand(
        forward=direction_from_two_sets_of_keys(
            keys_held, KEYS_THAT_MOVE_THE_HAND_FORWARD, KEYS_THAT_MOVE_THE_HAND_BACK
        ),
        left=direction_from_two_sets_of_keys(keys_held, KEYS_THAT_MOVE_THE_HAND_LEFT, KEYS_THAT_MOVE_THE_HAND_RIGHT),
        upward=direction_from_two_sets_of_keys(keys_held, KEYS_THAT_MOVE_THE_HAND_UP, KEYS_THAT_MOVE_THE_HAND_DOWN),
        turn=direction_from_two_sets_of_keys(
            keys_held, KEYS_THAT_TURN_THE_GRIPPER_COUNTERCLOCKWISE, KEYS_THAT_TURN_THE_GRIPPER_CLOCKWISE
        ),
        grip=direction_of_the_gripper,
    )
