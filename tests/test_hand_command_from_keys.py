"""누른 키를 손의 명령으로 바꾸는 규칙의 테스트."""

import pytest
from hand_command_from_keys import (
    GRIPPER_CLOSES,
    GRIPPER_OPENS,
    GRIPPER_STAYS,
    KEY_A,
    KEY_ARROW_DOWN,
    KEY_ARROW_LEFT,
    KEY_ARROW_RIGHT,
    KEY_ARROW_UP,
    KEY_D,
    KEY_ENTER,
    KEY_O,
    KEY_P,
    KEY_PERIOD,
    KEY_S,
    KEY_SEMICOLON,
    KEY_W,
    GripperSwitch,
    HandCommand,
    hand_command_from,
)


@pytest.mark.parametrize(
    ("key", "expected"),
    [
        (KEY_ARROW_UP, HandCommand(forward=1)),
        (KEY_ARROW_DOWN, HandCommand(forward=-1)),
        (KEY_ARROW_LEFT, HandCommand(left=1)),
        (KEY_ARROW_RIGHT, HandCommand(left=-1)),
        (KEY_W, HandCommand(upward=1)),
        (KEY_S, HandCommand(upward=-1)),
        (KEY_SEMICOLON, HandCommand(upward=1)),
        (KEY_PERIOD, HandCommand(upward=-1)),
        (KEY_A, HandCommand(turn=1)),
        (KEY_D, HandCommand(turn=-1)),
        (KEY_P, HandCommand(turn=1)),
        (KEY_O, HandCommand(turn=-1)),
    ],
)
def test_one_key_gives_one_direction(key: str, expected: HandCommand) -> None:
    assert hand_command_from(frozenset({key}), GRIPPER_STAYS) == expected


def test_no_key_gives_a_command_that_moves_nothing() -> None:
    command = hand_command_from(frozenset(), GRIPPER_STAYS)
    assert command == HandCommand()
    assert not command.moves_anything()


def test_keys_of_both_sides_cancel_each_other() -> None:
    command = hand_command_from(frozenset({KEY_ARROW_UP, KEY_ARROW_DOWN, KEY_W, KEY_PERIOD}), GRIPPER_STAYS)
    assert command.forward == 0
    assert command.upward == 0


def test_several_keys_move_along_several_directions_at_once() -> None:
    command = hand_command_from(frozenset({KEY_ARROW_UP, KEY_ARROW_LEFT, KEY_S, KEY_D}), GRIPPER_OPENS)
    assert command.as_five_numbers() == (1, 1, -1, -1, 1)
    assert command.moves_anything()


def test_keys_that_only_change_the_progress_give_no_command() -> None:
    assert hand_command_from(frozenset({KEY_ENTER}), GRIPPER_STAYS) == HandCommand()


def test_the_direction_of_the_gripper_alone_moves_something() -> None:
    assert hand_command_from(frozenset(), GRIPPER_CLOSES).moves_anything()


def test_the_gripper_switch_opens_first_and_then_alternates() -> None:
    switch = GripperSwitch()
    assert switch.direction == GRIPPER_STAYS
    switch.press()
    assert switch.direction == GRIPPER_OPENS
    switch.press()
    assert switch.direction == GRIPPER_CLOSES
    switch.press()
    assert switch.direction == GRIPPER_OPENS
    switch.forget()
    assert switch.direction == GRIPPER_STAYS
