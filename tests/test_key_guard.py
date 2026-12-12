import threading
import time

import jetson_launch

SECONDS_TO_WAIT_FOR_A_THREAD = 5.0


def guard_with_a_list_of_keys_passed_on(episodes_wanted: int) -> tuple[jetson_launch.KeyGuard, list[str]]:
    keys_passed_on: list[str] = []

    def control_of_lerobot(control: str, events: dict) -> None:
        keys_passed_on.append(control)

    def save_episode_of_lerobot(dataset: object) -> str:
        return "saved"

    def clear_episode_buffer_of_lerobot(dataset: object) -> str:
        return "cleared"

    guard = jetson_launch.KeyGuard(
        episodes_wanted, control_of_lerobot, save_episode_of_lerobot, clear_episode_buffer_of_lerobot
    )
    return guard, keys_passed_on


def let_two_seconds_of_the_episode_pass(guard: jetson_launch.KeyGuard) -> None:
    guard.episode_started_at = time.monotonic() - 3.0


def wait_until_the_guard_waits(guard: jetson_launch.KeyGuard) -> None:
    deadline = time.monotonic() + SECONDS_TO_WAIT_FOR_A_THREAD
    while guard.phase != "waiting" and time.monotonic() < deadline:
        time.sleep(0.01)
    assert guard.phase == "waiting"


def test_a_key_pressed_while_an_episode_is_being_saved_is_not_passed_on() -> None:
    guard, keys_passed_on = guard_with_a_list_of_keys_passed_on(episodes_wanted=2)
    guard.phase = "saving"
    guard.control("right", {})
    guard.control("left", {})
    assert keys_passed_on == []


def test_the_end_key_does_nothing_in_the_first_two_seconds_of_an_episode() -> None:
    guard, keys_passed_on = guard_with_a_list_of_keys_passed_on(episodes_wanted=2)
    guard.control("right", {})
    assert keys_passed_on == []
    let_two_seconds_of_the_episode_pass(guard)
    guard.control("right", {})
    assert keys_passed_on == ["right"]


def test_after_saving_the_next_episode_waits_for_the_start_key() -> None:
    guard, keys_passed_on = guard_with_a_list_of_keys_passed_on(episodes_wanted=2)
    saving = threading.Thread(target=guard.save_episode, args=(object(),), daemon=True)
    saving.start()
    wait_until_the_guard_waits(guard)
    guard.control("left", {})
    assert saving.is_alive()
    guard.control("right", {})
    saving.join(SECONDS_TO_WAIT_FOR_A_THREAD)
    assert not saving.is_alive()
    assert guard.phase == "recording"
    assert guard.episodes_saved == 1
    assert keys_passed_on == []


def test_the_last_episode_does_not_wait_for_a_key() -> None:
    guard, _ = guard_with_a_list_of_keys_passed_on(episodes_wanted=1)
    assert guard.save_episode(object()) == "saved"
    assert guard.phase == "recording"


def test_the_stop_key_ends_the_waiting_and_is_passed_on() -> None:
    guard, keys_passed_on = guard_with_a_list_of_keys_passed_on(episodes_wanted=3)
    discarding = threading.Thread(target=guard.clear_episode_buffer, args=(object(),), daemon=True)
    discarding.start()
    wait_until_the_guard_waits(guard)
    guard.control("esc", {})
    discarding.join(SECONDS_TO_WAIT_FOR_A_THREAD)
    assert not discarding.is_alive()
    assert keys_passed_on == ["esc"]
    assert guard.stop_was_asked
