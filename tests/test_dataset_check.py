import dataset_check

FPS = 30.0
VALUE_NAMES = ["shoulder_pan.pos", "shoulder_lift.pos", "gripper.pos"]


def episode_with_states(states: list[list[float]]) -> dict:
    frame_count = len(states)
    return {
        "length_in_record": frame_count,
        "frame_numbers": list(range(frame_count)),
        "timestamps": [frame_number / FPS for frame_number in range(frame_count)],
        "states": states,
        "actions": states,
    }


def states_of_a_pick_and_place() -> list[list[float]]:
    return [[float(step), 2.0 * step, min(40.0, 4.0 * step)] for step in range(30)]


def test_an_episode_that_moves_and_grips_has_no_problem() -> None:
    assert dataset_check.problems_of_episode(episode_with_states(states_of_a_pick_and_place()), FPS, VALUE_NAMES) == []


def test_an_episode_without_motion_is_reported() -> None:
    episode = episode_with_states([[10.0, 20.0, 1.0]] * 30)
    assert dataset_check.problems_of_episode(episode, FPS, VALUE_NAMES) == ["arm_did_not_move", "gripper_did_not_move"]


def test_an_arm_that_moves_without_gripping_is_reported() -> None:
    episode = episode_with_states([[float(step), 2.0 * step, 1.0] for step in range(30)])
    assert dataset_check.problems_of_episode(episode, FPS, VALUE_NAMES) == ["gripper_did_not_move"]


def test_a_missing_frame_and_a_shifted_timestamp_are_reported() -> None:
    episode = episode_with_states(states_of_a_pick_and_place())
    episode["frame_numbers"][10] = 11
    episode["timestamps"][20] += 0.01
    problems = dataset_check.problems_of_episode(episode, FPS, VALUE_NAMES)
    assert "frame_numbers_are_not_0_to_n_minus_1" in problems
    assert "timestamp_off_by_0.0100_s" in problems


def test_nan_in_the_states_is_reported() -> None:
    states = states_of_a_pick_and_place()
    states[5] = [float("nan"), 0.0, 0.0]
    assert "nan_in_states" in dataset_check.problems_of_episode(episode_with_states(states), FPS, VALUE_NAMES)


def test_seconds_standing_still_at_the_ends() -> None:
    states = [[0.0, 0.0, 0.0]] * 30 + [[float(step), 0.0, 0.0] for step in range(2, 32)] + [[40.0, 0.0, 0.0]] * 60
    still_at_start, still_at_end = dataset_check.seconds_standing_still_at_the_ends(states, FPS)
    assert still_at_start == 1.0
    assert still_at_end == 2.0


def record_of_episode(episode_index: int, length: int, start: float, end: float) -> dict:
    return {
        "episode_index": episode_index,
        "length": length,
        "videos/observation.images.top/chunk_index": 0,
        "videos/observation.images.top/file_index": 0,
        "videos/observation.images.top/from_timestamp": start,
        "videos/observation.images.top/to_timestamp": end,
    }


def test_video_spans_that_follow_each_other_have_no_problem() -> None:
    records = [record_of_episode(0, 30, 0.0, 1.0), record_of_episode(1, 60, 1.0, 3.0)]
    assert dataset_check.problems_of_video_spans(records, "observation.images.top", FPS) == []
    assert dataset_check.frames_needed_in_each_video_file(records, "observation.images.top") == {(0, 0): 90}


def test_a_video_span_of_the_wrong_length_and_a_gap_are_reported() -> None:
    records = [record_of_episode(0, 30, 0.0, 1.5), record_of_episode(1, 60, 2.0, 4.0)]
    problems = dataset_check.problems_of_video_spans(records, "observation.images.top", FPS)
    assert problems == [
        "episode_0_span_1.500_s_but_frames_need_1.000_s",
        "episode_1_does_not_start_where_the_last_one_ended",
    ]
