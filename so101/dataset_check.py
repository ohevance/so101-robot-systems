"""Checks a LeRobot dataset (format v3.0) right after recording. Reads only; prints lines that start with RESULT.

What it looks at:
  - the counts in meta/info.json against the episode records and the frame rows,
  - every episode: number of rows, frame numbers 0..n-1, timestamps at steps of 1/fps, no NaN,
    whether the arm moved at all, whether the gripper was used, how long the arm stood still at the start and
    at the end (a long still end teaches a policy to wait),
  - every camera: the time span of each episode inside the video file, and the number of frames in each video
    file against the frames the episodes need.

LeRobot writes the timestamp of a frame as frame number / fps, not as the time on a clock. A control loop that ran
too slowly therefore does not show in these files; it shows in the "Cadence" lines LeRobot printed while recording.

Runs inside the LeRobot container (pandas with pyarrow, and av). The checks themselves are plain functions on
lists, so they can be tried without those packages.
"""

from __future__ import annotations

import glob
import json
import math
import os
import sys
from collections.abc import Iterable

TIMESTAMP_TOLERANCE_SECONDS = 0.001
DEGREES_OF_TRAVEL_THAT_COUNT_AS_MOVING = 5.0
NAME_OF_THE_GRIPPER_VALUE = "gripper.pos"
GRIPPER_RANGE_THAT_COUNTS_AS_USED = 10.0  # the gripper value runs from 0 (closed) to 100 (open)
CHANGE_THAT_COUNTS_AS_MOTION = 1.0  # a value that stays within this of where it started (or ended) is standing still
EXIT_CODE_WHEN_PROBLEMS_WERE_FOUND = 1
BYTES_PER_MEGABYTE = 2**20
SECONDS_PER_MINUTE = 60


def result(text: str) -> None:
    print(f"RESULT {text}", flush=True)


def rows_hold_a_nan(rows: list[list[float]]) -> bool:
    for row in rows:
        for value in row:
            if math.isnan(value):
                return True
    return False


def rows_of_floats(rows: Iterable[Iterable[float]]) -> list[list[float]]:
    """Copies a column whose cells are arrays of numbers into plain lists of floats."""
    plain_rows = []
    for row in rows:
        plain_rows.append([float(value) for value in row])
    return plain_rows


def problems_of_episode(episode: dict, fps: float, value_names: list[str]) -> list[str]:
    """Problems of one episode. episode: length_in_record, frame_numbers, timestamps, states, actions."""
    problems = []
    row_count = len(episode["frame_numbers"])
    if row_count != episode["length_in_record"]:
        problems.append(f"rows_{row_count}_but_record_says_{episode['length_in_record']}")
    if episode["frame_numbers"] != list(range(row_count)):
        problems.append("frame_numbers_are_not_0_to_n_minus_1")
    largest_timestamp_error = max(
        (abs(timestamp - index / fps) for index, timestamp in enumerate(episode["timestamps"])), default=0.0
    )
    if largest_timestamp_error > TIMESTAMP_TOLERANCE_SECONDS:
        problems.append(f"timestamp_off_by_{largest_timestamp_error:.4f}_s")
    for kind in ("states", "actions"):
        if rows_hold_a_nan(episode[kind]):
            problems.append(f"nan_in_{kind}")
    travel = travel_of_each_value(episode["states"])
    arm_travel = [
        amount for name, amount in zip(value_names, travel, strict=False) if name != NAME_OF_THE_GRIPPER_VALUE
    ]
    if len(arm_travel) > 0 and max(arm_travel) < DEGREES_OF_TRAVEL_THAT_COUNT_AS_MOVING:
        problems.append("arm_did_not_move")
    gripper_range = range_of_value(episode["states"], value_names, NAME_OF_THE_GRIPPER_VALUE)
    if gripper_range is not None and gripper_range[1] - gripper_range[0] < GRIPPER_RANGE_THAT_COUNTS_AS_USED:
        problems.append("gripper_did_not_move")
    return problems


def seconds_standing_still_at_the_ends(rows: list[list[float]], fps: float) -> tuple[float, float]:
    """Seconds before the first motion and seconds after the last motion (motion: any value leaves its start or end)."""
    if len(rows) == 0:
        return 0.0, 0.0
    first_row = rows[0]
    last_row = rows[-1]
    rows_still_at_start = len(rows)
    for index, row in enumerate(rows):
        if any(abs(value - start) > CHANGE_THAT_COUNTS_AS_MOTION for value, start in zip(row, first_row, strict=False)):
            rows_still_at_start = index
            break
    rows_still_at_end = len(rows)
    for count_from_the_end, row in enumerate(reversed(rows)):
        if any(abs(value - end) > CHANGE_THAT_COUNTS_AS_MOTION for value, end in zip(row, last_row, strict=False)):
            rows_still_at_end = count_from_the_end
            break
    return rows_still_at_start / fps, rows_still_at_end / fps


def travel_of_each_value(rows: list[list[float]]) -> list[float]:
    """Largest value minus smallest value, for every column."""
    if len(rows) == 0:
        return []
    return [max(column) - min(column) for column in zip(*rows, strict=False)]


def range_of_value(rows: list[list[float]], value_names: list[str], wanted_name: str) -> tuple[float, float] | None:
    if wanted_name not in value_names or len(rows) == 0:
        return None
    column = [row[value_names.index(wanted_name)] for row in rows]
    return min(column), max(column)


def problems_of_video_spans(episode_records: list[dict], video_key: str, fps: float) -> list[str]:
    """Each episode's span inside the video file must be as long as its frames and start where the last one ended."""
    problems = []
    end_of_file: dict[tuple, float] = {}
    for record in episode_records:
        file_key = (record[f"videos/{video_key}/chunk_index"], record[f"videos/{video_key}/file_index"])
        start = record[f"videos/{video_key}/from_timestamp"]
        end = record[f"videos/{video_key}/to_timestamp"]
        expected_seconds = record["length"] / fps
        if abs((end - start) - expected_seconds) > 1.0 / fps:
            problems.append(
                f"episode_{record['episode_index']}_span_{end - start:.3f}_s_but_frames_need_{expected_seconds:.3f}_s"
            )
        if abs(start - end_of_file.get(file_key, 0.0)) > 1.0 / fps:
            problems.append(f"episode_{record['episode_index']}_does_not_start_where_the_last_one_ended")
        end_of_file[file_key] = end
    return problems


def frames_needed_in_each_video_file(episode_records: list[dict], video_key: str) -> dict[tuple, int]:
    needed: dict[tuple, int] = {}
    for record in episode_records:
        file_key = (int(record[f"videos/{video_key}/chunk_index"]), int(record[f"videos/{video_key}/file_index"]))
        needed[file_key] = needed.get(file_key, 0) + int(record["length"])
    return needed


def video_keys_of(info: dict) -> list[str]:
    return [name for name, feature in info.get("features", {}).items() if feature.get("dtype") == "video"]


def load_tables(folder: str) -> tuple[dict, list[dict], dict[int, dict]]:
    """Reads info.json, the episode records and the frame rows. Returns (info, records, rows of each episode)."""
    import pandas  # in the LeRobot container; the checks above do not need it

    with open(os.path.join(folder, "meta", "info.json"), encoding="utf-8") as info_file:
        info = json.load(info_file)
    record_files = sorted(glob.glob(os.path.join(folder, "meta", "episodes", "*", "*.parquet")))
    frame_files = sorted(glob.glob(os.path.join(folder, "data", "*", "*.parquet")))
    if len(record_files) == 0 or len(frame_files) == 0:
        return info, [], {}
    records_table = pandas.concat([pandas.read_parquet(path) for path in record_files], ignore_index=True)
    wanted = [name for name in records_table.columns if not name.startswith("stats/")]
    records = records_table[wanted].sort_values("episode_index").to_dict("records")
    frames_table = pandas.concat([pandas.read_parquet(path) for path in frame_files], ignore_index=True)
    frames_table = frames_table.sort_values("index")
    episodes: dict[int, dict] = {}
    for record in records:
        rows = frames_table[frames_table["episode_index"] == record["episode_index"]]
        episodes[int(record["episode_index"])] = {
            "length_in_record": int(record["length"]),
            "frame_numbers": [int(value) for value in rows["frame_index"]],
            "timestamps": [float(value) for value in rows["timestamp"]],
            "states": rows_of_floats(rows["observation.state"]),
            "actions": rows_of_floats(rows["action"]),
        }
    return info, records, episodes


def frames_and_codec_of_video(path: str) -> tuple[int, str]:
    import av  # in the LeRobot container

    with av.open(path) as container:
        stream = container.streams.video[0]
        frame_count = sum(1 for packet in container.demux(stream) if packet.size > 0)
        return frame_count, stream.codec_context.name


def megabytes_of_folder(folder: str) -> float:
    total_bytes = 0
    for current_folder, _, file_names in os.walk(folder):
        for file_name in file_names:
            total_bytes += os.path.getsize(os.path.join(current_folder, file_name))
    return total_bytes / BYTES_PER_MEGABYTE


def report_the_episodes(episodes: dict[int, dict], fps: float, value_names: list[str]) -> int:
    """Prints one RESULT line for every episode and a summary line. Returns the number of problems found."""
    problem_count = 0
    seconds_of_each_episode = []
    still_end_of_each_episode = []
    for episode_index, episode in sorted(episodes.items()):
        problems = problems_of_episode(episode, fps, value_names)
        problem_count += len(problems)
        travel = " ".join(f"{amount:.0f}" for amount in travel_of_each_value(episode["states"]))
        gripper = range_of_value(episode["states"], value_names, NAME_OF_THE_GRIPPER_VALUE)
        gripper_text = "?"
        if gripper is not None:
            gripper_text = f"{gripper[0]:.0f}..{gripper[1]:.0f}"
        problems_text = "none"
        if len(problems) > 0:
            problems_text = " ".join(problems)
        still_at_start, still_at_end = seconds_standing_still_at_the_ends(episode["states"], fps)
        seconds_of_each_episode.append(len(episode["frame_numbers"]) / fps)
        still_end_of_each_episode.append(still_at_end)
        result(
            f"episode {episode_index} frames {len(episode['frame_numbers'])}"
            f" seconds {len(episode['frame_numbers']) / fps:.1f} still_at_start {still_at_start:.1f}"
            f" still_at_end {still_at_end:.1f} travel_of_each_value {travel}"
            f" gripper {gripper_text} problems {problems_text}"
        )
    if len(seconds_of_each_episode) > 0:
        result(
            f"summary episodes {len(seconds_of_each_episode)} seconds_shortest {min(seconds_of_each_episode):.1f}"
            f" mean {sum(seconds_of_each_episode) / len(seconds_of_each_episode):.1f}"
            f" longest {max(seconds_of_each_episode):.1f}"
            f" minutes_in_all {sum(seconds_of_each_episode) / SECONDS_PER_MINUTE:.1f}"
            f" still_at_end_mean {sum(still_end_of_each_episode) / len(still_end_of_each_episode):.1f}"
            f" still_at_end_longest {max(still_end_of_each_episode):.1f}"
        )
    return problem_count


def report_the_videos_of_one_camera(folder: str, records: list[dict], video_key: str, fps: float) -> int:
    """Prints the RESULT lines of the video files of one camera. Returns the number of problems found."""
    span_problems = problems_of_video_spans(records, video_key, fps)
    problem_count = len(span_problems)
    for problem in span_problems:
        result(f"problem video {video_key} {problem}")
    frames_needed = frames_needed_in_each_video_file(records, video_key)
    for (chunk_index, file_index), needed in sorted(frames_needed.items()):
        relative_path = f"videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
        path = os.path.join(folder, relative_path)
        if not os.path.isfile(path):
            problem_count += 1
            result(f"problem video_file_missing {relative_path}")
            continue
        frame_count, codec = frames_and_codec_of_video(path)
        megabytes = os.path.getsize(path) / BYTES_PER_MEGABYTE
        verdict = "same"
        if frame_count != needed:
            verdict = "DIFFERENT"
            problem_count += 1
        result(
            f"video {video_key} {relative_path} frames {frame_count} needed {needed} {verdict}"
            f" codec {codec} megabytes {megabytes:.1f}"
        )
    return problem_count


def check_folder(folder: str) -> int:
    """Checks one dataset folder, prints the RESULT lines, returns the number of problems."""
    info, records, episodes = load_tables(folder)
    if len(records) == 0:
        result(f"dataset {os.path.basename(folder)} episodes 0 megabytes {megabytes_of_folder(folder):.1f}")
        result("check FAILED no_episode_was_saved problems 1")
        return 1
    fps = float(info["fps"])
    names_in_info = info["features"]["observation.state"].get("names")
    value_names: list[str] = []
    if isinstance(names_in_info, list):
        value_names = names_in_info
    video_keys = video_keys_of(info)
    problem_count = 0
    total_rows = sum(len(episode["frame_numbers"]) for episode in episodes.values())
    result(
        f"dataset {os.path.basename(folder)} version {info.get('codebase_version')} robot {info.get('robot_type')}"
        f" fps {fps:g} episodes {len(records)} frames {total_rows} cameras {','.join(video_keys)}"
        f" megabytes {megabytes_of_folder(folder):.1f}"
    )
    if info.get("total_episodes") != len(records) or info.get("total_frames") != total_rows:
        problem_count += 1
        result(f"problem info_json_says {info.get('total_episodes')} episodes {info.get('total_frames')} frames")
    problem_count += report_the_episodes(episodes, fps, value_names)
    for video_key in video_keys:
        problem_count += report_the_videos_of_one_camera(folder, records, video_key, fps)
    check_verdict = "passed"
    if problem_count > 0:
        check_verdict = "FAILED"
    result(f"check {check_verdict} problems {problem_count}")
    return problem_count


def main() -> None:
    folder = os.environ.get("SO101_DATASET_FOLDER", "")
    if not os.path.isfile(os.path.join(folder, "meta", "info.json")):
        result(f"check FAILED no_dataset_at {folder}")
        sys.exit(EXIT_CODE_WHEN_PROBLEMS_WERE_FOUND)
    problem_count = check_folder(folder)
    if problem_count > 0:
        sys.exit(EXIT_CODE_WHEN_PROBLEMS_WERE_FOUND)
    sys.exit(0)


if __name__ == "__main__":
    main()
