"""시범을 재생해서, 기록에서 추정한 장면과 사진에서 측정한 장면을 비교한다.

실제 팔에서는 49번 모두 블록을 상자에 넣었다. 장면이 실제 책상과 같을수록, 같은 명령을 시뮬레이션에서 재생했을 때
더 많이 성공한다. 합격 기준은 기록에서 장면을 추정할 때 정한 것과 같다: 검증용 시범 24개의 80% 이상이 성공해야 한다.

사진에서 측정한 장면은 재생의 성공 여부를 한 번도 보지 않고 정했다. 그래서 시범 49개가 모두 검증용이다.
기록에서 추정한 장면과 비교하려고
같은 24개의 성공 횟수도 따로 적는다.

실행: python compare_demonstration_replay_on_two_scenes.py --motors <모터 json> --scene-from-records <장면 json>
      --scene-from-images <scene_of_the_pictures.json> --output <결과 폴더>
"""

import argparse
import csv
from pathlib import Path

import numpy
from demonstration_replay import (
    DemonstrationReplayer,
    DemonstrationScene,
    load_real_arm_demonstrations,
)
from joint_records_of_the_follower import halves_of
from motors_of_the_so101 import load_the_motors
from real_table_environment import load_scene

RESULT_CSV_NAME = "replays_on_two_desks.csv"
MIN_REPLAY_SUCCESS_RATE = 0.80
PERCENT = 100.0
CENTIMETERS_PER_METER = 100.0


def make_scene_replay_rows(
    scene_name: str, scene: DemonstrationScene, replayer: DemonstrationReplayer, validation_episodes: set[int]
) -> list[dict[str, object]]:
    replay_result = replayer.replay(scene)
    was_lifted, has_succeeded = replay_result.was_lifted(), replay_result.has_succeeded()
    grasp_heights_m = replayer.compute_grasp_heights_m(scene)
    rows = []
    for index, block_pose in enumerate(replayer.get_block_poses(scene)):
        episode_index = replayer.records[index].number_of_the_episode
        rows.append(
            {
                "scene": scene_name,
                "episode_index": episode_index,
                "is_validation": episode_index in validation_episodes,
                "forward_m": round(block_pose.forward_m, 4),
                "left_m": round(block_pose.left_m, 4),
                "yaw_deg": round(float(numpy.rad2deg(block_pose.yaw_rad)), 1),
                "grasp_height_cm": round(grasp_heights_m[index] * CENTIMETERS_PER_METER, 2),
                "is_lifted": bool(was_lifted[index]),
                "is_in_box": bool(has_succeeded[index]),
            }
        )
    return rows


def compute_replay_success_rate(rows: list[dict[str, object]]) -> float:
    return sum(bool(row["is_in_box"]) for row in rows) / len(rows)


def print_replay_summary(scene_name: str, rows: list[dict[str, object]]) -> None:
    validation_rows = [row for row in rows if row["is_validation"]]
    failed_episodes = [row["episode_index"] for row in rows if not row["is_in_box"]]
    verdict = "기준에 못 미침"
    if compute_replay_success_rate(validation_rows) >= MIN_REPLAY_SUCCESS_RATE:
        verdict = "통과"
    print(
        f"  {scene_name}: 49개 가운데 {round(compute_replay_success_rate(rows) * len(rows))}개 성공, "
        f"검증용 24개 가운데 "
        f"{round(compute_replay_success_rate(validation_rows) * len(validation_rows))}개 성공"
        f"({compute_replay_success_rate(validation_rows) * PERCENT:.0f}%. "
        f"기준 {MIN_REPLAY_SUCCESS_RATE * PERCENT:.0f}% 이상) | {verdict} | 재생이 실패한 시범 {failed_episodes}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="기록에서 추정한 장면과 사진에서 측정한 장면에서 시범을 재생한다.")
    parser.add_argument("--motors", type=Path, required=True)
    parser.add_argument("--scene-from-records", type=Path, required=True)
    parser.add_argument("--scene-from-images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=None)
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)

    records = load_real_arm_demonstrations()
    _, validation_records = halves_of(records)
    validation_episodes = {record.number_of_the_episode for record in validation_records}
    replayer = DemonstrationReplayer(records, load_the_motors(arguments.motors), arguments.threads)
    rows = []
    for scene_name, scene_path in (
        ("records", arguments.scene_from_records),
        ("pictures", arguments.scene_from_images),
    ):
        scene_rows = make_scene_replay_rows(scene_name, load_scene(scene_path), replayer, validation_episodes)
        print_replay_summary(scene_name, scene_rows)
        rows.extend(scene_rows)
    with (arguments.output / RESULT_CSV_NAME).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"[저장] {arguments.output / RESULT_CSV_NAME}")


if __name__ == "__main__":
    main()
