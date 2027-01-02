"""시범의 기록에서 장면의 값(관절 각도의 보정값, 집게 턱의 마찰, 블록과 상자의 위치)을 추정한다.

추정에 쓰지 않은 시범으로 결과를 검증한다.

실제 팔에서는 49번 모두 블록을 쥔 채로 상자 위까지 가서 놓았다(집게의 각도가 놓을 때까지 4도 넘게 벌어져 있다).
따라서 장면을 맞게 추정했다면, 같은 명령을 시뮬레이션에서 재생했을 때도 블록이 상자에 들어가야 한다.
시범을 하나씩 번갈아 두 묶음으로 나눠, 25개로 값을 추정하고 나머지 24개로 한 번 검증한다.

1. 어깨 관절에 더할 각도, 집게 턱의 마찰, 블록의 위치: 재생에서 블록을 들어 올린 시범이 가장 많은 값을 고른다.
2. 상자의 위치: 재생에서 블록이 상자에 들어간 시범이 가장 많은 값을 고른다.

값을 추정한 뒤에는 보정값을 하나씩 더해 가며 시범 49개를 모두 재생해서, 각 값이 성공 횟수를 얼마나 바꾸는지도 측정한다.

성공한 시범의 수는 시범 하나 차이로도 달라진다.
그래서 값 하나의 성공 횟수가 아니라, 격자에서 바로 옆에 있는 값들까지 합친 평균이 가장 높은 값을 고른다.
격자의 가장자리에 있는 값은 고르지 않는다. 가장자리의 칸은 옆 칸이 한쪽에만 있어서 평균이 한쪽으로 치우친다.

    python estimate_scene_from_joint_records.py --motors <모터 값 json> --output <결과 폴더>
"""

import argparse
import csv
import itertools
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy
from demonstration_replay import (
    BlockPose,
    DemonstrationReplayer,
    SceneFromJointRecords,
    load_real_arm_demonstrations,
)
from joint_records_of_the_follower import halves_of
from motors_of_the_so101 import MOTORS_OF_THE_ROBOT_FILE, load_the_motors

SCENE_FILE_NAME = "scene_of_the_records.json"
SEARCH_CSV_NAME = "search_of_the_scene.csv"
REPLAY_CSV_NAME = "replays_of_the_demonstrations.csv"
PARAMETER_EFFECT_CSV_NAME = "what_each_value_does.csv"

# 팔꿈치를 끝까지 접으면 실제 팔꿈치는 93.1도에서 멈추고, 로봇 파일의 한계는 96.8도다.
ELBOW_OFFSET_DEG = 3.7
SHOULDER_LIFT_OFFSET_CANDIDATES_DEG = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0)
JAW_FRICTION_CANDIDATES = (0.5, 1.0, 1.5, 2.0, 2.5)
BLOCK_AHEAD_CANDIDATES_M = (-0.010, -0.005, 0.0, 0.005, 0.010)
BOX_FORWARD_OFFSET_CANDIDATES_M = (-0.02, 0.0, 0.02, 0.04, 0.06)
BOX_LEFT_OFFSET_CANDIDATES_M = (-0.02, 0.0, 0.02, 0.04, 0.06, 0.08)

# 값을 추정하기 전에 정한 합격 기준: 검증용 시범의 80% 이상이 재생에서도 성공해야 한다.
MIN_REPLAY_SUCCESS_RATE = 0.80
UNCORRECTED_SCENE = SceneFromJointRecords(0.0, 0.0, 1.0, 0.0, (0.0, 0.0))
PERCENT = 100.0


def find_best_interior_cell(counts: numpy.ndarray) -> tuple[int, ...]:
    """가장자리가 아닌 칸 가운데, 모든 방향으로 바로 옆에 있는 칸들까지 합친 평균이 가장 높은 칸."""
    best_index = tuple(1 for _ in counts.shape)
    best_mean = -1.0
    for index in numpy.ndindex(counts.shape):
        is_interior = all(0 < position < size - 1 for position, size in zip(index, counts.shape, strict=True))
        if not is_interior:
            continue
        neighborhood = tuple(slice(position - 1, position + 2) for position in index)
        neighborhood_mean = float(counts[neighborhood].mean())
        if neighborhood_mean > best_mean:
            best_mean = neighborhood_mean
            best_index = index
    return best_index


def search_grasp_parameters(
    replayer: DemonstrationReplayer, search_rows: list[dict[str, object]]
) -> SceneFromJointRecords:
    """재생에서 블록을 들어 올린 시범이 가장 많은 값을 찾는다.

    이 단계에서 상자의 위치는 블록을 놓은 순간들의 손 위치 평균을 그대로 쓴다.
    """
    grid_shape = (len(SHOULDER_LIFT_OFFSET_CANDIDATES_DEG), len(JAW_FRICTION_CANDIDATES), len(BLOCK_AHEAD_CANDIDATES_M))
    lifted_counts = numpy.zeros(grid_shape)
    for grid_index in numpy.ndindex(grid_shape):
        scene = SceneFromJointRecords(
            shoulder_lift_offset_deg=SHOULDER_LIFT_OFFSET_CANDIDATES_DEG[grid_index[0]],
            elbow_offset_deg=ELBOW_OFFSET_DEG,
            jaw_friction=JAW_FRICTION_CANDIDATES[grid_index[1]],
            block_ahead_of_hand_m=BLOCK_AHEAD_CANDIDATES_M[grid_index[2]],
            box_offset_from_releases_m=(0.0, 0.0),
        )
        replay_result = replayer.replay(scene)
        lifted_counts[grid_index] = replay_result.was_lifted().sum()
        search_rows.append(make_search_row("grasp", scene, replay_result.was_lifted(), replay_result.has_succeeded()))
    lift_index, friction_index, ahead_index = find_best_interior_cell(lifted_counts)
    return SceneFromJointRecords(
        shoulder_lift_offset_deg=SHOULDER_LIFT_OFFSET_CANDIDATES_DEG[lift_index],
        elbow_offset_deg=ELBOW_OFFSET_DEG,
        jaw_friction=JAW_FRICTION_CANDIDATES[friction_index],
        block_ahead_of_hand_m=BLOCK_AHEAD_CANDIDATES_M[ahead_index],
        box_offset_from_releases_m=(0.0, 0.0),
    )


def search_box_offset(
    replayer: DemonstrationReplayer, scene: SceneFromJointRecords, search_rows: list[dict[str, object]]
) -> SceneFromJointRecords:
    """재생에서 블록이 상자에 들어간 시범이 가장 많은 상자의 위치를 찾는다."""
    success_counts = numpy.zeros((len(BOX_FORWARD_OFFSET_CANDIDATES_M), len(BOX_LEFT_OFFSET_CANDIDATES_M)))
    for grid_index in numpy.ndindex(success_counts.shape):
        box_offset_m = (BOX_FORWARD_OFFSET_CANDIDATES_M[grid_index[0]], BOX_LEFT_OFFSET_CANDIDATES_M[grid_index[1]])
        shifted_scene = replace(scene, box_offset_from_releases_m=box_offset_m)
        replay_result = replayer.replay(shifted_scene)
        success_counts[grid_index] = replay_result.has_succeeded().sum()
        search_rows.append(
            make_search_row("box", shifted_scene, replay_result.was_lifted(), replay_result.has_succeeded())
        )
    forward_index, left_index = find_best_interior_cell(success_counts)
    box_offset_m = (BOX_FORWARD_OFFSET_CANDIDATES_M[forward_index], BOX_LEFT_OFFSET_CANDIDATES_M[left_index])
    return replace(scene, box_offset_from_releases_m=box_offset_m)


def make_search_row(
    stage: str, scene: SceneFromJointRecords, was_lifted: numpy.ndarray, has_succeeded: numpy.ndarray
) -> dict[str, object]:
    forward_m, left_m = scene.box_offset_from_releases_m
    return {
        "stage": stage,
        "shoulder_lift_offset_deg": scene.shoulder_lift_offset_deg,
        "jaw_friction": scene.jaw_friction,
        "block_ahead_of_hand_m": scene.block_ahead_of_hand_m,
        "box_forward_offset_m": forward_m,
        "box_left_offset_m": left_m,
        "lifted_count": int(was_lifted.sum()),
        "success_count": int(has_succeeded.sum()),
        "demonstration_count": len(was_lifted),
    }


def save_csv(rows: list[dict[str, object]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def compute_mean_positions(block_poses: list[BlockPose], episode_indices: list[int]) -> dict[int, tuple[float, float]]:
    """블록 위치 1~5번마다, 그 위치에서 기록한 시범들의 블록 위치 평균.

    시범은 1번 위치부터 차례로 돌아가며 기록했고, 10번 시범이 1번 위치다.
    """
    groups: dict[int, list[tuple[float, float]]] = {}
    for block_pose, episode_index in zip(block_poses, episode_indices, strict=True):
        groups.setdefault(episode_index % 5 + 1, []).append((block_pose.forward_m, block_pose.left_m))
    means = {}
    for position_number, members in sorted(groups.items()):
        forward_m, left_m = numpy.mean(members, axis=0)
        means[position_number] = (round(float(forward_m), 4), round(float(left_m), 4))
    return means


def make_replay_rows(
    replayer: DemonstrationReplayer, scene: SceneFromJointRecords, scene_name: str
) -> list[dict[str, object]]:
    replay_result = replayer.replay(scene)
    was_lifted, has_succeeded = replay_result.was_lifted(), replay_result.has_succeeded()
    rows = []
    for index, block_pose in enumerate(replayer.get_block_poses(scene)):
        rows.append(
            {
                "scene": scene_name,
                "episode_index": replayer.records[index].number_of_the_episode,
                "forward_m": round(block_pose.forward_m, 4),
                "left_m": round(block_pose.left_m, 4),
                "yaw_deg": round(float(numpy.rad2deg(block_pose.yaw_rad)), 1),
                "is_lifted": bool(was_lifted[index]),
                "is_in_box": bool(has_succeeded[index]),
            }
        )
    return rows


def build_incremental_scenes(scene: SceneFromJointRecords) -> list[tuple[str, SceneFromJointRecords]]:
    """아무것도 보정하지 않은 장면에서 시작해, 추정한 값을 하나씩 더해 간 장면들."""
    with_joint_offsets = replace(
        UNCORRECTED_SCENE,
        shoulder_lift_offset_deg=scene.shoulder_lift_offset_deg,
        elbow_offset_deg=scene.elbow_offset_deg,
    )
    with_friction = replace(with_joint_offsets, jaw_friction=scene.jaw_friction)
    with_block_offset = replace(with_friction, block_ahead_of_hand_m=scene.block_ahead_of_hand_m)
    return [
        ("nothing", UNCORRECTED_SCENE),
        ("angles", with_joint_offsets),
        ("angles and friction", with_friction),
        ("angles, friction and block", with_block_offset),
        ("everything", scene),
    ]


def measure_parameter_effects(
    full_replayer: DemonstrationReplayer, scene: SceneFromJointRecords, thread_count: int | None
) -> list[dict[str, object]]:
    """추정한 값을 하나씩 더했을 때마다 재생이 성공한 횟수.

    마지막 줄은 모터 값만 로봇 파일의 값으로 되돌린 경우다.
    """
    rows = []
    for parameter_name, partial_scene in build_incremental_scenes(scene):
        rows.append(
            {
                "corrected_parameters": parameter_name,
                "motors": "found in the records",
                **count_replay_outcomes(full_replayer, partial_scene),
            }
        )
    robot_file_replayer = DemonstrationReplayer(full_replayer.records, MOTORS_OF_THE_ROBOT_FILE, thread_count)
    rows.append(
        {
            "corrected_parameters": "everything",
            "motors": "robot file",
            **count_replay_outcomes(robot_file_replayer, scene),
        }
    )
    return rows


def count_replay_outcomes(replayer: DemonstrationReplayer, scene: SceneFromJointRecords) -> dict[str, int]:
    replay_result = replayer.replay(scene)
    return {
        "lifted_count": int(replay_result.was_lifted().sum()),
        "success_count": int(replay_result.has_succeeded().sum()),
        "demonstration_count": len(replayer.records),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="시범의 기록에서 장면의 값을 추정한다.")
    parser.add_argument("--motors", type=Path, required=True, help="실제 팔의 기록에서 찾은 모터 값의 json 파일")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=None)
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)

    motors = load_the_motors(arguments.motors)
    records = load_real_arm_demonstrations()
    search_records, validation_records = halves_of(records)
    search_replayer = DemonstrationReplayer(search_records, motors, arguments.threads)
    search_rows: list[dict[str, object]] = []
    scene = search_box_offset(search_replayer, search_grasp_parameters(search_replayer, search_rows), search_rows)
    save_csv(search_rows, arguments.output / SEARCH_CSV_NAME)

    validation_replayer = DemonstrationReplayer(validation_records, motors, arguments.threads)
    search_success_rate = float(search_replayer.replay(scene).has_succeeded().mean())
    validation_success_rate = float(validation_replayer.replay(scene).has_succeeded().mean())
    full_replayer = DemonstrationReplayer(records, motors, arguments.threads)
    replay_rows = list(
        itertools.chain(
            make_replay_rows(full_replayer, UNCORRECTED_SCENE, "without any correction"),
            make_replay_rows(full_replayer, scene, "found"),
        )
    )
    save_csv(replay_rows, arguments.output / REPLAY_CSV_NAME)
    parameter_rows = measure_parameter_effects(full_replayer, scene, arguments.threads)
    save_csv(parameter_rows, arguments.output / PARAMETER_EFFECT_CSV_NAME)
    episode_indices = [record.number_of_the_episode for record in records]
    block_poses = full_replayer.get_block_poses(scene)
    contents = {
        "scene": asdict(scene),
        "box_center_m": [round(value, 4) for value in full_replayer.get_box_center(scene)],
        "block_positions_m": compute_mean_positions(block_poses, episode_indices),
        "facts": {
            "search_success_rate": round(search_success_rate, 4),
            "validation_success_rate": round(validation_success_rate, 4),
            "min_success_rate": MIN_REPLAY_SUCCESS_RATE,
            "uncorrected_grasp_height_m": round(
                float(full_replayer.compute_grasp_heights_m(UNCORRECTED_SCENE).mean()), 4
            ),
            "grasp_height_m": round(float(full_replayer.compute_grasp_heights_m(scene).mean()), 4),
        },
    }
    scene_path = arguments.output / SCENE_FILE_NAME
    scene_path.write_text(json.dumps(contents, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    verdict = "통과"
    if validation_success_rate < MIN_REPLAY_SUCCESS_RATE:
        verdict = "기준에 못 미침"
    print(f"추정한 장면: {scene}")
    print(f"  추정에 쓴 시범 {len(search_records)}개 가운데 재생이 성공한 비율 {search_success_rate * PERCENT:.0f}%")
    print(
        f"  검증용 시범 {len(validation_records)}개 가운데 재생이 성공한 비율 {validation_success_rate * PERCENT:.0f}%"
        f"(기준 {MIN_REPLAY_SUCCESS_RATE * PERCENT:.0f}% 이상) | {verdict}"
    )
    for row in parameter_rows:
        print(
            f"  보정한 값 {row['corrected_parameters']}, 모터 {row['motors']}: {row['demonstration_count']}개 가운데 "
            f"블록을 들어 올린 시범 {row['lifted_count']}개, 상자에 넣은 시범 {row['success_count']}개"
        )
    print(f"[장면] 저장: {scene_path}")


if __name__ == "__main__":
    main()
