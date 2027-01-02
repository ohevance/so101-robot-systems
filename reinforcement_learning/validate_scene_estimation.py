"""이미지로 값을 추정하는 방법이 맞는지, 정답을 아는 이미지로 확인한다.

실제 이미지에서 추정한 장면을 정답으로 삼고, 같은 시점들의 이미지를 시뮬레이션으로 그린다. 그 이미지들에 같은 방법을
처음부터 적용해서, 추정한 값과 정답의 차이를 측정한다. 추정하는 코드에는 정답을 주지 않는다.

기준(측정하기 전에 정함): 영점의 오차가 1도 이하, 블록 위치의 오차(중앙값)가 3mm 이하.

실행: python validate_scene_estimation.py --scene <scene_of_the_pictures.json>
      --moments <misfits_of_the_pictures.csv> --output <결과 폴더>
"""

import argparse
import csv
from pathlib import Path

import numpy
from arm_silhouette import ArmSilhouette
from cuboid_outline import ObjectPose
from estimate_camera_and_joint_zeros import estimate_scene, read_real_arm_records
from scene_in_the_pictures import ZERO_NAMES, DeskScene, SceneEstimator, load_the_scene
from synthetic_images import SyntheticImageRenderer

TABLE_NAME = "search_with_known_answers.csv"
ESTIMATION_GROUP_NAME = "to find"
MAX_ZERO_ERROR_DEG = 1.0
MAX_BLOCK_POSITION_ERROR_MM = 3.0
MILLIMETERS_PER_METER = 1000.0


def read_image_keys(path: Path) -> list[tuple[int, int]]:
    """실제 이미지로 값을 추정할 때 쓴 이미지들의 (에피소드, 스텝)."""
    with path.open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    return [(int(row["episode"]), int(row["step"])) for row in rows if row["group"] == ESTIMATION_GROUP_NAME]


def compute_distance_mm(first_pose: ObjectPose, second_pose: ObjectPose) -> float:
    return (
        float(numpy.hypot(first_pose.forward_m - second_pose.forward_m, first_pose.left_m - second_pose.left_m))
        * MILLIMETERS_PER_METER
    )


def compute_angle_difference_deg(first_angle_rad: float, second_angle_rad: float) -> float:
    """두 각도의 차이. 한 바퀴를 넘는 차이는 한 바퀴를 뺀 값으로 바꾼다."""
    return abs(float(numpy.rad2deg(numpy.angle(numpy.exp(1j * (first_angle_rad - second_angle_rad))))))


def compare_scenes(true_scene: DeskScene, estimated_scene: DeskScene) -> list[dict[str, object]]:
    """값마다 정답, 추정한 값, 차이를 구한다. 블록은 전체의 중앙값을 기록한다."""
    rows = []
    for joint_name, true_value, estimated_value in zip(
        ZERO_NAMES, true_scene.zeros, estimated_scene.zeros, strict=True
    ):
        difference = compute_angle_difference_deg(true_value, estimated_value)
        rows.append(
            make_row(
                f"zero of {joint_name} (degrees)", numpy.rad2deg(true_value), numpy.rad2deg(estimated_value), difference
            )
        )
    distance_mm = (
        float(numpy.linalg.norm(true_scene.camera.compute_position() - estimated_scene.camera.compute_position()))
        * MILLIMETERS_PER_METER
    )
    rows.append(make_row("place of the camera (mm)", 0.0, distance_mm, distance_mm))
    cosine = float(true_scene.camera.compute_viewing_direction() @ estimated_scene.camera.compute_viewing_direction())
    direction_difference_deg = float(numpy.rad2deg(numpy.arccos(numpy.clip(cosine, -1.0, 1.0))))
    rows.append(make_row("direction of the camera (degrees)", 0.0, direction_difference_deg, direction_difference_deg))
    true_value, estimated_value = true_scene.camera.focal_length_px, estimated_scene.camera.focal_length_px
    rows.append(make_row("focal length (pixels)", true_value, estimated_value, abs(true_value - estimated_value)))
    true_value, estimated_value = true_scene.delay_steps, estimated_scene.delay_steps
    rows.append(make_row("delay (steps)", true_value, estimated_value, abs(true_value - estimated_value)))
    distance_mm = compute_distance_mm(true_scene.box_pose, estimated_scene.box_pose)
    rows.append(make_row("place of the box (mm)", 0.0, distance_mm, distance_mm))
    distances, angle_differences_deg = [], []
    for episode, block_pose in estimated_scene.block_poses.items():
        distances.append(compute_distance_mm(true_scene.block_poses[episode], block_pose))
        angle_differences_deg.append(
            compute_angle_difference_deg(true_scene.block_poses[episode].yaw_rad, block_pose.yaw_rad)
        )
    rows.append(make_row("places of the blocks, median (mm)", 0.0, *([float(numpy.median(distances))] * 2)))
    rows.append(make_row("places of the blocks, largest (mm)", 0.0, *([max(distances)] * 2)))
    rows.append(
        make_row("turns of the blocks, median (degrees)", 0.0, *([float(numpy.median(angle_differences_deg))] * 2))
    )
    return rows


def make_row(value_name: str, true_value: float, estimated_value: float, difference: float) -> dict[str, object]:
    return {
        "quantity": value_name,
        "true_value": round(float(true_value), 3),
        "estimated_value": round(float(estimated_value), 3),
        "difference": round(float(difference), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="정답을 아는 이미지로, 값을 추정하는 방법을 확인한다.")
    parser.add_argument("--scene", type=Path, required=True, help="정답으로 삼을 장면(scene_of_the_pictures.json)")
    parser.add_argument("--moments", type=Path, required=True, help="이미지를 그릴 시점들(misfits_of_the_pictures.csv)")
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)

    records = read_real_arm_records()
    true_scene = load_the_scene(arguments.scene)
    image_renderer = SyntheticImageRenderer(true_scene, records)
    images = [image_renderer.render_image(episode, step) for episode, step in read_image_keys(arguments.moments)]
    image_renderer.close()
    print(f"정답을 아는 이미지 {len(images)}장을 그렸습니다. 같은 방법으로 처음부터 추정합니다.", flush=True)
    estimated_scene = estimate_scene(SceneEstimator(ArmSilhouette(), records), images)

    rows = compare_scenes(true_scene, estimated_scene)
    with (arguments.output / TABLE_NAME).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(f"  {row['quantity']}: 정답 {row['true_value']}, 추정 {row['estimated_value']}, 차이 {row['difference']}")
    # shoulder_pan의 영점은 추정하지 않으므로 뺀다.
    max_zero_error_deg = max(row["difference"] for row in rows[1 : len(ZERO_NAMES)])
    block_error_mm = next(row["difference"] for row in rows if row["quantity"] == "places of the blocks, median (mm)")
    print(f"[판정] 영점의 최대 오차 {max_zero_error_deg}도(기준 {MAX_ZERO_ERROR_DEG}도 이하)")
    print(f"       블록 위치의 오차 {block_error_mm}mm(기준 {MAX_BLOCK_POSITION_ERROR_MM}mm 이하)")


if __name__ == "__main__":
    main()
