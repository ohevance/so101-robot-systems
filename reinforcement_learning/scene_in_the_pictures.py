"""실제 책상의 이미지 여러 장을 보고, 시뮬레이션의 책상이 이미지와 같아지는 값들을 추정한다(Real2Sim).

추정하는 값
  - 카메라: 초점 거리, 위치, 방향.
  - 관절의 영점: 실제 팔에서 읽은 각도에 얼마를 더하면 로봇 모델의 각도가 되는가. LeRobot의 영점은 사람이 팔을 가운데
    자세로 놓고 정한 것이라서, 로봇 모델의 영점과 몇 도씩 다르다. 팔의 밑동을 돌리는 관절(shoulder_pan)의 영점은
    추정하지 않는다. 밑동과 카메라를 함께 돌리면 이미지가 같아서 이미지로는 정할 수 없다. 그래서 이 관절은 읽은 각도를
    그대로 쓴다.
  - 카메라의 지연: 이미지가 관절 기록보다 몇 스텝 늦게 찍혔는가.
  - 상자와 블록의 위치와 방향.

추정하는 방법(윤곽 맞추기)
  1. 지금의 값으로 팔, 상자, 블록의 윤곽을 계산한다.
  2. 윤곽의 점마다, 이미지에서 그 색이 끝나는 곳까지의 거리를 윤곽의 바깥쪽 방향으로 측정한다.
  3. 그 거리들이 가장 작아지도록 값들을 한꺼번에 고친다(가우스-뉴턴 방법). 전선에 가려져서 크게 벗어난 점은 가중치를
     낮춘다.
  4. 1~3을 반복한다.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy
from arm_silhouette import ArmOutline, ArmSilhouette
from color_segmentation import (
    MAX_BOX_BRIGHTNESS,
    MIN_PURPLE_RATIO,
    MIN_RED_RATIO,
    compute_darkness,
    compute_purple_ratio,
    compute_red_ratio,
    find_edge_distances,
    interpolate_values,
    is_inside_image,
)
from cuboid_outline import (
    BLOCK,
    BOX,
    CuboidOutline,
    CuboidSize,
    ObjectPose,
    compute_cuboid_outline,
    project_cuboid_outline,
)
from joint_records_of_the_follower import JointRecord
from motors_of_the_so101 import NUMBER_OF_MOTORS
from overhead_camera import CAMERA_PARAMETER_COUNT, OverheadCamera

POSE_PARAMETER_COUNT = 3
COLOR_COUNT = 3
FIRST_ESTIMATED_JOINT = 1
ZERO_COUNT = NUMBER_OF_MOTORS - FIRST_ESTIMATED_JOINT
# 벡터에서 값들의 순서: 카메라, 영점 5개, 지연, 색 경계의 치우침 3개, 상자, 블록들.
FIRST_ZERO_INDEX = CAMERA_PARAMETER_COUNT
DELAY_INDEX = FIRST_ZERO_INDEX + ZERO_COUNT
FIRST_EDGE_BIAS_INDEX = DELAY_INDEX + 1
FIRST_BOX_INDEX = FIRST_EDGE_BIAS_INDEX + COLOR_COUNT
FIRST_BLOCK_INDEX = FIRST_BOX_INDEX + POSE_PARAMETER_COUNT
PURPLE_INDEX, RED_INDEX, DARK_INDEX = 0, 1, 2

# 값마다의 대략적인 크기. 이 크기의 1/1,000만큼 바꿔서 기울기를 계산한다.
FOCAL_LENGTH_SCALE_PX = 100.0
ANGLE_SCALE_RAD = 0.1
LENGTH_SCALE_M = 0.05
DELAY_SCALE_STEPS = 1.0
FINITE_DIFFERENCE_RATIO = 1e-3

# 추정하기 전에 미리 정한 범위. 이미지로 정할 수 없는 값에만 영향을 주고, 이미지로 정할 수 있는 값에는 거의 영향을
# 주지 않는다.
PRIOR_ZERO_SPREAD_RAD = float(numpy.deg2rad(5.0))
PRIOR_DELAY_SPREAD_STEPS = 3.0
PRIOR_EDGE_BIAS_SPREAD_PX = 1.0
# 사람은 블록을 책상과 나란히 놓았다. 이미지 밖으로 잘려서 방향이 보이지 않는 블록의 방향은 이 값으로 정해진다.
PRIOR_BLOCK_YAW_SPREAD_RAD = float(numpy.deg2rad(5.0))

# 거리가 중앙값의 약 4배를 넘는 점은 쓰지 않는다(Tukey의 biweight).
MIN_DISTANCE_SPREAD_PX = 0.7
MEDIAN_TO_STANDARD_DEVIATION = 1.4826
OUTLIER_LIMIT_IN_SPREADS = 4.0
MIN_POINT_COUNT = 20
# 블록의 바로 바깥이 팔의 색이면, 블록이 끝난 것이 아니라 팔에 가려진 것이다.
OCCLUSION_CHECK_DISTANCE_PX = 3.0
IMAGE_MARGIN_PX = 3.0
FIRST_STEP = 0

ZERO_NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


@dataclass(frozen=True)
class DeskImage:
    """에피소드의 한 스텝에서 찍은 이미지와, 그 이미지에서 계산한 색의 비율."""

    episode_index: int
    step: int
    purple_ratio: numpy.ndarray
    red_ratio: numpy.ndarray
    darkness: numpy.ndarray


def make_desk_image(episode_index: int, step: int, pixels: numpy.ndarray) -> DeskImage:
    return DeskImage(
        episode_index, step, compute_purple_ratio(pixels), compute_red_ratio(pixels), compute_darkness(pixels)
    )


@dataclass(frozen=True)
class DeskScene:
    """이미지에서 추정한 값들. zeros는 읽은 관절 각도에 더할 각도(rad)이고, 관절 6개의 순서로 들어 있다."""

    camera: OverheadCamera
    zeros: tuple[float, ...]
    delay_steps: float
    box_pose: ObjectPose
    block_poses: dict[int, ObjectPose]
    # 이미지에서 색이 끝나는 곳이 실제 윤곽보다 바깥쪽에 있는 정도(픽셀). 팔, 블록, 상자의 순서다.
    edge_biases_px: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def to_vector(self) -> numpy.ndarray:
        parameters = [
            self.camera.to_vector(),
            self.zeros[FIRST_ESTIMATED_JOINT:],
            [self.delay_steps],
            self.edge_biases_px,
            self.box_pose.to_vector(),
        ]
        parameters.extend(pose.to_vector() for pose in self.block_poses.values())
        return numpy.concatenate(parameters)

    def from_vector(self, parameters: numpy.ndarray) -> "DeskScene":
        parameter_values = parameters.tolist()
        poses = {}
        for block_order, episode in enumerate(self.block_poses):
            first_index = FIRST_BLOCK_INDEX + block_order * POSE_PARAMETER_COUNT
            poses[episode] = ObjectPose(*parameter_values[first_index : first_index + POSE_PARAMETER_COUNT])
        return DeskScene(
            camera=self.camera.from_vector(parameters[:CAMERA_PARAMETER_COUNT]),
            zeros=(self.zeros[0], *parameter_values[FIRST_ZERO_INDEX:DELAY_INDEX]),
            delay_steps=parameter_values[DELAY_INDEX],
            box_pose=ObjectPose(*parameter_values[FIRST_BOX_INDEX:FIRST_BLOCK_INDEX]),
            block_poses=poses,
            edge_biases_px=tuple(parameter_values[FIRST_EDGE_BIAS_INDEX:FIRST_BOX_INDEX]),
        )

    def compute_joint_positions(self, image: DeskImage, records: dict[int, JointRecord]) -> numpy.ndarray:
        """이미지가 찍힌 시점의 관절 각도(로봇 모델의 각도). 스텝과 스텝 사이는 보간해서 계산한다."""
        measured_positions = records[image.episode_index].measured
        record_step = min(max(image.step - self.delay_steps, 0.0), len(measured_positions) - 1.0)
        previous_step = int(record_step)
        next_step = min(previous_step + 1, len(measured_positions) - 1)
        step_fraction = record_step - previous_step
        return (
            (1.0 - step_fraction) * measured_positions[previous_step]
            + step_fraction * measured_positions[next_step]
            + numpy.asarray(self.zeros)
        )


def get_parameter_scales(scene: DeskScene) -> numpy.ndarray:
    """값마다의 대략적인 크기. 단위가 다른 값들을 같은 기준으로 다루려고 쓴다."""
    pose_scales = [LENGTH_SCALE_M, LENGTH_SCALE_M, ANGLE_SCALE_RAD]
    scales = [FOCAL_LENGTH_SCALE_PX] + [ANGLE_SCALE_RAD] * 3 + [LENGTH_SCALE_M] * 3
    scales += [ANGLE_SCALE_RAD] * ZERO_COUNT + [DELAY_SCALE_STEPS] + [1.0] * COLOR_COUNT
    scales += pose_scales * (1 + len(scene.block_poses))
    return numpy.array(scales)


@dataclass(frozen=True)
class OutlineResiduals:
    """이미지 한 장에서, 물체 하나의 윤곽이 색의 경계에서 벗어난 거리.

    distances_px는 점마다, 지금의 윤곽에서 색이 끝나는 곳까지 바깥쪽으로 측정한 거리(픽셀)다.
    project_with는 값들을 바꾼 장면에서 같은 점들이 찍히는 픽셀을 반환한다.
    """

    distances_px: numpy.ndarray
    normals: numpy.ndarray
    pixels: numpy.ndarray
    project_with: Callable[[DeskScene], numpy.ndarray]
    affected_parameters: list[int]
    color_index: int


class SceneEstimator:
    """이미지들과 관절 기록으로, 장면의 값들을 조금씩 고쳐 나간다."""

    def __init__(self, arm: ArmSilhouette, records: list[JointRecord]) -> None:
        self.arm = arm
        self.records_by_episode = {record.number_of_the_episode: record for record in records}

    def compute_arm_residuals(self, image: DeskImage, scene: DeskScene, search_range_px: float) -> OutlineResiduals:
        outline = self.arm.compute_outline(scene.camera, scene.compute_joint_positions(image, self.records_by_episode))
        distances = find_edge_distances(
            image.purple_ratio, MIN_PURPLE_RATIO, outline.pixels, outline.normals, search_range_px
        )
        is_found = numpy.isfinite(distances)
        kept_points = ArmOutline(
            outline.positions_on_bodies[is_found],
            outline.body_ids[is_found],
            outline.pixels[is_found],
            outline.normals[is_found],
        )

        def project_with(changed_scene: DeskScene) -> numpy.ndarray:
            return self.arm.project_outline(
                kept_points, changed_scene.camera, changed_scene.compute_joint_positions(image, self.records_by_episode)
            )

        parameters = list(range(FIRST_EDGE_BIAS_INDEX))
        return OutlineResiduals(
            distances[is_found], kept_points.normals, kept_points.pixels, project_with, parameters, PURPLE_INDEX
        )

    def compute_box_residuals(self, image: DeskImage, scene: DeskScene, search_range_px: float) -> OutlineResiduals:
        parameters = [*range(CAMERA_PARAMETER_COUNT), *range(FIRST_BOX_INDEX, FIRST_BLOCK_INDEX)]

        def get_pose(changed_scene: DeskScene) -> ObjectPose:
            return changed_scene.box_pose

        return self.compute_cuboid_residuals(image, scene, search_range_px, (BOX, get_pose, parameters, DARK_INDEX))

    def compute_block_residuals(self, image: DeskImage, scene: DeskScene, search_range_px: float) -> OutlineResiduals:
        episode = image.episode_index
        first_index = FIRST_BLOCK_INDEX + list(scene.block_poses).index(episode) * POSE_PARAMETER_COUNT
        parameters = [*range(CAMERA_PARAMETER_COUNT), *range(first_index, first_index + POSE_PARAMETER_COUNT)]

        def get_pose(changed_scene: DeskScene) -> ObjectPose:
            return changed_scene.block_poses[episode]

        return self.compute_cuboid_residuals(image, scene, search_range_px, (BLOCK, get_pose, parameters, RED_INDEX))

    def compute_cuboid_residuals(
        self,
        image: DeskImage,
        scene: DeskScene,
        search_range_px: float,
        cuboid: tuple[CuboidSize, Callable[[DeskScene], ObjectPose], list[int], int],
    ) -> OutlineResiduals:
        cuboid_size, get_pose, parameters, color_index = cuboid
        outline = compute_cuboid_outline(cuboid_size, get_pose(scene), scene.camera)
        color_ratios, min_ratio = image.red_ratio, MIN_RED_RATIO
        if color_index == DARK_INDEX:
            color_ratios, min_ratio = image.darkness, -MAX_BOX_BRIGHTNESS
        distances = find_edge_distances(color_ratios, min_ratio, outline.pixels, outline.normals, search_range_px)
        outside_pixels = outline.pixels + outline.normals * (
            numpy.nan_to_num(distances)[:, None] + OCCLUSION_CHECK_DISTANCE_PX
        )
        is_used = (
            numpy.isfinite(distances)
            & is_inside_image(outside_pixels, color_ratios.shape, IMAGE_MARGIN_PX)
            & (interpolate_values(image.purple_ratio, outside_pixels) < MIN_PURPLE_RATIO)
        )
        kept_points = CuboidOutline(
            outline.first_corners[is_used],
            outline.second_corners[is_used],
            outline.edge_ratios[is_used],
            outline.pixels[is_used],
            outline.normals[is_used],
        )

        def project_with(changed_scene: DeskScene) -> numpy.ndarray:
            return project_cuboid_outline(kept_points, cuboid_size, get_pose(changed_scene), changed_scene.camera)

        return OutlineResiduals(
            distances[is_used], kept_points.normals, kept_points.pixels, project_with, parameters, color_index
        )

    def compute_residuals(
        self, image: DeskImage, scene: DeskScene, search_range_px: float, is_parameter_updated: numpy.ndarray
    ) -> list[OutlineResiduals]:
        """이미지 한 장에서 비교할 것들. 상자와 블록은 팔이 움직이기 전의 첫 이미지에서만 비교한다.

        카메라와 영점을 바꾸지 않을 때는 팔을 비교하지 않는다. 팔을 그리는 데 시간이 가장 많이 걸리기 때문이다.
        """
        all_residuals = []
        if is_parameter_updated[:FIRST_EDGE_BIAS_INDEX].any():
            all_residuals.append(self.compute_arm_residuals(image, scene, search_range_px))
        if image.step == FIRST_STEP and image.episode_index in scene.block_poses:
            all_residuals.append(self.compute_box_residuals(image, scene, search_range_px))
            all_residuals.append(self.compute_block_residuals(image, scene, search_range_px))
        return all_residuals

    def refine(
        self,
        scene: DeskScene,
        images: list[DeskImage],
        prior_scene: DeskScene,
        search_range_px: float,
        is_parameter_updated: numpy.ndarray,
    ) -> DeskScene:
        """값들을 한 번 고친다. is_parameter_updated가 참인 값만 바꾼다. 이미지에 나오지 않는 블록은 그대로 둔다."""
        parameters = scene.to_vector()
        scales = get_parameter_scales(scene)
        normal_matrix = numpy.diag(get_prior_weights(scene) * scales**2)
        normal_vector = get_prior_weights(scene) * scales * (prior_scene.to_vector() - parameters)
        for image in images:
            for residuals in self.compute_residuals(image, scene, search_range_px, is_parameter_updated):
                if len(residuals.distances_px) < MIN_POINT_COUNT:
                    continue
                jacobian = compute_jacobian(residuals, scene, scales)
                distances = residuals.distances_px - parameters[FIRST_EDGE_BIAS_INDEX + residuals.color_index]
                weights = compute_robust_weights(distances)
                normal_matrix += jacobian.T @ (weights[:, None] * jacobian)
                normal_vector += jacobian.T @ (weights * distances)
        is_observed = numpy.diag(normal_matrix) > 0.0
        chosen_parameters = numpy.flatnonzero(is_parameter_updated & is_observed)
        scaled_update = numpy.zeros_like(parameters)
        scaled_update[chosen_parameters] = numpy.linalg.solve(
            normal_matrix[numpy.ix_(chosen_parameters, chosen_parameters)], normal_vector[chosen_parameters]
        )
        return scene.from_vector(parameters + scaled_update * scales)


def compute_jacobian(residuals: OutlineResiduals, scene: DeskScene, scales: numpy.ndarray) -> numpy.ndarray:
    """값마다, 그 값을 대략적인 크기만큼 키우면 윤곽의 점들이 바깥쪽으로 얼마나 움직이는가(픽셀)."""
    parameters = scene.to_vector()
    jacobian = numpy.zeros((len(residuals.distances_px), len(parameters)))
    for index in residuals.affected_parameters:
        changed_scene = parameters.copy()
        changed_scene[index] += FINITE_DIFFERENCE_RATIO * scales[index]
        pixel_shift = residuals.project_with(scene.from_vector(changed_scene)) - residuals.pixels
        jacobian[:, index] = (pixel_shift * residuals.normals).sum(axis=1) / FINITE_DIFFERENCE_RATIO
    jacobian[:, FIRST_EDGE_BIAS_INDEX + residuals.color_index] = 1.0
    return jacobian


def compute_robust_weights(distances: numpy.ndarray) -> numpy.ndarray:
    """크게 벗어난 점은 가중치를 낮춘다. 벗어난 정도가 들쭉날쭉한 이미지의 점들도 가중치를 낮춘다."""
    spread_px = max(MIN_DISTANCE_SPREAD_PX, MEDIAN_TO_STANDARD_DEVIATION * float(numpy.median(numpy.abs(distances))))
    scaled_distances = distances / (OUTLIER_LIMIT_IN_SPREADS * spread_px)
    return numpy.clip(1.0 - scaled_distances**2, 0.0, None) ** 2 / spread_px**2


def get_prior_weights(scene: DeskScene) -> numpy.ndarray:
    """값마다, 미리 정한 범위를 얼마나 믿는가(범위의 제곱의 역수). 0이면 미리 정한 것이 없다는 뜻이다."""
    prior_weights = numpy.zeros(len(scene.to_vector()))
    prior_weights[FIRST_ZERO_INDEX:DELAY_INDEX] = 1.0 / PRIOR_ZERO_SPREAD_RAD**2
    prior_weights[DELAY_INDEX] = 1.0 / PRIOR_DELAY_SPREAD_STEPS**2
    prior_weights[FIRST_EDGE_BIAS_INDEX:FIRST_BOX_INDEX] = 1.0 / PRIOR_EDGE_BIAS_SPREAD_PX**2
    prior_weights[FIRST_BLOCK_INDEX + 2 :: POSE_PARAMETER_COUNT] = 1.0 / PRIOR_BLOCK_YAW_SPREAD_RAD**2
    return prior_weights


def save_scene(scene: DeskScene, path: Path, summary: dict[str, object]) -> None:
    zeros_deg = numpy.rad2deg(scene.zeros).round(3).tolist()
    scene_contents = {
        "camera": {
            "focal_length_px": round(scene.camera.focal_length_px, 2),
            "rotation_vector": [round(value, 6) for value in scene.camera.rotation_vector],
            "translation_m": [round(value, 6) for value in scene.camera.translation],
            "width": scene.camera.width,
            "height": scene.camera.height,
        },
        "joint_zeros_deg": dict(zip(ZERO_NAMES, zeros_deg, strict=True)),
        "delay_steps": round(scene.delay_steps, 3),
        "edge_biases_px": [round(value, 3) for value in scene.edge_biases_px],
        "box_pose": convert_pose_to_dictionary(scene.box_pose),
        "block_poses": {str(episode): convert_pose_to_dictionary(pose) for episode, pose in scene.block_poses.items()},
        "summary": summary,
    }
    path.write_text(json.dumps(scene_contents, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def convert_pose_to_dictionary(pose: ObjectPose) -> dict[str, float]:
    return {
        "forward_m": round(pose.forward_m, 5),
        "left_m": round(pose.left_m, 5),
        "yaw_deg": round(float(numpy.rad2deg(pose.yaw_rad)), 2),
    }


def make_pose_from_dictionary(parameters: dict[str, float]) -> ObjectPose:
    return ObjectPose(parameters["forward_m"], parameters["left_m"], float(numpy.deg2rad(parameters["yaw_deg"])))


def load_the_scene(path: Path) -> DeskScene:
    scene_contents = json.loads(path.read_text(encoding="utf-8"))
    camera = scene_contents["camera"]
    zeros = scene_contents["joint_zeros_deg"]
    return DeskScene(
        camera=OverheadCamera(
            camera["focal_length_px"],
            tuple(camera["rotation_vector"]),
            tuple(camera["translation_m"]),
            camera["width"],
            camera["height"],
        ),
        zeros=tuple(float(numpy.deg2rad(zeros[name])) for name in ZERO_NAMES),
        delay_steps=scene_contents["delay_steps"],
        box_pose=make_pose_from_dictionary(scene_contents["box_pose"]),
        block_poses={
            int(episode): make_pose_from_dictionary(parameters)
            for episode, parameters in scene_contents["block_poses"].items()
        },
        edge_biases_px=tuple(scene_contents["edge_biases_px"]),
    )


def remove_block_poses(scene: DeskScene) -> DeskScene:
    return replace(scene, block_poses={})
