"""정답을 아는 이미지를 만든다: 정해 둔 카메라, 영점, 물체의 위치로 시뮬레이션의 책상을 그린다.

실제 이미지에서 추정한 값이 맞는지는 실제 책상에서 확인할 수 없다. 그래서 정답을 아는 이미지에 같은 방법을 적용해서,
추정한 값과 정답의 차이를 측정한다. 색은 실제 책상과 비슷하게 칠하고, 이미지에 노이즈를 넣는다.
"""

import mujoco
import numpy
from arm_silhouette import MOTOR_MATERIAL_KEYWORD
from joint_records_of_the_follower import JointRecord
from scene_in_the_pictures import FIRST_STEP, DeskImage, DeskScene, make_desk_image
from so101_table_scene import (
    NAME_OF_THE_BLOCK,
    NAME_OF_THE_BOX,
    NAME_OF_THE_TOP_CAMERA,
    NAMES_OF_THE_ARM_JOINTS,
    NUMBER_OF_POSITION_VALUES,
    NUMBER_OF_QUATERNION_VALUES,
    SIDE_OF_THE_BLOCK,
    build_the_table_scene,
)

PLASTIC_COLOR = (0.33, 0.24, 0.78, 1.0)
BOX_COLOR = (0.10, 0.15, 0.10, 1.0)
BLOCK_COLOR = (0.80, 0.33, 0.29, 1.0)
IMAGE_NOISE_STANDARD_DEVIATION = 4.0
MAX_PIXEL_VALUE = 255
UP_AXIS = (0.0, 0.0, 1.0)


class SyntheticImageRenderer:
    """정답으로 정한 장면에서, 기록의 시점마다 이미지를 그린다."""

    def __init__(self, true_scene: DeskScene, records: list[JointRecord], seed: int = 0) -> None:
        self.true_scene = true_scene
        self.records_by_episode = {record.number_of_the_episode: record for record in records}
        self.noise_generator = numpy.random.default_rng(seed)
        self.model = build_the_table_scene()
        self.paint_objects()
        true_scene.camera.apply_to_model(self.model, NAME_OF_THE_TOP_CAMERA)
        box_id = self.model.body(NAME_OF_THE_BOX).id
        self.model.body_pos[box_id, :2] = (true_scene.box_pose.forward_m, true_scene.box_pose.left_m)
        mujoco.mju_axisAngle2Quat(self.model.body_quat[box_id], UP_AXIS, true_scene.box_pose.yaw_rad)
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=true_scene.camera.height, width=true_scene.camera.width)
        self.option = mujoco.MjvOption()

    def paint_objects(self) -> None:
        """플라스틱은 보라색, 상자는 어두운 초록색, 블록은 빨간색으로 칠한다."""
        for element_id in range(self.model.nmat):
            name = self.model.material(element_id).name
            if name.endswith("_material") and MOTOR_MATERIAL_KEYWORD not in name:
                self.model.mat_rgba[element_id] = PLASTIC_COLOR
        for element_id in range(self.model.ngeom):
            body_name = self.model.body(self.model.geom_bodyid[element_id]).name
            if body_name == NAME_OF_THE_BOX:
                self.model.geom_rgba[element_id] = BOX_COLOR
            elif body_name == NAME_OF_THE_BLOCK:
                self.model.geom_rgba[element_id] = BLOCK_COLOR

    def close(self) -> None:
        self.renderer.close()

    def render_image(self, episode_index: int, step: int) -> DeskImage:
        """주어진 에피소드와 스텝의 이미지. 첫 이미지에만 책상에 블록이 있다."""
        empty_image = numpy.zeros((1, 1))
        empty_desk_image = DeskImage(episode_index, step, empty_image, empty_image, empty_image)
        joint_positions = self.true_scene.compute_joint_positions(empty_desk_image, self.records_by_episode)
        for name, angle in zip(NAMES_OF_THE_ARM_JOINTS, joint_positions, strict=True):
            self.data.joint(name).qpos[0] = angle
        self.place_block(episode_index, step)
        mujoco.mj_forward(self.model, self.data)
        self.renderer.update_scene(self.data, NAME_OF_THE_TOP_CAMERA, self.option)
        pixels = self.renderer.render().astype(numpy.float64)
        pixels += self.noise_generator.normal(0.0, IMAGE_NOISE_STANDARD_DEVIATION, pixels.shape)
        return make_desk_image(episode_index, step, numpy.clip(pixels, 0, MAX_PIXEL_VALUE).astype(numpy.uint8))

    def place_block(self, episode_index: int, step: int) -> None:
        """팔이 움직인 뒤의 이미지에서는 블록이 어디에 있는지 모른다. 그래서 블록을 책상 밑에 숨긴다."""
        qpos_start = self.model.joint(NAME_OF_THE_BLOCK).qposadr[0]
        block_pose = self.true_scene.block_poses.get(episode_index)
        block_position = (0.0, 0.0, -1.0)
        yaw_rad = 0.0
        if step == FIRST_STEP and block_pose is not None:
            block_position = (block_pose.forward_m, block_pose.left_m, SIDE_OF_THE_BLOCK / 2)
            yaw_rad = block_pose.yaw_rad
        quaternion = numpy.zeros(NUMBER_OF_QUATERNION_VALUES)
        mujoco.mju_axisAngle2Quat(quaternion, UP_AXIS, yaw_rad)
        quaternion_start = qpos_start + NUMBER_OF_POSITION_VALUES
        self.data.qpos[qpos_start:quaternion_start] = block_position
        self.data.qpos[quaternion_start : quaternion_start + NUMBER_OF_QUATERNION_VALUES] = quaternion
