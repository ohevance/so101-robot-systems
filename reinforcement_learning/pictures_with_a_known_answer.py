"""답을 아는 사진을 만든다: 시뮬레이션의 책상을, 정해 둔 카메라와 영점과 물건의 자리로 그린다.

실제 사진에서 찾은 값이 맞는지는 실제 책상에서 알 수 없다. 그래서 같은 방법을 답을 아는 사진에 써 보고, 찾은 값이 답과
얼마나 다른지 잰다. 색은 실제 책상의 것과 비슷하게 칠하고, 사진의 잡음을 더한다.
"""

import mujoco
import numpy
from arm_in_the_pictures import WORD_IN_THE_NAMES_OF_THE_MOTORS
from joint_records_of_the_follower import JointRecord
from scene_in_the_pictures import FIRST_STEP, PictureOfTheDesk, SceneInThePictures, picture_of_the_desk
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

COLOR_OF_THE_PLASTIC = (0.33, 0.24, 0.78, 1.0)
COLOR_OF_THE_BOX = (0.10, 0.15, 0.10, 1.0)
COLOR_OF_THE_BLOCK = (0.80, 0.33, 0.29, 1.0)
SPREAD_OF_THE_NOISE = 4.0
BRIGHTEST = 255
UPWARD = (0.0, 0.0, 1.0)


class PainterOfTheDesk:
    """답이 되는 장면 하나를 갖고, 기록의 순간마다 사진을 그린다."""

    def __init__(self, answer: SceneInThePictures, records: list[JointRecord], seed: int = 0) -> None:
        self.answer = answer
        self.records = {record.number_of_the_episode: record for record in records}
        self.noise = numpy.random.default_rng(seed)
        self.model = build_the_table_scene()
        self.paint_the_things()
        answer.camera.put_into(self.model, NAME_OF_THE_TOP_CAMERA)
        box = self.model.body(NAME_OF_THE_BOX).id
        self.model.body_pos[box, :2] = (answer.place_of_the_box.forward, answer.place_of_the_box.left)
        mujoco.mju_axisAngle2Quat(self.model.body_quat[box], UPWARD, answer.place_of_the_box.turn)
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=answer.camera.height, width=answer.camera.width)
        self.option = mujoco.MjvOption()

    def paint_the_things(self) -> None:
        """플라스틱은 보라색, 상자는 어두운 초록색, 블록은 빨간색으로 칠한다."""
        for number in range(self.model.nmat):
            name = self.model.material(number).name
            if name.endswith("_material") and WORD_IN_THE_NAMES_OF_THE_MOTORS not in name:
                self.model.mat_rgba[number] = COLOR_OF_THE_PLASTIC
        for number in range(self.model.ngeom):
            name_of_the_body = self.model.body(self.model.geom_bodyid[number]).name
            if name_of_the_body == NAME_OF_THE_BOX:
                self.model.geom_rgba[number] = COLOR_OF_THE_BOX
            elif name_of_the_body == NAME_OF_THE_BLOCK:
                self.model.geom_rgba[number] = COLOR_OF_THE_BLOCK

    def close(self) -> None:
        self.renderer.close()

    def picture(self, number_of_the_episode: int, step: int) -> PictureOfTheDesk:
        """그 에피소드의 그 스텝의 사진. 첫 사진에만 책상에 블록이 있다."""
        nothing_yet = numpy.zeros((1, 1))
        moment = PictureOfTheDesk(number_of_the_episode, step, nothing_yet, nothing_yet, nothing_yet)
        angles = self.answer.angles_in(moment, self.records)
        for name, angle in zip(NAMES_OF_THE_ARM_JOINTS, angles, strict=True):
            self.data.joint(name).qpos[0] = angle
        self.put_the_block(number_of_the_episode, step)
        mujoco.mj_forward(self.model, self.data)
        self.renderer.update_scene(self.data, NAME_OF_THE_TOP_CAMERA, self.option)
        pixels = self.renderer.render().astype(numpy.float64)
        pixels += self.noise.normal(0.0, SPREAD_OF_THE_NOISE, pixels.shape)
        return picture_of_the_desk(number_of_the_episode, step, numpy.clip(pixels, 0, BRIGHTEST).astype(numpy.uint8))

    def put_the_block(self, number_of_the_episode: int, step: int) -> None:
        """팔이 움직인 뒤의 사진에서는 블록이 어디 있는지 모른다. 그래서 책상 밑에 숨긴다."""
        first = self.model.joint(NAME_OF_THE_BLOCK).qposadr[0]
        place = self.answer.places_of_the_blocks.get(number_of_the_episode)
        position = (0.0, 0.0, -1.0)
        turn = 0.0
        if step == FIRST_STEP and place is not None:
            position = (place.forward, place.left, SIDE_OF_THE_BLOCK / 2)
            turn = place.turn
        quaternion = numpy.zeros(NUMBER_OF_QUATERNION_VALUES)
        mujoco.mju_axisAngle2Quat(quaternion, UPWARD, turn)
        after_the_position = first + NUMBER_OF_POSITION_VALUES
        self.data.qpos[first:after_the_position] = position
        self.data.qpos[after_the_position : after_the_position + NUMBER_OF_QUATERNION_VALUES] = quaternion
