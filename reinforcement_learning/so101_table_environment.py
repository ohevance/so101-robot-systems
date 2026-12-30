"""블록을 집어 상자에 넣는 과제의 Gymnasium 환경.

so101_table_scene.py의 장면 위에서, 실제 평가와 같은 규칙으로 한 시도를 돌린다
(docs/decisions/0006-evaluation-protocol.md). 블록은 다섯 자리 가운데 한 곳에 놓이고, 한 시도는 40초이며,
시도가 끝났을 때 블록이 상자 안에 있으면 성공이다.

- 행동: 관절 6개의 목표 각도다. -1에서 1 사이의 값 6개로 받아 각 관절의 범위로 옮긴다(-1이 범위의 아래 끝, 1이 위 끝).
  실제 팔이 받는 명령(관절의 목표 위치)과 같은 종류다.
- 관측: 관절 각도 6개(rad), 관절 속도 6개(rad/s), 그리퍼의 자리 3개(m), 블록의 자리 3개(m), 블록의 방향 4개(쿼터니언).
- 보상: 시도가 성공으로 끝나는 스텝에 1, 그 밖의 스텝에는 0이다.
- 끝: 블록이 상자 안에 1초 동안 이어서 있으면 성공으로 끝난다(terminated).
  40초가 지나면 그때의 판정을 남기고 끝난다(truncated).
- 제어 주기: 1초에 30번이다(실제 팔의 데이터가 1초에 30번이다). 계산 간격 1/300초로 명령 하나에 10스텝을 계산한다.
"""

import gymnasium
import mujoco
import numpy
from motors_of_the_so101 import MOTORS_OF_THE_ROBOT_FILE, MotorValues, move_with_a_delay, put_the_motors_into
from so101_table_judgment import JudgmentOfTheBlock, judge_the_block
from so101_table_scene import (
    NAME_OF_THE_BLOCK,
    NAME_OF_THE_GRIPPER_SITE,
    NAME_OF_THE_TOP_CAMERA,
    NAMES_OF_THE_ARM_JOINTS,
    NUMBER_OF_POSITION_VALUES,
    NUMBER_OF_QUATERNION_VALUES,
    build_the_table_scene,
    places_of_the_block,
    position_of_the_block,
    put_the_block_on_a_place,
)

# 제어 주기. 실제 팔의 데이터(LeRobot 데이터셋)는 1초에 30번이다. 계산 간격의 정수배로 1/30초가 나오게 한다.
CONTROL_STEPS_PER_SECOND = 30
PHYSICS_STEPS_PER_CONTROL_STEP = 10
SECONDS_OF_ONE_PHYSICS_STEP = 1.0 / (CONTROL_STEPS_PER_SECOND * PHYSICS_STEPS_PER_CONTROL_STEP)
LARGEST_DIFFERENCE_OF_THE_PHYSICS_STEP_IN_SECONDS = 1e-12

# 실제 평가의 규칙: 한 시도의 제한 시간은 40초다.
SECONDS_OF_ONE_TRIAL = 40
CONTROL_STEPS_OF_ONE_TRIAL = SECONDS_OF_ONE_TRIAL * CONTROL_STEPS_PER_SECOND

# 블록이 상자 안에 이만큼 이어서 있으면 시도를 성공으로 끝낸다. 튀어 나오는 블록을 성공으로 세지 않으려는 시간이다.
SECONDS_THE_BLOCK_MUST_STAY_IN_THE_BOX = 1
CONTROL_STEPS_THE_BLOCK_MUST_STAY_IN_THE_BOX = SECONDS_THE_BLOCK_MUST_STAY_IN_THE_BOX * CONTROL_STEPS_PER_SECOND

# 시작 자세(rad). 실제 평가는 팔이 쉬는 자세에서 시작한다. 12월 12일에 읽은 팔로워 팔의 관절 값
# (results/2026-12-12/01_state_and_bus_reads.txt)을 각 관절의 범위 안에서의 비율로 옮긴 뒤,
# 팔이 책상과 자기 몸에 닿지 않도록 elbow_flex를 0.15rad, wrist_flex를 0.10rad 덜 접은 값이다.
# 모델과 실제 팔의 관절 방향과 영점이 같은지는 실제 팔에서 확인하기 전이다.
START_POSE_OF_THE_ARM_IN_RADIANS = (-0.087, -1.644, 1.540, 1.038, 0.0, -0.148)

LOWEST_ACTION = -1.0
HIGHEST_ACTION = 1.0
REWARD_OF_A_SUCCESS = 1.0
REWARD_OF_ANY_OTHER_STEP = 0.0

NUMBER_OF_JOINTS = len(NAMES_OF_THE_ARM_JOINTS)
NUMBER_OF_OBSERVED_VALUES = (
    NUMBER_OF_JOINTS  # 관절 각도
    + NUMBER_OF_JOINTS  # 관절 속도
    + NUMBER_OF_POSITION_VALUES  # 그리퍼의 자리
    + NUMBER_OF_POSITION_VALUES  # 블록의 자리
    + NUMBER_OF_QUATERNION_VALUES  # 블록의 방향
)

# 로봇 파일에서 팔의 뿌리가 되는 몸체의 이름이다. 이 몸체에 달린 것은 모두 팔이다.
NAME_OF_THE_BASE_OF_THE_ARM = "base"

KEY_OF_THE_PLACE_IN_THE_OPTIONS = "place_of_the_block"
RENDER_MODE_THAT_RETURNS_A_PICTURE = "rgb_array"
WIDTH_OF_A_PICTURE = 640
HEIGHT_OF_A_PICTURE = 480


def build_the_model_of_the_environment(times_finer: int = 1) -> mujoco.MjModel:
    """책상 장면을 만들고 계산 간격만 1/300초로 바꾼다. 그 밖의 설정은 로봇 파일 그대로다.

    times_finer를 주면 그만큼 더 촘촘하게 셈한다. 배운 정책이 계산 간격에 기댄 것인지 볼 때 쓴다.
    """
    model = build_the_table_scene()
    model.opt.timestep = SECONDS_OF_ONE_PHYSICS_STEP / times_finer
    return model


def targets_of_the_joints_for(
    action: numpy.ndarray, lowest_targets: numpy.ndarray, highest_targets: numpy.ndarray
) -> numpy.ndarray:
    """-1에서 1 사이의 행동 6개를 관절의 목표 각도(rad)로 옮긴다.

    행동에 NaN이나 무한대가 있거나 개수가 6이 아니면 ValueError를 낸다.
    -1보다 작은 값은 -1로, 1보다 큰 값은 1로 본다(정책이 낸 값이 범위를 조금 넘는 일은 흔하다).
    """
    values = numpy.asarray(action, dtype=numpy.float64)
    if values.shape != (NUMBER_OF_JOINTS,):
        message = f"행동은 값 {NUMBER_OF_JOINTS}개여야 합니다: 받은 모양 {values.shape}"
        raise ValueError(message)
    if not numpy.all(numpy.isfinite(values)):
        message = f"행동에 유한하지 않은 값이 있습니다: {values}"
        raise ValueError(message)
    values_inside_the_range = numpy.clip(values, LOWEST_ACTION, HIGHEST_ACTION)
    fraction_of_the_range = (values_inside_the_range - LOWEST_ACTION) / (HIGHEST_ACTION - LOWEST_ACTION)
    return lowest_targets + fraction_of_the_range * (highest_targets - lowest_targets)


def action_for_the_targets(
    targets_in_radians: tuple[float, ...], lowest_targets: numpy.ndarray, highest_targets: numpy.ndarray
) -> numpy.ndarray:
    """관절의 목표 각도(rad)를 -1에서 1 사이의 행동으로 옮긴다. targets_of_the_joints_for의 반대 방향이다."""
    targets = numpy.asarray(targets_in_radians, dtype=numpy.float64)
    fraction_of_the_range = (targets - lowest_targets) / (highest_targets - lowest_targets)
    action = LOWEST_ACTION + fraction_of_the_range * (HIGHEST_ACTION - LOWEST_ACTION)
    return action.astype(numpy.float32)


class So101TableEnvironment(gymnasium.Env):
    """블록을 집어 상자에 넣는 과제의 한 시도를 돌린다. 모델은 build_the_model_of_the_environment로 만들어 넣어 준다.

    motors를 주면 팔의 모터를 그 값으로 바꾼다(실제 팔의 기록에서 찾은 값 등). 주지 않으면 로봇 파일의 모터 그대로다.
    times_finer는 모델을 만들 때 준 것과 같아야 한다.
    """

    metadata = {"render_modes": [RENDER_MODE_THAT_RETURNS_A_PICTURE], "render_fps": CONTROL_STEPS_PER_SECOND}

    def __init__(
        self,
        model: mujoco.MjModel,
        render_mode: str | None = None,
        motors: MotorValues | None = None,
        times_finer: int = 1,
    ) -> None:
        super().__init__()
        seconds_of_a_physics_step = SECONDS_OF_ONE_PHYSICS_STEP / times_finer
        difference_of_the_physics_step = abs(model.opt.timestep - seconds_of_a_physics_step)
        if difference_of_the_physics_step > LARGEST_DIFFERENCE_OF_THE_PHYSICS_STEP_IN_SECONDS:
            message = f"모델의 계산 간격이 {seconds_of_a_physics_step}초가 아닙니다: {model.opt.timestep}"
            raise ValueError(message)
        self.times_finer = times_finer

        self.model = model
        self.physics_steps_of_the_delay = MOTORS_OF_THE_ROBOT_FILE.physics_steps_of_the_delay
        if motors is not None:
            self.use_the_motors(motors)
        self.data = mujoco.MjData(model)
        self.render_mode = render_mode
        self.renderer: mujoco.Renderer | None = None

        self.indices_of_the_actuators = [model.actuator(name).id for name in NAMES_OF_THE_ARM_JOINTS]
        self.addresses_of_the_joint_positions = [int(model.joint(name).qposadr[0]) for name in NAMES_OF_THE_ARM_JOINTS]
        self.addresses_of_the_joint_velocities = [int(model.joint(name).dofadr[0]) for name in NAMES_OF_THE_ARM_JOINTS]
        self.lowest_targets = model.actuator_ctrlrange[self.indices_of_the_actuators, 0].copy()
        self.highest_targets = model.actuator_ctrlrange[self.indices_of_the_actuators, 1].copy()
        self.id_of_the_block = int(model.body(NAME_OF_THE_BLOCK).id)
        self.id_of_the_base_of_the_arm = int(model.body(NAME_OF_THE_BASE_OF_THE_ARM).id)

        self.action_space = gymnasium.spaces.Box(
            low=LOWEST_ACTION, high=HIGHEST_ACTION, shape=(NUMBER_OF_JOINTS,), dtype=numpy.float32
        )
        self.observation_space = gymnasium.spaces.Box(
            low=-numpy.inf, high=numpy.inf, shape=(NUMBER_OF_OBSERVED_VALUES,), dtype=numpy.float32
        )

        self.number_of_the_place = min(places_of_the_block())
        self.number_of_control_steps_done = 0
        self.number_of_control_steps_in_the_box = 0
        self.start_a_trial_on(self.number_of_the_place)

    def use_the_motors(self, motors: MotorValues) -> None:
        """팔의 모터를 그 값으로 바꾼다. 다음 스텝부터 그 값으로 움직인다."""
        put_the_motors_into(self.model, motors)
        self.physics_steps_of_the_delay = motors.physics_steps_of_the_delay

    def start_a_trial_on(self, number_of_the_place: int) -> None:
        """팔을 시작 자세로, 블록을 그 자리에 놓고, 센 스텝 수를 0으로 돌린다."""
        if number_of_the_place not in places_of_the_block():
            message = f"블록 자리는 {sorted(places_of_the_block())} 가운데 하나여야 합니다: {number_of_the_place}"
            raise ValueError(message)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.addresses_of_the_joint_positions] = START_POSE_OF_THE_ARM_IN_RADIANS
        self.data.ctrl[self.indices_of_the_actuators] = START_POSE_OF_THE_ARM_IN_RADIANS
        put_the_block_on_a_place(self.model, self.data, number_of_the_place)
        self.number_of_the_place = number_of_the_place
        self.number_of_control_steps_done = 0
        self.number_of_control_steps_in_the_box = 0

    def place_asked_by(self, options: dict[str, object] | None) -> int:
        """options에 자리 번호가 있으면 그 자리, 없으면 다섯 자리 가운데 하나를 무작위로 고른다."""
        if options is None or KEY_OF_THE_PLACE_IN_THE_OPTIONS not in options:
            return int(self.np_random.choice(sorted(places_of_the_block())))
        return int(options[KEY_OF_THE_PLACE_IN_THE_OPTIONS])

    def reset(
        self, *, seed: int | None = None, options: dict[str, object] | None = None
    ) -> tuple[numpy.ndarray, dict[str, object]]:
        """새 시도를 시작한다. options={"place_of_the_block": 3}처럼 블록 자리를 정할 수 있다."""
        super().reset(seed=seed)
        self.start_a_trial_on(self.place_asked_by(options))
        return self.observation(), self.information_about(self.judgment_of_the_block())

    def step(self, action: numpy.ndarray) -> tuple[numpy.ndarray, float, bool, bool, dict[str, object]]:
        """명령 하나를 주고 1/30초를 계산한 뒤 관측, 보상, 끝났는지를 돌려준다."""
        targets = targets_of_the_joints_for(action, self.lowest_targets, self.highest_targets)
        move_with_a_delay(
            self.model,
            self.data,
            self.indices_of_the_actuators,
            targets,
            self.physics_steps_of_the_delay * self.times_finer,
            PHYSICS_STEPS_PER_CONTROL_STEP * self.times_finer,
        )
        self.number_of_control_steps_done += 1

        judgment = self.judgment_of_the_block()
        if judgment.block_is_in_the_box():
            self.number_of_control_steps_in_the_box += 1
        else:
            self.number_of_control_steps_in_the_box = 0

        terminated = self.number_of_control_steps_in_the_box >= CONTROL_STEPS_THE_BLOCK_MUST_STAY_IN_THE_BOX
        time_is_over = self.number_of_control_steps_done >= CONTROL_STEPS_OF_ONE_TRIAL
        truncated = time_is_over and not terminated
        trial_is_over = terminated or truncated

        reward = REWARD_OF_ANY_OTHER_STEP
        if trial_is_over and judgment.block_is_in_the_box():
            reward = REWARD_OF_A_SUCCESS
        return self.observation(), reward, terminated, truncated, self.information_about(judgment)

    def observation(self) -> numpy.ndarray:
        """관절 각도 6, 관절 속도 6, 그리퍼의 자리 3, 블록의 자리 3, 블록의 방향 4의 순서로 값 22개를 돌려준다."""
        block = self.data.body(NAME_OF_THE_BLOCK)
        observed_values = numpy.concatenate(
            [
                self.data.qpos[self.addresses_of_the_joint_positions],
                self.data.qvel[self.addresses_of_the_joint_velocities],
                self.data.site(NAME_OF_THE_GRIPPER_SITE).xpos,
                block.xpos,
                block.xquat,
            ]
        )
        return observed_values.astype(numpy.float32)

    def is_a_body_of_the_arm(self, id_of_the_body: int) -> bool:
        return int(self.model.body_rootid[id_of_the_body]) == self.id_of_the_base_of_the_arm

    def arm_touches_the_block(self) -> bool:
        """MuJoCo가 찾은 접촉 가운데 팔의 몸체와 블록 사이의 것이 하나라도 있는가."""
        for index_of_the_contact in range(self.data.ncon):
            first_geom, second_geom = self.data.contact[index_of_the_contact].geom
            first_body = int(self.model.geom_bodyid[first_geom])
            second_body = int(self.model.geom_bodyid[second_geom])
            if self.is_a_body_of_the_arm(first_body) and second_body == self.id_of_the_block:
                return True
            if self.is_a_body_of_the_arm(second_body) and first_body == self.id_of_the_block:
                return True
        return False

    def judgment_of_the_block(self) -> JudgmentOfTheBlock:
        """지금 블록이 상자 안에 있는지를 판정한다."""
        return judge_the_block(position_of_the_block(self.data), arm_touches_the_block=self.arm_touches_the_block())

    def information_about(self, judgment: JudgmentOfTheBlock) -> dict[str, object]:
        """판정과 시도의 진행을 사전으로 돌려준다. is_success는 지금 블록이 상자 안에 있는지다."""
        return {
            "is_success": judgment.block_is_in_the_box(),
            "is_between_the_walls": judgment.is_between_the_walls,
            "is_below_the_rim": judgment.is_below_the_rim,
            "is_released_by_the_arm": judgment.is_released_by_the_arm,
            "number_of_the_place": self.number_of_the_place,
            "seconds_of_the_trial": self.number_of_control_steps_done / CONTROL_STEPS_PER_SECOND,
        }

    def action_that_keeps_the_start_pose(self) -> numpy.ndarray:
        """팔을 시작 자세에 그대로 두는 행동이다."""
        return action_for_the_targets(START_POSE_OF_THE_ARM_IN_RADIANS, self.lowest_targets, self.highest_targets)

    def picture_from_the_camera(self, camera: str | mujoco.MjvCamera) -> numpy.ndarray:
        """카메라 하나로 지금의 장면을 그린다. (480, 640, 3)의 RGB다. 그리는 도구는 처음 부를 때 만든다."""
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, height=HEIGHT_OF_A_PICTURE, width=WIDTH_OF_A_PICTURE)
        self.renderer.update_scene(self.data, camera=camera)
        return self.renderer.render().copy()

    def render(self) -> numpy.ndarray | None:
        """render_mode가 rgb_array이면 위쪽 카메라의 그림을 돌려준다."""
        if self.render_mode != RENDER_MODE_THAT_RETURNS_A_PICTURE:
            return None
        return self.picture_from_the_camera(NAME_OF_THE_TOP_CAMERA)

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
