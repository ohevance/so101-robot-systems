"""손의 명령을 SO-101의 관절 목표 각도 여섯 개로 바꾼다.

조종하는 사람이 움직이는 것은 셋이고, 정해 둔 것이 하나다.
  1. 그리퍼 끝(로봇 파일의 gripperframe)의 자리 x, y, z
  2. 두 턱이 맞물리는 방향: 위에서 볼 때의 각도. 0이면 팔의 앞(x)이고, 시계 반대 방향이 +다
  3. 그리퍼를 연 정도
  4. (정해 둔 것) 그리퍼의 기울기: 될 수 있으면 책상을 똑바로 내려다보게 한다

명령을 받을 때마다(1초에 30번) 위의 셋을 조금씩 옮기고, 거기에 맞는 관절 각도를 찾는다(역기구학).

관절 넷(shoulder_pan, shoulder_lift, elbow_flex, wrist_flex)으로 자리 셋과 기울기 하나를 맞춘다.
  - 자리가 먼저다. 한 번 고칠 때의 변화는 dq = J⁺ e다. J는 그리퍼 끝의 야코비안(3행 4열), e는 목표까지의 오차이고,
    J⁺ = Jᵀ (J Jᵀ + λ² I)⁻¹, λ² = λ₀² + |e|²다. 오차가 클수록 감쇠가 커진다(Sugihara, 2011).
  - 기울기는 자리를 움직이지 않는 변화로만 맞춘다.
    기울기는 세 관절(shoulder_lift, elbow_flex, wrist_flex)의 합이다. 세 관절의 축이 나란하기 때문이다.
    합을 바꾸는 방향 s = (0, 1, 1, 1)에 (I - J⁺ J)를 곱해 자리를 그대로 두는 부분만 쓴다.
    여기의 J⁺는 감쇠가 없는 것(numpy.linalg.pinv)이다. 감쇠가 있는 J⁺로 만든 (I - J⁺ J)는 자리를 조금 움직인다.
    그래서 바라는 기울기로는 닿지 않는 자리에서는 기울기를 내주고 자리를 맞춘다.
    먼 상자 위에서 그리퍼가 기우는 까닭이다.
  - 한계에 닿아 더 갈 수 없는 관절은 빼고 한 번 더 푼다.
wrist_roll은 턱이 맞물리는 방향이 바라는 각도가 되게 따로 정한다. gripper는 연 정도 그대로다.

목표가 팔을 두고 달아나지 않게 두 가지를 한다.
  - 목표는 실제 그리퍼 끝에서 정해 둔 거리보다 멀어지지 않는다. 책상이나 상자에 막혔을 때 미는 힘이 쌓이지 않는다.
  - 역기구학이 닿지 못한 만큼은 목표에서 덜어 낸다. 팔이 닿지 않는 쪽으로 키를 계속 눌러도 목표가 쌓이지 않는다.

자세만 계산한다(mj_kinematics, mj_comPos, mj_jacSite). 힘과 속도는 계산하지 않는다.
"""

import math
from dataclasses import dataclass

import mujoco
import numpy
from hand_command_from_keys import HandCommand
from so101_table_scene import NAME_OF_THE_GRIPPER_SITE, NAMES_OF_THE_ARM_JOINTS

NUMBER_OF_POSITION_VALUES = 3
NUMBER_OF_JOINTS_THAT_PLACE_THE_HAND = 4
INDEX_OF_THE_PAN = 0
INDEX_OF_THE_WRIST_ROLL = 4
INDEX_OF_THE_GRIPPER = 5
INDEX_OF_THE_HEIGHT = 2
# 기울기를 바꾸는 방향: shoulder_pan은 기울기와 무관하고, 나머지 셋은 1라디안에 1라디안씩 바꾼다.
SHARE_OF_EACH_JOINT_IN_THE_PITCH = (0.0, 1.0, 1.0, 1.0)
# gripperframe의 축. x는 그리퍼가 가리키는 쪽(손목에서 끝으로), z는 두 턱이 맞물리는 방향이다.
COLUMN_OF_THE_POINTING_AXIS = 0
COLUMN_OF_THE_CLOSING_AXIS = 2

# 턱이 맞물리는 방향이 거의 위아래를 향하면(수평 성분이 이보다 짧으면) 위에서 본 각도를 정할 수 없다.
SHORTEST_HORIZONTAL_PART_TO_TELL_THE_DIRECTION = 0.2
# wrist_roll을 찾을 때 기울기를 재려고 돌려 보는 각도와, 고쳐 보는 횟수.
SMALL_ROLL_TO_MEASURE_THE_SLOPE = 0.01
CORRECTIONS_OF_THE_ROLL = 4
SMALLEST_SLOPE_TO_DIVIDE_BY = 1e-6
# 자리를 그대로 두고 기울기를 바꿀 여유가 이보다 작으면 기울기는 건드리지 않는다.
SMALLEST_ROOM_TO_CHANGE_THE_PITCH = 1e-6
# 고친 양이 이보다 작으면 더 고치지 않는다.
CHANGE_THAT_IS_TOO_SMALL_TO_GO_ON = 1e-7
# 관절이 한계에 닿았다고 보는 거리.
DISTANCE_FROM_A_LIMIT_THAT_COUNTS_AS_ON_IT = 1e-9


@dataclass(frozen=True)
class SettingsOfTheHandFollower:
    """손이 명령을 따르는 방식의 설정. 길이는 m, 각도는 라디안, 시간은 초다."""

    # 키를 누르고 있을 때 손이 움직이는 속도.
    speed_of_the_hand: float = 0.08
    # 키를 누르고 있을 때 그리퍼가 도는 속도.
    speed_of_the_turn: float = 1.0
    # 그리퍼가 열리고 닫히는 속도.
    speed_of_the_gripper: float = 2.0
    # 바라는 기울기. 그리퍼가 수평에서 아래로 숙인 각도이고, π/2면 책상을 똑바로 내려다본다.
    wanted_pitch: float = math.pi / 2
    # 그리퍼를 열었을 때와 닫았을 때의 목표 각도. 닫는 쪽은 로봇 파일의 아래 한계 가까이다.
    angle_of_the_open_gripper: float = 1.2
    angle_of_the_closed_gripper: float = -0.17
    # 손의 목표가 내려갈 수 있는 가장 낮은 높이. 책상의 윗면이 0이다.
    lowest_height_of_the_hand: float = 0.010
    # 손의 목표가 실제 그리퍼 끝보다 앞서갈 수 있는 가장 먼 거리.
    longest_lead_of_the_target: float = 0.03
    # 역기구학이 닿지 못했을 때 목표에 남겨 두는 거리.
    longest_miss_to_keep_in_the_target: float = 0.002
    # λ₀. 팔을 다 편 자세 근처에서 각도가 튀지 않게 한다.
    damping: float = 0.02
    # 한 번 고칠 때 한 관절이 움직일 수 있는 가장 큰 각도.
    largest_change_of_a_joint_in_one_correction: float = 0.2
    # 한 번 고칠 때 없애는 기울기 오차의 몫.
    share_of_the_pitch_error_to_remove_in_one_correction: float = 0.5
    # 목표 하나에 고치는 횟수의 상한.
    most_corrections_for_one_target: int = 30


@dataclass(frozen=True)
class AnswerOfTheHandFollower:
    """역기구학의 답: 관절 넷의 각도, 그 각도에서의 손의 자리, 남은 오차(m), 기울기(rad), 고친 횟수."""

    angles_of_the_four_joints: numpy.ndarray
    place_of_the_hand: numpy.ndarray
    error: float
    pitch: float
    number_of_corrections: int


def angle_between_minus_pi_and_pi(angle: float) -> float:
    """각도를 -π에서 π 사이의 같은 방향으로 옮긴다."""
    return math.atan2(math.sin(angle), math.cos(angle))


def pitch_of(angles_of_the_four_joints: numpy.ndarray) -> float:
    """그리퍼가 수평에서 아래로 숙인 각도. 나란한 세 관절의 합이다."""
    return float(numpy.dot(SHARE_OF_EACH_JOINT_IN_THE_PITCH, angles_of_the_four_joints))


class So101HandFollower:
    """손의 목표(자리, 턱의 방향, 연 정도)를 갖고 있다가, 명령을 받을 때마다 옮기고 관절 목표를 낸다."""

    def __init__(self, model: mujoco.MjModel, settings: SettingsOfTheHandFollower) -> None:
        self.model = model
        self.settings = settings
        # 자세를 계산해 보는 데만 쓰는 자리다. 시뮬레이션의 상태는 건드리지 않는다.
        self.scratch = mujoco.MjData(model)
        self.id_of_the_site = int(model.site(NAME_OF_THE_GRIPPER_SITE).id)
        self.addresses_of_the_positions = [int(model.joint(name).qposadr[0]) for name in NAMES_OF_THE_ARM_JOINTS]
        self.addresses_of_the_velocities = [int(model.joint(name).dofadr[0]) for name in NAMES_OF_THE_ARM_JOINTS]
        indices_of_the_actuators = [int(model.actuator(name).id) for name in NAMES_OF_THE_ARM_JOINTS]
        lowest_of_the_joints = numpy.array([model.joint(name).range[0] for name in NAMES_OF_THE_ARM_JOINTS])
        highest_of_the_joints = numpy.array([model.joint(name).range[1] for name in NAMES_OF_THE_ARM_JOINTS])
        # 목표는 관절의 범위와 모터가 받는 명령의 범위 둘 다의 안에 있어야 한다.
        self.lowest_angles = numpy.maximum(lowest_of_the_joints, model.actuator_ctrlrange[indices_of_the_actuators, 0])
        self.highest_angles = numpy.minimum(
            highest_of_the_joints, model.actuator_ctrlrange[indices_of_the_actuators, 1]
        )

        self.targets_of_the_joints = numpy.zeros(len(NAMES_OF_THE_ARM_JOINTS))
        self.target_of_the_hand = numpy.zeros(NUMBER_OF_POSITION_VALUES)
        self.wanted_direction_of_the_jaws = 0.0
        self.start_from(self.targets_of_the_joints)

    def start_from(self, angles_of_the_six_joints: numpy.ndarray) -> None:
        """팔이 이 각도에 있다고 보고 목표를 거기에 맞춘다. 새 시도를 시작할 때 부른다."""
        self.targets_of_the_joints = numpy.array(angles_of_the_six_joints, dtype=numpy.float64)
        self.target_of_the_hand = self.place_of_the_hand_at(self.targets_of_the_joints)
        self.wanted_direction_of_the_jaws = 0.0
        direction_now = self.direction_of_the_jaws_at(self.targets_of_the_joints)
        if direction_now is not None:
            self.wanted_direction_of_the_jaws = direction_now

    def put_the_scratch_arm_at(self, angles_of_the_six_joints: numpy.ndarray) -> None:
        """계산용 자리의 팔을 이 각도로 놓고 자세를 계산한다."""
        self.scratch.qpos[self.addresses_of_the_positions] = angles_of_the_six_joints
        mujoco.mj_kinematics(self.model, self.scratch)
        mujoco.mj_comPos(self.model, self.scratch)

    def place_of_the_hand_at(self, angles_of_the_six_joints: numpy.ndarray) -> numpy.ndarray:
        """이 각도에서 그리퍼 끝의 자리."""
        self.put_the_scratch_arm_at(angles_of_the_six_joints)
        return self.scratch.site_xpos[self.id_of_the_site].copy()

    def axis_of_the_hand_at(self, angles_of_the_six_joints: numpy.ndarray, column: int) -> numpy.ndarray:
        """이 각도에서 gripperframe의 축 하나(세계 좌표의 단위 벡터)."""
        self.put_the_scratch_arm_at(angles_of_the_six_joints)
        axes = self.scratch.site_xmat[self.id_of_the_site].reshape(NUMBER_OF_POSITION_VALUES, NUMBER_OF_POSITION_VALUES)
        return axes[:, column].copy()

    def direction_of_the_jaws_at(self, angles_of_the_six_joints: numpy.ndarray) -> float | None:
        """턱이 맞물리는 방향을 위에서 본 각도. 그 방향이 거의 위아래를 향해 정할 수 없으면 None."""
        closing_axis = self.axis_of_the_hand_at(angles_of_the_six_joints, COLUMN_OF_THE_CLOSING_AXIS)
        horizontal_part = math.hypot(closing_axis[0], closing_axis[1])
        if horizontal_part < SHORTEST_HORIZONTAL_PART_TO_TELL_THE_DIRECTION:
            return None
        return math.atan2(closing_axis[1], closing_axis[0])

    def jacobian_of_the_hand(self) -> numpy.ndarray:
        """계산용 자리의 지금 자세에서, 관절 넷에 대한 그리퍼 끝의 야코비안(3행 4열)."""
        jacobian_of_every_joint = numpy.zeros((NUMBER_OF_POSITION_VALUES, self.model.nv))
        mujoco.mj_jacSite(self.model, self.scratch, jacobian_of_every_joint, None, self.id_of_the_site)
        columns = self.addresses_of_the_velocities[:NUMBER_OF_JOINTS_THAT_PLACE_THE_HAND]
        return jacobian_of_every_joint[:, columns]

    def change_for_the_joints_that_may_move(
        self,
        jacobian: numpy.ndarray,
        error_of_the_place: numpy.ndarray,
        error_of_the_pitch: float,
        joints_that_may_move: numpy.ndarray,
    ) -> numpy.ndarray:
        """움직여도 되는 관절만으로 한 번 고칠 양을 구한다. 움직일 수 없는 관절의 자리에는 0이 들어간다."""
        change = numpy.zeros(NUMBER_OF_JOINTS_THAT_PLACE_THE_HAND)
        if not numpy.any(joints_that_may_move):
            return change
        jacobian_of_the_free_joints = jacobian[:, joints_that_may_move]

        squared_damping = self.settings.damping**2 + float(numpy.dot(error_of_the_place, error_of_the_place))
        matrix_to_invert = jacobian_of_the_free_joints @ jacobian_of_the_free_joints.T
        matrix_to_invert = matrix_to_invert + squared_damping * numpy.eye(NUMBER_OF_POSITION_VALUES)
        change_for_the_place = jacobian_of_the_free_joints.T @ numpy.linalg.solve(matrix_to_invert, error_of_the_place)

        number_of_free_joints = jacobian_of_the_free_joints.shape[1]
        part_that_keeps_the_place = numpy.eye(number_of_free_joints)
        part_that_keeps_the_place = part_that_keeps_the_place - (
            numpy.linalg.pinv(jacobian_of_the_free_joints) @ jacobian_of_the_free_joints
        )
        share_in_the_pitch = numpy.array(SHARE_OF_EACH_JOINT_IN_THE_PITCH)[joints_that_may_move]
        direction_that_changes_the_pitch = part_that_keeps_the_place @ share_in_the_pitch
        room_to_change_the_pitch = float(numpy.dot(share_in_the_pitch, direction_that_changes_the_pitch))
        change_for_the_pitch = numpy.zeros(number_of_free_joints)
        if room_to_change_the_pitch > SMALLEST_ROOM_TO_CHANGE_THE_PITCH:
            pitch_to_remove = self.settings.share_of_the_pitch_error_to_remove_in_one_correction * error_of_the_pitch
            change_for_the_pitch = direction_that_changes_the_pitch * (pitch_to_remove / room_to_change_the_pitch)

        change[joints_that_may_move] = change_for_the_place + change_for_the_pitch
        largest_change = float(numpy.max(numpy.abs(change)))
        if largest_change > self.settings.largest_change_of_a_joint_in_one_correction:
            change = change * (self.settings.largest_change_of_a_joint_in_one_correction / largest_change)
        return change

    def joints_that_would_leave_their_range(
        self, angles_of_the_four_joints: numpy.ndarray, change: numpy.ndarray
    ) -> numpy.ndarray:
        """한계에 닿아 있으면서 그 바깥으로 가려는 관절을 True로 표시한다."""
        lowest = self.lowest_angles[:NUMBER_OF_JOINTS_THAT_PLACE_THE_HAND]
        highest = self.highest_angles[:NUMBER_OF_JOINTS_THAT_PLACE_THE_HAND]
        on_the_lower_limit = angles_of_the_four_joints <= lowest + DISTANCE_FROM_A_LIMIT_THAT_COUNTS_AS_ON_IT
        on_the_upper_limit = angles_of_the_four_joints >= highest - DISTANCE_FROM_A_LIMIT_THAT_COUNTS_AS_ON_IT
        return (on_the_lower_limit & (change < 0.0)) | (on_the_upper_limit & (change > 0.0))

    def angles_that_put_the_hand_on(
        self, target_of_the_hand: numpy.ndarray, angles_to_start_from: numpy.ndarray
    ) -> AnswerOfTheHandFollower:
        """손이 목표 자리에 가는 관절 넷의 각도를 찾는다. 나머지 둘(wrist_roll, gripper)은 시작 각도 그대로 둔다."""
        angles = numpy.array(angles_to_start_from, dtype=numpy.float64)
        four_angles = angles[:NUMBER_OF_JOINTS_THAT_PLACE_THE_HAND].copy()
        lowest = self.lowest_angles[:NUMBER_OF_JOINTS_THAT_PLACE_THE_HAND]
        highest = self.highest_angles[:NUMBER_OF_JOINTS_THAT_PLACE_THE_HAND]
        number_of_corrections = 0
        for _ in range(self.settings.most_corrections_for_one_target):
            angles[:NUMBER_OF_JOINTS_THAT_PLACE_THE_HAND] = four_angles
            self.put_the_scratch_arm_at(angles)
            error_of_the_place = target_of_the_hand - self.scratch.site_xpos[self.id_of_the_site]
            error_of_the_pitch = self.settings.wanted_pitch - pitch_of(four_angles)
            jacobian = self.jacobian_of_the_hand()

            every_joint_may_move = numpy.ones(NUMBER_OF_JOINTS_THAT_PLACE_THE_HAND, dtype=bool)
            change = self.change_for_the_joints_that_may_move(
                jacobian, error_of_the_place, error_of_the_pitch, every_joint_may_move
            )
            joints_to_leave_out = self.joints_that_would_leave_their_range(four_angles, change)
            if numpy.any(joints_to_leave_out):
                change = self.change_for_the_joints_that_may_move(
                    jacobian, error_of_the_place, error_of_the_pitch, ~joints_to_leave_out
                )
            if float(numpy.max(numpy.abs(change))) < CHANGE_THAT_IS_TOO_SMALL_TO_GO_ON:
                break
            four_angles = numpy.clip(four_angles + change, lowest, highest)
            number_of_corrections += 1

        angles[:NUMBER_OF_JOINTS_THAT_PLACE_THE_HAND] = four_angles
        place_of_the_hand = self.place_of_the_hand_at(angles)
        error = float(numpy.linalg.norm(target_of_the_hand - place_of_the_hand))
        return AnswerOfTheHandFollower(
            angles_of_the_four_joints=four_angles,
            place_of_the_hand=place_of_the_hand,
            error=error,
            pitch=pitch_of(four_angles),
            number_of_corrections=number_of_corrections,
        )

    def roll_that_turns_the_jaws_to(self, wanted_direction: float, angles_of_the_six_joints: numpy.ndarray) -> float:
        """턱이 맞물리는 방향이 바라는 각도가 되는 wrist_roll을 찾는다. 정할 수 없는 자세에서는 지금 값을 돌려준다."""
        angles = numpy.array(angles_of_the_six_joints, dtype=numpy.float64)
        lowest = self.lowest_angles[INDEX_OF_THE_WRIST_ROLL]
        highest = self.highest_angles[INDEX_OF_THE_WRIST_ROLL]
        for _ in range(CORRECTIONS_OF_THE_ROLL):
            direction_now = self.direction_of_the_jaws_at(angles)
            if direction_now is None:
                break
            angles_a_little_further = angles.copy()
            angles_a_little_further[INDEX_OF_THE_WRIST_ROLL] += SMALL_ROLL_TO_MEASURE_THE_SLOPE
            direction_a_little_further = self.direction_of_the_jaws_at(angles_a_little_further)
            if direction_a_little_further is None:
                break
            slope = angle_between_minus_pi_and_pi(direction_a_little_further - direction_now)
            slope = slope / SMALL_ROLL_TO_MEASURE_THE_SLOPE
            if abs(slope) < SMALLEST_SLOPE_TO_DIVIDE_BY:
                break
            turn_still_to_make = angle_between_minus_pi_and_pi(wanted_direction - direction_now)
            roll = angles[INDEX_OF_THE_WRIST_ROLL] + turn_still_to_make / slope
            angles[INDEX_OF_THE_WRIST_ROLL] = float(numpy.clip(roll, lowest, highest))
        return float(angles[INDEX_OF_THE_WRIST_ROLL])

    def target_of_the_hand_after(
        self, command: HandCommand, place_of_the_hand_now: numpy.ndarray, seconds_of_one_step: float
    ) -> numpy.ndarray:
        """명령만큼 옮긴 손의 목표. 책상보다 낮아지지 않고, 실제 그리퍼 끝에서 정해 둔 거리보다 멀어지지 않는다."""
        distance_of_one_step = self.settings.speed_of_the_hand * seconds_of_one_step
        direction = numpy.array([command.forward, command.left, command.upward], dtype=numpy.float64)
        target = self.target_of_the_hand + distance_of_one_step * direction
        target[INDEX_OF_THE_HEIGHT] = max(target[INDEX_OF_THE_HEIGHT], self.settings.lowest_height_of_the_hand)

        lead = target - place_of_the_hand_now
        length_of_the_lead = float(numpy.linalg.norm(lead))
        if length_of_the_lead > self.settings.longest_lead_of_the_target:
            target = place_of_the_hand_now + lead * (self.settings.longest_lead_of_the_target / length_of_the_lead)
        return target

    def angle_of_the_gripper_after(self, command: HandCommand, seconds_of_one_step: float) -> float:
        """명령만큼 열거나 닫은 그리퍼의 목표 각도. 연 각도와 닫은 각도 사이에 머문다."""
        change = self.settings.speed_of_the_gripper * seconds_of_one_step * command.grip
        angle = self.targets_of_the_joints[INDEX_OF_THE_GRIPPER] + change
        lowest = max(self.settings.angle_of_the_closed_gripper, self.lowest_angles[INDEX_OF_THE_GRIPPER])
        highest = min(self.settings.angle_of_the_open_gripper, self.highest_angles[INDEX_OF_THE_GRIPPER])
        if command.grip == 0:
            # 명령이 없을 때는 지금 값을 그대로 둔다(시작 자세의 값이 닫은 각도보다 조금 열려 있어도 건드리지 않는다).
            return float(angle)
        return float(numpy.clip(angle, lowest, highest))

    def follow(
        self, command: HandCommand, place_of_the_hand_now: numpy.ndarray, seconds_of_one_step: float
    ) -> numpy.ndarray:
        """명령 하나를 따른다. 손의 목표를 옮기고, 거기에 맞는 관절 여섯 개의 목표 각도를 돌려준다.

        place_of_the_hand_now는 시뮬레이션(또는 실제 팔)에서 읽은 지금의 그리퍼 끝의 자리다.
        """
        target = self.target_of_the_hand_after(command, place_of_the_hand_now, seconds_of_one_step)
        answer = self.angles_that_put_the_hand_on(target, self.targets_of_the_joints)
        miss = target - answer.place_of_the_hand
        length_of_the_miss = float(numpy.linalg.norm(miss))
        if length_of_the_miss > self.settings.longest_miss_to_keep_in_the_target:
            shorter_miss = miss * (self.settings.longest_miss_to_keep_in_the_target / length_of_the_miss)
            target = answer.place_of_the_hand + shorter_miss
        self.target_of_the_hand = target

        targets = self.targets_of_the_joints.copy()
        targets[:NUMBER_OF_JOINTS_THAT_PLACE_THE_HAND] = answer.angles_of_the_four_joints
        targets[INDEX_OF_THE_GRIPPER] = self.angle_of_the_gripper_after(command, seconds_of_one_step)

        turn = self.settings.speed_of_the_turn * seconds_of_one_step * command.turn
        wanted_direction = angle_between_minus_pi_and_pi(self.wanted_direction_of_the_jaws + turn)
        targets[INDEX_OF_THE_WRIST_ROLL] = self.roll_that_turns_the_jaws_to(wanted_direction, targets)
        direction_reached = self.direction_of_the_jaws_at(targets)
        if direction_reached is not None:
            # wrist_roll이 한계에 닿아 다 돌지 못했으면, 바라는 방향을 실제로 간 데까지만 둔다.
            wanted_direction = direction_reached
        self.wanted_direction_of_the_jaws = wanted_direction

        self.targets_of_the_joints = targets
        return targets.copy()
