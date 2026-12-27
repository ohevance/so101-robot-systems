"""손이 가야 할 자리를 주면 팔의 관절 각도를 찾는다(역기구학). 감쇠 최소제곱법을 직접 쓴 것이다.

리타겟팅에서 쓴다. 한 로봇의 손이 간 자리를 다른 로봇의 손의 목표로 삼고,
그 목표에 이르는 각도를 여기서 찾는다.

한 번 고치기:
  1. 지금 자세에서 손의 자리와, 손의 야코비안 J를 계산한다. J는 3행(x, y, z)이고 열은 팔의 관절 수다.
     J의 한 열은 "그 관절을 1라디안 돌리면 손이 어느 쪽으로 몇 m 가는가"다.
  2. 오차 e = 목표 - 손의 자리.
  3. 각도를 고칠 양 dq = J⁺ e, 여기서 J⁺ = Jᵀ (J Jᵀ + λ² I)⁻¹.
     λ(감쇠)가 0이면 e를 한 번에 없애는 가장 작은 dq다. 팔을 다 편 자세 근처에서는 J Jᵀ가 0에 가까워져 dq가 터지는데,
     λ²를 더해 이를 막는다. 대신 한 번에 없애는 오차가 조금 줄어든다.
     λ²는 고정된 값이 아니라 λ₀² + |e|²로 둔다. 목표가 멀수록(오차가 클수록) 감쇠가 커진다.
     고정된 λ로는 닿을 수 없는 목표 앞에서 팔이 멈추지 못하고 계속 움직였다(재어 확인한 것이다).
     오차의 제곱을 감쇠에 쓰는 것은 Sugihara(2011, IEEE Transactions on Robotics 27(5))의 방법이다.
     |e|²에 곱하는 몫은 0, 0.25, 0.5, 1.0, 2.0을 돌려 보고 정했다. 0.25까지는 팔이 멈추지 않고 0.5부터 멈춘다.
     멈추지 않는 값에서 한 칸 떨어진 1.0을 쓴다. 목표 가까이에서는 λ₀와 거의 같아 손끝 추적 오차는 달라지지 않는다.
  4. (팔을 몸에서 밀어내기를 켰을 때) 팔이 몸의 다른 부분에 정해 둔 거리보다 가까우면, 가까운 점을 멀어지는 쪽으로
     보내는 각도의 변화 p를 구해 dq에 (I - J⁺ J) p를 더한다. (I - J⁺ J)는 손을 움직이지 않는 변화만 남긴다.
     관절이 7개이고 손의 목표는 값 3개라서, 손을 그대로 두고도 팔꿈치의 자리를 바꿀 여유가 있다.
  5. dq의 가장 큰 값이 정해 둔 폭을 넘으면 방향은 그대로 두고 크기를 줄인다.
  6. 각도를 관절의 한계 안으로 자른다.
이것을 오차가 정해 둔 값보다 작아지거나 정해 둔 횟수가 될 때까지 되풀이한다.

자세만 계산한다(mj_kinematics, mj_comPos, mj_collision). 힘과 속도는 계산하지 않는다.
"""

from dataclasses import dataclass

import mujoco
import numpy
from arms_of_so101_and_allex import (
    KIND_OF_POINT_SITE,
    ArmToMeasure,
    addresses_of_the_joints,
    hand_point_of_the_arm,
    limits_of_the_joints,
)

NUMBER_OF_POSITION_VALUES = 3
NUMBER_OF_THE_WORLD_BODY = 0
# 충돌을 정해 둔 짝 사이에서만 계산하게 하는 표시(MuJoCo의 contype, conaffinity에 쓰는 비트).
# MuJoCo는 한쪽의 contype과 다른 쪽의 conaffinity에 같은 비트가 있을 때만 두 도형의 충돌을 계산한다.
MARK_OF_THE_ARM = 2
MARK_OF_THE_ARM_BELOW_THE_ELBOW = 4
NO_MARK = 0


@dataclass(frozen=True)
class SettingsOfTheInverseKinematics:
    """역기구학의 설정. 길이는 m, 각도는 라디안이다."""

    # λ₀. 팔을 다 편 자세 근처에서 각도가 터지지 않게 하는 값이다.
    damping: float = 0.05
    # 감쇠에 더하는 오차의 몫: λ² = damping² + (이 값) × |e|². 0이면 감쇠가 늘 같다.
    share_of_the_squared_error_in_the_damping: float = 1.0
    # 한 번 고칠 때 한 관절이 움직일 수 있는 가장 큰 각도.
    largest_change_of_a_joint_in_one_correction: float = 0.2
    # 오차가 이보다 작으면 그만 고친다.
    error_that_is_small_enough: float = 0.0005
    # 목표 하나에 고치는 횟수의 상한.
    most_corrections_for_one_target: int = 20
    # 팔과 나머지 몸 사이에 두려는 거리. 이보다 가까운 점을 밀어낸다.
    distance_to_keep_from_the_rest_of_the_body: float = 0.03
    # 밀어내는 세기. 0이면 밀어내지 않는다(손의 목표만 따른다).
    strength_of_the_push_away: float = 0.0


@dataclass(frozen=True)
class AnswerOfTheInverseKinematics:
    """목표 하나에 대한 답: 찾은 각도, 그 각도에서의 손의 자리, 남은 오차(m), 고친 횟수."""

    angles_of_the_joints: numpy.ndarray
    place_of_the_hand: numpy.ndarray
    error: float
    number_of_corrections: int


def bodies_from_the_joint_down(model: mujoco.MjModel, name_of_the_joint: str) -> numpy.ndarray:
    """몸체마다, 준 관절이 달린 몸체이거나 그 아래(손과 손가락까지)에 달린 몸체인지."""
    body_of_the_joint = int(model.joint(name_of_the_joint).bodyid[0])
    is_below = numpy.zeros(model.nbody, dtype=bool)
    for number_of_the_body in range(model.nbody):
        ancestor = number_of_the_body
        while ancestor != NUMBER_OF_THE_WORLD_BODY and ancestor != body_of_the_joint:
            ancestor = int(model.body_parentid[ancestor])
        is_below[number_of_the_body] = ancestor == body_of_the_joint
    return is_below


@dataclass(frozen=True)
class PartsOfTheBodyForThePush:
    """팔을 몸에서 밀어낼 때 몸체가 맡는 역할. 몸체마다 참/거짓이다.

    밀어낼 팔          팔의 둘째 관절이 달린 몸체부터 아래(손과 손가락까지).
    팔꿈치부터 아래     밀어낼 팔 가운데 팔꿈치 관절이 달린 몸체부터 아래.
    팔의 첫 몸체       팔의 첫 관절이 달린 몸체.
    나머지 몸          팔에 속하지 않는 몸체 전부(몸통, 목, 반대쪽 팔, 다리).

    충돌을 계산하는 짝은 둘이다(재어 보고 정한 것이다).
      밀어낼 팔 ↔ 나머지 몸
      팔꿈치부터 아래 ↔ 팔의 첫 몸체   팔을 접으면 아래팔과 손이 자기 어깨에 닿을 수 있다.
    계산하지 않는 짝:
      팔의 첫 몸체 ↔ 나머지 몸   첫 몸체를 움직이는 관절은 첫 관절 하나인데, 그 관절을 한계에서 한계까지 돌려도
                               목과 몸통에 겹치지 않게 만들어져 있다. 밀어낼 것이 없다.
      위팔 ↔ 팔의 첫 몸체       어깨의 관절들을 한계에서 한계까지 돌려도 겹치지 않게 만들어져 있고, 늘 3cm 안에 있다.
                               짝으로 두면 밀어도 멀어질 수 없는 것을 계속 밀게 된다.
      팔 ↔ 팔, 몸 ↔ 몸         이 일에 필요 없다(손가락과 손가락, 다리와 다리).
    """

    is_pushed: numpy.ndarray
    is_below_the_elbow: numpy.ndarray
    is_the_first_body_of_the_arm: numpy.ndarray
    is_the_rest_of_the_body: numpy.ndarray


def parts_of_the_body_for_the_push(model: mujoco.MjModel, arm: ArmToMeasure) -> PartsOfTheBodyForThePush:
    belongs_to_the_arm = bodies_from_the_joint_down(model, arm.names_of_the_joints[0])
    is_pushed = bodies_from_the_joint_down(model, arm.names_of_the_joints[1])
    return PartsOfTheBodyForThePush(
        is_pushed=is_pushed,
        is_below_the_elbow=bodies_from_the_joint_down(model, arm.name_of_the_joint_of_the_elbow),
        is_the_first_body_of_the_arm=numpy.logical_and(belongs_to_the_arm, numpy.logical_not(is_pushed)),
        is_the_rest_of_the_body=numpy.logical_not(belongs_to_the_arm),
    )


def let_only_the_arm_and_the_rest_of_the_body_collide(
    model: mujoco.MjModel, parts: PartsOfTheBodyForThePush, distance_to_keep: float
) -> None:
    """모델을 고쳐, 충돌 계산이 정해 둔 두 짝(PartsOfTheBodyForThePush의 설명) 사이에서만 일어나게 한다.

    필요 없는 짝을 빼면 한 번의 충돌 계산이 훨씬 가벼워진다.
    팔의 도형에는 여유(margin)를 줘서, 겹치기 전에 정해 둔 거리 안에 들어오면 접촉으로 잡히게 한다.
    충돌용이 아닌 도형(보이기만 하는 것)은 그대로 둔다.
    """
    for number_of_the_geom in range(model.ngeom):
        collides_with_nothing = (
            model.geom_contype[number_of_the_geom] == NO_MARK and model.geom_conaffinity[number_of_the_geom] == NO_MARK
        )
        if collides_with_nothing:
            continue
        number_of_the_body = model.geom_bodyid[number_of_the_geom]
        if parts.is_pushed[number_of_the_body]:
            model.geom_contype[number_of_the_geom] = MARK_OF_THE_ARM
            if parts.is_below_the_elbow[number_of_the_body]:
                model.geom_contype[number_of_the_geom] = MARK_OF_THE_ARM | MARK_OF_THE_ARM_BELOW_THE_ELBOW
            model.geom_conaffinity[number_of_the_geom] = NO_MARK
            model.geom_margin[number_of_the_geom] = distance_to_keep
        elif parts.is_the_first_body_of_the_arm[number_of_the_body]:
            model.geom_contype[number_of_the_geom] = NO_MARK
            model.geom_conaffinity[number_of_the_geom] = MARK_OF_THE_ARM_BELOW_THE_ELBOW
        elif parts.is_the_rest_of_the_body[number_of_the_body]:
            model.geom_contype[number_of_the_geom] = NO_MARK
            model.geom_conaffinity[number_of_the_geom] = MARK_OF_THE_ARM
        else:
            # 네 역할 어디에도 들지 않은 몸체의 도형은 아무것과도 충돌하지 않는다.
            model.geom_contype[number_of_the_geom] = NO_MARK
            model.geom_conaffinity[number_of_the_geom] = NO_MARK
    # MuJoCo는 몸체마다 그 도형들의 표시를 합친 값과 여유의 가장 큰 값을 따로 들고, 몸체끼리 먼저 거른다.
    # 모델을 읽을 때 한 번 계산해 둔 값이라, 도형의 값을 고친 뒤에는 그 셋도 함께 고쳐야 한다.
    # (고치지 않으면 몸체 단계에서 걸러져 팔과 몸의 접촉 일부가 잡히지 않는다.)
    model.body_contype[:] = NO_MARK
    model.body_conaffinity[:] = NO_MARK
    model.body_margin[:] = 0.0
    for number_of_the_geom in range(model.ngeom):
        number_of_the_body = model.geom_bodyid[number_of_the_geom]
        model.body_contype[number_of_the_body] |= model.geom_contype[number_of_the_geom]
        model.body_conaffinity[number_of_the_body] |= model.geom_conaffinity[number_of_the_geom]
        model.body_margin[number_of_the_body] = max(
            model.body_margin[number_of_the_body], model.geom_margin[number_of_the_geom]
        )


class ArmThatFollowsAHandTarget:
    """팔 하나와 그 자세. 손의 목표를 주면 관절을 고쳐 손을 그리로 보낸다.

    앞의 목표에서 찾은 자세를 간직하고, 다음 목표는 그 자세에서 고치기 시작한다.
    목표가 조금씩 움직이면 몇 번만 고쳐도 된다.
    받은 모델의 충돌 설정을 고쳐 쓴다(let_only_the_arm_and_the_rest_of_the_body_collide).
    그래서 모델은 이 일에만 쓸 것을 따로 읽어서 넘긴다.
    """

    def __init__(self, model: mujoco.MjModel, arm: ArmToMeasure, settings: SettingsOfTheInverseKinematics) -> None:
        self.model = model
        self.data = mujoco.MjData(model)
        self.arm = arm
        self.settings = settings
        self.addresses_of_the_angles = addresses_of_the_joints(model, arm)
        self.addresses_of_the_speeds = []
        for name in arm.names_of_the_joints:
            self.addresses_of_the_speeds.append(int(model.joint(name).dofadr[0]))
        self.lowest_angles, self.highest_angles = limits_of_the_joints(model, arm)
        self.parts = parts_of_the_body_for_the_push(model, arm)
        let_only_the_arm_and_the_rest_of_the_body_collide(
            model, self.parts, settings.distance_to_keep_from_the_rest_of_the_body
        )
        self.jacobian_of_the_position = numpy.zeros((NUMBER_OF_POSITION_VALUES, model.nv))
        self.jacobian_of_a_near_point = numpy.zeros((NUMBER_OF_POSITION_VALUES, model.nv))
        self.put_the_joints_at(numpy.zeros(len(arm.names_of_the_joints)))

    def pushes_the_arm_away_from_the_body(self) -> bool:
        return self.settings.strength_of_the_push_away > 0.0

    def put_the_joints_at(self, angles_of_the_joints: numpy.ndarray) -> None:
        """팔의 관절을 준 각도(한계 안으로 자른 값)로 놓고, 몸체의 자리와 야코비안에 쓰는 값을 다시 계산한다."""
        angles_inside_the_limits = numpy.clip(angles_of_the_joints, self.lowest_angles, self.highest_angles)
        self.data.qpos[self.addresses_of_the_angles] = angles_inside_the_limits
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    def angles_of_the_joints(self) -> numpy.ndarray:
        return self.data.qpos[self.addresses_of_the_angles].copy()

    def place_of_the_hand(self) -> numpy.ndarray:
        return hand_point_of_the_arm(self.model, self.data, self.arm).copy()

    def a_joint_is_at_its_limit(self) -> bool:
        angles = self.angles_of_the_joints()
        return bool(numpy.any(angles <= self.lowest_angles) or numpy.any(angles >= self.highest_angles))

    def jacobian_of_the_hand(self) -> numpy.ndarray:
        """손의 야코비안에서 팔의 관절에 해당하는 열만 뽑은 것. 모양은 (3, 관절 수)다."""
        if self.arm.kind_of_the_hand_point == KIND_OF_POINT_SITE:
            number_of_the_site = self.model.site(self.arm.name_of_the_hand_point).id
            mujoco.mj_jacSite(self.model, self.data, self.jacobian_of_the_position, None, number_of_the_site)
        else:
            number_of_the_body = self.model.body(self.arm.name_of_the_hand_point).id
            mujoco.mj_jacBody(self.model, self.data, self.jacobian_of_the_position, None, number_of_the_body)
        return self.jacobian_of_the_position[:, self.addresses_of_the_speeds]

    def nearest_distance_to_the_rest_of_the_body(self) -> float:
        """팔과 나머지 몸 사이의 가장 가까운 거리(m). 겹쳤으면 음수이고 그 크기가 겹친 깊이다.

        아래팔과 손에게는 팔의 첫 몸체도 '나머지 몸'에 든다(계산하는 짝은 PartsOfTheBodyForThePush의 설명에 있다).
        정해 둔 거리보다 먼 것은 접촉으로 잡히지 않는다. 그때는 정해 둔 거리를 돌려준다.
        """
        mujoco.mj_collision(self.model, self.data)
        nearest = self.settings.distance_to_keep_from_the_rest_of_the_body
        for number_of_the_contact in range(self.data.ncon):
            nearest = min(nearest, float(self.data.contact[number_of_the_contact].dist))
        return nearest

    def push_away_from_the_rest_of_the_body(self) -> numpy.ndarray:
        """팔이 몸의 다른 부분에 가까운 곳마다, 그 점을 멀어지는 쪽으로 보내는 각도의 변화를 더한 것.

        접촉 하나의 방향(frame의 첫 축)은 첫 도형에서 둘째 도형을 향한다. 팔의 도형이 첫째면 그 반대쪽으로,
        둘째면 그쪽으로 민다. 세기는 정해 둔 거리에서 모자란 만큼이다. 가까운 곳이 없으면 0이다.
        """
        mujoco.mj_collision(self.model, self.data)
        push = numpy.zeros(len(self.addresses_of_the_angles))
        for number_of_the_contact in range(self.data.ncon):
            contact = self.data.contact[number_of_the_contact]
            body_of_the_first_geom = int(self.model.geom_bodyid[contact.geom1])
            body_of_the_second_geom = int(self.model.geom_bodyid[contact.geom2])
            direction_from_the_first_to_the_second = contact.frame[:NUMBER_OF_POSITION_VALUES]
            if self.parts.is_pushed[body_of_the_first_geom]:
                body_of_the_arm = body_of_the_first_geom
                direction_away = -direction_from_the_first_to_the_second
            else:
                body_of_the_arm = body_of_the_second_geom
                direction_away = direction_from_the_first_to_the_second
            mujoco.mj_jac(self.model, self.data, self.jacobian_of_a_near_point, None, contact.pos, body_of_the_arm)
            jacobian_of_the_point = self.jacobian_of_a_near_point[:, self.addresses_of_the_speeds]
            shortage = self.settings.distance_to_keep_from_the_rest_of_the_body - float(contact.dist)
            push += self.settings.strength_of_the_push_away * shortage * (jacobian_of_the_point.T @ direction_away)
        return push

    def change_of_the_angles_toward(self, target_of_the_hand: numpy.ndarray) -> numpy.ndarray:
        """지금 자세에서 손을 목표 쪽으로 보내는 각도의 변화(감쇠 최소제곱). 폭을 넘으면 크기를 줄인다."""
        error = target_of_the_hand - self.place_of_the_hand()
        jacobian = self.jacobian_of_the_hand()
        squared_damping = self.settings.damping**2 + self.settings.share_of_the_squared_error_in_the_damping * float(
            error @ error
        )
        damped = jacobian @ jacobian.T + squared_damping * numpy.eye(NUMBER_OF_POSITION_VALUES)
        damped_inverse_of_the_jacobian = jacobian.T @ numpy.linalg.inv(damped)
        change = damped_inverse_of_the_jacobian @ error
        if self.pushes_the_arm_away_from_the_body():
            push = self.push_away_from_the_rest_of_the_body()
            changes_that_leave_the_hand_alone = numpy.eye(len(push)) - damped_inverse_of_the_jacobian @ jacobian
            change = change + changes_that_leave_the_hand_alone @ push
        largest = float(numpy.max(numpy.abs(change)))
        if largest > self.settings.largest_change_of_a_joint_in_one_correction:
            change = change * (self.settings.largest_change_of_a_joint_in_one_correction / largest)
        return change

    def error_of_the_hand(self, target_of_the_hand: numpy.ndarray) -> float:
        return float(numpy.linalg.norm(target_of_the_hand - self.place_of_the_hand()))

    def follow(self, target_of_the_hand: numpy.ndarray) -> AnswerOfTheInverseKinematics:
        """지금 자세에서 시작해 손을 목표로 보낸다. 오차가 충분히 작아지거나 횟수가 다 되면 멈춘다.

        팔을 몸에서 밀어내기를 켰으면 오차가 이미 작아도 한 번은 고친다(손이 제자리여도 팔꿈치가 몸에 가까울 수 있다).
        """
        number_of_corrections = 0
        must_correct_once_more = self.pushes_the_arm_away_from_the_body()
        error = self.error_of_the_hand(target_of_the_hand)
        while number_of_corrections < self.settings.most_corrections_for_one_target:
            if error <= self.settings.error_that_is_small_enough and not must_correct_once_more:
                break
            change = self.change_of_the_angles_toward(target_of_the_hand)
            self.put_the_joints_at(self.angles_of_the_joints() + change)
            number_of_corrections += 1
            must_correct_once_more = False
            error = self.error_of_the_hand(target_of_the_hand)
        return AnswerOfTheInverseKinematics(
            angles_of_the_joints=self.angles_of_the_joints(),
            place_of_the_hand=self.place_of_the_hand(),
            error=error,
            number_of_corrections=number_of_corrections,
        )
