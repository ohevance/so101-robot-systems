"""역기구학(teleop_eval/inverse_kinematics_of_an_arm.py)의 테스트.

길이를 아는 작은 팔을 글로 적어 만들어 쓴다. 로봇 모델이 없어도 돈다.
작은 팔: 위팔 0.30m, 아래팔 0.25m, 손 0.15m. 관절은 돌리는 것 하나(pan)와 드는 것 셋(lift, elbow, wrist)이다.
손의 목표는 값이 셋이고 관절은 넷이라, 손을 그대로 두고도 팔꿈치와 손목의 자리를 바꿀 여유가 하나 있다.
팔 옆에는 공 하나(pillar)가 서 있다. 팔을 밀어내는 것을 시험하는 데 쓴다.
"""

import numpy
import pytest

mujoco = pytest.importorskip("mujoco")

import inverse_kinematics_of_an_arm as inverse_kinematics  # noqa: E402  mujoco가 없으면 위에서 건너뛰어야 한다.
from arms_of_so101_and_allex import KIND_OF_POINT_SITE, ArmToMeasure  # noqa: E402

ONE_MILLIMETER = 0.001
ONE_CENTIMETER = 0.01
LENGTH_OF_THE_SMALL_ARM = 0.70

SMALL_ARM = """
<mujoco>
  <worldbody>
    <body name="pillar" pos="0.313 0 0.488">
      <geom type="sphere" size="0.04"/>
    </body>
    <body name="turning" pos="0 0 0.5">
      <joint name="pan" type="hinge" axis="0 0 1" range="-170 170"/>
      <geom type="sphere" size="0.01"/>
      <body name="upper" pos="0 0 0">
        <joint name="lift" type="hinge" axis="0 1 0" range="-170 170"/>
        <geom type="capsule" size="0.015" fromto="0 0 0 0.30 0 0"/>
        <body name="lower" pos="0.30 0 0">
          <joint name="elbow" type="hinge" axis="0 1 0" range="-150 150"/>
          <geom type="capsule" size="0.015" fromto="0 0 0 0.25 0 0"/>
          <body name="palm" pos="0.25 0 0">
            <joint name="wrist" type="hinge" axis="0 1 0" range="-150 150"/>
            <geom type="capsule" size="0.015" fromto="0 0 0 0.15 0 0"/>
            <site name="hand" pos="0.15 0 0"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""
SMALL_ARM_TO_MEASURE = ArmToMeasure(
    name_of_the_robot="small arm",
    names_of_the_joints=("pan", "lift", "elbow", "wrist"),
    name_of_the_first_joint_of_the_shoulder="pan",
    name_of_the_joint_that_turns_the_upper_arm="lift",
    name_of_the_joint_of_the_elbow="elbow",
    name_of_the_joint_of_the_wrist="wrist",
    kind_of_the_hand_point=KIND_OF_POINT_SITE,
    name_of_the_hand_point="hand",
)
# 팔꿈치를 아래로 굽힌 자세. 여기서 아래의 목표로 가면 손목이 공을 지나간다.
ANGLES_TO_START_FROM = numpy.array([0.0, 0.5, -1.0, 0.5])
TARGET_BEHIND_THE_PILLAR = numpy.array([0.45, 0.0, 0.5])


def small_arm_that_follows(
    settings: inverse_kinematics.SettingsOfTheInverseKinematics,
) -> inverse_kinematics.ArmThatFollowsAHandTarget:
    model = mujoco.MjModel.from_xml_string(SMALL_ARM)
    return inverse_kinematics.ArmThatFollowsAHandTarget(model, SMALL_ARM_TO_MEASURE, settings)


def test_the_hand_reaches_a_target_inside_the_reach() -> None:
    arm = small_arm_that_follows(inverse_kinematics.SettingsOfTheInverseKinematics())
    arm.put_the_joints_at(ANGLES_TO_START_FROM)
    target = numpy.array([0.30, 0.20, 0.60])
    answer = arm.follow(target)
    assert answer.error <= inverse_kinematics.SettingsOfTheInverseKinematics().error_that_is_small_enough
    assert numpy.linalg.norm(answer.place_of_the_hand - target) == pytest.approx(answer.error)
    assert (
        0
        < answer.number_of_corrections
        <= inverse_kinematics.SettingsOfTheInverseKinematics().most_corrections_for_one_target
    )


def test_a_hand_already_at_the_target_needs_no_correction() -> None:
    arm = small_arm_that_follows(inverse_kinematics.SettingsOfTheInverseKinematics())
    arm.put_the_joints_at(ANGLES_TO_START_FROM)
    answer = arm.follow(arm.place_of_the_hand())
    assert answer.number_of_corrections == 0
    assert answer.angles_of_the_joints == pytest.approx(ANGLES_TO_START_FROM)


def test_the_jacobian_tells_how_the_hand_moves_when_one_joint_turns_a_little() -> None:
    arm = small_arm_that_follows(inverse_kinematics.SettingsOfTheInverseKinematics())
    arm.put_the_joints_at(ANGLES_TO_START_FROM)
    jacobian = arm.jacobian_of_the_hand().copy()
    hand_before = arm.place_of_the_hand()
    small_angle = 1e-6
    for number_of_the_joint in range(len(ANGLES_TO_START_FROM)):
        angles = ANGLES_TO_START_FROM.copy()
        angles[number_of_the_joint] += small_angle
        arm.put_the_joints_at(angles)
        measured = (arm.place_of_the_hand() - hand_before) / small_angle
        assert jacobian[:, number_of_the_joint] == pytest.approx(measured, abs=1e-5)


def test_the_angles_are_cut_to_the_limits_of_the_joints() -> None:
    arm = small_arm_that_follows(inverse_kinematics.SettingsOfTheInverseKinematics())
    arm.put_the_joints_at(numpy.array([0.0, 0.5, -1.0, 0.5]))
    assert not arm.a_joint_is_at_its_limit()
    arm.put_the_joints_at(numpy.array([9.0, 0.5, -9.0, 0.5]))
    angles = arm.angles_of_the_joints()
    assert angles[0] == pytest.approx(numpy.radians(170.0))
    assert angles[2] == pytest.approx(numpy.radians(-150.0))
    assert arm.a_joint_is_at_its_limit()


def test_one_correction_turns_no_joint_more_than_the_largest_change() -> None:
    settings = inverse_kinematics.SettingsOfTheInverseKinematics(largest_change_of_a_joint_in_one_correction=0.1)
    arm = small_arm_that_follows(settings)
    arm.put_the_joints_at(ANGLES_TO_START_FROM)
    change = arm.change_of_the_angles_toward(numpy.array([-0.40, 0.30, 0.80]))
    assert numpy.max(numpy.abs(change)) == pytest.approx(0.1)


def test_a_target_out_of_reach_leaves_the_part_that_cannot_be_reached() -> None:
    settings = inverse_kinematics.SettingsOfTheInverseKinematics(most_corrections_for_one_target=300)
    arm = small_arm_that_follows(settings)
    arm.put_the_joints_at(numpy.array([0.0, -0.5, 1.0, -0.5]))
    target = numpy.array([1.00, 0.0, 0.5])
    answer = arm.follow(target)
    assert numpy.all(numpy.isfinite(answer.angles_of_the_joints))
    assert answer.error == pytest.approx(1.00 - LENGTH_OF_THE_SMALL_ARM, abs=ONE_CENTIMETER)


def largest_move_of_the_hand_in_ten_more_corrections(
    arm: inverse_kinematics.ArmThatFollowsAHandTarget, target: numpy.ndarray
) -> float:
    """목표를 100번 고쳐 따라간 뒤, 열 번을 더 고치는 동안 손이 한 번에 움직인 가장 큰 거리(m)."""
    arm.put_the_joints_at(ANGLES_TO_START_FROM)
    for _ in range(5):
        arm.follow(target)
    largest_move = 0.0
    for _ in range(10):
        place_before = arm.place_of_the_hand()
        arm.put_the_joints_at(arm.angles_of_the_joints() + arm.change_of_the_angles_toward(target))
        largest_move = max(largest_move, float(numpy.linalg.norm(arm.place_of_the_hand() - place_before)))
    return largest_move


def test_the_arm_comes_to_rest_stretched_out_in_front_of_a_target_out_of_reach() -> None:
    arm = small_arm_that_follows(inverse_kinematics.SettingsOfTheInverseKinematics())
    target = numpy.array([1.00, 0.0, 0.5])
    largest_move = largest_move_of_the_hand_in_ten_more_corrections(arm, target)
    assert largest_move < ONE_MILLIMETER / 100
    assert arm.error_of_the_hand(target) == pytest.approx(1.00 - LENGTH_OF_THE_SMALL_ARM, abs=ONE_MILLIMETER)
    assert arm.angles_of_the_joints() == pytest.approx(numpy.zeros(4), abs=0.01)


def test_with_the_same_damping_everywhere_the_arm_keeps_moving_in_front_of_that_target() -> None:
    # 감쇠에 오차를 더하지 않으면(몫 0) 같은 목표 앞에서 팔이 멈추지 못한다. 오차를 더하게 된 까닭을 적어 두는 테스트다.
    settings = inverse_kinematics.SettingsOfTheInverseKinematics(share_of_the_squared_error_in_the_damping=0.0)
    arm = small_arm_that_follows(settings)
    largest_move = largest_move_of_the_hand_in_ten_more_corrections(arm, numpy.array([1.00, 0.0, 0.5]))
    assert largest_move > ONE_MILLIMETER


def test_a_body_in_none_of_the_parts_collides_with_nothing() -> None:
    model = mujoco.MjModel.from_xml_string(SMALL_ARM)
    parts = inverse_kinematics.parts_of_the_body_for_the_push(model, SMALL_ARM_TO_MEASURE)
    parts_without_the_rest = inverse_kinematics.PartsOfTheBodyForThePush(
        is_pushed=parts.is_pushed,
        is_below_the_elbow=parts.is_below_the_elbow,
        is_the_first_body_of_the_arm=parts.is_the_first_body_of_the_arm,
        is_the_rest_of_the_body=numpy.zeros(model.nbody, dtype=bool),
    )
    inverse_kinematics.let_only_the_arm_and_the_rest_of_the_body_collide(model, parts_without_the_rest, 0.03)
    assert not left_to_collide(model, "upper", "pillar")
    assert not left_to_collide(model, "lower", "pillar")
    assert left_to_collide(model, "lower", "turning")


def test_the_bodies_are_split_into_four_parts() -> None:
    arm = small_arm_that_follows(inverse_kinematics.SettingsOfTheInverseKinematics())
    parts_of_the_bodies = {}
    for name in ("pillar", "turning", "upper", "lower", "palm"):
        number_of_the_body = arm.model.body(name).id
        parts_of_the_bodies[name] = (
            bool(arm.parts.is_pushed[number_of_the_body]),
            bool(arm.parts.is_below_the_elbow[number_of_the_body]),
            bool(arm.parts.is_the_first_body_of_the_arm[number_of_the_body]),
            bool(arm.parts.is_the_rest_of_the_body[number_of_the_body]),
        )
    assert parts_of_the_bodies == {
        "pillar": (False, False, False, True),
        "turning": (False, False, True, False),
        "upper": (True, False, False, False),
        "lower": (True, True, False, False),
        "palm": (True, True, False, False),
    }


def left_to_collide(model: mujoco.MjModel, name_of_one_body: str, name_of_the_other_body: str) -> bool:
    """두 몸체의 첫 도형이 MuJoCo의 규칙으로 충돌을 계산하는 짝인지(한쪽의 contype과 다른 쪽의 conaffinity가 맞는지)."""
    one_geom = int(model.body(name_of_one_body).geomadr[0])
    other_geom = int(model.body(name_of_the_other_body).geomadr[0])
    one_way = int(model.geom_contype[one_geom]) & int(model.geom_conaffinity[other_geom])
    other_way = int(model.geom_contype[other_geom]) & int(model.geom_conaffinity[one_geom])
    return bool(one_way or other_way)


def test_only_the_two_kinds_of_pairs_are_left_to_collide() -> None:
    arm = small_arm_that_follows(inverse_kinematics.SettingsOfTheInverseKinematics())
    model = arm.model
    # 밀어낼 팔 ↔ 나머지 몸
    assert left_to_collide(model, "upper", "pillar")
    assert left_to_collide(model, "lower", "pillar")
    assert left_to_collide(model, "palm", "pillar")
    # 팔꿈치부터 아래 ↔ 팔의 첫 몸체
    assert left_to_collide(model, "lower", "turning")
    assert left_to_collide(model, "palm", "turning")
    # 계산하지 않는 짝: 위팔 ↔ 첫 몸체, 첫 몸체 ↔ 나머지 몸, 팔 ↔ 팔
    assert not left_to_collide(model, "upper", "turning")
    assert not left_to_collide(model, "turning", "pillar")
    assert not left_to_collide(model, "upper", "lower")
    assert not left_to_collide(model, "lower", "palm")


def test_the_arm_gets_the_margin_and_the_values_of_the_bodies_are_made_again() -> None:
    arm = small_arm_that_follows(inverse_kinematics.SettingsOfTheInverseKinematics())
    model = arm.model
    assert model.geom_margin[int(model.body("lower").geomadr[0])] == pytest.approx(0.03)
    assert model.geom_margin[int(model.body("pillar").geomadr[0])] == pytest.approx(0.0)
    # 몸체마다 들고 있는 표시와 여유도 함께 고쳐져야 한다(고치지 않으면 접촉의 일부가 잡히지 않는다).
    marks_of_the_arm_below_the_elbow = (
        inverse_kinematics.MARK_OF_THE_ARM | inverse_kinematics.MARK_OF_THE_ARM_BELOW_THE_ELBOW
    )
    assert model.body_contype[model.body("upper").id] == inverse_kinematics.MARK_OF_THE_ARM
    assert model.body_contype[model.body("lower").id] == marks_of_the_arm_below_the_elbow
    assert model.body_conaffinity[model.body("pillar").id] == inverse_kinematics.MARK_OF_THE_ARM
    assert model.body_conaffinity[model.body("turning").id] == inverse_kinematics.MARK_OF_THE_ARM_BELOW_THE_ELBOW
    assert model.body_contype[model.body("turning").id] == inverse_kinematics.NO_MARK
    assert model.body_margin[model.body("lower").id] == pytest.approx(0.03)
    assert model.body_margin[model.body("pillar").id] == pytest.approx(0.0)


def test_the_marks_stay_the_same_when_a_second_arm_is_made_on_the_same_model() -> None:
    model = mujoco.MjModel.from_xml_string(SMALL_ARM)
    settings = inverse_kinematics.SettingsOfTheInverseKinematics()
    inverse_kinematics.ArmThatFollowsAHandTarget(model, SMALL_ARM_TO_MEASURE, settings)
    marks_after_the_first = (model.geom_contype.copy(), model.geom_conaffinity.copy(), model.geom_margin.copy())
    inverse_kinematics.ArmThatFollowsAHandTarget(model, SMALL_ARM_TO_MEASURE, settings)
    assert model.geom_contype.tolist() == marks_after_the_first[0].tolist()
    assert model.geom_conaffinity.tolist() == marks_after_the_first[1].tolist()
    assert model.geom_margin == pytest.approx(marks_after_the_first[2])


def test_nothing_near_gives_the_distance_to_keep() -> None:
    arm = small_arm_that_follows(inverse_kinematics.SettingsOfTheInverseKinematics())
    arm.put_the_joints_at(numpy.array([1.5, 0.0, 0.0, 0.0]))
    assert arm.nearest_distance_to_the_rest_of_the_body() == pytest.approx(0.03)


def test_without_the_push_the_arm_goes_through_the_pillar_and_with_it_keeps_off() -> None:
    nearest_distances = {}
    errors = {}
    for strength in (0.0, 3.0):
        settings = inverse_kinematics.SettingsOfTheInverseKinematics(strength_of_the_push_away=strength)
        arm = small_arm_that_follows(settings)
        arm.put_the_joints_at(ANGLES_TO_START_FROM)
        for _ in range(40):
            answer = arm.follow(TARGET_BEHIND_THE_PILLAR)
        nearest_distances[strength] = arm.nearest_distance_to_the_rest_of_the_body()
        errors[strength] = answer.error
    assert nearest_distances[0.0] < 0.0
    assert nearest_distances[3.0] > ONE_CENTIMETER
    assert errors[0.0] < ONE_MILLIMETER
    assert errors[3.0] < ONE_MILLIMETER
