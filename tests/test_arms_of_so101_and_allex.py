"""두 팔을 재는 도구(teleop_eval/arms_of_so101_and_allex.py)의 테스트.

앞의 테스트들은 길이를 아는 작은 팔을 글로 적어 만들어 쓴다. 로봇 모델이 없어도 돈다.
뒤의 두 테스트는 SO-101 모델과 ALLEX 모델을 받은 곳에서만 돈다(fetch_so101_model.sh, fetch_allex_model.sh).
"""

import numpy
import pytest

mujoco = pytest.importorskip("mujoco")

import arms_of_so101_and_allex as arms  # noqa: E402  mujoco가 없으면 위에서 건너뛰어야 해서 그 뒤에 불러온다.

ONE_TENTH_OF_A_MILLIMETER = 0.0001
ONE_MILLIMETER = 0.001
CHANGE_OF_THE_FOREARM_OF_ALLEX = 0.011

# 길이를 아는 작은 팔: 위팔 0.30m, 아래팔 0.20m, 손 0.10m. 어깨를 돌리는 축(위아래)과 드는 축(좌우)은 0.05m 떨어져 있다.
SMALL_ARM = """
<mujoco>
  <worldbody>
    <body name="turning" pos="0 0 0.5">
      <joint name="pan" type="hinge" axis="0 0 1" range="-90 90"/>
      <geom type="sphere" size="0.01"/>
      <body name="upper" pos="0.05 0 0">
        <joint name="lift" type="hinge" axis="0 1 0" range="-90 90"/>
        <geom type="capsule" size="0.01" fromto="0 0 0 0.30 0 0"/>
        <body name="lower" pos="0.30 0 0">
          <joint name="elbow" type="hinge" axis="0 1 0" range="-120 120"/>
          <geom type="capsule" size="0.01" fromto="0 0 0 0.20 0 0"/>
          <body name="palm" pos="0.20 0 0">
            <joint name="wrist" type="hinge" axis="0 1 0" range="-90 90"/>
            <geom type="capsule" size="0.01" fromto="0 0 0 0.10 0 0"/>
            <site name="tip" pos="0.10 0 0"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""

THE_SMALL_ARM = arms.ArmToMeasure(
    name_of_the_robot="small arm",
    names_of_the_joints=("pan", "lift", "elbow", "wrist"),
    name_of_the_first_joint_of_the_shoulder="pan",
    name_of_the_joint_that_turns_the_upper_arm="lift",
    name_of_the_joint_of_the_elbow="elbow",
    name_of_the_joint_of_the_wrist="wrist",
    kind_of_the_hand_point=arms.KIND_OF_POINT_SITE,
    name_of_the_hand_point="tip",
)

needs_the_so101_model = pytest.mark.skipif(
    not (arms.FOLDER_OF_THE_SO101_MODEL / arms.NAME_OF_THE_SO101_FILE).is_file(),
    reason="SO-101 모델이 없습니다. reinforcement_learning/fetch_so101_model.sh를 먼저 실행하세요.",
)
needs_the_allex_model = pytest.mark.skipif(
    not (arms.FOLDER_OF_THE_ALLEX_MODEL / arms.NAME_OF_THE_ALLEX_FILE).is_file(),
    reason="ALLEX 모델이 없습니다. teleop_eval/fetch_allex_model.sh를 먼저 실행하세요.",
)


def model_of_the_small_arm() -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string(SMALL_ARM)


def test_the_foot_of_the_perpendicular_is_the_nearest_point_on_the_axis() -> None:
    point = numpy.array([1.0, 2.0, 3.0])
    foot = arms.foot_of_the_perpendicular(point, numpy.array([0.0, 0.0, 1.0]), numpy.array([0.0, 4.0, 0.0]))
    assert foot == pytest.approx([0.0, 2.0, 1.0])


def test_two_axes_that_meet_give_the_point_where_they_meet() -> None:
    meeting_point = arms.point_on_the_second_axis_nearest_to_the_first_axis(
        numpy.array([0.0, 0.0, 5.0]),
        numpy.array([0.0, 0.0, 1.0]),
        numpy.array([3.0, 0.0, 1.0]),
        numpy.array([1.0, 0.0, 0.0]),
    )
    assert meeting_point == pytest.approx([0.0, 0.0, 1.0])


def test_two_axes_that_pass_each_other_give_the_nearest_point_on_the_second() -> None:
    nearest_point = arms.point_on_the_second_axis_nearest_to_the_first_axis(
        numpy.array([0.0, 0.0, 0.0]),
        numpy.array([0.0, 0.0, 1.0]),
        numpy.array([0.05, 7.0, 0.5]),
        numpy.array([0.0, 1.0, 0.0]),
    )
    assert nearest_point == pytest.approx([0.05, 0.0, 0.5])


def test_two_parallel_axes_give_the_foot_of_the_perpendicular() -> None:
    nearest_point = arms.point_on_the_second_axis_nearest_to_the_first_axis(
        numpy.array([0.0, 2.0, 0.0]),
        numpy.array([0.0, 1.0, 0.0]),
        numpy.array([1.0, 9.0, 0.0]),
        numpy.array([0.0, 1.0, 0.0]),
    )
    assert nearest_point == pytest.approx([1.0, 2.0, 0.0])


def test_the_small_arm_measures_the_lengths_written_in_its_file() -> None:
    model = model_of_the_small_arm()
    points = arms.four_points_in_the_zero_pose(model, THE_SMALL_ARM)
    lengths = arms.lengths_between_the_four_points(points)
    assert points.shoulder == pytest.approx([0.05, 0.0, 0.5])
    assert lengths.upper_arm == pytest.approx(0.30, abs=ONE_TENTH_OF_A_MILLIMETER)
    assert lengths.forearm == pytest.approx(0.20, abs=ONE_TENTH_OF_A_MILLIMETER)
    assert lengths.hand == pytest.approx(0.10, abs=ONE_TENTH_OF_A_MILLIMETER)
    assert lengths.total() == pytest.approx(0.60, abs=ONE_TENTH_OF_A_MILLIMETER)


def test_the_lengths_do_not_change_when_the_arm_moves() -> None:
    model = model_of_the_small_arm()
    data = mujoco.MjData(model)
    points_on_the_arm = arms.points_fixed_to_the_arm(model, THE_SMALL_ARM)
    addresses = arms.addresses_of_the_joints(model, THE_SMALL_ARM)
    arms.put_the_arm_in_the_pose(model, data, addresses, numpy.array([0.7, -0.4, 1.1, -0.6]))
    lengths = arms.lengths_between_the_four_points(
        arms.four_points_of_the_arm(model, data, THE_SMALL_ARM, points_on_the_arm)
    )
    assert lengths.upper_arm == pytest.approx(0.30, abs=ONE_TENTH_OF_A_MILLIMETER)
    assert lengths.forearm == pytest.approx(0.20, abs=ONE_TENTH_OF_A_MILLIMETER)
    assert lengths.hand == pytest.approx(0.10, abs=ONE_TENTH_OF_A_MILLIMETER)


def test_the_shoulder_point_turns_with_the_first_joint() -> None:
    model = model_of_the_small_arm()
    data = mujoco.MjData(model)
    shoulder_on_the_arm = arms.shoulder_point_fixed_to_the_upper_arm(model, THE_SMALL_ARM)
    addresses = arms.addresses_of_the_joints(model, THE_SMALL_ARM)
    a_quarter_turn = numpy.pi / 2.0
    arms.put_the_arm_in_the_pose(model, data, addresses, numpy.array([a_quarter_turn, 0.3, 0.0, 0.0]))
    assert arms.place_in_the_world(data, shoulder_on_the_arm) == pytest.approx([0.0, 0.05, 0.5], abs=1e-9)


def test_the_hand_never_goes_farther_than_the_sum_of_the_lengths() -> None:
    model = model_of_the_small_arm()
    reach = arms.reach_of_the_arm(model, THE_SMALL_ARM, number_of_poses=3000, seed=1)
    assert reach.farthest() <= 0.60 + ONE_TENTH_OF_A_MILLIMETER
    assert reach.farthest() > 0.59
    assert reach.nearest() >= 0.0


def test_the_same_seed_gives_the_same_reach() -> None:
    model = model_of_the_small_arm()
    first = arms.reach_of_the_arm(model, THE_SMALL_ARM, number_of_poses=200, seed=7)
    again = arms.reach_of_the_arm(model, THE_SMALL_ARM, number_of_poses=200, seed=7)
    another = arms.reach_of_the_arm(model, THE_SMALL_ARM, number_of_poses=200, seed=8)
    assert numpy.array_equal(first.distances, again.distances)
    assert not numpy.array_equal(first.distances, another.distances)


def test_the_outline_keeps_the_nearest_and_the_farthest_of_each_direction() -> None:
    # 방향 하나(0~3도)에 점 서른 개를 놓는다. 거리는 0.20m에서 0.49m까지다. 다른 방향에는 점이 없다.
    distances = numpy.linspace(0.20, 0.49, 30)
    angles = numpy.radians(numpy.full(30, 1.5))
    reach = arms.ReachOfAnArm(
        horizontal_distances=distances * numpy.cos(angles),
        heights=distances * numpy.sin(angles),
        distances=distances,
    )
    outline = arms.outline_of_the_reach(reach)
    assert outline.angles_in_degrees == pytest.approx([1.5])
    assert outline.nearest_distances == pytest.approx([0.20])
    assert outline.farthest_distances == pytest.approx([0.49])


def test_a_direction_with_too_few_poses_is_left_out_of_the_outline() -> None:
    distances = numpy.linspace(0.20, 0.30, arms.FEWEST_POSES_IN_ONE_DIRECTION - 1)
    reach = arms.ReachOfAnArm(
        horizontal_distances=distances, heights=numpy.zeros(len(distances)) + 0.001, distances=distances
    )
    assert len(arms.outline_of_the_reach(reach).angles_in_degrees) == 0


@needs_the_so101_model
def test_the_so101_arm_measures_what_its_file_says() -> None:
    model = arms.read_the_model(arms.FOLDER_OF_THE_SO101_MODEL / arms.NAME_OF_THE_SO101_FILE)
    lengths = arms.lengths_between_the_four_points(arms.four_points_in_the_zero_pose(model, arms.ARM_OF_SO101))
    assert lengths.upper_arm == pytest.approx(0.1160, abs=ONE_MILLIMETER)
    assert lengths.forearm == pytest.approx(0.1350, abs=ONE_MILLIMETER)
    assert lengths.hand == pytest.approx(0.1597, abs=ONE_MILLIMETER)


@needs_the_allex_model
def test_the_shoulder_of_allex_stays_where_its_three_axes_meet() -> None:
    model = arms.read_the_model(arms.FOLDER_OF_THE_ALLEX_MODEL / arms.NAME_OF_THE_ALLEX_FILE)
    data = mujoco.MjData(model)
    shoulder_on_the_arm = arms.shoulder_point_fixed_to_the_upper_arm(model, arms.RIGHT_ARM_OF_ALLEX)
    addresses = arms.addresses_of_the_joints(model, arms.RIGHT_ARM_OF_ALLEX)
    mujoco.mj_kinematics(model, data)
    shoulder_in_the_zero_pose = arms.place_in_the_world(data, shoulder_on_the_arm)
    # 어깨를 옆으로 105도 든 자세: 어깨의 첫 축과 위팔을 돌리는 축이 나란해진다.
    # 자세마다 어깨의 점을 다시 찾으면 여기서 틀린 점이 나온다.
    arms.put_the_arm_in_the_pose(
        model, data, addresses, numpy.array([-0.8, numpy.radians(-105.0), 0.9, -1.2, 0.5, 0.2, -0.3])
    )
    points_on_the_arm = arms.points_fixed_to_the_arm(model, arms.RIGHT_ARM_OF_ALLEX)
    points = arms.four_points_of_the_arm(model, data, arms.RIGHT_ARM_OF_ALLEX, points_on_the_arm)
    lengths = arms.lengths_between_the_four_points(points)
    assert points.shoulder == pytest.approx(shoulder_in_the_zero_pose, abs=ONE_TENTH_OF_A_MILLIMETER)
    assert shoulder_in_the_zero_pose == pytest.approx([0.1015, -0.1865, 0.7030], abs=ONE_MILLIMETER)
    assert lengths.upper_arm == pytest.approx(0.2955, abs=ONE_MILLIMETER)


@needs_the_allex_model
def test_the_lengths_of_allex_hardly_change_when_the_arm_moves() -> None:
    model = arms.read_the_model(arms.FOLDER_OF_THE_ALLEX_MODEL / arms.NAME_OF_THE_ALLEX_FILE)
    data = mujoco.MjData(model)
    arm = arms.RIGHT_ARM_OF_ALLEX
    points_on_the_arm = arms.points_fixed_to_the_arm(model, arm)
    lengths_in_the_zero_pose = arms.lengths_between_the_four_points(arms.four_points_in_the_zero_pose(model, arm))
    lowest, highest = arms.limits_of_the_joints(model, arm)
    random_numbers = numpy.random.default_rng(4)
    for _ in range(200):
        angles = random_numbers.uniform(lowest, highest)
        arms.put_the_arm_in_the_pose(model, data, arms.addresses_of_the_joints(model, arm), angles)
        points = arms.four_points_of_the_arm(model, data, arm, points_on_the_arm)
        lengths = arms.lengths_between_the_four_points(points)
        assert lengths.upper_arm == pytest.approx(lengths_in_the_zero_pose.upper_arm, abs=ONE_TENTH_OF_A_MILLIMETER)
        # 손목의 두 축(Roll, Pitch)이 한 점에서 만나지 않아, 아래팔의 길이는 손목이 도는 만큼 실제로 조금 달라진다.
        assert lengths.forearm == pytest.approx(lengths_in_the_zero_pose.forearm, abs=CHANGE_OF_THE_FOREARM_OF_ALLEX)
        assert lengths.hand == pytest.approx(lengths_in_the_zero_pose.hand, abs=ONE_TENTH_OF_A_MILLIMETER)
