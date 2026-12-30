"""사람의 동작을 G1로 옮기는 부분의 테스트. G1의 모델과 받은 동작이 없으면 건너뛴다.

모델의 자리는 환경 변수 SO101_FILE_OF_THE_G1(g1_mjlab.xml), 동작은 fetch_the_human_motions.sh가 받는 곳이다.
"""

import os
from pathlib import Path

import mujoco
import numpy
import pytest

FILE_OF_THE_ROBOT = Path(os.environ.get("SO101_FILE_OF_THE_G1", ""))
if not FILE_OF_THE_ROBOT.is_file():
    pytest.skip("G1의 모델이 없습니다(SO101_FILE_OF_THE_G1).", allow_module_level=True)

import move_a_motion_to_the_g1  # noqa: E402
from check_of_the_moved_motion import SolesOfTheG1, angles_between_the_limbs, check_the_motion  # noqa: E402
from footsteps_of_a_person import at_even_times  # noqa: E402
from human_motion_on_the_g1 import (  # noqa: E402
    SMALLEST_GAP,
    G1ThatFollowsAPerson,
    directions_of,
    turn_as_a_vector,
)
from motion_capture_file import read_the_motion  # noqa: E402

FOLDER_OF_THE_MOTIONS = Path(move_a_motion_to_the_g1.__file__).parent / "external" / "human_motions"
WALK = FOLDER_OF_THE_MOTIONS / "36_02.bvh"
needs_the_walk = pytest.mark.skipif(not WALK.is_file(), reason="사람의 동작을 받지 않았습니다.")


@pytest.fixture(scope="module")
def robot() -> G1ThatFollowsAPerson:
    return G1ThatFollowsAPerson(mujoco.MjModel.from_xml_path(str(FILE_OF_THE_ROBOT)))


@pytest.fixture(scope="module")
def moved_walk(robot: G1ThatFollowsAPerson) -> tuple:
    motion = move_a_motion_to_the_g1.part_of(at_even_times(read_the_motion(WALK)), 2.0, 5.0)
    poses, footsteps = move_a_motion_to_the_g1.move_the_motion(robot, motion)
    return motion, poses, footsteps


def test_a_quarter_turn_is_a_vector_along_its_axis() -> None:
    turn = numpy.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    assert turn_as_a_vector(turn) == pytest.approx([0.0, 0.0, numpy.pi / 2])


def test_the_size_of_the_robot_is_read_from_its_model(robot: G1ThatFollowsAPerson) -> None:
    robot.data.qpos[:] = 0.0
    robot.data.qpos[3] = 1.0
    mujoco.mj_kinematics(robot.model, robot.data)
    body = move_a_motion_to_the_g1.body_of(robot)
    assert body.length_of_the_leg == pytest.approx(0.624, abs=0.005)
    assert body.half_width_of_the_hips == pytest.approx(0.119, abs=0.002)
    assert body.height_of_the_ankle == pytest.approx(0.035, abs=0.005)


@needs_the_walk
def test_the_limbs_of_the_robot_point_where_those_of_the_person_do(
    robot: G1ThatFollowsAPerson, moved_walk: tuple
) -> None:
    motion, poses, _ = moved_walk
    assert numpy.mean(angles_between_the_limbs(robot, poses, directions_of(motion))) < 5.0


@needs_the_walk
def test_the_soles_neither_sink_nor_slip(robot: G1ThatFollowsAPerson, moved_walk: tuple) -> None:
    motion, poses, footsteps = moved_walk
    check = check_the_motion(robot, poses, footsteps, directions_of(motion), motion.seconds_of_a_frame)
    assert check.passes
    assert check.deepest_sole_in_centimeters > -1.0
    assert check.slip_while_standing_in_centimeters_per_second < 5.0
    lowest = SolesOfTheG1(robot).lowest_points(poses)
    assert numpy.abs(lowest[footsteps.stands]).mean() < 0.01


@needs_the_walk
def test_the_joints_stay_in_their_range_and_the_parts_apart(robot: G1ThatFollowsAPerson, moved_walk: tuple) -> None:
    _, poses, _ = moved_walk
    joints = poses[:, 7:]
    assert numpy.all(joints >= robot.model.jnt_range[1:, 0] - 1e-9)
    assert numpy.all(joints <= robot.model.jnt_range[1:, 1] + 1e-9)
    data = mujoco.MjData(robot.model)
    for pose in poses[::10]:
        data.qpos[:] = pose
        mujoco.mj_forward(robot.model, data)
        gaps = [contact.dist for contact in data.contact]
        assert min(gaps, default=SMALLEST_GAP) > -0.005


@needs_the_walk
def test_the_file_has_the_direction_in_the_order_x_y_z_w(tmp_path: Path, moved_walk: tuple) -> None:
    _, poses, _ = moved_walk
    path = tmp_path / "walk.csv"
    move_a_motion_to_the_g1.save_the_poses(path, poses)
    rows = numpy.loadtxt(path, delimiter=",")
    assert rows.shape == (len(poses), 36)
    assert rows[:, 6] == pytest.approx(poses[:, 3], abs=1e-6)
    assert rows[:, 3:6] == pytest.approx(poses[:, 4:7], abs=1e-6)
