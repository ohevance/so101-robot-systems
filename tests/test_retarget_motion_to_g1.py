"""사람의 동작을 G1의 동작으로 바르게 바꾸는지 확인한다. G1의 모델이나 사람의 동작 파일이 없으면 건너뛴다.

모델의 경로는 환경 변수 SO101_FILE_OF_THE_G1(g1_mjlab.xml)에 적는다. 동작은 fetch_the_human_motions.sh가 내려받은
폴더에서 읽는다.
"""

import os
from pathlib import Path

import mujoco
import numpy
import pytest

G1_MODEL_PATH = Path(os.environ.get("SO101_FILE_OF_THE_G1", ""))
if not G1_MODEL_PATH.is_file():
    pytest.skip("G1의 모델이 없습니다(SO101_FILE_OF_THE_G1).", allow_module_level=True)

import retarget_motion_to_g1  # noqa: E402
from footstep_retargeting import resample_motion  # noqa: E402
from g1_retargeting_solver import (  # noqa: E402
    MIN_GAP_M,
    G1RetargetingSolver,
    compute_limb_directions,
    convert_rotation_to_vector,
)
from motion_capture_file import read_motion_file  # noqa: E402
from retargeted_motion_quality import (  # noqa: E402
    G1SoleGeometry,
    compute_limb_angle_errors_deg,
    measure_retargeted_motion,
)

MOTION_DIRECTORY = Path(retarget_motion_to_g1.__file__).parent / "external" / "human_motions"
WALK_PATH = MOTION_DIRECTORY / "36_02.bvh"
needs_walk_motion = pytest.mark.skipif(not WALK_PATH.is_file(), reason="사람의 동작 파일이 없습니다.")


@pytest.fixture(scope="module")
def solver() -> G1RetargetingSolver:
    return G1RetargetingSolver(mujoco.MjModel.from_xml_path(str(G1_MODEL_PATH)))


@pytest.fixture(scope="module")
def retargeted_walk(solver: G1RetargetingSolver) -> tuple:
    motion = retarget_motion_to_g1.select_motion_interval(resample_motion(read_motion_file(WALK_PATH)), 2.0, 5.0)
    poses, footsteps = retarget_motion_to_g1.retarget_motion(solver, motion)
    return motion, poses, footsteps


def test_quarter_turn_becomes_vector_along_axis() -> None:
    rotation = numpy.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    assert convert_rotation_to_vector(rotation) == pytest.approx([0.0, 0.0, numpy.pi / 2])


def test_robot_dimensions_are_read_from_model(solver: G1RetargetingSolver) -> None:
    solver.data.qpos[:] = 0.0
    solver.data.qpos[3] = 1.0
    mujoco.mj_kinematics(solver.model, solver.data)
    robot_dimensions = retarget_motion_to_g1.measure_robot_dimensions(solver)
    assert robot_dimensions.leg_length_m == pytest.approx(0.624, abs=0.005)
    assert robot_dimensions.hip_half_width_m == pytest.approx(0.119, abs=0.002)
    assert robot_dimensions.ankle_height_m == pytest.approx(0.035, abs=0.005)


@needs_walk_motion
def test_robot_limbs_follow_human_directions(solver: G1RetargetingSolver, retargeted_walk: tuple) -> None:
    motion, poses, _ = retargeted_walk
    assert numpy.mean(compute_limb_angle_errors_deg(solver, poses, compute_limb_directions(motion))) < 5.0


@needs_walk_motion
def test_soles_neither_sink_nor_slip(solver: G1RetargetingSolver, retargeted_walk: tuple) -> None:
    motion, poses, footsteps = retargeted_walk
    quality = measure_retargeted_motion(
        solver, poses, footsteps, compute_limb_directions(motion), motion.frame_period_s
    )
    assert quality.meets_criteria
    assert quality.min_sole_height_cm > -1.0
    assert quality.stance_slip_cmps < 5.0
    sole_heights_m = G1SoleGeometry(solver).compute_min_heights_m(poses)
    assert numpy.abs(sole_heights_m[footsteps.is_stance]).mean() < 0.01


@needs_walk_motion
def test_joints_stay_in_range_without_self_collision(solver: G1RetargetingSolver, retargeted_walk: tuple) -> None:
    _, poses, _ = retargeted_walk
    joint_angles_rad = poses[:, 7:]
    assert numpy.all(joint_angles_rad >= solver.model.jnt_range[1:, 0] - 1e-9)
    assert numpy.all(joint_angles_rad <= solver.model.jnt_range[1:, 1] + 1e-9)
    data = mujoco.MjData(solver.model)
    for pose in poses[::10]:
        data.qpos[:] = pose
        mujoco.mj_forward(solver.model, data)
        gaps_m = [contact.dist for contact in data.contact]
        assert min(gaps_m, default=MIN_GAP_M) > -0.005


@needs_walk_motion
def test_saved_quaternion_order_is_xyzw(tmp_path: Path, retargeted_walk: tuple) -> None:
    _, poses, _ = retargeted_walk
    path = tmp_path / "walk.csv"
    retarget_motion_to_g1.save_poses_as_csv(path, poses)
    rows = numpy.loadtxt(path, delimiter=",")
    assert rows.shape == (len(poses), 36)
    assert rows[:, 6] == pytest.approx(poses[:, 3], abs=1e-6)
    assert rows[:, 3:6] == pytest.approx(poses[:, 4:7], abs=1e-6)
