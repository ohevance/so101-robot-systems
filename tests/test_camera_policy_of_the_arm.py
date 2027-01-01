"""ROS에서 쓰는 정책의 셈이 과제 환경의 것과 같은지 본다. 그림은 그리지 않고 무작위로 채운 것을 양쪽에 똑같이 준다."""

from pathlib import Path

import numpy
import pytest
from camera_policy_of_the_arm import (
    CameraPolicyOfTheArm,
    RangeOfTheTargets,
    WhatTheArmSees,
    load_the_camera_policy,
    range_of_the_targets_in_the_training,
)
from pictures_of_the_pick_task import NUMBER_OF_COLORS, SIDE_OF_THE_TOP_PICTURE, SIDE_OF_THE_WRIST_PICTURE
from so101_pick_policy import PolicyInTheTableEnvironment, load_the_policy, trials_of_the_evaluation
from so101_student_policy import (
    NUMBER_OF_JOINT_VALUES,
    SCALES_OF_THE_JOINT_VALUES,
    WhatTheStudentSees,
    action_of_the_student,
    load_the_student,
)

RESULTS = Path(__file__).resolve().parents[1] / "results"
FILE_OF_THE_STUDENT = RESULTS / "2026-12-29" / "pick_student" / "students" / "both_seed_1" / "student.pt"
FILE_OF_THE_TEACHER = RESULTS / "2026-12-27" / "pick_teacher" / "policies" / "middle_seed_1" / "policy.pt"
STEPS_TO_COMPARE = 45
SEED = 11


def random_picture(random_numbers: numpy.random.Generator, side: int) -> numpy.ndarray:
    return random_numbers.integers(0, 256, (side, side, NUMBER_OF_COLORS), dtype=numpy.uint8)


def test_the_targets_are_those_of_the_table_environment() -> None:
    teacher, _ = load_the_policy(FILE_OF_THE_TEACHER)
    student, _ = load_the_student(FILE_OF_THE_STUDENT)
    policy_of_the_arm = load_the_camera_policy(FILE_OF_THE_STUDENT, range_of_the_targets_in_the_training())
    runner = PolicyInTheTableEnvironment(teacher)
    runner.start(trials_of_the_evaluation(1)[1])
    data = runner.environment.data
    random_numbers = numpy.random.default_rng(SEED)
    for step in range(STEPS_TO_COMPARE):
        top_picture = random_picture(random_numbers, SIDE_OF_THE_TOP_PICTURE)
        wrist_picture = random_picture(random_numbers, SIDE_OF_THE_WRIST_PICTURE)
        new_targets = policy_of_the_arm.new_targets(
            WhatTheArmSees(
                top_picture=top_picture,
                wrist_picture=wrist_picture,
                angles=data.qpos[runner.environment.addresses_of_the_joint_positions],
                speeds=data.qvel[runner.environment.addresses_of_the_joint_velocities],
                targets=runner.targets_of_the_joints,
            )
        )
        joint_values = runner.observation()[:NUMBER_OF_JOINT_VALUES] * SCALES_OF_THE_JOINT_VALUES
        action = action_of_the_student(student, WhatTheStudentSees(top_picture, wrist_picture, joint_values))
        runner.step_with(action)
        assert new_targets == pytest.approx(runner.targets_of_the_joints, abs=1e-6), f"{step}번째 스텝"


def test_the_targets_stay_inside_the_range() -> None:
    student, _ = load_the_student(FILE_OF_THE_STUDENT)
    here = numpy.array([-0.087, -1.644, 1.540, 1.038, 0.0, -0.148])
    policy = CameraPolicyOfTheArm(student, RangeOfTheTargets(lowest=here - 0.001, highest=here + 0.001))
    random_numbers = numpy.random.default_rng(SEED)
    seen = WhatTheArmSees(
        top_picture=random_picture(random_numbers, SIDE_OF_THE_TOP_PICTURE),
        wrist_picture=random_picture(random_numbers, SIDE_OF_THE_WRIST_PICTURE),
        angles=here,
        speeds=numpy.zeros(6),
        targets=here,
    )
    new_targets = policy.new_targets(seen)
    assert numpy.all(new_targets >= here - 0.001)
    assert numpy.all(new_targets <= here + 0.001)
    assert not numpy.array_equal(new_targets, here)
