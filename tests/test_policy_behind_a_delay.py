"""지연을 넣은 세계의 테스트. 정책과 카메라는 가짜다. 그림을 그리지 않는다."""

import mujoco
import numpy
import pytest
from measure_the_delay_the_policy_bears import RowOfTheTable, physics_steps_in, summary_of
from motion_of_the_arm_ahead import ArmAtAMoment
from policy_behind_a_delay import TableBehindADelay, WhatStandsBetween
from policy_that_looks_ahead import PicturesOfAMoment
from so101_pick_policy import trials_of_the_evaluation
from so101_table_environment import (
    START_POSE_OF_THE_ARM_IN_RADIANS,
    So101TableEnvironment,
    build_the_model_of_the_environment,
)

NO_LIMIT = (100.0,) * 6
STEP_OF_THE_POLICY = 0.01


class BlindCameras:
    def look(self, data: mujoco.MjData) -> tuple[numpy.ndarray, numpy.ndarray]:
        nothing = numpy.zeros((1, 1, 3), dtype=numpy.uint8)
        return nothing, nothing


class PolicyThatOpensTheJaw:
    """볼 때마다 집게를 조금씩 연다. 그때 본 집게의 목표와 들은 지연을 적어 둔다."""

    def __init__(self) -> None:
        self.jaws_it_saw: list[float] = []
        self.delays_it_heard: list[int] = []
        self.times_it_started = 0

    def start_again(self) -> None:
        self.times_it_started += 1

    def new_targets(self, pictures: PicturesOfAMoment, arm: ArmAtAMoment, delay_ns: int) -> numpy.ndarray:
        self.jaws_it_saw.append(float(arm.destination[5]))
        self.delays_it_heard.append(delay_ns)
        new_targets = arm.destination.copy()
        new_targets[5] += STEP_OF_THE_POLICY
        return new_targets


@pytest.fixture(scope="module")
def environment() -> So101TableEnvironment:
    return So101TableEnvironment(build_the_model_of_the_environment())


def jaws_seen_behind(environment: So101TableEnvironment, between: WhatStandsBetween) -> list[float]:
    """처음에 본 것에서 얼마나 열렸는가(정책이 한 번에 여는 폭을 1로 센다)."""
    policy = PolicyThatOpensTheJaw()
    outcome = TableBehindADelay(environment, BlindCameras(), between).run(policy, trials_of_the_evaluation(1)[0])
    assert not outcome.is_success
    assert outcome.seconds == pytest.approx(40.0)
    assert policy.times_it_started == 1
    assert policy.jaws_it_saw[0] == pytest.approx(START_POSE_OF_THE_ARM_IN_RADIANS[5])
    return [(jaw - policy.jaws_it_saw[0]) / STEP_OF_THE_POLICY for jaw in policy.jaws_it_saw]


def test_targets_that_arrive_before_the_next_picture_are_seen_in_it(environment: So101TableEnvironment) -> None:
    """장면은 물리 스텝 열 번마다 찍힌다.

    아홉 스텝 늦은 목표는 다음 장면에서 보이고, 열 스텝 늦은 목표는 그다음 장면에서 보인다.
    """
    just_in_time = jaws_seen_behind(environment, WhatStandsBetween(9, NO_LIMIT))
    one_step_later = jaws_seen_behind(environment, WhatStandsBetween(10, NO_LIMIT))
    assert just_in_time[:5] == pytest.approx([0, 1, 2, 3, 4])
    assert one_step_later[:5] == pytest.approx([0, 0, 1, 1, 2])


def test_the_policy_is_told_the_delay(environment: So101TableEnvironment) -> None:
    policy = PolicyThatOpensTheJaw()
    table = TableBehindADelay(environment, BlindCameras(), WhatStandsBetween(6, NO_LIMIT))
    next(table.steps_of(policy, trials_of_the_evaluation(1)[0]))
    assert policy.delays_it_heard == pytest.approx([20_000_000], abs=10)


def test_the_command_goes_no_faster_than_the_limit(environment: So101TableEnvironment) -> None:
    """1초에 0.15rad까지만 옮기면, 1/30초마다 0.01rad을 바라도 모터의 목표는 1초에 0.15rad만 열린다."""
    speeds = (100.0, 100.0, 100.0, 100.0, 100.0, 0.15)
    table = TableBehindADelay(environment, BlindCameras(), WhatStandsBetween(0, speeds))
    table.run(PolicyThatOpensTheJaw(), trials_of_the_evaluation(1)[0])
    opened = environment.data.ctrl[environment.indices_of_the_actuators][5] - START_POSE_OF_THE_ARM_IN_RADIANS[5]
    assert opened == pytest.approx(0.15 * 40.0, abs=0.01)


@pytest.mark.parametrize(("delay_ms", "steps"), [(0, 0), (10, 3), (20, 6), (40, 12), (5, 2), (4, 1)])
def test_a_delay_is_counted_in_physics_steps(delay_ms: int, steps: int) -> None:
    assert physics_steps_in(delay_ms) == steps


def test_what_cannot_stand_between_is_refused() -> None:
    with pytest.raises(ValueError, match="지연"):
        WhatStandsBetween(-1, NO_LIMIT)
    with pytest.raises(ValueError, match="속도"):
        WhatStandsBetween(0, (1.0, 1.0, 0.0, 1.0, 1.0, 1.0))


def test_the_summary_names_the_worst_place() -> None:
    rows = []
    for number in range(1, 11):
        place = 1 + (number - 1) % 2
        is_success = place == 1 or number > 4
        seconds = 40.0
        if is_success:
            seconds = float(number)
        rows.append(RowOfTheTable("looks_ahead", 20, number, place, is_success=is_success, seconds=seconds))
    summary = summary_of(rows)
    assert (summary.way, summary.delay_ms) == ("looks_ahead", 20)
    assert (summary.trials, summary.successes) == (10, 8)
    assert summary.share_of_successes == pytest.approx(0.8)
    assert summary.lowest_share_of_a_place == pytest.approx(0.6)
    # 1, 3, 5, 6, 7, 8, 9, 10초의 평균이다. 실패한 시도의 40초는 넣지 않는다.
    assert summary.mean_seconds_of_the_successes == pytest.approx(6.12, abs=0.006)


def test_the_summary_of_nothing_but_failures_has_no_time() -> None:
    rows = [RowOfTheTable("sees_the_moment", 60, 1, 1, is_success=False, seconds=40.0)]
    assert summary_of(rows).mean_seconds_of_the_successes is None
