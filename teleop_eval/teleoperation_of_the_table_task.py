"""키보드 조종의 시도 하나를 돌린다: 키 → 손의 명령 → 관절 목표 → 과제 환경의 한 스텝 → 기록.

창을 띄우는 도구와, 정해 둔 동작대로 키를 누르는 조종자(scripted_operator_of_the_table_task.py)가 같은 이 길을 지난다.
그래서 창 없이 도는 시험도 사람이 조종할 때와 같은 코드를 지난다.

시도의 순서
  1. begin: 팔을 시작 자세로, 블록을 정한 자리에 놓는다. 아직 시간은 가지 않는다.
  2. 조종하는 사람이 처음으로 키를 누른 스텝부터 시간이 가고 기록이 시작된다.
  3. 블록이 상자 안에 1초 동안 있으면 성공으로 끝난다. 40초가 지나면 시간 초과로 끝난다(과제 환경의 규칙 그대로다).
     도중에 버리거나(give_up) 세션을 끝내면(stop) 그 결과를 남기고 끝난다.
"""

import platform

import mujoco
import numpy
from hand_command_from_keys import GripperSwitch, hand_command_from
from recorded_attempts import (
    OUTCOME_GIVEN_UP,
    OUTCOME_STOPPED,
    OUTCOME_SUCCESS,
    OUTCOME_TIME_OVER,
    RecordOfAnAttempt,
)
from so101_hand_follower import So101HandFollower
from so101_table_environment import (
    CONTROL_STEPS_PER_SECOND,
    KEY_OF_THE_PLACE_IN_THE_OPTIONS,
    So101TableEnvironment,
    action_for_the_targets,
)

SECONDS_OF_ONE_CONTROL_STEP = 1.0 / CONTROL_STEPS_PER_SECOND
OUTCOME_NOT_DECIDED_YET = ""


class AttemptOfTheTableTask:
    """시도 하나. 스텝마다 누르고 있는 키를 받아 환경을 한 스텝 돌리고 기록에 한 줄을 더한다."""

    def __init__(
        self,
        environment: So101TableEnvironment,
        follower: So101HandFollower,
        *,
        number_of_the_attempt: int,
        number_of_the_place: int,
        name_of_the_operator: str,
    ) -> None:
        self.environment = environment
        self.follower = follower
        self.gripper_switch = GripperSwitch()
        self.number_of_the_attempt = number_of_the_attempt
        self.number_of_the_place = number_of_the_place
        self.name_of_the_operator = name_of_the_operator
        self.has_started = False
        self.outcome = OUTCOME_NOT_DECIDED_YET
        self.last_information: dict[str, object] = {}
        self.record = RecordOfAnAttempt(facts={}, start_positions=numpy.zeros(0), start_velocities=numpy.zeros(0))

    def begin(self) -> None:
        """팔을 시작 자세로, 블록을 이 시도의 자리에 놓는다. 손의 목표도 시작 자세에 맞춘다."""
        options = {KEY_OF_THE_PLACE_IN_THE_OPTIONS: self.number_of_the_place}
        _, self.last_information = self.environment.reset(options=options)
        self.follower.start_from(self.angles_of_the_arm_now())
        self.gripper_switch.forget()
        self.has_started = False
        self.outcome = OUTCOME_NOT_DECIDED_YET
        self.record = RecordOfAnAttempt(
            facts=self.facts_of_the_attempt(),
            start_positions=self.environment.data.qpos.copy(),
            start_velocities=self.environment.data.qvel.copy(),
        )

    def facts_of_the_attempt(self) -> dict[str, object]:
        """기록의 facts에 넣을 것. 결과(outcome)는 시도가 끝날 때 채운다."""
        settings = self.follower.settings
        return {
            "number_of_the_attempt": self.number_of_the_attempt,
            "number_of_the_place": self.number_of_the_place,
            "operator": self.name_of_the_operator,
            "outcome": OUTCOME_NOT_DECIDED_YET,
            "control_steps_per_second": CONTROL_STEPS_PER_SECOND,
            "version_of_mujoco": mujoco.__version__,
            "version_of_numpy": numpy.__version__,
            "version_of_python": platform.python_version(),
            "speed_of_the_hand": settings.speed_of_the_hand,
            "speed_of_the_turn": settings.speed_of_the_turn,
            "speed_of_the_gripper": settings.speed_of_the_gripper,
            "wanted_pitch": settings.wanted_pitch,
            "longest_lead_of_the_target": settings.longest_lead_of_the_target,
        }

    def angles_of_the_arm_now(self) -> numpy.ndarray:
        """시뮬레이션에서 읽은 지금의 관절 각도 여섯 개."""
        return self.environment.data.qpos[self.environment.addresses_of_the_joint_positions].copy()

    def is_over(self) -> bool:
        return self.outcome != OUTCOME_NOT_DECIDED_YET

    def finish_with(self, outcome: str) -> None:
        self.outcome = outcome
        self.record.facts["outcome"] = outcome

    def give_up(self) -> None:
        """조종하는 사람이 이 시도를 버렸다."""
        if not self.is_over():
            self.finish_with(OUTCOME_GIVEN_UP)

    def stop(self) -> None:
        """세션을 끝내느라 이 시도가 도중에 멈췄다."""
        if not self.is_over():
            self.finish_with(OUTCOME_STOPPED)

    def step_with(self, keys_held: frozenset[str], *, space_was_pressed: bool, seconds_on_the_clock: float) -> None:
        """한 스텝(1/30초). 누르고 있는 키와 이번 스텝에 Space를 눌렀는지를 받는다.

        처음으로 무엇인가를 움직이는 명령이 오기 전에는 시간이 가지 않고 기록도 하지 않는다.
        """
        if self.is_over():
            return
        if space_was_pressed:
            self.gripper_switch.press()
        command = hand_command_from(keys_held, self.gripper_switch.direction)
        if not self.has_started:
            if not command.moves_anything():
                return
            self.has_started = True

        place_of_the_hand_now = self.follower.place_of_the_hand_at(self.angles_of_the_arm_now())
        targets = self.follower.follow(command, place_of_the_hand_now, SECONDS_OF_ONE_CONTROL_STEP)
        action = action_for_the_targets(
            tuple(targets), self.environment.lowest_targets, self.environment.highest_targets
        )
        observation, _, terminated, truncated, information = self.environment.step(action)
        self.last_information = information

        self.record.seconds_of_the_simulation.append(float(self.environment.data.time))
        self.record.seconds_on_the_clock.append(seconds_on_the_clock)
        self.record.commands.append(command.as_five_numbers())
        self.record.targets_of_the_joints.append(targets)
        self.record.actions.append(action)
        self.record.positions.append(self.environment.data.qpos.copy())
        self.record.velocities.append(self.environment.data.qvel.copy())
        self.record.observations.append(observation)
        self.record.is_between_the_walls.append(bool(information["is_between_the_walls"]))
        self.record.is_below_the_rim.append(bool(information["is_below_the_rim"]))
        self.record.is_released_by_the_arm.append(bool(information["is_released_by_the_arm"]))

        if terminated:
            self.finish_with(OUTCOME_SUCCESS)
        elif truncated:
            self.finish_with(OUTCOME_TIME_OVER)
