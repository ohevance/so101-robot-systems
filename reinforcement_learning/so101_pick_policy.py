"""블록 집어 넣기의 정책: 만들기, 저장하기, 읽기, 그리고 과제 환경(so101_table_environment.py)에서 평가하기.

학습은 여러 벌을 한꺼번에 돌리는 환경에서 하지만, 평가는 과제 환경에서 한다. 과제 환경의 규칙은 실제 평가와 같다:
한 시도는 40초이고, 블록이 상자 안에 1초 이어서 있으면 성공으로 끝난다. 판정도 과제 환경의 것이다.

평가의 시도는 정해져 있다(시드가 같다). 자리 다섯 곳에 같은 수씩, 블록을 자리에서 1cm 안에서 옮기고 15도 안에서 튼다.
"""

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy
import torch
from motors_of_the_so101 import MotorValues
from ppo import PolicyAndValueNetworks, RunningAverage
from so101_pick_environments import (
    HEIGHT_OF_A_LIFTED_BLOCK,
    HIGHEST_ACTION,
    LARGEST_CHANGES_OF_THE_TARGETS_IN_ONE_STEP,
    LOWEST_ACTION,
    NAME_OF_THE_BODY_WITH_THE_FIXED_JAW,
    NAME_OF_THE_BODY_WITH_THE_MOVING_JAW,
    NUMBER_OF_JOINTS,
    NUMBER_OF_OBSERVED_VALUES,
    PLACE_ABOVE_THE_BOX,
    first_two_columns_of_the_rotations,
)
from so101_table_environment import (
    KEY_OF_THE_PLACE_IN_THE_OPTIONS,
    START_POSE_OF_THE_ARM_IN_RADIANS,
    So101TableEnvironment,
    action_for_the_targets,
    build_the_model_of_the_environment,
)
from so101_table_scene import (
    NAME_OF_THE_BLOCK,
    NAME_OF_THE_GRIPPER_SITE,
    NUMBER_OF_POSITION_VALUES,
    SIDE_OF_THE_BLOCK,
    places_of_the_block,
    put_the_block_at,
)

NAME_OF_THE_POLICY_FILE = "policy.pt"
NUMBER_OF_HIDDEN_UNITS = 256
FIRST_LOGARITHM_OF_THE_STANDARD_DEVIATION = -0.5

SEED_OF_THE_EVALUATION = 20261227
SEED_OF_THE_NOISE = 0
TRIALS_ON_EACH_PLACE = 60
LARGEST_SHIFT_OF_THE_BLOCK = 0.01
LARGEST_TURN_OF_THE_BLOCK = numpy.deg2rad(15.0)

# 재기 전에 정한 기준. 실제 팔의 모방학습 모델은 20번 가운데 17번(85%) 성공했다.
LEAST_SHARE_OF_SUCCESSES = 0.85
LEAST_SHARE_OF_SUCCESSES_ON_ONE_PLACE = 0.70

HOW_FAR_NOTHING = "never grasped"
HOW_FAR_GRASPED = "grasped, never lifted"
HOW_FAR_LIFTED = "lifted, not in the box"
HOW_FAR_DONE = "in the box"


@dataclass
class PickPolicy:
    """정책의 신경망과, 관측을 고르게 맞추는 평균과 분산."""

    networks: PolicyAndValueNetworks
    average_of_the_observations: RunningAverage

    def actions_without_noise(self, observations: numpy.ndarray) -> numpy.ndarray:
        normalized = self.average_of_the_observations.normalized(observations)
        with torch.no_grad():
            means = self.networks.mean_of_the_actions(torch.as_tensor(normalized, dtype=torch.float32))
        return means.numpy()


def new_pick_policy() -> PickPolicy:
    networks = PolicyAndValueNetworks(
        NUMBER_OF_OBSERVED_VALUES,
        NUMBER_OF_JOINTS,
        number_of_hidden_units=NUMBER_OF_HIDDEN_UNITS,
        first_logarithm_of_the_standard_deviation=FIRST_LOGARITHM_OF_THE_STANDARD_DEVIATION,
    )
    return PickPolicy(networks, RunningAverage((NUMBER_OF_OBSERVED_VALUES,)))


def save_the_policy(policy: PickPolicy, path: Path, facts_of_the_training: dict[str, object]) -> None:
    contents = {
        "networks": policy.networks.state_dict(),
        "mean_of_the_observations": torch.as_tensor(policy.average_of_the_observations.mean),
        "variance_of_the_observations": torch.as_tensor(policy.average_of_the_observations.variance),
        "facts_of_the_training": facts_of_the_training,
    }
    torch.save(contents, path)


def load_the_policy(path: Path) -> tuple[PickPolicy, dict[str, object]]:
    contents = torch.load(path, map_location="cpu", weights_only=True)
    policy = new_pick_policy()
    policy.networks.load_state_dict(contents["networks"])
    policy.average_of_the_observations.mean = contents["mean_of_the_observations"].numpy()
    policy.average_of_the_observations.variance = contents["variance_of_the_observations"].numpy()
    return policy, contents["facts_of_the_training"]


@dataclass(frozen=True)
class TrialToRun:
    """평가의 시도 하나: 자리의 번호와, 블록을 놓을 곳과 방향."""

    number_of_the_place: int
    forward: float
    left: float
    turn: float


@dataclass(frozen=True)
class ResultOfATrial:
    """시도 하나의 결과. how_far는 실패했을 때 어느 단계까지 갔는지다."""

    number_of_the_place: int
    forward: float
    left: float
    turn_in_degrees: float
    is_success: bool
    seconds: float
    how_far: str


def trials_of_the_evaluation(trials_on_each_place: int) -> list[TrialToRun]:
    random_numbers = numpy.random.default_rng(SEED_OF_THE_EVALUATION)
    trials = []
    for number_of_the_place, (forward, left) in sorted(places_of_the_block().items()):
        for _ in range(trials_on_each_place):
            shift = random_numbers.uniform(-LARGEST_SHIFT_OF_THE_BLOCK, LARGEST_SHIFT_OF_THE_BLOCK, 2)
            turn = random_numbers.uniform(-LARGEST_TURN_OF_THE_BLOCK, LARGEST_TURN_OF_THE_BLOCK)
            trials.append(TrialToRun(number_of_the_place, forward + shift[0], left + shift[1], float(turn)))
    return trials


class PolicyInTheTableEnvironment:
    """학습한 정책으로 과제 환경의 시도를 한 스텝씩 돌린다.

    noise_of_the_actions가 0보다 크면 행동마다 그 표준편차의 잡음을 더한다. 멈춘 정책이 흔들면 벗어나는지 볼 때 쓴다.
    times_finer가 1보다 크면 물리를 그만큼 더 촘촘하게 셈한다.
    """

    def __init__(
        self,
        policy: PickPolicy,
        noise_of_the_actions: float = 0.0,
        motors: MotorValues | None = None,
        times_finer: int = 1,
    ) -> None:
        self.policy = policy
        self.noise_of_the_actions = noise_of_the_actions
        self.random_numbers = numpy.random.default_rng(SEED_OF_THE_NOISE)
        self.environment = So101TableEnvironment(
            build_the_model_of_the_environment(times_finer), motors=motors, times_finer=times_finer
        )
        model = self.environment.model
        self.id_of_the_fixed_jaw = int(model.body(NAME_OF_THE_BODY_WITH_THE_FIXED_JAW).id)
        self.id_of_the_moving_jaw = int(model.body(NAME_OF_THE_BODY_WITH_THE_MOVING_JAW).id)
        self.targets_of_the_joints = numpy.asarray(START_POSE_OF_THE_ARM_IN_RADIANS, dtype=numpy.float64)
        self.was_grasped = False
        self.was_lifted = False

    def start(self, trial: TrialToRun) -> None:
        environment = self.environment
        environment.reset(options={KEY_OF_THE_PLACE_IN_THE_OPTIONS: trial.number_of_the_place})
        put_the_block_at(environment.model, environment.data, (trial.forward, trial.left, SIDE_OF_THE_BLOCK / 2))
        first_quaternion_value = int(environment.model.joint(NAME_OF_THE_BLOCK).qposadr[0]) + NUMBER_OF_POSITION_VALUES
        quaternion = (numpy.cos(trial.turn / 2), 0.0, 0.0, numpy.sin(trial.turn / 2))
        environment.data.qpos[first_quaternion_value : first_quaternion_value + len(quaternion)] = quaternion
        mujoco.mj_forward(environment.model, environment.data)
        self.targets_of_the_joints = numpy.asarray(START_POSE_OF_THE_ARM_IN_RADIANS, dtype=numpy.float64)
        self.was_grasped = False
        self.was_lifted = False

    def jaws_that_touch_the_block(self) -> tuple[bool, bool]:
        """고정된 턱과 움직이는 턱이 블록에 닿아 있는가."""
        environment = self.environment
        fixed_jaw_touches = False
        moving_jaw_touches = False
        for index in range(environment.data.ncon):
            bodies = {int(environment.model.geom_bodyid[geom]) for geom in environment.data.contact[index].geom}
            if environment.id_of_the_block not in bodies:
                continue
            if self.id_of_the_fixed_jaw in bodies:
                fixed_jaw_touches = True
            if self.id_of_the_moving_jaw in bodies:
                moving_jaw_touches = True
        return fixed_jaw_touches, moving_jaw_touches

    def height_of_the_block(self) -> float:
        return float(self.environment.data.body(NAME_OF_THE_BLOCK).xpos[2])

    def observation(self) -> numpy.ndarray:
        """학습용 환경의 관측과 같은 순서의 값 38개."""
        environment = self.environment
        data = environment.data
        angles = data.qpos[environment.addresses_of_the_joint_positions]
        place_of_the_gripper = data.site(NAME_OF_THE_GRIPPER_SITE).xpos
        block = data.body(NAME_OF_THE_BLOCK)
        return numpy.concatenate(
            [
                angles,
                data.qvel[environment.addresses_of_the_joint_velocities],
                self.targets_of_the_joints - angles,
                place_of_the_gripper,
                block.xpos,
                first_two_columns_of_the_rotations(block.xquat[None, :])[0],
                block.xpos - place_of_the_gripper,
                numpy.asarray(PLACE_ABOVE_THE_BOX) - block.xpos,
                numpy.asarray(self.jaws_that_touch_the_block(), dtype=numpy.float64),
            ]
        ).astype(numpy.float32)

    def step(self) -> tuple[bool, dict[str, object]]:
        """정책이 낸 행동 하나를 준다. 시도가 끝났는지와 환경의 판정을 돌려준다."""
        action = self.policy.actions_without_noise(self.observation()[None, :])[0]
        if self.noise_of_the_actions > 0.0:
            action = action + self.noise_of_the_actions * self.random_numbers.normal(size=NUMBER_OF_JOINTS)
        return self.step_with(action)

    def step_with(self, action: numpy.ndarray) -> tuple[bool, dict[str, object]]:
        """밖에서 정한 행동 하나를 준다. 카메라를 보는 정책도 이 길로 같은 환경을 움직인다."""
        action_inside = numpy.clip(action, LOWEST_ACTION, HIGHEST_ACTION)
        environment = self.environment
        self.targets_of_the_joints = numpy.clip(
            self.targets_of_the_joints + action_inside * LARGEST_CHANGES_OF_THE_TARGETS_IN_ONE_STEP,
            environment.lowest_targets,
            environment.highest_targets,
        )
        action_of_the_environment = action_for_the_targets(
            tuple(self.targets_of_the_joints), environment.lowest_targets, environment.highest_targets
        )
        _, _, terminated, truncated, information = environment.step(action_of_the_environment)
        if all(self.jaws_that_touch_the_block()):
            self.was_grasped = True
            if self.height_of_the_block() > HEIGHT_OF_A_LIFTED_BLOCK:
                self.was_lifted = True
        return terminated or truncated, information

    def how_far_it_went(self, *, is_success: bool) -> str:
        if is_success:
            return HOW_FAR_DONE
        if self.was_lifted:
            return HOW_FAR_LIFTED
        if self.was_grasped:
            return HOW_FAR_GRASPED
        return HOW_FAR_NOTHING

    def run(self, trial: TrialToRun) -> ResultOfATrial:
        self.start(trial)
        trial_is_over = False
        information: dict[str, object] = {}
        while not trial_is_over:
            trial_is_over, information = self.step()
        is_success = bool(information["is_success"])
        return ResultOfATrial(
            number_of_the_place=trial.number_of_the_place,
            forward=trial.forward,
            left=trial.left,
            turn_in_degrees=float(numpy.rad2deg(trial.turn)),
            is_success=is_success,
            seconds=float(information["seconds_of_the_trial"]),
            how_far=self.how_far_it_went(is_success=is_success),
        )


def shares_of_successes_by_place(results: list[ResultOfATrial]) -> dict[int, float]:
    successes_of_the_places: dict[int, list[bool]] = {}
    for result in results:
        successes_of_the_places.setdefault(result.number_of_the_place, []).append(result.is_success)
    shares = {}
    for number_of_the_place, successes in sorted(successes_of_the_places.items()):
        shares[number_of_the_place] = sum(successes) / len(successes)
    return shares


def share_of_successes(results: list[ResultOfATrial]) -> float:
    return sum(result.is_success for result in results) / len(results)


def passes(results: list[ResultOfATrial]) -> bool:
    """재기 전에 정한 두 기준: 전체 85% 이상, 자리마다 70% 이상."""
    lowest_share_of_a_place = min(shares_of_successes_by_place(results).values())
    return (
        share_of_successes(results) >= LEAST_SHARE_OF_SUCCESSES
        and lowest_share_of_a_place >= LEAST_SHARE_OF_SUCCESSES_ON_ONE_PLACE
    )
