"""블록 집어 넣기 정책 만들기, 저장하기, 읽기, 과제 환경(so101_table_environment.py)에서 평가하기.

학습은 여러 환경을 한꺼번에 실행하는 학습용 환경에서 하지만, 평가는 과제 환경에서 한다. 과제 환경의 규칙은 실제 평가와
같다: 한 에피소드는 40초이고, 블록이 상자 안에 1초 동안 계속 있으면 성공으로 끝난다. 판정도 과제 환경의 것을 쓴다.

평가의 에피소드는 정해져 있다(시드가 같다). 블록 위치 5곳에서 같은 횟수씩 실행하고, 블록을 1cm 안에서 옮기고 15도
안에서 회전시킨다.
"""

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy
import torch
from motors_of_the_so101 import MotorValues
from ppo import ActorCriticNetworks, RunningStatistics
from so101_pick_environments import (
    FIXED_JAW_BODY_NAME,
    HIGHEST_ACTION,
    LARGEST_CHANGES_OF_THE_TARGETS_IN_ONE_STEP,
    LIFTED_BLOCK_HEIGHT_M,
    LOWEST_ACTION,
    MOVING_JAW_BODY_NAME,
    NUMBER_OF_JOINTS,
    OBSERVATION_SIZE,
    POSITION_ABOVE_BOX,
    get_rotation_first_two_columns,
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
    place_block_at,
    places_of_the_block,
)

NAME_OF_THE_POLICY_FILE = "policy.pt"
HIDDEN_UNIT_COUNT = 256
INITIAL_LOG_STANDARD_DEVIATION = -0.5

EVALUATION_SEED = 20261227
NOISE_SEED = 0
EPISODES_PER_POSITION = 60
MAX_BLOCK_SHIFT_M = 0.01
MAX_BLOCK_YAW_RAD = numpy.deg2rad(15.0)

# 측정하기 전에 정한 합격 기준. 실제 팔의 모방학습 모델은 20번 가운데 17번(85%) 성공했다.
MIN_SUCCESS_RATE = 0.85
MIN_SUCCESS_RATE_PER_POSITION = 0.70

OUTCOME_NOT_GRASPED = "never grasped"
OUTCOME_GRASPED = "grasped, never lifted"
OUTCOME_LIFTED = "lifted, not in the box"
OUTCOME_SUCCESS = "in the box"


@dataclass
class PickPolicy:
    """액터와 크리틱, 그리고 관측의 크기를 맞추는 데 쓰는 평균과 분산."""

    networks: ActorCriticNetworks
    observation_statistics: RunningStatistics

    def predict_actions_without_noise(self, observations: numpy.ndarray) -> numpy.ndarray:
        normalized = self.observation_statistics.normalize(observations)
        with torch.no_grad():
            action_mean = self.networks.predict_action_mean(torch.as_tensor(normalized, dtype=torch.float32))
        return action_mean.numpy()


def make_pick_policy() -> PickPolicy:
    networks = ActorCriticNetworks(
        OBSERVATION_SIZE,
        NUMBER_OF_JOINTS,
        hidden_unit_count=HIDDEN_UNIT_COUNT,
        initial_log_standard_deviation=INITIAL_LOG_STANDARD_DEVIATION,
    )
    return PickPolicy(networks, RunningStatistics((OBSERVATION_SIZE,)))


def save_policy(policy: PickPolicy, path: Path, training_facts: dict[str, object]) -> None:
    contents = {
        "networks": policy.networks.state_dict(),
        "observation_mean": torch.as_tensor(policy.observation_statistics.mean),
        "observation_variance": torch.as_tensor(policy.observation_statistics.variance),
        "training_facts": training_facts,
    }
    torch.save(contents, path)


def load_the_policy(path: Path) -> tuple[PickPolicy, dict[str, object]]:
    contents = torch.load(path, map_location="cpu", weights_only=True)
    policy = make_pick_policy()
    policy.networks.load_state_dict(contents["networks"])
    policy.observation_statistics.mean = contents["observation_mean"].numpy()
    policy.observation_statistics.variance = contents["observation_variance"].numpy()
    return policy, contents["training_facts"]


@dataclass(frozen=True)
class TrialToRun:
    """평가의 에피소드 하나: 위치의 번호와, 블록을 놓을 위치와 방향."""

    number_of_the_place: int
    forward: float
    left: float
    turn: float


@dataclass(frozen=True)
class EpisodeResult:
    """에피소드 하나의 결과. outcome은 실패했을 때 어느 단계까지 갔는지다."""

    position_number: int
    forward_m: float
    left_m: float
    yaw_deg: float
    is_success: bool
    duration_s: float
    outcome: str


def trials_of_the_evaluation(episodes_per_position: int) -> list[TrialToRun]:
    random_generator = numpy.random.default_rng(EVALUATION_SEED)
    episodes = []
    for position_number, (forward, left) in sorted(places_of_the_block().items()):
        for _ in range(episodes_per_position):
            shift = random_generator.uniform(-MAX_BLOCK_SHIFT_M, MAX_BLOCK_SHIFT_M, 2)
            yaw_rad = random_generator.uniform(-MAX_BLOCK_YAW_RAD, MAX_BLOCK_YAW_RAD)
            episodes.append(TrialToRun(position_number, forward + shift[0], left + shift[1], float(yaw_rad)))
    return episodes


class PolicyInTheTableEnvironment:
    """학습한 정책으로 과제 환경의 에피소드를 한 스텝씩 실행한다.

    action_noise가 0보다 크면 명령마다 그 표준편차의 잡음을 더한다. 멈춘 정책이 잡음을 더하면 다시 움직이는지 확인할
    때 쓴다. times_finer가 1보다 크면 물리를 그만큼 더 촘촘하게 계산한다.
    """

    def __init__(
        self,
        policy: PickPolicy,
        action_noise: float = 0.0,
        motors: MotorValues | None = None,
        times_finer: int = 1,
    ) -> None:
        self.policy = policy
        self.action_noise = action_noise
        self.random_generator = numpy.random.default_rng(NOISE_SEED)
        self.environment = So101TableEnvironment(
            build_the_model_of_the_environment(times_finer), motors=motors, times_finer=times_finer
        )
        model = self.environment.model
        self.fixed_jaw_id = int(model.body(FIXED_JAW_BODY_NAME).id)
        self.moving_jaw_id = int(model.body(MOVING_JAW_BODY_NAME).id)
        self.targets_of_the_joints = numpy.asarray(START_POSE_OF_THE_ARM_IN_RADIANS, dtype=numpy.float64)
        self.was_grasped = False
        self.was_lifted = False

    def start(self, episode: TrialToRun) -> None:
        environment = self.environment
        environment.reset(options={KEY_OF_THE_PLACE_IN_THE_OPTIONS: episode.number_of_the_place})
        place_block_at(environment.model, environment.data, (episode.forward, episode.left, SIDE_OF_THE_BLOCK / 2))
        quaternion_address = int(environment.model.joint(NAME_OF_THE_BLOCK).qposadr[0]) + NUMBER_OF_POSITION_VALUES
        quaternion = (numpy.cos(episode.turn / 2), 0.0, 0.0, numpy.sin(episode.turn / 2))
        environment.data.qpos[quaternion_address : quaternion_address + len(quaternion)] = quaternion
        mujoco.mj_forward(environment.model, environment.data)
        self.targets_of_the_joints = numpy.asarray(START_POSE_OF_THE_ARM_IN_RADIANS, dtype=numpy.float64)
        self.was_grasped = False
        self.was_lifted = False

    def find_touching_jaws(self) -> tuple[bool, bool]:
        """집게의 고정된 턱과 움직이는 턱이 블록에 닿아 있는지."""
        environment = self.environment
        is_fixed_jaw_touching = False
        is_moving_jaw_touching = False
        for index in range(environment.data.ncon):
            bodies = {int(environment.model.geom_bodyid[geom]) for geom in environment.data.contact[index].geom}
            if environment.block_id not in bodies:
                continue
            if self.fixed_jaw_id in bodies:
                is_fixed_jaw_touching = True
            if self.moving_jaw_id in bodies:
                is_moving_jaw_touching = True
        return is_fixed_jaw_touching, is_moving_jaw_touching

    def get_block_height_m(self) -> float:
        return float(self.environment.data.body(NAME_OF_THE_BLOCK).xpos[2])

    def observation(self) -> numpy.ndarray:
        """학습용 환경의 관측과 같은 순서의 값 38개."""
        environment = self.environment
        data = environment.data
        angles = data.qpos[environment.addresses_of_the_joint_positions]
        gripper_position = data.site(NAME_OF_THE_GRIPPER_SITE).xpos
        block = data.body(NAME_OF_THE_BLOCK)
        return numpy.concatenate(
            [
                angles,
                data.qvel[environment.addresses_of_the_joint_velocities],
                self.targets_of_the_joints - angles,
                gripper_position,
                block.xpos,
                get_rotation_first_two_columns(block.xquat[None, :])[0],
                block.xpos - gripper_position,
                numpy.asarray(POSITION_ABOVE_BOX) - block.xpos,
                numpy.asarray(self.find_touching_jaws(), dtype=numpy.float64),
            ]
        ).astype(numpy.float32)

    def step(self) -> tuple[bool, dict[str, object]]:
        """정책이 낸 명령 하나를 준다. 에피소드가 끝났는지와 환경의 판정을 돌려준다."""
        action = self.policy.predict_actions_without_noise(self.observation()[None, :])[0]
        if self.action_noise > 0.0:
            action = action + self.action_noise * self.random_generator.normal(size=NUMBER_OF_JOINTS)
        return self.step_with(action)

    def step_with(self, action: numpy.ndarray) -> tuple[bool, dict[str, object]]:
        """밖에서 정한 명령 하나로 움직인다. 카메라 이미지를 보는 정책도 이 메서드로 같은 환경을 움직인다."""
        action_inside = numpy.clip(action, LOWEST_ACTION, HIGHEST_ACTION)
        environment = self.environment
        self.targets_of_the_joints = numpy.clip(
            self.targets_of_the_joints + action_inside * LARGEST_CHANGES_OF_THE_TARGETS_IN_ONE_STEP,
            environment.lowest_targets,
            environment.highest_targets,
        )
        environment_action = action_for_the_targets(
            tuple(self.targets_of_the_joints), environment.lowest_targets, environment.highest_targets
        )
        _, _, terminated, truncated, information = environment.step(environment_action)
        if all(self.find_touching_jaws()):
            self.was_grasped = True
            if self.get_block_height_m() > LIFTED_BLOCK_HEIGHT_M:
                self.was_lifted = True
        return terminated or truncated, information

    def get_outcome(self, *, is_success: bool) -> str:
        if is_success:
            return OUTCOME_SUCCESS
        if self.was_lifted:
            return OUTCOME_LIFTED
        if self.was_grasped:
            return OUTCOME_GRASPED
        return OUTCOME_NOT_GRASPED

    def run(self, episode: TrialToRun) -> EpisodeResult:
        self.start(episode)
        is_episode_over = False
        information: dict[str, object] = {}
        while not is_episode_over:
            is_episode_over, information = self.step()
        is_success = bool(information["is_success"])
        return EpisodeResult(
            position_number=episode.number_of_the_place,
            forward_m=episode.forward,
            left_m=episode.left,
            yaw_deg=float(numpy.rad2deg(episode.turn)),
            is_success=is_success,
            duration_s=float(information["seconds_of_the_trial"]),
            outcome=self.get_outcome(is_success=is_success),
        )


def compute_success_rates_by_position(results: list[EpisodeResult]) -> dict[int, float]:
    successes_by_position: dict[int, list[bool]] = {}
    for result in results:
        successes_by_position.setdefault(result.position_number, []).append(result.is_success)
    fractions = {}
    for position_number, successes in sorted(successes_by_position.items()):
        fractions[position_number] = sum(successes) / len(successes)
    return fractions


def compute_success_rate(results: list[EpisodeResult]) -> float:
    return sum(result.is_success for result in results) / len(results)


def meets_criteria(results: list[EpisodeResult]) -> bool:
    """측정하기 전에 정한 합격 기준 2가지: 전체 85% 이상, 위치마다 70% 이상."""
    min_position_success_rate = min(compute_success_rates_by_position(results).values())
    return (
        compute_success_rate(results) >= MIN_SUCCESS_RATE and min_position_success_rate >= MIN_SUCCESS_RATE_PER_POSITION
    )
