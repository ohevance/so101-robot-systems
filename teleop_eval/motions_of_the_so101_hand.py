"""리타겟팅에 넣을 SO-101의 손 움직임을 만든다.

둘이다.
  1. 학습한 팔 뻗기 정책이 시뮬레이션의 SO-101을 움직일 때의 손의 자리. 제어 주기(30Hz)마다 한 점이다.
     실제 리더 팔을 붙이기 전에 쓰는 움직임이다. 목표는 평가에 쓰는 정해 둔 목표들이라 언제 돌려도 같다.
  2. 손이 닿는 범위의 가장자리에 있는 자세들. 팔을 다 편 자리 근처에서 옮긴 목표를 따라갈 수 있는지를 따로 보는 데 쓴다.

정책을 돌리는 데는 저장소의 강화학습 코드(reinforcement_learning 폴더)와 PyTorch가 필요하다. 그래서 그 부분은
함수 안에서 불러온다. 가장자리의 자세는 MuJoCo만 있으면 된다.
"""

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy
from arms_of_so101_and_allex import (
    ArmToMeasure,
    addresses_of_the_joints,
    hand_point_of_the_arm,
    limits_of_the_joints,
    put_the_arm_in_the_pose,
)
from inverse_kinematics_of_an_arm import NUMBER_OF_POSITION_VALUES


@dataclass(frozen=True)
class EpisodeOfTheSo101:
    """에피소드 하나에서 스텝마다 적은 것. 첫 줄은 시작 자세다.

    손의 자리 말고도 모델의 자세 전체와 목표 공의 자리를 적어 둔다. 나중에 같은 장면을 다시 그리는 데 쓴다.
    """

    places_of_the_hand: numpy.ndarray
    poses_of_the_model: numpy.ndarray
    places_of_the_target_ball: numpy.ndarray


@dataclass(frozen=True)
class MotionsOfTheReachPolicy:
    """정책이 낸 에피소드들과, 같은 장면을 다시 그리는 데 필요한 것(환경의 모델, 목표 공의 번호와 반지름)."""

    model_of_the_reach_environment: mujoco.MjModel
    index_of_the_target_ball: int
    radius_of_the_target_ball: float
    episodes: list[EpisodeOfTheSo101]


def episodes_of_the_reach_policy(
    file_of_the_policy: Path, number_of_episodes: int, name_of_the_hand_site: str
) -> MotionsOfTheReachPolicy:
    """학습한 정책으로 팔 뻗기 에피소드를 돌리고, 에피소드마다의 기록을 환경의 모델과 함께 돌려준다.

    에피소드 하나는 목표 3개, 12초, 360스텝이다. 행동에는 탐색 잡음을 넣지 않는다.
    """
    from so101_reach_environment import (
        NAME_OF_THE_TARGET,
        So101ReachEnvironment,
        build_the_model_of_the_reach_environment,
    )
    from so101_reach_policy import load_the_policy, targets_of_the_evaluation

    policy, _ = load_the_policy(file_of_the_policy)
    model = build_the_model_of_the_reach_environment()
    environment = So101ReachEnvironment(model)
    number_of_the_hand_site = model.site(name_of_the_hand_site).id
    all_targets = targets_of_the_evaluation(number_of_episodes)
    episodes = []
    for number_of_the_episode in range(number_of_episodes):
        observation, _ = environment.reset(options={"positions_of_the_targets": all_targets[number_of_the_episode]})
        places_of_the_hand = [environment.data.site_xpos[number_of_the_hand_site].copy()]
        poses_of_the_model = [environment.data.qpos.copy()]
        places_of_the_target_ball = [environment.data.mocap_pos[environment.index_of_the_target_ball].copy()]
        episode_is_over = False
        while not episode_is_over:
            action = policy.action_without_noise(observation)
            observation, _, terminated, truncated, _ = environment.step(action)
            episode_is_over = terminated or truncated
            places_of_the_hand.append(environment.data.site_xpos[number_of_the_hand_site].copy())
            poses_of_the_model.append(environment.data.qpos.copy())
            places_of_the_target_ball.append(environment.data.mocap_pos[environment.index_of_the_target_ball].copy())
        episodes.append(
            EpisodeOfTheSo101(
                places_of_the_hand=numpy.asarray(places_of_the_hand),
                poses_of_the_model=numpy.asarray(poses_of_the_model),
                places_of_the_target_ball=numpy.asarray(places_of_the_target_ball),
            )
        )
    index_of_the_target_ball = environment.index_of_the_target_ball
    environment.close()
    return MotionsOfTheReachPolicy(
        model_of_the_reach_environment=model,
        index_of_the_target_ball=index_of_the_target_ball,
        radius_of_the_target_ball=float(model.geom(NAME_OF_THE_TARGET).size[0]),
        episodes=episodes,
    )


def places_of_the_hand_in_random_poses(
    model: mujoco.MjModel, arm: ArmToMeasure, number_of_poses: int, seed: int
) -> numpy.ndarray:
    """팔의 관절을 한계 안에서 고르게 뽑은 자세마다의 손의 자리. 모양은 (자세의 수, 3)이다."""
    data = mujoco.MjData(model)
    addresses = addresses_of_the_joints(model, arm)
    lowest_angles, highest_angles = limits_of_the_joints(model, arm)
    random_numbers = numpy.random.default_rng(seed)
    places = numpy.zeros((number_of_poses, NUMBER_OF_POSITION_VALUES))
    for number_of_the_pose in range(number_of_poses):
        angles = random_numbers.uniform(lowest_angles, highest_angles)
        put_the_arm_in_the_pose(model, data, addresses, angles)
        places[number_of_the_pose] = hand_point_of_the_arm(model, data, arm)
    return places


def places_near_the_edge_of_the_reach(
    places_of_the_hand: numpy.ndarray, shoulder: numpy.ndarray, share_of_the_farthest: float
) -> numpy.ndarray:
    """손의 자리들 가운데, 어깨의 점에서의 거리가 가장 먼 것의 정해 둔 몫 이상인 것만 고른다."""
    distances = numpy.linalg.norm(places_of_the_hand - shoulder, axis=1)
    return places_of_the_hand[distances >= share_of_the_farthest * distances.max()]
