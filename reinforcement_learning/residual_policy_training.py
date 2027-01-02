"""모방 정책에 더할 보정을 PPO로 학습하는 데 필요한 계산: 보상, 학습 데이터 수집, 갱신 한 번.

보상은 다음 둘 가운데 하나를 쓴다.
- success: 블록이 상자 안에 1초 동안 연속으로 있으면 1을 한 번 주고 에피소드를 끝낸다. 그 밖에는 0이다.
  블록에 다가가거나 블록을 쥐는 것에는
  보상이 없다. 성공한 뒤에도 에피소드를 계속하면 수집한 데이터의 절반이 더 학습할 것이 없는 장면이 되므로, 바로 끝낸다.
- stages: 사람이 다섯 단계로 설계한 보상(so101_pick_environments.py).
  스텝마다 주고, 정해진 시간이 지나야 에피소드가 끝난다.
  비교 실험에 쓴다.

모방 정책이 있으면 처음 20번의 갱신에서는 크리틱(critic)만 학습하고 액터(actor)는 고정한다.
크리틱이 상태의 가치를 아직 모르는 채로 액터를 갱신하면 엉뚱한
방향으로 바뀌어서, 모방 정책이 원래 하던 동작까지 못 하게 된다.
"""

from dataclasses import dataclass, field

import numpy
import torch
from action_chunk_queue import ActionChunkQueue
from normalized_policy import NormalizedPolicy
from ppo import (
    CollectedExperience,
    ResultOfAnUpdate,
    ScaleOfTheRewards,
    SettingsOfPpo,
    advantages_and_returns,
    optimizer_for,
    set_the_learning_rate,
    update_the_networks,
)
from real_table_environment import RealTablePickEnvironment
from residual_action import RESIDUAL_OBSERVATION_SIZE, ResidualTargets
from so101_pick_environments import NUMBER_OF_JOINTS, StepOfAllEnvironments
from so101_table_environment import CONTROL_STEPS_THE_BLOCK_MUST_STAY_IN_THE_BOX

STEPS_PER_ROLLOUT = 48
PPO_SETTINGS = SettingsOfPpo(number_of_minibatches=6, number_of_epochs=5)
# 처음부터 학습하는 정책의 설정은 블록을 집어 상자에 넣는 다른 정책과 같다(train_so101_pick_with_ppo.py).
PPO_SETTINGS_FROM_SCRATCH = SettingsOfPpo(number_of_minibatches=6, number_of_epochs=5, weight_of_the_entropy=0.002)
CRITIC_ONLY_UPDATES = 20

SUCCESS_REWARD = "success"
STAGE_REWARD = "stages"
REWARD_NAMES = (SUCCESS_REWARD, STAGE_REWARD)


@dataclass
class RolloutStatistics:
    """학습 데이터를 수집하는 동안, 스텝마다 각 상태에 있던 환경의 비율."""

    grasped_fractions: list[float] = field(default_factory=list)
    lifted_fractions: list[float] = field(default_factory=list)
    in_box_fractions: list[float] = field(default_factory=list)


def convert_to_tensor(values: numpy.ndarray) -> torch.Tensor:
    return torch.as_tensor(values, dtype=torch.float32)


class ResidualPolicyTrainer:
    """학습하는 동안 바뀌는 값들을 저장하고, 학습 데이터를 수집하고, 신경망을 갱신한다.

    imitation_queue가 없으면 모방 정책 없이 처음부터 학습한다.
    """

    def __init__(
        self,
        residual_policy: NormalizedPolicy,
        environment: RealTablePickEnvironment,
        imitation_queue: ActionChunkQueue | None,
        reward_name: str,
        update_count: int,
        seed: int,
    ) -> None:
        self.residual_policy = residual_policy
        self.environment = environment
        self.residual_targets = ResidualTargets(imitation_queue, environment.number_of_environments)
        self.uses_success_reward = reward_name == SUCCESS_REWARD
        self.consecutive_steps_in_box = numpy.zeros(environment.number_of_environments, dtype=numpy.int64)
        self.update_count = update_count
        self.completed_updates = 0
        self.settings = PPO_SETTINGS
        self.critic_only_updates = CRITIC_ONLY_UPDATES
        if imitation_queue is None:
            self.settings = PPO_SETTINGS_FROM_SCRATCH
            self.critic_only_updates = 0
        self.reward_scaler = ScaleOfTheRewards(environment.number_of_environments, self.settings.discount)
        self.optimizer = optimizer_for(residual_policy.networks, self.settings)
        self.sample_order_generator = torch.Generator()
        self.sample_order_generator.manual_seed(seed)

    def get_steps_per_update(self) -> int:
        return self.environment.number_of_environments * STEPS_PER_ROLLOUT

    def build_policy_observation(self) -> numpy.ndarray:
        return self.residual_targets.build_policy_observation(
            self.environment.observations(), self.environment.targets_of_the_joints
        )

    def update(self) -> tuple[ResultOfAnUpdate, RolloutStatistics]:
        """학습 데이터를 한 번 수집해서 신경망을 갱신한다. 학습률은 학습이 끝날 때 0이 되도록 줄여 간다."""
        remaining_fraction = 1.0 - self.completed_updates / self.update_count
        set_the_learning_rate(self.optimizer, self.settings.learning_rate * remaining_fraction)
        self.set_actor_trainable(is_trainable=self.completed_updates >= self.critic_only_updates)
        experience, statistics = self.collect_rollout()
        result = update_the_networks(
            self.residual_policy.networks, self.optimizer, experience, self.settings, self.sample_order_generator
        )
        self.completed_updates += 1
        return result, statistics

    def set_actor_trainable(self, *, is_trainable: bool) -> None:
        """액터(actor)의 가중치를 학습하게 하거나 고정한다.

        크리틱(critic)은 액터와 다른 신경망이어서 언제나 학습한다.
        """
        networks = self.residual_policy.networks
        for parameter in networks.network_of_the_action_mean.parameters():
            parameter.requires_grad_(is_trainable)
        networks.logarithm_of_the_standard_deviation.requires_grad_(is_trainable)

    def collect_rollout(self) -> tuple[CollectedExperience, RolloutStatistics]:
        """지금의 보정 정책으로 모든 환경을 48스텝 실행해서 학습 데이터를 수집한다."""
        environment = self.environment
        networks = self.residual_policy.networks
        normalizer = self.residual_policy.observation_normalizer
        rollout_shape = (STEPS_PER_ROLLOUT, environment.number_of_environments)
        observations = numpy.zeros((*rollout_shape, RESIDUAL_OBSERVATION_SIZE), dtype=numpy.float32)
        residual_changes = numpy.zeros((*rollout_shape, NUMBER_OF_JOINTS), dtype=numpy.float32)
        log_probabilities = numpy.zeros(rollout_shape)
        values = numpy.zeros(rollout_shape)
        rewards = numpy.zeros(rollout_shape)
        is_done = numpy.zeros(rollout_shape, dtype=bool)
        statistics = RolloutStatistics()
        for step in range(STEPS_PER_ROLLOUT):
            policy_observation = self.build_policy_observation()
            normalizer.add(policy_observation)
            observations[step] = normalizer.normalized(policy_observation)
            with torch.no_grad():
                distribution = networks.distribution_of_the_actions(convert_to_tensor(observations[step]))
                sampled_actions = distribution.sample()
                log_probabilities[step] = distribution.log_prob(sampled_actions).sum(dim=1).numpy()
                values[step] = networks.value_of(convert_to_tensor(observations[step])).numpy()
            residual_changes[step] = sampled_actions.numpy()
            result = environment.step(
                self.residual_targets.compute_actions(residual_changes[step], environment.targets_of_the_joints)
            )
            step_rewards, has_succeeded = self.compute_rewards_and_successes(result)
            is_done_now = result.episode_ended | has_succeeded
            rewards[step] = self.reward_scaler.scaled(step_rewards, is_done_now)
            is_done[step] = is_done_now
            # 시간이 다 되어 끝난 에피소드에는, 계속했다면 받았을 보상의 예측값(크리틱의 출력)을 더한다.
            # 성공해서 끝난 에피소드에는 더하지 않는다.
            is_truncated = result.episode_ended & ~has_succeeded
            rewards[step, is_truncated] += self.settings.discount * values[step, is_truncated]
            self.reset_finished(is_done_now, has_succeeded & ~result.episode_ended)
            statistics.grasped_fractions.append(float(result.is_grasped.mean()))
            statistics.lifted_fractions.append(float(result.is_lifted.mean()))
            statistics.in_box_fractions.append(float(result.is_in_the_box.mean()))
        advantages, returns = advantages_and_returns(
            rewards, values, self.compute_values_after_last_step(), is_done, self.settings
        )
        sample_count = self.get_steps_per_update()
        experience = CollectedExperience(
            observations=convert_to_tensor(observations.reshape(sample_count, RESIDUAL_OBSERVATION_SIZE)),
            actions=convert_to_tensor(residual_changes.reshape(sample_count, NUMBER_OF_JOINTS)),
            logarithms_of_the_probabilities=convert_to_tensor(log_probabilities.reshape(sample_count)),
            values=convert_to_tensor(values.reshape(sample_count)),
            advantages=convert_to_tensor(advantages.reshape(sample_count)),
            returns=convert_to_tensor(returns.reshape(sample_count)),
        )
        return experience, statistics

    def compute_rewards_and_successes(self, result: StepOfAllEnvironments) -> tuple[numpy.ndarray, numpy.ndarray]:
        """이번 스텝의 보상과, 이번 스텝에 성공해서 에피소드를 끝낼 환경들."""
        self.consecutive_steps_in_box = numpy.where(result.is_in_the_box, self.consecutive_steps_in_box + 1, 0)
        if not self.uses_success_reward:
            return result.rewards, numpy.zeros(len(result.rewards), dtype=bool)
        has_succeeded = self.consecutive_steps_in_box >= CONTROL_STEPS_THE_BLOCK_MUST_STAY_IN_THE_BOX
        return has_succeeded.astype(numpy.float64), has_succeeded

    def reset_finished(self, is_done: numpy.ndarray, is_done_by_success: numpy.ndarray) -> None:
        """끝난 환경들을 초기 상태로 되돌린다.

        시간이 다 되어 끝난 환경은 환경이 스스로 초기 상태로 되돌렸고, 성공해서 끝난 환경은 여기서 되돌린다.
        """
        if is_done_by_success.any():
            self.environment.seen = self.environment.start_again(numpy.flatnonzero(is_done_by_success))
        if is_done.any():
            self.consecutive_steps_in_box[is_done] = 0
            self.residual_targets.reset(is_done)

    def compute_values_after_last_step(self) -> numpy.ndarray:
        """마지막 스텝 다음의 상태에 대해 크리틱(critic)이 예측한 가치."""
        normalized_observation = self.residual_policy.observation_normalizer.normalized(self.build_policy_observation())
        with torch.no_grad():
            return self.residual_policy.networks.value_of(convert_to_tensor(normalized_observation)).numpy()
