"""설정을 하나씩 바꿔 볼 목록: 알고리즘의 설정값(하이퍼파라미터)과, 과제의 설정값(보상, 커리큘럼, 명령, 관측).

변형 하나는 기본값에서 한 가지만 바꾼 학습이다. 나머지가 같아야, 결과의 차이가 그 설정 때문이라고 말할 수 있다.
하이퍼파라미터의 값은 기본값보다 크고 작은 쪽으로 같은 배수만큼 떨어진 값을 골랐다. 그러지 않은 것은 줄마다 이유를
적었다. 기본값으로 한 학습은 여기에 없다. results/2026-12-24/reach_ppo_and_sac의 결과를 쓴다.
"""

from dataclasses import dataclass

from command_line_settings import make_training_arguments

PPO_ARGUMENT = "ppo"
SAC_ARGUMENT = "sac"
TASK_ARGUMENT = "task"


@dataclass(frozen=True)
class SettingVariant:
    """설정값 하나와 새 값. 값은 명령에 적는 글자 그대로다."""

    setting_name: str
    value_text: str
    published_directory_name: str = ""

    def format_change(self) -> str:
        return f"{self.setting_name}={self.value_text}"

    def make_training_arguments(self) -> list[str]:
        return make_training_arguments([self.format_change()], [])

    def get_directory_name(self) -> str:

        if self.published_directory_name:
            return self.published_directory_name
        return f"{self.setting_name}_{self.value_text}"


@dataclass(frozen=True)
class TaskVariant:
    """과제에서 바꾼 것 하나. 함께 바꿔야 뜻이 있는 설정은 2개 이상 적는다.

    name은 폴더와 표와 그림에 적는 이름이고, group은 함께 비교할 변형들의 묶음이다.
    """

    group: str
    name: str
    changes: tuple[str, ...]

    def make_training_arguments(self) -> list[str]:
        return make_training_arguments([], self.changes)

    def get_directory_name(self) -> str:
        return self.name


PPO_VARIANTS = (
    # 기본값 3e-4의 약 1/3배와 약 3배.
    SettingVariant("learning_rate", "1e-4"),
    SettingVariant("learning_rate", "1e-3"),
    # 약 10배. 학습률이 얼마나 크면 학습이 되지 않는지 확인한다.
    SettingVariant("learning_rate", "3e-3"),
    # SAC는 학습률을 줄이지 않는다. 두 알고리즘을 비교할 때 함께 있던 차이다.
    SettingVariant("is_learning_rate_annealed", "false", "learning_rate_goes_down_to_zero_false"),
    # 미니배치의 크기로는 256개와 16개다(기본값은 미니배치 32개, 크기 64).
    SettingVariant("minibatch_count", "8", "number_of_minibatches_8"),
    SettingVariant("minibatch_count", "128", "number_of_minibatches_128"),
    SettingVariant("epoch_count", "3", "number_of_epochs_3"),
    SettingVariant("epoch_count", "30", "number_of_epochs_30"),
    # 1 - 할인율이 10배와 1/10배다. 보상을 내다보는 스텝이 10, 100(기본값), 1,000쯤이 된다.
    SettingVariant("discount", "0.9"),
    SettingVariant("discount", "0.999"),
    SettingVariant("clip_range", "0.1"),
    SettingVariant("clip_range", "0.4"),
    # 클리핑하지 않는 것과 같다. 확률의 비율이 101배를 넘을 때만 제한한다.
    SettingVariant("clip_range", "100"),
    # 양쪽 끝의 값이다. 0이면 한 스텝 앞까지만, 1이면 끝까지 받은 보상으로 어드밴티지를 계산한다.
    SettingVariant("gae_lambda", "0", "lambda_of_the_advantage_0"),
    SettingVariant("gae_lambda", "1", "lambda_of_the_advantage_1"),
    # 기본값이 0이라 큰 쪽만 있다. 0.01은 CleanRL의 ppo.py(이산 명령)의 기본값이다.
    SettingVariant("entropy_weight", "0.01", "weight_of_the_entropy_0.01"),
)

# SAC는 변형 하나에 1시간 30분쯤 걸린다. 오차가 튀는 이유를 찾는 데 먼저 확인할 것부터 순서대로 놓았다.
SAC_VARIANTS = (
    # 정책의 학습률(3e-4)과 같게 한다. 기본값 1e-3의 약 1/3배다.
    SettingVariant("action_value_learning_rate", "3e-4", "learning_rate_of_the_action_values_3e-4"),
    # PPO처럼 학습률을 줄여서 학습이 끝날 때 0이 되게 한다.
    SettingVariant("are_learning_rates_annealed", "true", "learning_rates_go_down_to_zero_true"),
    SettingVariant("target_update_rate", "0.001", "step_of_the_target_networks_0.001"),
    SettingVariant("target_update_rate", "0.025", "step_of_the_target_networks_0.025"),
    SettingVariant("discount", "0.9"),
    SettingVariant("discount", "0.999"),
    # 기본값은 계수를 학습하면서 조절한다(학습이 끝났을 때 0.005~0.007이었다). 그보다 큰 값과 작은 값으로 고정한다.
    SettingVariant("fixed_entropy_coefficient", "0.2"),
    SettingVariant("fixed_entropy_coefficient", "0.001"),
    SettingVariant("batch_size", "64", "size_of_a_batch_64"),
    # 계산량이 4배라서 가장 오래 걸린다. 그래서 마지막에 놓았다.
    SettingVariant("batch_size", "1024", "size_of_a_batch_1024"),
)

REMOVED_REWARD_TERM_GROUP = "reward: one term removed"
ADDED_REWARD_TERM_GROUP = "reward: different term"
CURRICULUM_GROUP = "curriculum: target range"
ACTION_GROUP = "action"
OBSERVATION_GROUP = "observation"

# 과제의 변형은 모두 PPO의 기본값으로 학습한다.
TASK_VARIANTS = (
    TaskVariant(REMOVED_REWARD_TERM_GROUP, "no_distance", ("distance_weight=0",)),
    TaskVariant(REMOVED_REWARD_TERM_GROUP, "no_nearness", ("nearness_weight=0",)),
    TaskVariant(REMOVED_REWARD_TERM_GROUP, "no_action_penalty", ("action_size_weight=0",)),
    TaskVariant(REMOVED_REWARD_TERM_GROUP, "no_speed_penalty", ("joint_speed_weight=0",)),
    # 목표에 가까울 때 받는 보상의 최댓값(0.5)과 같은 크기의 벌점이다.
    TaskVariant(ADDED_REWARD_TERM_GROUP, "desk_penalty", ("desk_contact_weight=0.5",)),
    # 거리를 알려 주는 두 항을 빼고, 합격 기준 안에 들어온 스텝에만 1을 준다(희소 보상).
    TaskVariant(
        ADDED_REWARD_TERM_GROUP,
        "success_only",
        ("distance_weight=0", "nearness_weight=0", "success_weight=1"),
    ),
    TaskVariant(CURRICULUM_GROUP, "widen_until_30_percent", ("target_widening_fraction=0.3",)),
    TaskVariant(CURRICULUM_GROUP, "widen_until_60_percent", ("target_widening_fraction=0.6",)),
    # 명령이 관절 목표의 각도 그 자체이면 명령의 크기는 움직임의 크기가 아니다. 그래서 명령의 크기에 대한 벌점도 함께
    # 뺀다.
    TaskVariant(
        ACTION_GROUP,
        "joint_positions",
        ("is_action_relative=false", "action_size_weight=0"),
    ),
    # 한 스텝에 옮길 수 있는 최대 폭이 기본값(0.05rad)의 절반과 2배다.
    TaskVariant(ACTION_GROUP, "steps_of_0.025_rad", ("max_joint_target_change_per_step_rad=0.025",)),
    TaskVariant(ACTION_GROUP, "steps_of_0.1_rad", ("max_joint_target_change_per_step_rad=0.1",)),
    TaskVariant(OBSERVATION_GROUP, "no_joint_speeds", ("has_joint_speed_observation=false",)),
    TaskVariant(OBSERVATION_GROUP, "no_vector_to_the_target", ("has_target_vector_observation=false",)),
    TaskVariant(OBSERVATION_GROUP, "with_the_time_left", ("has_remaining_time_observation=true",)),
)

ALGORITHM_VARIANTS = {
    PPO_ARGUMENT: PPO_VARIANTS,
    SAC_ARGUMENT: SAC_VARIANTS,
}
ALL_VARIANTS = {**ALGORITHM_VARIANTS, TASK_ARGUMENT: TASK_VARIANTS}
