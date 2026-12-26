"""하나씩 바꿔 볼 것들의 목록: 알고리즘의 설정값(하이퍼파라미터)과, 과제의 설정값(보상, 커리큘럼, 행동, 관측).

변형 하나는 기본값과 하나만 다르게 한 학습이다. 나머지가 같아야, 달라진 것이 그것 때문이라고 말할 수 있다.
하이퍼파라미터의 숫자는 기본값의 양쪽으로 같은 배수만큼 떨어진 값을 골랐다. 그러지 않은 것은 줄마다 까닭을 적었다.
기본값의 학습은 여기에 없다. results/2026-12-24/reach_ppo_and_sac의 결과를 쓴다.
"""

from dataclasses import dataclass

from settings_from_the_command import arguments_for_the_training

NAME_OF_PPO_IN_THE_COMMAND = "ppo"
NAME_OF_SAC_IN_THE_COMMAND = "sac"
NAME_OF_THE_TASK_IN_THE_COMMAND = "task"


@dataclass(frozen=True)
class VariantOfTheSettings:
    """설정값 하나와 새 값. 값은 명령에 적는 글자 그대로다."""

    name_of_the_setting: str
    text_of_the_value: str

    def change(self) -> str:
        return f"{self.name_of_the_setting}={self.text_of_the_value}"

    def arguments_of_the_training(self) -> list[str]:
        return arguments_for_the_training([self.change()], [])

    def name_of_the_folder(self) -> str:
        return f"{self.name_of_the_setting}_{self.text_of_the_value}"


@dataclass(frozen=True)
class VariantOfTheTask:
    """과제에서 바꾼 것 하나. 함께 바꿔야 뜻이 있는 것은 설정값을 둘 이상 적는다.

    name은 폴더와 표와 그림에 적는 이름이고, group은 함께 견줄 것들의 묶음이다.
    """

    group: str
    name: str
    changes: tuple[str, ...]

    def arguments_of_the_training(self) -> list[str]:
        return arguments_for_the_training([], self.changes)

    def name_of_the_folder(self) -> str:
        return self.name


VARIANTS_OF_PPO = (
    # 기본값 3e-4의 약 1/3배와 약 3배.
    VariantOfTheSettings("learning_rate", "1e-4"),
    VariantOfTheSettings("learning_rate", "1e-3"),
    # 약 10배. 얼마나 크면 배우지 못하는지 본다.
    VariantOfTheSettings("learning_rate", "3e-3"),
    # SAC는 학습률을 줄이지 않는다. 두 알고리즘을 견줄 때 섞여 있던 차이다.
    VariantOfTheSettings("learning_rate_goes_down_to_zero", "false"),
    # 묶음의 크기로는 256개와 16개다(기본값은 32묶음, 64개).
    VariantOfTheSettings("number_of_minibatches", "8"),
    VariantOfTheSettings("number_of_minibatches", "128"),
    VariantOfTheSettings("number_of_epochs", "3"),
    VariantOfTheSettings("number_of_epochs", "30"),
    # 1 - 할인율이 10배와 1/10배다. 내다보는 스텝이 10, 100(기본값), 1,000쯤이 된다.
    VariantOfTheSettings("discount", "0.9"),
    VariantOfTheSettings("discount", "0.999"),
    VariantOfTheSettings("clip_range", "0.1"),
    VariantOfTheSettings("clip_range", "0.4"),
    # 자르지 않는 것과 같다. 확률의 비율이 101배를 넘을 때만 자른다.
    VariantOfTheSettings("clip_range", "100"),
    # 두 끝이다. 0이면 한 스텝 앞까지만, 1이면 끝까지 받은 보상으로 이득을 잰다.
    VariantOfTheSettings("lambda_of_the_advantage", "0"),
    VariantOfTheSettings("lambda_of_the_advantage", "1"),
    # 기본값이 0이라 큰 쪽만 있다. 0.01은 CleanRL의 ppo.py(이산 행동)의 기본값이다.
    VariantOfTheSettings("weight_of_the_entropy", "0.01"),
)

# SAC는 변형 하나에 한 시간 반쯤 걸린다. 튀는 까닭을 찾는 데 먼저 볼 것부터 차례로 놓았다.
VARIANTS_OF_SAC = (
    # 정책의 학습률(3e-4)과 같게 한다. 기본값 1e-3의 약 1/3배다.
    VariantOfTheSettings("learning_rate_of_the_action_values", "3e-4"),
    # PPO처럼 학습률을 끝에 0이 되게 줄인다.
    VariantOfTheSettings("learning_rates_go_down_to_zero", "true"),
    VariantOfTheSettings("step_of_the_target_networks", "0.001"),
    VariantOfTheSettings("step_of_the_target_networks", "0.025"),
    VariantOfTheSettings("discount", "0.9"),
    VariantOfTheSettings("discount", "0.999"),
    # 기본값은 계수를 학습하면서 맞춘다(끝에는 0.005~0.007이 됐다). 그보다 큰 값과 작은 값에 고정한다.
    VariantOfTheSettings("fixed_entropy_coefficient", "0.2"),
    VariantOfTheSettings("fixed_entropy_coefficient", "0.001"),
    VariantOfTheSettings("size_of_a_batch", "64"),
    # 계산이 네 배라 가장 오래 걸린다. 그래서 마지막에 놓았다.
    VariantOfTheSettings("size_of_a_batch", "1024"),
)

REWARD_WITHOUT_ONE_TERM = "reward: one term taken out"
REWARD_WITH_ANOTHER_TERM = "reward: another term"
CURRICULUM = "curriculum: range of the targets"
KIND_OF_ACTION = "action"
KIND_OF_OBSERVATION = "observation"

# 과제의 변형은 모두 PPO의 기본값으로 학습한다.
VARIANTS_OF_THE_TASK = (
    VariantOfTheTask(REWARD_WITHOUT_ONE_TERM, "no_distance", ("weight_of_the_distance=0",)),
    VariantOfTheTask(REWARD_WITHOUT_ONE_TERM, "no_nearness", ("weight_of_being_near=0",)),
    VariantOfTheTask(REWARD_WITHOUT_ONE_TERM, "no_action_penalty", ("weight_of_the_size_of_the_action=0",)),
    VariantOfTheTask(REWARD_WITHOUT_ONE_TERM, "no_speed_penalty", ("weight_of_the_joint_speed=0",)),
    # 가까이 있을 때 받는 값의 최대(0.5)와 같은 크기의 벌점이다.
    VariantOfTheTask(REWARD_WITH_ANOTHER_TERM, "desk_penalty", ("weight_of_touching_the_desk=0.5",)),
    # 거리를 알려 주는 두 항을 빼고, 기준 오차 안에 들어온 스텝에만 1을 준다(성긴 보상).
    VariantOfTheTask(
        REWARD_WITH_ANOTHER_TERM,
        "success_only",
        ("weight_of_the_distance=0", "weight_of_being_near=0", "weight_of_a_success=1"),
    ),
    VariantOfTheTask(CURRICULUM, "widen_until_30_percent", ("fraction_of_the_training_that_widens_the_targets=0.3",)),
    VariantOfTheTask(CURRICULUM, "widen_until_60_percent", ("fraction_of_the_training_that_widens_the_targets=0.6",)),
    # 행동이 관절 목표의 자리이면 행동의 크기는 움직임의 크기가 아니다. 그래서 행동의 크기에 매기는 벌점도 함께 뺀다.
    VariantOfTheTask(
        KIND_OF_ACTION,
        "joint_positions",
        ("action_moves_the_joint_targets=false", "weight_of_the_size_of_the_action=0"),
    ),
    # 한 스텝에 옮기는 가장 큰 폭이 기본값(0.05rad)의 절반과 두 배다.
    VariantOfTheTask(KIND_OF_ACTION, "steps_of_0.025_rad", ("largest_change_of_a_joint_target_in_one_step=0.025",)),
    VariantOfTheTask(KIND_OF_ACTION, "steps_of_0.1_rad", ("largest_change_of_a_joint_target_in_one_step=0.1",)),
    VariantOfTheTask(KIND_OF_OBSERVATION, "no_joint_speeds", ("observation_has_the_joint_speeds=false",)),
    VariantOfTheTask(
        KIND_OF_OBSERVATION, "no_vector_to_the_target", ("observation_has_the_vector_to_the_target=false",)
    ),
    VariantOfTheTask(KIND_OF_OBSERVATION, "with_the_time_left", ("observation_has_the_time_left=true",)),
)

VARIANTS_OF_THE_ALGORITHMS = {
    NAME_OF_PPO_IN_THE_COMMAND: VARIANTS_OF_PPO,
    NAME_OF_SAC_IN_THE_COMMAND: VARIANTS_OF_SAC,
}
ALL_VARIANTS = {**VARIANTS_OF_THE_ALGORITHMS, NAME_OF_THE_TASK_IN_THE_COMMAND: VARIANTS_OF_THE_TASK}
