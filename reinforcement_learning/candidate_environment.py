"""에이전트가 정한 보상과 설정으로 실행하는 학습용 환경.

물리, 책상, 팔은 그대로다. 달라지는 것은 두 가지다.
- 보상: 사람이 다섯 단계로 설계한 보상 대신, 에이전트가 쓴 코드가 스텝마다 계산한 항들의 합을 쓴다.
- 환경 설정: 에피소드를 어디에서 시작할지(커리큘럼), 에피소드의 길이, 블록을 놓는 위치, 모터 값을 바꾸는 범위.
설정마다 허용하는 범위가 정해져 있다. 범위를 벗어나면 이유를 글로 돌려준다.
"""

import json
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import numpy
from candidate_reward import CandidateReward, compute_reward_observation
from motors_of_the_so101 import MotorsOfTheTraining, MotorValues
from real_table_environment import RealTable, RealTablePickEnvironment
from so101_pick_environments import StartingStates, StepOfAllEnvironments
from so101_table_environment import CONTROL_STEPS_PER_SECOND


class SettingsRejectedError(Exception):
    """설정을 거부하는 이유. 이 글은 에이전트에게 그대로 돌려준다."""


@dataclass(frozen=True)
class CandidateSettings:
    """에이전트가 정하는 환경 설정. 에이전트가 적지 않은 항목은 아래의 기본값을 쓴다.

    항목 이름은 에이전트가 쓰는 설정 파일의 이름이라, 실험을 실행했을 때의 이름 그대로 둔다.
    """

    share_of_the_starts_in_the_middle_at_first: float = 0.0
    share_of_the_starts_in_the_middle_at_the_end: float = 0.0
    seconds_of_one_episode: float = 20.0
    share_of_the_blocks_near_the_demonstrations: float = 0.5
    spread_of_the_motors: float = 1.0


# 이 두 항목은 반드시 적게 한다. 처음에는 적지 않으면 0을 썼는데, 에이전트는 후보 13개 가운데 10개에서 적지 않았다.
# 0이면 항상 처음 자세에서 시작한다. 그렇게 하면 사람이 설계한 보상으로도 600만 스텝 동안 한 번도 성공하지 못한다.
REQUIRED_SETTINGS = (
    "share_of_the_starts_in_the_middle_at_first",
    "share_of_the_starts_in_the_middle_at_the_end",
)
SETTING_LIMITS = {
    "share_of_the_starts_in_the_middle_at_first": (0.0, 0.9),
    "share_of_the_starts_in_the_middle_at_the_end": (0.0, 0.9),
    "seconds_of_one_episode": (5.0, 20.0),
    "share_of_the_blocks_near_the_demonstrations": (0.0, 1.0),
    "spread_of_the_motors": (1.0, 1.5),
}
SETTING_DESCRIPTIONS = {
    "share_of_the_starts_in_the_middle_at_first": (
        "과제의 중간 상태(다가가는 중, 쥔 상태, 들고 가는 상태)에서 시작하는 에피소드의 몫. 학습을 시작할 때의 것. "
        "0이면 언제나 처음 자세에서 시작하므로, 앞의 때를 익히기 전에는 뒤의 때를 겪지 못한다"
    ),
    "share_of_the_starts_in_the_middle_at_the_end": (
        "학습이 끝날 때의 그 몫. 사이는 고르게 바뀐다(커리큘럼). 평가는 언제나 처음 자세에서 시작한다"
    ),
    "seconds_of_one_episode": "에피소드 하나의 길이(초). 과제를 마치는 데는 5~10초가 든다",
    "share_of_the_blocks_near_the_demonstrations": (
        "블록을 사람이 놓았던 자리의 1.5cm 안에 놓는 몫. 나머지는 그 사이사이에 아무 방향으로 놓는다"
    ),
    "spread_of_the_motors": (
        "모터의 값을 에피소드마다 바꾸는 폭(도메인 랜덤화). 1이면 바꾸지 않고, 1.5면 1/1.5배에서 1.5배 사이"
    ),
}


def parse_settings(values: dict[str, object]) -> CandidateSettings:
    """이름과 값을 읽는다. 모르는 이름, 숫자가 아닌 값, 범위를 벗어난 값은 거부한다."""
    setting_names = [field.name for field in fields(CandidateSettings)]
    chosen_settings = {}
    for name, value in values.items():
        if name not in setting_names:
            raise SettingsRejectedError(f"설정 '{name}'은 없습니다. 있는 것: {', '.join(setting_names)}")
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise SettingsRejectedError(f"설정 '{name}'의 값은 수여야 합니다: {value!r}")
        min_value, max_value = SETTING_LIMITS[name]
        if not min_value <= value <= max_value:
            raise SettingsRejectedError(f"설정 '{name}'은 {min_value}에서 {max_value} 사이여야 합니다: {value}")
        chosen_settings[name] = float(value)
    for name in REQUIRED_SETTINGS:
        if name not in chosen_settings:
            raise SettingsRejectedError(f"설정 '{name}'을 적어야 합니다: {SETTING_DESCRIPTIONS[name]}.")
    return CandidateSettings(**chosen_settings)


def load_settings(path: Path) -> CandidateSettings:
    return parse_settings(json.loads(path.read_text(encoding="utf-8")))


def save_settings(settings: CandidateSettings, path: Path) -> None:
    path.write_text(json.dumps(asdict(settings), indent=2) + "\n", encoding="utf-8")


class CandidateEnvironment(RealTablePickEnvironment):
    """보상을 에이전트가 쓴 것으로 바꾼 환경. 항마다의 합도 함께 기록한다."""

    def __init__(
        self,
        environment_count: int,
        seed: int,
        real_table: RealTable,
        motors: MotorValues,
        reward: CandidateReward,
        settings: CandidateSettings,
        thread_count: int | None = None,
    ) -> None:
        self.candidate_reward = reward
        self.settings = settings
        self.term_sums: dict[str, float] = {}
        self.summed_step_count = 0
        episode_length_steps = round(settings.seconds_of_one_episode * CONTROL_STEPS_PER_SECOND)
        task_table = replace(real_table.task_table, episode_length_steps=episode_length_steps)
        super().__init__(
            environment_count,
            seed,
            replace(real_table, task_table=task_table),
            MotorsOfTheTraining(motors, spread=settings.spread_of_the_motors),
            thread_count=thread_count,
        )

    def set_mid_task_start_states(self, starting_states: StartingStates) -> None:
        self.starting_states = starting_states
        self.set_training_progress(training_progress=0.0)

    def set_training_progress(self, *, training_progress: float) -> None:
        """학습이 진행된 정도에 맞춰, 과제의 중간 상태에서 시작하는 에피소드의 비율을 바꾼다."""
        initial_fraction = self.settings.share_of_the_starts_in_the_middle_at_first
        final_fraction = self.settings.share_of_the_starts_in_the_middle_at_the_end
        self.share_of_the_starts_in_the_middle = (
            initial_fraction + (final_fraction - initial_fraction) * training_progress
        )

    def random_places_of_the_block(self, number: int) -> tuple[numpy.ndarray, numpy.ndarray]:
        between_poses = self.real_table.sample_poses_between_demonstrations(number, self.random_numbers)
        around_poses = self.real_table.sample_poses_around_demonstrations(number, self.random_numbers)
        is_near_demonstration = (
            self.random_numbers.random(number) < self.settings.share_of_the_blocks_near_the_demonstrations
        )
        poses = numpy.where(is_near_demonstration[:, None], around_poses, between_poses)
        return poses[:, :2], poses[:, 2]

    def step(self, actions: numpy.ndarray) -> StepOfAllEnvironments:
        steps_done = self.steps_done + 1
        result = super().step(actions)
        # last_observations는 새 에피소드로 넘어가기 직전의 관측이다. 보상은 이 스텝이 끝난 순간의 값으로 계산해야 한다.
        reward_observation = compute_reward_observation(
            result.last_observations, actions, steps_done, self.limits_of_the_box
        )
        rewards = numpy.zeros(self.number_of_environments)
        for name, values in self.candidate_reward.compute_terms(reward_observation).items():
            rewards += values
            self.term_sums[name] = self.term_sums.get(name, 0.0) + float(values.mean())
        self.summed_step_count += 1
        return replace(result, rewards=rewards)

    def take_term_means(self) -> dict[str, float]:
        """지난번에 호출한 뒤로, 항마다 한 스텝에 평균 얼마였는지 돌려준다. 돌려준 뒤에는 합을 0으로 되돌린다."""
        term_means = {name: term_sum / max(self.summed_step_count, 1) for name, term_sum in self.term_sums.items()}
        self.term_sums = {}
        self.summed_step_count = 0
        return term_means
