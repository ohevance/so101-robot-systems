"""시뮬레이션에서 학습한 정책을 다른 팔에 맞추는 실험에서 에이전트가 호출할 수 있는 도구와, 그 한도.

도구는 다섯 개다.
- ask_for_trials: 지금의 정책을 다른 팔에서 몇 번 실행해 달라고 요청한다. 실제 팔이라면 사람이 팔 옆에서 허락해야
  시작한다.
- replay_in_the_simulation: 그 기록의 명령을 시뮬레이션의 팔에 그대로 보낸다. 모터 값을 바꿔 가며, 두 팔이 같게
  움직이는지 확인한다. 팔을 움직이지 않으므로 몇 초 만에 끝난다.
- search_in_the_simulation: 에이전트가 이름을 적은 값들을 도구가 자동으로 바꿔 가며, 두 팔이 가장 비슷하게 움직이는
  값을 찾는다.
  처음에는 없던 도구다. 값 여섯 개를 하나씩 직접 바꿔 보기에는 회차마다 12번의 재생으로 부족했다.
- train_again: 찾은 값으로 바꾼 시뮬레이션에서 정책을 추가로 학습시킨다. 호출하면 이번 회차가 끝난다.
- finish: 실험을 끝낸다.
보상과 환경 설정은 앞의 실험에서 고른 후보의 것을 그대로 쓴다.
도구의 이름과 인자, 도구가 돌려주는 글은 실험을 실행했을 때의 것 그대로 둔다.
"""

import json
import shutil
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy
from hidden_motor_arm import (
    EpisodeLog,
    HiddenMotorArm,
    JointResponse,
    compute_joint_differences_deg,
    measure_joint_responses,
    replay_commands_in_simulation,
    sample_episodes,
)
from local_language_model import Message, ToolCall
from motor_parameter_search import search_matching_values
from motors_of_the_so101 import MotorValues, save_the_motors, the_same_motor_six_times
from normalized_policy import load_policy
from real_table_environment import PROGRESS_IN_BOX, EvaluationEpisode
from residual_action import ImitationWithResidual
from reward_experiment_tools import (
    FAILURE_DESCRIPTIONS,
    FINISH_TOOL_NAME,
    PERCENT,
    ToolCallRejectedError,
    get_text_argument,
    make_tool_description,
)
from so101_table_environment import CONTROL_STEPS_PER_SECOND, PHYSICS_STEPS_PER_CONTROL_STEP
from so101_table_scene import NAMES_OF_THE_ARM_JOINTS
from train_candidate import REWARD_FILE_NAME, SETTINGS_FILE_NAME

ASK_TOOL_NAME = "ask_for_trials"
REPLAY_TOOL_NAME = "replay_in_the_simulation"
SEARCH_TOOL_NAME = "search_in_the_simulation"
TRAIN_AGAIN_TOOL_NAME = "train_again"
MOTORS_FILE_NAME = "motors.json"
PHYSICS_STEP_MS = 1000.0 / (CONTROL_STEPS_PER_SECOND * PHYSICS_STEPS_PER_CONTROL_STEP)

MOTOR_VALUE_LIMITS = {
    "stiffness": (1.0, 2000.0),
    "damping_of_the_controller": (0.0, 40.0),
    "damping_of_the_joint": (0.0, 5.0),
    "friction": (0.0, 1.0),
    "inertia_of_the_rotor": (0.0, 0.3),
    "delay_in_milliseconds": (0.0, 60.0),
}
MOTOR_VALUE_DESCRIPTIONS = {
    "stiffness": "버티는 힘(Nm/rad). 목표에서 1rad 벗어났을 때 되돌리는 힘. 약하면 멈춰 있을 때 제 무게에 처진다",
    "damping_of_the_controller": "제어기가 움직임을 늦추는 힘(Nm·s/rad)",
    "damping_of_the_joint": "관절의 기어와 기름이 움직임을 늦추는 힘(Nm·s/rad)",
    "friction": "움직이기 시작하려면 넘어야 하는 힘(Nm)",
    "inertia_of_the_rotor": "관절과 함께 도는 기어와 회전자의 무거움(kg·m²)",
    "delay_in_milliseconds": "명령이 모터에 닿기까지의 시간(ms)",
}


@dataclass(frozen=True)
class AdaptationLimits:
    """팔을 움직이는 횟수의 한도. 실험을 시작하기 전에 정한다."""

    round_count: int = 5
    max_episodes_per_round: int = 10
    max_replays_per_round: int = 12
    max_searches_per_round: int = 2
    replays_per_search: int = 150
    max_calls_per_round: int = 24


@dataclass
class AdaptationRound:
    """회차 하나에서 있었던 일. 결과 표에 기록한다."""

    round_number: int
    episodes: list[EvaluationEpisode] = field(default_factory=list)
    logs: list[EpisodeLog] = field(default_factory=list)
    replays: list[tuple[dict[str, float], float]] = field(default_factory=list)
    manual_replay_count: int = 0
    search_count: int = 0
    training_values: dict[str, float] | None = None
    simulation_success_rate: float | None = None

    def compute_arm_success_rate(self) -> float | None:
        if not self.logs:
            return None
        return sum(episode_log.result.is_success for episode_log in self.logs) / len(self.logs)


# (후보와 모터 값이 있는 폴더, 추가 학습을 시작할 정책)을 받아 학습시키고, 결과나 실패한 이유를 돌려주는 함수.
ContinuedTrainingFunction = Callable[[Path, Path], dict[str, object] | str]


def make_motor_values(values: dict[str, float]) -> MotorValues:
    return the_same_motor_six_times(
        stiffness=values["stiffness"],
        damping_of_the_controller=values["damping_of_the_controller"],
        damping_of_the_joint=values["damping_of_the_joint"],
        friction=values["friction"],
        inertia_of_the_rotor=values["inertia_of_the_rotor"],
        physics_steps_of_the_delay=round(values["delay_in_milliseconds"] / PHYSICS_STEP_MS),
    )


def to_agent_values(motors: MotorValues) -> dict[str, float]:
    """모터 여섯 개의 값이 모두 같을 때, 에이전트가 쓰는 형식(이름과 값)으로 바꾼다."""
    return {
        "stiffness": motors.stiffness[0],
        "damping_of_the_controller": motors.damping_of_the_controller[0],
        "damping_of_the_joint": motors.damping_of_the_joint[0],
        "friction": motors.friction[0],
        "inertia_of_the_rotor": motors.inertia_of_the_rotor[0],
        "delay_in_milliseconds": round(motors.physics_steps_of_the_delay * PHYSICS_STEP_MS, 1),
    }


@dataclass
class ArmAdaptationTools:
    """에이전트가 도구를 호출하면 그 일을 하고, 에이전트에게 보여 줄 결과를 글로 돌려준다."""

    directory: Path
    limits: AdaptationLimits
    arm: HiddenMotorArm
    candidate_directory: Path
    policy_path: Path
    current_values: dict[str, float]
    trainer: ContinuedTrainingFunction
    random_generator: numpy.random.Generator
    approve: Callable[[str], bool]
    rounds: list[AdaptationRound] = field(default_factory=list)
    round_number: int = 0
    is_round_over: bool = False
    has_finished: bool = False

    def start_round(self) -> None:
        self.round_number += 1
        self.is_round_over = False
        self.rounds.append(AdaptationRound(self.round_number))

    def get_current_round(self) -> AdaptationRound:
        return self.rounds[-1]

    def get_max_calls_per_round(self) -> int:
        return self.limits.max_calls_per_round

    def get_tool_descriptions(self) -> list[Message]:
        value_properties: dict[str, object] = {}
        for name, (min_value, max_value) in MOTOR_VALUE_LIMITS.items():
            description = f"{MOTOR_VALUE_DESCRIPTIONS[name]}. {min_value}~{max_value}. 적지 않으면 지금의 값"
            value_properties[name] = {"type": "number", "description": description}
        reason = {"type": "string", "description": "까닭. 무엇을 보고 이렇게 하는지 한두 문장"}
        return [
            make_tool_description(
                ASK_TOOL_NAME,
                f"지금의 정책을 다른 팔에서 {self.limits.max_episodes_per_round}번 돌려 기록을 받는다. "
                "회차마다 한 번이다.",
                {"reason": reason},
                ["reason"],
            ),
            make_tool_description(
                REPLAY_TOOL_NAME,
                "받은 기록의 명령을 시뮬레이션의 팔에 그대로 준다. 모터의 값을 바꿔 가며 두 팔이 같게 움직이는지 본다.",
                {**value_properties, "reason": reason},
                ["reason"],
            ),
            make_tool_description(
                SEARCH_TOOL_NAME,
                "적은 이름의 값들을 도구가 스스로 바꿔 가며, 두 팔의 차이가 가장 작은 값을 찾는다. 팔은 움직이지 "
                f"않는다. 회차마다 {self.limits.max_searches_per_round}번까지.",
                {
                    "values_to_search": {
                        "type": "array",
                        "items": {"type": "string", "enum": list(MOTOR_VALUE_LIMITS)},
                        "description": "찾을 값들의 이름. 나머지는 지금의 값에 둔다",
                    },
                    "reason": reason,
                },
                ["values_to_search", "reason"],
            ),
            make_tool_description(
                TRAIN_AGAIN_TOOL_NAME,
                "이 값의 시뮬레이션에서 정책을 이어서 가르친다. 부르면 이번 회차가 끝나고, 다음 회차에 다시 돌려 본다.",
                {**value_properties, "reason": reason},
                ["reason"],
            ),
            make_tool_description(
                FINISH_TOOL_NAME, "더 고칠 것이 없다고 볼 때 끝낸다.", {"reason": reason}, ["reason"]
            ),
        ]

    def run_tool(self, tool_call: ToolCall) -> str:
        handlers = {
            ASK_TOOL_NAME: self.ask_for_episodes,
            REPLAY_TOOL_NAME: self.replay_in_simulation,
            SEARCH_TOOL_NAME: self.search_in_simulation,
            TRAIN_AGAIN_TOOL_NAME: self.train_again,
            FINISH_TOOL_NAME: self.finish_adaptation,
        }
        if tool_call.name not in handlers:
            return f"받지 못함: '{tool_call.name}'이라는 도구는 없습니다. 있는 것: {', '.join(handlers)}"
        try:
            return handlers[tool_call.name](tool_call.arguments)
        except ToolCallRejectedError as error:
            return f"받지 못함: {error}"

    def end_round(self) -> str:
        """에이전트가 추가 학습을 호출하지 않고 회차가 끝났으면, 두 팔이 가장 비슷하게 움직인 값으로 학습시킨다."""
        self.is_round_over = True
        replays = self.get_current_round().replays
        if not replays:
            return "되풀이해 본 값이 없어 가르치지 않았습니다."
        best_values, _ = min(replays, key=get_replay_difference_deg)
        return self.train_with_values(best_values)

    def ask_for_episodes(self, arguments: dict[str, object]) -> str:
        reason = get_text_argument(arguments, "reason")
        current_round = self.get_current_round()
        if current_round.logs:
            raise ToolCallRejectedError("이번 회차에는 이미 돌렸습니다. 그 기록을 쓰세요.")
        if not self.approve(reason):
            raise ToolCallRejectedError("사람이 허락하지 않았습니다. 팔은 움직이지 않았습니다.")
        policy, _ = load_policy(self.policy_path)
        current_round.episodes = sample_episodes(
            self.arm.real_table, self.limits.max_episodes_per_round, self.random_generator
        )
        evaluated_policy = ImitationWithResidual(None, policy, len(current_round.episodes))
        current_round.logs = self.arm.run_episodes(evaluated_policy, current_round.episodes)
        return self.format_episode_logs(current_round.logs)

    def format_episode_logs(self, logs: list[EpisodeLog]) -> str:
        progress_counts = {progress: 0 for progress in (PROGRESS_IN_BOX, *FAILURE_DESCRIPTIONS)}
        for episode_log in logs:
            progress_counts[episode_log.result.progress] += 1
        failure_texts = [
            f"{description} {progress_counts[progress]}번" for progress, description in FAILURE_DESCRIPTIONS.items()
        ]
        responses = measure_joint_responses(
            [episode_log.commands for episode_log in logs], [episode_log.joint_positions for episode_log in logs]
        )
        lines = [
            f"다른 팔에서 {len(logs)}번 가운데 {progress_counts[PROGRESS_IN_BOX]}번 성공. {', '.join(failure_texts)}.",
            f"지금까지 팔을 움직인 시간: {self.arm.moved_duration_s:.0f}초.",
            "| 관절 | 멈춰 있을 때 명령에서 벗어난 각도(도) | 명령보다 늦는 시간(ms) |",
            "|---|---|---|",
        ]
        for name, response in zip(NAMES_OF_THE_ARM_JOINTS, responses, strict=True):
            lines.append(f"| {name} | {response.steady_state_error_deg:.2f} | {response.lag_ms:.0f} |")
        return "\n".join(lines)

    def parse_motor_values(self, arguments: dict[str, object]) -> dict[str, float]:
        """에이전트가 적지 않은 값은 지금의 값을 그대로 쓴다."""
        values = dict(self.current_values)
        for name, (min_value, max_value) in MOTOR_VALUE_LIMITS.items():
            value = arguments.get(name)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, int | float) or not min_value <= value <= max_value:
                raise ToolCallRejectedError(f"'{name}'은 {min_value}에서 {max_value} 사이의 수여야 합니다: {value!r}")
            values[name] = float(value)
        return values

    def replay_in_simulation(self, arguments: dict[str, object]) -> str:
        current_round = self.find_round_with_logs()
        if current_round.manual_replay_count >= self.limits.max_replays_per_round:
            raise ToolCallRejectedError(f"이번 회차의 되풀이를 다 썼습니다. 가르치세요({TRAIN_AGAIN_TOOL_NAME}).")
        values = self.parse_motor_values(arguments)
        current_round.manual_replay_count += 1
        remaining_replays = self.limits.max_replays_per_round - current_round.manual_replay_count
        return f"{self.replay_and_describe(values)}\n남은 되풀이 {remaining_replays}번."

    def search_in_simulation(self, arguments: dict[str, object]) -> str:
        current_round = self.find_round_with_logs()
        if current_round.search_count >= self.limits.max_searches_per_round:
            raise ToolCallRejectedError(f"이번 회차의 찾기를 다 썼습니다. 가르치세요({TRAIN_AGAIN_TOOL_NAME}).")
        names = arguments.get("values_to_search")
        if not isinstance(names, list) or not names or not set(names) <= set(MOTOR_VALUE_LIMITS):
            known_names = ", ".join(MOTOR_VALUE_LIMITS)
            raise ToolCallRejectedError(f"'values_to_search'에 찾을 값의 이름들을 적으세요. 있는 이름: {known_names}")
        current_round.search_count += 1

        def compute_difference(values: dict[str, float]) -> float:
            return compute_overall_difference_deg(self.compare_with_simulation(values)[0])

        search_result = search_matching_values(
            compute_difference,
            self.current_values,
            names,
            MOTOR_VALUE_LIMITS,
            self.limits.replays_per_search,
            self.random_generator,
        )
        rounded_values = {name: float(f"{value:.4g}") for name, value in search_result.values.items()}
        description = self.replay_and_describe(rounded_values)
        remaining_searches = self.limits.max_searches_per_round - current_round.search_count
        return (
            f"되풀이 {self.limits.replays_per_search}번으로 찾았습니다.\n{description}\n"
            f"남은 찾기 {remaining_searches}번."
        )

    def find_round_with_logs(self) -> AdaptationRound:
        if not self.get_current_round().logs:
            raise ToolCallRejectedError(f"먼저 기록을 받으세요({ASK_TOOL_NAME}).")
        return self.get_current_round()

    def compare_with_simulation(self, values: dict[str, float]) -> tuple[numpy.ndarray, list[numpy.ndarray]]:
        """values로 바꾼 시뮬레이션에 이번 회차의 명령을 그대로 보낸다.

        관절마다의 차이(도)와 시뮬레이션의 관절 각도를 돌려준다.
        """
        current_round = self.get_current_round()
        simulation_joint_positions = replay_commands_in_simulation(
            self.arm.real_table, current_round.episodes, current_round.logs, make_motor_values(values)
        )
        return compute_joint_differences_deg(
            [episode_log.joint_positions for episode_log in current_round.logs], simulation_joint_positions
        ), simulation_joint_positions

    def replay_and_describe(self, values: dict[str, float]) -> str:
        """한 번 재생하고, 두 팔을 비교한 결과를 글로 돌려준다. 이때 쓴 값이 지금의 값이 된다."""
        current_round = self.get_current_round()
        joint_differences_deg, simulation_joint_positions = self.compare_with_simulation(values)
        overall_difference_deg = compute_overall_difference_deg(joint_differences_deg)
        current_round.replays.append((values, overall_difference_deg))
        self.current_values = values
        commands = [episode_log.commands for episode_log in current_round.logs]
        two_arm_table = format_two_arm_table(
            joint_differences_deg,
            measure_joint_responses(commands, [episode_log.joint_positions for episode_log in current_round.logs]),
            measure_joint_responses(commands, simulation_joint_positions),
        )
        description = f"두 팔의 관절 각도의 차이: {overall_difference_deg:.2f}도(작을수록 같다)."
        return f"{description}\n쓴 값: {json.dumps(values)}\n{two_arm_table}"

    def train_again(self, arguments: dict[str, object]) -> str:
        values = self.parse_motor_values(arguments)
        get_text_argument(arguments, "reason")
        self.is_round_over = True
        return self.train_with_values(values)

    def train_with_values(self, values: dict[str, float]) -> str:
        directory = self.directory / f"round_{self.round_number}"
        directory.mkdir(parents=True, exist_ok=True)
        for name in (REWARD_FILE_NAME, SETTINGS_FILE_NAME):
            shutil.copyfile(self.candidate_directory / name, directory / name)
        save_the_motors(make_motor_values(values), directory / MOTORS_FILE_NAME, {"chosen_by": "the agent"})
        self.current_values = values
        current_round = self.get_current_round()
        current_round.training_values = values
        training_answer = self.trainer(directory, self.policy_path)
        if isinstance(training_answer, str):
            return f"학습이 끝까지 가지 못했습니다. {training_answer}"
        self.policy_path = Path(str(training_answer["policy_path"]))
        current_round.simulation_success_rate = float(training_answer["success_rate"])
        success_rate = current_round.simulation_success_rate * PERCENT
        return (
            f"가르쳤습니다. 이 값의 시뮬레이션에서는 {training_answer['episodes']}번 가운데 "
            f"{success_rate:.0f}% 성공합니다."
        )

    def finish_adaptation(self, arguments: dict[str, object]) -> str:
        reason = get_text_argument(arguments, "reason")
        self.is_round_over = True
        self.has_finished = True
        return f"끝냄: {reason}"


def compute_overall_difference_deg(joint_differences_deg: numpy.ndarray) -> float:
    """관절마다의 차이를 값 하나로 합친다: 차이의 제곱 평균의 제곱근(도)."""
    return float(numpy.sqrt(numpy.mean(numpy.square(joint_differences_deg))))


def get_replay_difference_deg(replay: tuple[dict[str, float], float]) -> float:
    return replay[1]


def format_two_arm_table(
    joint_differences_deg: numpy.ndarray, arm_responses: list[JointResponse], simulation_responses: list[JointResponse]
) -> str:
    lines = [
        "| 관절 | 두 팔의 차이(도) | 벗어난 각도(도): 다른 팔 | 시뮬레이션 | 늦는 시간(ms): 다른 팔 | 시뮬레이션 |",
        "|---|---|---|---|---|---|",
    ]
    for name, difference_deg, arm_response, simulation_response in zip(
        NAMES_OF_THE_ARM_JOINTS, joint_differences_deg, arm_responses, simulation_responses, strict=True
    ):
        lines.append(
            f"| {name} | {difference_deg:.2f} | {arm_response.steady_state_error_deg:.2f} | "
            f"{simulation_response.steady_state_error_deg:.2f} | "
            f"{arm_response.lag_ms:.0f} | {simulation_response.lag_ms:.0f} |"
        )
    return "\n".join(lines)
