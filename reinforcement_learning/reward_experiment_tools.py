"""보상을 설계하는 실험에서 에이전트가 호출할 수 있는 도구와, 그 한도.

도구는 네 개다. 에이전트는 이 도구로 할 수 있는 일만 할 수 있다.
- write_a_candidate: 보상 코드와 환경 설정을 써서 후보를 만든다. 정해 둔 폴더 안에만 쓰고, 쓰는 즉시 검사한다.
- read_a_candidate: 이전에 쓴 후보의 코드, 설정, 결과를 다시 읽는다.
- train_the_candidates: 검사를 통과한 후보들을 학습시킨다. 학습 스텝 수와 제한 시간은 여기에 정해져 있고,
  에이전트가 바꿀 수 없다.
- finish: 실험을 끝낸다.

후보마다 폴더를 하나씩 쓴다: reward.py, settings.json, reason.txt, 학습한 뒤에는 training/result.json 등.
도구의 이름과 인자, 도구가 돌려주는 글은 실험을 실행했을 때의 것 그대로 둔다. 글에서 '안'은 후보(candidate)를 가리킨다.
"""

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from candidate_environment import (
    REQUIRED_SETTINGS,
    SETTING_DESCRIPTIONS,
    SETTING_LIMITS,
    SettingsRejectedError,
    parse_settings,
    save_settings,
)
from candidate_reward import CandidateReward, RewardRejectedError
from demonstration_selection import TrainingDemonstration
from local_language_model import Message, ToolCall
from real_table_environment import PROGRESS_GRASPED, PROGRESS_LIFTED, PROGRESS_NEVER_GRASPED
from reward_along_demonstrations import (
    compute_rewards_along_demonstrations,
    describe_non_growing_phases,
    format_reward_table,
)
from so101_table_judgment import InnerLimitsOfTheBox
from train_candidate import RESULT_FILE_NAME, REWARD_FILE_NAME, SETTINGS_FILE_NAME

REASON_FILE_NAME = "reason.txt"
TRAINING_DIRECTORY_NAME = "training"
CANDIDATE_NAME_PATTERN = re.compile(r"[a-z][a-z0-9_]{2,39}")
MAX_REASON_LENGTH = 600
PERCENT = 100.0
TEN_THOUSAND = 10_000

FAILURE_DESCRIPTIONS = {
    PROGRESS_NEVER_GRASPED: "쥐지 못함",
    PROGRESS_GRASPED: "쥐었지만 들지 못함",
    PROGRESS_LIFTED: "들었지만 넣지 못함",
}

WRITE_TOOL_NAME = "write_a_candidate"
READ_TOOL_NAME = "read_a_candidate"
TRAIN_TOOL_NAME = "train_the_candidates"
FINISH_TOOL_NAME = "finish"


@dataclass(frozen=True)
class ExperimentLimits:
    """에이전트가 넘을 수 없는 한도."""

    round_count: int = 8
    max_candidates_per_round: int = 4
    # 후보 하나를 쓸 수 있는 횟수. 처음 쓴 것과 고쳐 쓴 것을 합친 횟수다.
    max_writes_per_candidate: int = 6
    max_calls_per_round: int = 32


@dataclass
class Candidate:
    """후보 하나. 검사를 통과해야 학습시킬 수 있다."""

    name: str
    round_number: int
    directory: Path
    reason: str = ""
    write_count: int = 0
    is_accepted: bool = False
    result: dict[str, object] | None = None


# 후보들의 폴더를 받아 함께 학습시키고, 후보마다 결과(result.json의 내용)나 실패한 이유를 돌려주는 함수.
TrainingFunction = Callable[[Sequence[Path]], list[dict[str, object] | str]]


def build_tool_descriptions() -> list[Message]:
    """모델에게 알려 주는 도구의 이름과 인자."""
    settings = {}
    for name, (min_value, max_value) in SETTING_LIMITS.items():
        settings[name] = {
            "type": "number",
            "description": f"{SETTING_DESCRIPTIONS[name]}. {min_value}~{max_value}",
        }
    return [
        make_tool_description(
            WRITE_TOOL_NAME,
            "보상 함수와 환경의 설정을 써서 안 하나를 만든다. 쓰자마자 검사한다. 사람이 성공한 시범을 지나가며 "
            "보상의 합이 커지지 않으면 받지 않고, 어디인지와 까닭이 된 항을 돌려준다.",
            {
                "name": {
                    "type": "string",
                    "description": "안의 이름. 영어 소문자, 숫자, 밑줄(보기: lift_before_carry)",
                },
                "reason": {
                    "type": "string",
                    "description": "이 안을 쓰는 까닭. 앞의 결과에서 무엇을 보고 무엇을 바꾸는지 두세 문장",
                },
                "reward_code": {"type": "string", "description": "def reward(seen): 로 시작하는 파이썬 함수 하나"},
                "settings": {
                    "type": "object",
                    "properties": settings,
                    "required": list(REQUIRED_SETTINGS),
                    "description": "환경의 설정. 중간에서 시작하는 몫 둘은 꼭 적는다. 적지 않은 나머지는 기본값",
                },
            },
            ["name", "reason", "reward_code", "settings"],
        ),
        make_tool_description(
            READ_TOOL_NAME,
            "앞에서 쓴 안의 코드, 설정, 까닭, 결과를 다시 본다.",
            {"name": {"type": "string", "description": "안의 이름"}},
            ["name"],
        ),
        make_tool_description(
            TRAIN_TOOL_NAME,
            "검사를 통과한 이번 회차의 안들을 함께 학습하고 평가한다. 부르면 이번 회차가 끝난다.",
            {"names": {"type": "array", "items": {"type": "string"}, "description": "학습할 안들의 이름"}},
            ["names"],
        ),
        make_tool_description(
            FINISH_TOOL_NAME,
            "더 나아질 것이 없다고 볼 때, 실험을 끝낸다.",
            {"reason": {"type": "string", "description": "끝내는 까닭"}},
            ["reason"],
        ),
    ]


def make_tool_description(name: str, description: str, properties: dict[str, object], required: list[str]) -> Message:
    parameters = {"type": "object", "properties": properties, "required": required}
    return {"type": "function", "function": {"name": name, "description": description, "parameters": parameters}}


class ToolCallRejectedError(Exception):
    """도구 호출을 거부하는 이유. 이 글은 에이전트에게 그대로 돌려준다."""


def get_text_argument(arguments: dict[str, object], name: str) -> str:
    value = arguments.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ToolCallRejectedError(f"'{name}'에 글을 적어야 합니다.")
    return value.strip()


@dataclass
class RewardExperimentTools:
    """에이전트가 도구를 호출하면 그 일을 하고, 에이전트에게 보여 줄 결과를 글로 돌려준다."""

    directory: Path
    limits: ExperimentLimits
    trainer: TrainingFunction
    demonstrations: list[TrainingDemonstration]
    box_limits: InnerLimitsOfTheBox
    candidates: dict[str, Candidate] = field(default_factory=dict)
    round_number: int = 0
    is_round_over: bool = False
    has_finished: bool = False

    def start_round(self) -> None:
        self.round_number += 1
        self.is_round_over = False

    def load_completed_rounds(self) -> None:
        """중단했던 실험을 이어서 한다. 학습까지 마친 회차의 후보들을 폴더에서 다시 읽는다."""
        while True:
            round_number = self.round_number + 1
            directories = sorted(
                path.parent for path in self.directory.glob(f"round_{round_number}/*/{REASON_FILE_NAME}")
            )
            results = [load_result(directory) for directory in directories]
            if all(result is None for result in results):
                return
            for directory, result in zip(directories, results, strict=True):
                self.candidates[directory.name] = Candidate(
                    name=directory.name,
                    round_number=round_number,
                    directory=directory,
                    reason=(directory / REASON_FILE_NAME).read_text(encoding="utf-8").strip(),
                    write_count=len(list(directory.glob("writing_*.py"))),
                    is_accepted=True,
                    result=result,
                )
            self.round_number = round_number

    def get_tool_descriptions(self) -> list[Message]:
        return build_tool_descriptions()

    def get_max_calls_per_round(self) -> int:
        return self.limits.max_calls_per_round

    def end_round(self) -> str:
        """에이전트가 학습을 호출하지 않고 회차가 끝났으면, 검사를 통과한 후보를 모두 학습시킨다."""
        names = [candidate.name for candidate in self.get_round_candidates() if candidate.is_accepted]
        self.is_round_over = True
        if not names:
            return "검사를 통과한 안이 없습니다."
        return self.train_candidates({"names": names})

    def run_tool(self, tool_call: ToolCall) -> str:
        """도구 하나를 실행한다. 잘못 호출했으면 실험을 멈추지 않고 이유를 돌려준다."""
        handlers = {
            WRITE_TOOL_NAME: self.write_candidate,
            READ_TOOL_NAME: self.read_candidate,
            TRAIN_TOOL_NAME: self.train_candidates,
            FINISH_TOOL_NAME: self.finish_experiment,
        }
        if tool_call.name not in handlers:
            return f"받지 못함: '{tool_call.name}'이라는 도구는 없습니다. 있는 것: {', '.join(handlers)}"
        try:
            return handlers[tool_call.name](tool_call.arguments)
        except (ToolCallRejectedError, RewardRejectedError, SettingsRejectedError) as error:
            return f"받지 못함: {error}"

    def get_round_candidates(self) -> list[Candidate]:
        return [candidate for candidate in self.candidates.values() if candidate.round_number == self.round_number]

    def get_writable_candidate(self, name: str) -> Candidate:
        """새 후보이거나, 이번 회차에 썼지만 아직 학습시키지 않은 후보."""
        if not CANDIDATE_NAME_PATTERN.fullmatch(name):
            raise ToolCallRejectedError("이름은 영어 소문자로 시작하고 소문자, 숫자, 밑줄로 3~40자여야 합니다.")
        candidate = self.candidates.get(name)
        if candidate is None:
            if len(self.get_round_candidates()) >= self.limits.max_candidates_per_round:
                raise ToolCallRejectedError(
                    f"한 회차에 안은 {self.limits.max_candidates_per_round}개까지입니다. "
                    f"쓴 안을 학습하세요({TRAIN_TOOL_NAME})."
                )
            directory = self.directory / f"round_{self.round_number}" / name
            candidate = Candidate(name, self.round_number, directory)
            self.candidates[name] = candidate
        if candidate.round_number != self.round_number:
            raise ToolCallRejectedError(f"'{name}'은 앞의 회차에서 쓴 이름입니다. 다른 이름을 쓰세요.")
        if candidate.write_count >= self.limits.max_writes_per_candidate:
            raise ToolCallRejectedError(f"'{name}'은 이미 {candidate.write_count}번 썼습니다. 이 안은 버립니다.")
        return candidate

    def write_candidate(self, arguments: dict[str, object]) -> str:
        name = get_text_argument(arguments, "name")
        reason = get_text_argument(arguments, "reason")[:MAX_REASON_LENGTH]
        code = get_text_argument(arguments, "reward_code")
        candidate = self.get_writable_candidate(name)
        candidate.write_count += 1
        candidate.is_accepted = False
        candidate.reason = reason
        candidate.directory.mkdir(parents=True, exist_ok=True)
        # 거부한 코드도 저장해 둔다. 몇 번 만에 통과했는지, 무엇 때문에 거부됐는지를 나중에 센다.
        (candidate.directory / f"writing_{candidate.write_count}.py").write_text(code + "\n", encoding="utf-8")
        reward = CandidateReward(code)
        settings = parse_settings(extract_settings(arguments))
        reward_table = self.build_reward_growth_table(reward, candidate)
        (candidate.directory / REWARD_FILE_NAME).write_text(code + "\n", encoding="utf-8")
        save_settings(settings, candidate.directory / SETTINGS_FILE_NAME)
        (candidate.directory / REASON_FILE_NAME).write_text(reason + "\n", encoding="utf-8")
        candidate.is_accepted = True
        return f"받음: '{name}'.\n{reward_table}"

    def build_reward_growth_table(self, reward: CandidateReward, candidate: Candidate) -> str:
        """시범을 따라가는 동안 합이 계속 커지는 보상이면 그 표를 돌려준다.

        커지지 않는 단계가 있으면 거부하고, 고칠 곳을 알려 준다.
        """
        rewards = compute_rewards_along_demonstrations(reward, self.demonstrations, self.box_limits)
        title = "사람이 성공한 시범을 지나가며, 때마다 가만히 있을 때 이 보상이 한 스텝에 주는 값"
        reward_table = f"{title}(시범 {len(self.demonstrations)}개의 평균):\n{format_reward_table(rewards)}"
        sentences = describe_non_growing_phases(rewards)
        if not sentences:
            return reward_table
        remaining_writes = self.limits.max_writes_per_candidate - candidate.write_count
        message_lines = [
            "시범을 지나가며 합이 커지지 않는 곳이 있습니다.",
            *sentences,
            reward_table,
            f"고쳐서 같은 이름으로 다시 부르세요. 이 안은 {remaining_writes}번 더 쓸 수 있습니다.",
        ]
        raise ToolCallRejectedError("\n".join(message_lines))

    def read_candidate(self, arguments: dict[str, object]) -> str:
        name = get_text_argument(arguments, "name")
        candidate = self.candidates.get(name)
        if candidate is None or not candidate.is_accepted:
            raise ToolCallRejectedError(f"'{name}'이라는 안은 없습니다.")
        return describe_candidate(candidate)

    def train_candidates(self, arguments: dict[str, object]) -> str:
        names = arguments.get("names")
        if not isinstance(names, list) or not names:
            raise ToolCallRejectedError("'names'에 학습할 안들의 이름을 적어야 합니다.")
        chosen_candidates = []
        for candidate in self.get_round_candidates():
            if candidate.name in names and candidate.is_accepted:
                chosen_candidates.append(candidate)
        if not chosen_candidates:
            raise ToolCallRejectedError(
                f"이번 회차에 검사를 통과한 안이 그 가운데 없습니다. 먼저 쓰세요({WRITE_TOOL_NAME})."
            )
        training_answers = self.trainer([candidate.directory for candidate in chosen_candidates])
        lines = []
        for candidate, training_answer in zip(chosen_candidates, training_answers, strict=True):
            if isinstance(training_answer, str):
                lines.append(f"'{candidate.name}': 학습이 끝까지 가지 못했습니다. {training_answer}")
                continue
            candidate.result = training_answer
            lines.append(f"'{candidate.name}':\n{format_result(training_answer)}")
        self.is_round_over = True
        return "\n\n".join(lines)

    def finish_experiment(self, arguments: dict[str, object]) -> str:
        reason = get_text_argument(arguments, "reason")
        self.is_round_over = True
        self.has_finished = True
        return f"끝냄: {reason}"

    def get_trained_candidates(self) -> list[Candidate]:
        return [candidate for candidate in self.candidates.values() if candidate.result is not None]

    def find_best_candidate(self) -> Candidate | None:
        """가장 멀리 진행한 후보.

        성공이 많은 후보, 같으면 블록을 들어 올린 횟수가 많은 후보, 그것도 같으면 쥔 횟수가 많은 후보다.
        모두 같으면 먼저 쓴 후보다.
        """
        trained_candidates = self.get_trained_candidates()
        if not trained_candidates:
            return None
        return max(trained_candidates, key=rank_progress)


def rank_progress(candidate: Candidate) -> tuple[float, int, int]:
    if candidate.result is None:
        return 0.0, 0, 0
    failure_counts = candidate.result["failure_counts"]
    return get_success_rate(candidate), failure_counts.get(PROGRESS_LIFTED, 0), failure_counts.get(PROGRESS_GRASPED, 0)


def get_success_rate(candidate: Candidate) -> float:
    if candidate.result is None:
        return 0.0
    return float(candidate.result["success_rate"])


def extract_settings(arguments: dict[str, object]) -> dict[str, object]:
    settings = arguments.get("settings")
    if settings is None:
        return {}
    if isinstance(settings, str):
        try:
            settings = json.loads(settings)
        except json.JSONDecodeError as error:
            raise ToolCallRejectedError(f"'settings'를 읽지 못했습니다: {error}") from error
    if not isinstance(settings, dict):
        raise ToolCallRejectedError("'settings'는 이름과 값의 짝이어야 합니다.")
    return settings


def format_result(result: dict[str, object]) -> str:
    """결과를 에이전트가 읽을 글로 바꾼다.

    성공률, 실패한 에피소드가 어디까지 진행했는지, 실패한 에피소드의 마지막 상태, 학습을 다섯 구간으로 나눈 기록이다.
    """
    lines = [f"- 시도 {result['episodes']}번: 성공 {float(result['success_rate']) * PERCENT:.0f}%"]
    failure_texts = []
    for progress, description in FAILURE_DESCRIPTIONS.items():
        failure_texts.append(f"{description} {result['failure_counts'].get(progress, 0)}번")
    lines.append(f"- 실패가 멈춘 곳: {', '.join(failure_texts)}")
    last_observation = result["last_failure_observation"]
    if last_observation:
        observation_texts = [f"{name} {value}" for name, value in last_observation.items()]
        lines.append(f"- 실패한 시도의 마지막 순간(평균): {', '.join(observation_texts)}")
        phase_counts = [f"'{phase}' {count}번" for phase, count in result["failure_phase_counts"].items()]
        lines.append(f"- 실패한 시도가 끝날 때 머물던 곳(검사의 표와 같은 때): {', '.join(phase_counts)}")
    training_phases = result["training_phases"]
    term_names = list(training_phases[0]["terms"])
    lines.append("- 배우는 동안(다섯 토막의 평균. 항은 한 스텝의 값):")
    lines.append(f"| 스텝(만) | 쥔 시간 | 든 시간 | 상자에 든 시간 | {' | '.join(term_names)} |")
    lines.append(f"|---|---|---|---|{'---|' * len(term_names)}")
    for training_phase in training_phases:
        fraction_texts = [
            f"{training_phase[key] * PERCENT:.0f}%"
            for key in ("grasped_fraction", "lifted_fraction", "in_box_fraction")
        ]
        term_texts = [f"{training_phase['terms'][name]:.3f}" for name in term_names]
        lines.append(
            f"| {training_phase['environment_steps'] / TEN_THOUSAND:.0f} | {' | '.join(fraction_texts)} | "
            f"{' | '.join(term_texts)} |"
        )
    return "\n".join(lines)


def describe_candidate(candidate: Candidate) -> str:
    """후보 하나의 코드, 설정, 이유, 결과."""
    code = (candidate.directory / REWARD_FILE_NAME).read_text(encoding="utf-8").strip()
    settings = (candidate.directory / SETTINGS_FILE_NAME).read_text(encoding="utf-8").strip()
    result = "아직 학습하지 않음"
    if candidate.result is not None:
        result = format_result(candidate.result)
    return (
        f"안 '{candidate.name}'(회차 {candidate.round_number})\n까닭: {candidate.reason}\n"
        f"```python\n{code}\n```\n설정: {settings}\n결과:\n{result}"
    )


def load_result(directory: Path) -> dict[str, object] | None:
    """이미 학습시킨 후보이면 그 결과."""
    path = directory / TRAINING_DIRECTORY_NAME / RESULT_FILE_NAME
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
