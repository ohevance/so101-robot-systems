"""에이전트가 정책을 다른 팔에 맞추는 실험의 테스트.

모터 값을 숨긴 팔이 돌려주는 것, 재생했을 때 두 팔의 차이, 도구의 한도, 회차의 순서를 확인한다.
"""

import csv
from collections.abc import Sequence
from pathlib import Path

import numpy
import pytest
from arm_adaptation_tools import (
    ASK_TOOL_NAME,
    REPLAY_TOOL_NAME,
    SEARCH_TOOL_NAME,
    TRAIN_AGAIN_TOOL_NAME,
    AdaptationLimits,
    ArmAdaptationTools,
    make_motor_values,
    to_agent_values,
)
from candidate_environment import CandidateSettings, save_settings
from demonstration_replay import SceneFromJointRecords
from hidden_motor_arm import (
    HiddenMotorArm,
    compute_joint_differences_deg,
    measure_joint_responses,
    replay_commands_in_simulation,
    sample_episodes,
)
from local_language_model import Message, ModelReply, ToolCall
from motor_parameter_search import perturb_values, search_matching_values
from motors_of_the_so101 import MOTORS_OF_THE_ROBOT_FILE, MotorValues, load_the_motors, the_same_motor_six_times
from normalized_policy import save_policy
from real_table_environment import RealTable, build_real_table
from residual_action import ImitationWithResidual, make_residual_policy
from reward_experiment_tools import FINISH_TOOL_NAME
from run_agent_arm_adaptation import build_adaptation_task_prompt, run_adaptation
from so101_table_scene import FILE_OF_THE_SO101_MODEL

SCENE = SceneFromJointRecords(2.0, 3.7, 2.0, 0.005, (0.02, 0.02))
REAL_ARM_MOTORS_PATH = (
    Path(__file__).resolve().parents[1] / "results/2026-12-29/real_motors/motors/motors_of_the_real_arm.json"
)
# 숨겨 둘 모터 값. 에이전트가 쓰는 값 여섯 개로 정확히 같게 만들 수 있도록, 모든 관절에 같은 값을 쓴다.
HIDDEN_MOTORS = the_same_motor_six_times(16.0, 0.5, 0.8, 0.1, 0.025, 4)


@pytest.fixture(scope="module")
def real_table() -> RealTable:
    if not FILE_OF_THE_SO101_MODEL.is_file():
        pytest.skip("SO-101 모델이 없습니다(tools/get_the_so101_model.sh).")
    return build_real_table(SCENE, load_the_motors(REAL_ARM_MOTORS_PATH))


def test_agent_values_round_trip_to_motor_values() -> None:
    assert make_motor_values(to_agent_values(HIDDEN_MOTORS)) == HIDDEN_MOTORS
    assert to_agent_values(MOTORS_OF_THE_ROBOT_FILE)["stiffness"] == pytest.approx(998.22)


def test_replaying_commands_with_same_motors_gives_same_joint_positions(real_table: RealTable) -> None:
    arm = HiddenMotorArm(real_table, HIDDEN_MOTORS, thread_count=1)
    episodes = sample_episodes(real_table, 2, numpy.random.default_rng(3))
    policy = make_residual_policy(has_imitation=False)
    logs = arm.run_episodes(ImitationWithResidual(None, policy, len(episodes)), episodes)
    assert arm.moved_duration_s == pytest.approx(sum(len(episode_log.commands) for episode_log in logs) / 30)
    joint_positions = [episode_log.joint_positions for episode_log in logs]

    def compute_difference(motors: MotorValues) -> float:
        return float(
            compute_joint_differences_deg(
                joint_positions, replay_commands_in_simulation(real_table, episodes, logs, motors)
            ).max()
        )

    assert compute_difference(HIDDEN_MOTORS) < 1e-6
    assert compute_difference(MOTORS_OF_THE_ROBOT_FILE) > 0.5


def test_weak_and_delayed_joint_shows_steady_state_error_and_lag() -> None:
    times_s = numpy.arange(300) / 30
    command = numpy.stack([numpy.where(times_s < 5, 0.3 * numpy.sin(2 * times_s), 0.3 * numpy.sin(10.0))] * 6, axis=1)
    delayed_positions = numpy.concatenate([numpy.repeat(command[:1], 3, axis=0), command[:-3]]) - numpy.deg2rad(2.0)
    response = measure_joint_responses([command], [delayed_positions])[1]
    assert response.steady_state_error_deg == pytest.approx(2.0, abs=0.3)
    assert response.lag_ms == pytest.approx(100.0)


class ScriptedModel:
    """미리 적어 둔 도구 호출을 차례로 돌려준다."""

    def __init__(self, tool_calls: Sequence[ToolCall]) -> None:
        self.tool_calls = list(tool_calls)
        self.last_message_texts: list[str] = []

    def generate_reply(self, messages: Sequence[Message], tools: Sequence[Message]) -> ModelReply:
        self.last_message_texts.append(str(messages[-1]["content"]))
        return ModelReply("", "", [self.tool_calls.pop(0)], 0.1, 10)


def test_agent_asks_for_episodes_replays_and_trains(tmp_path: Path, real_table: RealTable) -> None:
    candidate_directory = tmp_path / "candidate"
    candidate_directory.mkdir()
    (candidate_directory / "reward.py").write_text(
        "def reward(seen):\n    return {'done': seen.block_rests_in_the_box}\n"
    )
    save_settings(CandidateSettings(), candidate_directory / "settings.json")
    policy_path = tmp_path / "policy.pt"
    save_policy(make_residual_policy(has_imitation=False), policy_path, {})
    trained_directories: list[Path] = []

    def trainer(directory: Path, policy_before: Path) -> dict[str, object] | str:
        assert policy_before == policy_path
        trained_directories.append(directory)
        new_policy_path = directory / "policy.pt"
        save_policy(make_residual_policy(has_imitation=False), new_policy_path, {})
        return {"episodes": 100, "success_rate": 0.5, "policy_path": str(new_policy_path)}

    tools = ArmAdaptationTools(
        directory=tmp_path / "output",
        limits=AdaptationLimits(2, max_episodes_per_round=2, max_replays_per_round=2, replays_per_search=3),
        arm=HiddenMotorArm(real_table, HIDDEN_MOTORS, thread_count=1, evaluation_episodes_per_position=1),
        candidate_directory=candidate_directory,
        policy_path=policy_path,
        current_values=to_agent_values(MOTORS_OF_THE_ROBOT_FILE),
        trainer=trainer,
        random_generator=numpy.random.default_rng(1),
        approve=bool,
    )
    tools.directory.mkdir()
    reason = {"reason": "이유"}
    model = ScriptedModel(
        [
            ToolCall(REPLAY_TOOL_NAME, {**reason, "stiffness": 20}),
            ToolCall(ASK_TOOL_NAME, reason),
            ToolCall(ASK_TOOL_NAME, reason),
            ToolCall(REPLAY_TOOL_NAME, {**reason, "stiffness": 1e9}),
            ToolCall(REPLAY_TOOL_NAME, {**reason, "stiffness": 20}),
            ToolCall(SEARCH_TOOL_NAME, {**reason, "values_to_search": ["the weight"]}),
            ToolCall(SEARCH_TOOL_NAME, {**reason, "values_to_search": ["stiffness", "delay_in_milliseconds"]}),
            ToolCall(REPLAY_TOOL_NAME, {**reason, **to_agent_values(HIDDEN_MOTORS)}),
            ToolCall(REPLAY_TOOL_NAME, reason),
            ToolCall(TRAIN_AGAIN_TOOL_NAME, reason),
            ToolCall(FINISH_TOOL_NAME, reason),
        ]
    )
    rows = run_adaptation(model, tools, tools.directory)
    message_texts = model.last_message_texts
    assert "먼저 기록을 받으세요" in message_texts[1]
    assert "번 성공" in message_texts[2]
    assert "이미 돌렸습니다" in message_texts[3]
    assert "사이의 수여야" in message_texts[4]
    assert "있는 이름" in message_texts[6]
    assert "되풀이 3번으로 찾았습니다" in message_texts[7]
    assert "두 팔의 관절 각도의 차이: 0.00도" in message_texts[8]
    assert "되풀이를 다 썼습니다" in message_texts[9]
    # 값을 적지 않고 추가 학습을 호출하면 마지막에 재생한 값, 곧 숨겨 둔 것과 같은 값으로 학습한다.
    assert load_the_motors(trained_directories[0] / "motors.json") == HIDDEN_MOTORS
    assert [row.completed_trainings for row in rows] == [0, 1]
    assert rows[1].min_difference_deg == pytest.approx(0.0, abs=1e-6)
    with (tools.directory / "adaptation.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 2
    assert float(rows[1]["stiffness"]) == 16.0


def test_search_finds_values_with_zero_difference() -> None:
    """두 값을 곱하고 나눈 값이 같아야 차이가 0이 되는 문제. 하나는 0에서 시작하고, 나머지 하나는 찾지 않는다."""
    limits = {"first": (0.0, 1000.0), "second": (0.0, 10.0), "third": (0.0, 1.0)}

    def compute_difference(values: dict[str, float]) -> float:
        return abs(numpy.log((values["first"] + 1) / 16)) + abs(values["second"] - 2.0) + values["third"]

    initial_values = {"first": 900.0, "second": 0.0, "third": 0.5}
    search_result = search_matching_values(
        compute_difference, initial_values, ["first", "second"], limits, 300, numpy.random.default_rng(1)
    )
    assert search_result.values["first"] == pytest.approx(15.0, rel=0.1)
    assert search_result.values["second"] == pytest.approx(2.0, abs=0.1)
    assert search_result.values["third"] == 0.5
    assert search_result.difference_deg == pytest.approx(compute_difference(search_result.values))


def test_perturbed_values_stay_within_limits() -> None:
    limits = {"first": (1.0, 20.0)}
    random_generator = numpy.random.default_rng(1)
    values = [perturb_values({"first": 5.0}, ["first"], limits, 3.0, random_generator)["first"] for _ in range(50)]
    assert min(values) == 1.0
    assert max(values) == 20.0


def test_task_prompt_does_not_reveal_hidden_motor_values() -> None:
    task = build_adaptation_task_prompt(AdaptationLimits())
    assert "15.9" not in task
    assert "{" not in task
