"""에이전트의 실험: 코드 검사, 보상 코드가 읽는 값, 설정의 범위, 도구의 한도, 회차의 순서, 모델에게 보내는 요청의 형식.

언어 모델은 쓰지 않는다. 미리 적어 둔 답을 차례로 돌려주는 것으로 바꿔서, 어떤 답이 와도 실험이 정해 둔 순서와 한도를
지키는지 확인한다.
"""

import json
import threading
from collections.abc import Iterator, Sequence
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy
import pytest
from agent_conversation import REMINDER
from agent_prompts import build_task_prompt
from candidate_environment import (
    CandidateEnvironment,
    CandidateSettings,
    SettingsRejectedError,
    parse_settings,
)
from candidate_reward import CandidateReward, RewardObservation, RewardRejectedError, compute_reward_observation
from demonstration_replay import SceneFromJointRecords
from demonstration_selection import (
    TrainingDemonstration,
    collect_states_before_reaching_box,
    collect_successful_demonstrations,
)
from human_designed_reward import HUMAN_REWARD_CODE
from local_language_model import (
    LocalLanguageModel,
    Message,
    ModelReply,
    ModelRequestError,
    ToolCall,
)
from motors_of_the_so101 import MotorsOfTheTraining, MotorValues, load_the_motors
from real_table_environment import PROGRESS_LIFTED, RealTable, RealTablePickEnvironment, build_real_table
from reward_along_demonstrations import (
    PHASE_APPROACHING,
    PHASE_CARRIED,
    PHASE_CLOSING,
    PHASE_FAR,
    PHASE_GRASPED,
    PHASE_IN_BOX,
    PHASES,
    classify_phases,
    compute_rewards_along_demonstrations,
    describe_non_growing_phases,
)
from reward_experiment_tools import (
    FINISH_TOOL_NAME,
    READ_TOOL_NAME,
    TRAIN_TOOL_NAME,
    WRITE_TOOL_NAME,
    ExperimentLimits,
    RewardExperimentTools,
    build_tool_descriptions,
)
from run_agent_reward_experiment import run_experiment
from so101_table_judgment import inner_limits_of_the_box
from so101_table_scene import FILE_OF_THE_SO101_MODEL

REAL_ARM_MOTORS_PATH = (
    Path(__file__).resolve().parents[1] / "results/2026-12-29/real_motors/motors/motors_of_the_real_arm.json"
)
SCENE = SceneFromJointRecords(2.0, 3.7, 2.0, 0.005, (0.02, 0.02))
VALID_REWARD_CODE = """import numpy as np
def reward(seen):
    held = seen.fixed_jaw_touches_the_block * seen.moving_jaw_touches_the_block
    near = 1 - np.tanh(seen.distance_from_the_hand_to_the_block / 0.1)
    closing = near * (1 - seen.how_open_the_jaws_are)
    lifted = held * (2 + 20 * seen.height_of_the_block_above_the_desk)
    over_the_box = 5 * seen.block_is_between_the_walls_of_the_box
    done = 9 * seen.block_rests_in_the_box
    return {"near": near, "closing": closing, "lifted": lifted, "over_the_box": over_the_box, "done": done}
"""
# 다가가는 동안에는 보상이 0이고, 블록을 쥔 뒤에는 더 커지지 않는 보상.
NON_GROWING_REWARD_CODE = """def reward(seen):
    held = seen.fixed_jaw_touches_the_block * seen.moving_jaw_touches_the_block
    return {"held": held, "calm": -0.01 * seen.speed_of_the_joints, "done": seen.block_rests_in_the_box}
"""


MID_TASK_START_SETTINGS = {
    "share_of_the_starts_in_the_middle_at_first": 0.5,
    "share_of_the_starts_in_the_middle_at_the_end": 0.0,
}


def make_reward_observation(environment_count: int = 3) -> RewardObservation:
    return compute_reward_observation(
        numpy.zeros((environment_count, 38)),
        numpy.zeros((environment_count, 6)),
        numpy.zeros(environment_count),
        inner_limits_of_the_box(),
    )


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("return {'a': open('/etc/passwd')}", "numpy의 함수뿐"),
        ("return {'a': seen.__class__}", "seen.__class__"),
        ("return {'a': numpy.load('some.npy')}", "numpy.load"),
        ("return {'a': seen.height_of_the_block}", "있는 것"),
        ("return {'a': (lambda: 1)()}", "numpy의 함수뿐"),
        ("return {'a': [part for part in seen.speed_of_the_joints]}", "쓸 수 없습니다"),
        ("return {'a': 1.0 if seen.seconds_since_the_start > 1 else 0.0}", "numpy.where"),
        ("return {'a': numpy.exp.__globals__}", "점(.)"),
    ],
)
def test_code_beyond_plain_calculation_is_rejected(line: str, message: str) -> None:
    with pytest.raises(RewardRejectedError) as rejection:
        CandidateReward(f"def reward(seen):\n    {line}")
    assert message in str(rejection.value)


@pytest.mark.parametrize(
    "code", ["import os\n" + VALID_REWARD_CODE, VALID_REWARD_CODE + "print(1)\n", "def other(seen):\n    return {}"]
)
def test_only_single_reward_function_is_accepted(code: str) -> None:
    with pytest.raises(RewardRejectedError):
        CandidateReward(code)


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("return {'a': 9 ** 9 ** 9}", "OverflowError"),
        ("return {'a': 1 / seen.speed_of_the_joints}", "무한대"),
        ("return {'a': 101.0}", "너무 큽니다"),
        ("return seen.speed_of_the_joints", "dict"),
        ("return {'a': 'many'}", "환경마다 하나인 수"),
    ],
)
def test_unusable_term_values_are_rejected(line: str, message: str) -> None:
    reward = CandidateReward(f"def reward(seen):\n    {line}")
    with pytest.raises(RewardRejectedError) as rejection:
        reward.compute_terms(make_reward_observation())
    assert message in str(rejection.value)


def test_reward_observation_matches_environment_observation() -> None:
    box_limits = inner_limits_of_the_box()
    observations = numpy.zeros((2, 38))
    # 첫째 환경: 블록이 상자 가운데의 바닥에 있고 어느 턱도 닿지 않았다.
    # 둘째 환경: 블록이 책상 위 2cm에 들려 있고 두 턱이 닿았다.
    observations[0, 21:24] = [
        (box_limits.lowest_x + box_limits.highest_x) / 2,
        (box_limits.lowest_y + box_limits.highest_y) / 2,
        0.02,
    ]
    observations[1, 21:24] = [0.2, -0.1, 0.035]
    observations[1, 30:33] = [0.0, 0.003, 0.004]
    observations[1, 36:38] = 1.0
    reward_observation = compute_reward_observation(
        observations, numpy.full((2, 6), 2.0), numpy.array([30, 60]), box_limits
    )
    assert reward_observation.block_rests_in_the_box.tolist() == [1.0, 0.0]
    assert reward_observation.fixed_jaw_touches_the_block.tolist() == [0.0, 1.0]
    assert reward_observation.height_of_the_block_above_the_desk[1] == pytest.approx(0.02)
    assert reward_observation.distance_from_the_hand_to_the_block[1] == pytest.approx(0.005)
    assert reward_observation.seconds_since_the_start.tolist() == [1.0, 2.0]
    # 명령(action)은 -1에서 1 사이로 잘려서 팔에 전달된다. 명령의 크기도 잘린 값으로 계산한다.
    assert reward_observation.size_of_the_action.tolist() == [6.0, 6.0]


@pytest.mark.parametrize(
    "values", [{"steps": 9_000_000}, {"spread_of_the_motors": 3.0}, {"seconds_of_one_episode": "long"}, {"seed": True}]
)
def test_settings_outside_limits_are_rejected(values: dict[str, object]) -> None:
    with pytest.raises(SettingsRejectedError):
        parse_settings({**MID_TASK_START_SETTINGS, **values})


def test_mid_task_start_settings_are_required() -> None:
    settings = parse_settings(MID_TASK_START_SETTINGS)
    assert settings.share_of_the_starts_in_the_middle_at_first == pytest.approx(0.5)
    with pytest.raises(SettingsRejectedError, match="적어야 합니다"):
        parse_settings({"share_of_the_starts_in_the_middle_at_first": 0.5})


@pytest.fixture(scope="module")
def motors() -> MotorValues:
    if not FILE_OF_THE_SO101_MODEL.is_file():
        pytest.skip("SO-101 모델이 없습니다(tools/get_the_so101_model.sh).")
    return load_the_motors(REAL_ARM_MOTORS_PATH)


@pytest.fixture(scope="module")
def real_table(motors: MotorValues) -> RealTable:
    return build_real_table(SCENE, motors)


@pytest.fixture(scope="module")
def demonstrations(motors: MotorValues) -> list[TrainingDemonstration]:
    return collect_successful_demonstrations(SCENE, motors)


def test_environment_returns_candidate_reward(
    real_table: RealTable, motors: MotorValues, demonstrations: list[TrainingDemonstration]
) -> None:
    code = "def reward(seen):\n    return {'time': seen.seconds_since_the_start, 'fixed': 2}"
    settings = CandidateSettings(0.8, 0.2, seconds_of_one_episode=5.0)
    environment = CandidateEnvironment(8, 1, real_table, motors, CandidateReward(code), settings)
    environment.set_mid_task_start_states(
        collect_states_before_reaching_box(demonstrations, environment.limits_of_the_box)
    )
    assert environment.share_of_the_starts_in_the_middle == pytest.approx(0.8)
    environment.set_training_progress(training_progress=0.5)
    assert environment.share_of_the_starts_in_the_middle == pytest.approx(0.5)
    environment.steps_done[:] = 149
    result = environment.step(numpy.zeros((8, 6)))
    # 5초(150스텝)짜리 에피소드의 마지막 스텝이다. 보상은 새 에피소드의 0초가 아니라, 끝난 순간의 5초로 계산해야 한다.
    assert result.episode_ended.all()
    assert result.rewards == pytest.approx(numpy.full(8, 7.0))
    assert environment.take_term_means() == {"time": pytest.approx(5.0), "fixed": pytest.approx(2.0)}


def test_reward_table_covers_every_phase(real_table: RealTable, demonstrations: list[TrainingDemonstration]) -> None:
    box_limits = inner_limits_of_the_box(real_table.task_table.box_center_m)
    rewards = {
        phase_reward.phase: phase_reward
        for phase_reward in compute_rewards_along_demonstrations(
            CandidateReward(VALID_REWARD_CODE), demonstrations, box_limits
        )
    }
    assert list(rewards) == list(PHASES)
    assert rewards[PHASE_IN_BOX].terms["done"] == pytest.approx(9.0)
    assert rewards[PHASE_IN_BOX].terms["lifted"] == 0.0
    assert rewards[PHASE_CARRIED].terms["lifted"] > 2 + 20 * 0.03


def test_non_growing_phases_are_reported(real_table: RealTable, demonstrations: list[TrainingDemonstration]) -> None:
    box_limits = inner_limits_of_the_box(real_table.task_table.box_center_m)
    assert (
        describe_non_growing_phases(
            compute_rewards_along_demonstrations(CandidateReward(VALID_REWARD_CODE), demonstrations, box_limits)
        )
        == []
    )
    rewards = compute_rewards_along_demonstrations(CandidateReward(NON_GROWING_REWARD_CODE), demonstrations, box_limits)
    # 머물러 있을 때의 값이므로, 사람이 빨리 움직인 단계라고 해서 속도에 대한 벌점이 들어가지 않는다.
    assert rewards[0].get_total() == 0.0
    sentences = describe_non_growing_phases(rewards)
    assert f"'{PHASE_FAR}'(0.000) → '{PHASE_APPROACHING}'(0.000)" in sentences[0]
    assert "커지는 항이 없습니다" in sentences[0]
    assert any(f"→ '{PHASE_CARRIED}'" in sentence for sentence in sentences)
    assert "줄어드는 항: held" in sentences[-1]


def test_human_reward_as_candidate_matches_environment_reward(
    real_table: RealTable, motors: MotorValues, demonstrations: list[TrainingDemonstration]
) -> None:
    reward = CandidateReward(HUMAN_REWARD_CODE)
    environment = RealTablePickEnvironment(32, 1, real_table, MotorsOfTheTraining(motors))
    box_limits = environment.limits_of_the_box
    environment.starting_states = collect_states_before_reaching_box(demonstrations, box_limits)
    environment.share_of_the_starts_in_the_middle = 1.0
    environment.start_again(numpy.arange(32))
    random_generator = numpy.random.default_rng(1)
    grasp_step_count = 0
    for _ in range(60):
        actions = random_generator.uniform(-0.4, 0.4, (32, 6))
        result = environment.step(actions)
        terms = reward.compute_terms(
            compute_reward_observation(result.last_observations, actions, numpy.zeros(32), box_limits)
        )
        assert sum(terms.values()) == pytest.approx(result.rewards, abs=1e-5)
        grasp_step_count += int(result.is_grasped.sum())
    assert grasp_step_count > 0
    assert describe_non_growing_phases(compute_rewards_along_demonstrations(reward, demonstrations, box_limits)) == []


def test_state_is_assigned_to_latest_matching_phase() -> None:
    box_limits = inner_limits_of_the_box()
    observations = numpy.zeros((4, 38))
    observations[:, 21:24] = [0.2, -0.1, 0.015]
    # 손에서 블록까지의 거리: 20cm, 7cm, 1cm(집게를 오므린 상태), 1cm(두 턱이 닿은 상태)
    observations[:, 30] = [0.20, 0.07, 0.01, 0.01]
    observations[3, 36:38] = 1.0
    reward_observation = compute_reward_observation(observations, numpy.zeros((4, 6)), numpy.zeros(4), box_limits)
    phase_names = [PHASES[index] for index in classify_phases(reward_observation)]
    assert phase_names == [PHASE_FAR, PHASE_APPROACHING, PHASE_CLOSING, PHASE_GRASPED]


class ScriptedModel:
    """미리 적어 둔 답을 차례로 돌려준다. 받은 요청은 모두 저장해 둔다."""

    def __init__(self, answers: Sequence[ToolCall | str]) -> None:
        self.answers = list(answers)
        self.questions: list[list[Message]] = []

    def generate_reply(self, messages: Sequence[Message], tools: Sequence[Message]) -> ModelReply:
        self.questions.append(list(messages))
        answer = self.answers.pop(0)
        if isinstance(answer, str):
            return ModelReply(answer, "", [], 0.1, 10)
        return ModelReply("", "생각", [answer], 0.1, 10)


def make_result(success_rate: float) -> dict[str, object]:
    training_phase = {
        "environment_steps": 600_000,
        "grasped_fraction": 0.1,
        "lifted_fraction": 0.05,
        "in_box_fraction": 0.0,
        "terms": {"near": 0.4},
    }
    return {
        "episodes": 100,
        "success_rate": success_rate,
        "failure_counts": {PROGRESS_LIFTED: round(100 - 100 * success_rate)},
        "last_failure_observation": {"how_open_the_jaws_are": 0.31},
        "failure_phase_counts": {PHASE_CARRIED: round(100 - 100 * success_rate)},
        "training_phases": [training_phase],
        "environment_steps": 4_000_000,
    }


def make_write_call(name: str, code: str = VALID_REWARD_CODE, **settings: object) -> ToolCall:
    arguments = {"name": name, "reason": f"{name}의 이유", "reward_code": code}
    return ToolCall(WRITE_TOOL_NAME, {**arguments, "settings": {**MID_TASK_START_SETTINGS, **settings}})


def make_tools_with_fixed_results(
    directory: Path,
    demonstrations: list[TrainingDemonstration],
    success_rates: Sequence[float],
    limits: ExperimentLimits,
) -> RewardExperimentTools:
    """학습은 하지 않고, 미리 적어 둔 성공률을 차례로 돌려주는 도구."""
    remaining_rates = list(success_rates)

    def trainer(directories: Sequence[Path]) -> list[dict[str, object] | str]:
        return [make_result(remaining_rates.pop(0)) for _ in directories]

    return RewardExperimentTools(directory, limits, trainer, demonstrations, inner_limits_of_the_box())


def test_agent_works_in_rounds_and_sees_previous_results(
    tmp_path: Path, demonstrations: list[TrainingDemonstration]
) -> None:
    model = ScriptedModel(
        [
            "먼저 생각해 보겠습니다.",
            make_write_call("first_idea", "def reward(seen):\n    return {'a': seen.nothing}"),
            make_write_call("first_idea", NON_GROWING_REWARD_CODE),
            make_write_call("first_idea"),
            make_write_call("second_idea", seconds_of_one_episode=10),
            ToolCall(TRAIN_TOOL_NAME, {"names": ["first_idea", "second_idea"]}),
            ToolCall(READ_TOOL_NAME, {"name": "first_idea"}),
            make_write_call("third_idea"),
            ToolCall(TRAIN_TOOL_NAME, {"names": ["third_idea"]}),
            ToolCall(FINISH_TOOL_NAME, {"reason": "더 나아지지 않음"}),
        ]
    )
    tools = make_tools_with_fixed_results(tmp_path, demonstrations, [0.1, 0.4, 0.3], ExperimentLimits(round_count=5))
    run_experiment(model, tools, tmp_path, "과제")

    assert model.answers == []
    assert model.questions[1][-1]["content"] == REMINDER
    assert "받지 못함" in model.questions[2][-1]["content"]
    # 새 회차는 새 대화로 시작한다. 이전 회차에서 한 일은 표와 가장 좋았던 후보의 코드로 전달한다.
    assert "합이 커지지 않는 곳" in model.questions[3][-1]["content"]
    second_round_first_question = model.questions[6]
    assert len(second_round_first_question) == 2
    assert "second_idea | 40%" in second_round_first_question[1]["content"]
    assert "def reward(seen)" in second_round_first_question[1]["content"]
    assert tools.find_best_candidate().name == "second_idea"
    assert tools.has_finished
    assert (tmp_path / "round_1/first_idea/writing_1.py").is_file()
    assert json.loads((tmp_path / "round_1/second_idea/settings.json").read_text())["seconds_of_one_episode"] == 10
    kinds = [json.loads(line)["kind"] for line in (tmp_path / "conversation.jsonl").read_text().splitlines()]
    assert kinds.count("reply") == 10
    assert (tmp_path / "candidates.csv").read_text().count("\n") == 4


def test_limits_hold_for_any_tool_call(tmp_path: Path, demonstrations: list[TrainingDemonstration]) -> None:
    limits = ExperimentLimits(max_candidates_per_round=2, max_writes_per_candidate=2)
    tools = make_tools_with_fixed_results(tmp_path, demonstrations, [0.5], limits)
    tools.start_round()
    rejected_code = "def reward(seen):\n    return 1"
    assert "없습니다" in tools.run_tool(ToolCall("run_a_command", {"command": "ls"}))
    assert "소문자" in tools.run_tool(make_write_call("../outside"))
    assert "먼저 쓰세요" in tools.run_tool(ToolCall(TRAIN_TOOL_NAME, {"names": ["idea"]}))
    assert "dict" in tools.run_tool(make_write_call("idea", rejected_code))
    assert "dict" in tools.run_tool(make_write_call("idea", rejected_code))
    assert "이 안은 버립니다" in tools.run_tool(make_write_call("idea"))
    assert "받음" in tools.run_tool(make_write_call("other_idea"))
    assert "2개까지" in tools.run_tool(make_write_call("one_too_many"))
    assert "성공 50%" in tools.run_tool(ToolCall(TRAIN_TOOL_NAME, {"names": ["idea", "other_idea"]}))
    assert tools.is_round_over
    tools.start_round()
    assert "앞의 회차" in tools.run_tool(make_write_call("other_idea"))
    assert sorted(path.name for path in tmp_path.iterdir()) == ["round_1"]


def test_interrupted_experiment_resumes_at_next_round(
    tmp_path: Path, demonstrations: list[TrainingDemonstration]
) -> None:
    tools = make_tools_with_fixed_results(tmp_path, demonstrations, [], ExperimentLimits())
    tools.start_round()
    tools.run_tool(make_write_call("trained_idea"))
    tools.run_tool(make_write_call("other_idea"))
    training = tmp_path / "round_1/trained_idea/training"
    training.mkdir()
    (training / "result.json").write_text(json.dumps(make_result(0.6)))
    tools.start_round()
    tools.run_tool(make_write_call("idea_of_the_round_that_was_stopped"))

    resumed_tools = make_tools_with_fixed_results(tmp_path, demonstrations, [], ExperimentLimits())
    resumed_tools.load_completed_rounds()
    assert resumed_tools.round_number == 1
    assert sorted(resumed_tools.candidates) == ["other_idea", "trained_idea"]
    assert resumed_tools.find_best_candidate().name == "trained_idea"
    assert resumed_tools.find_best_candidate().reason == "trained_idea의 이유"


def test_round_without_tool_call_trains_written_candidates(
    tmp_path: Path, demonstrations: list[TrainingDemonstration]
) -> None:
    answers = [make_write_call("only_idea"), "끝났습니다.", "끝났습니다.", "끝났습니다.", "끝났습니다."]
    tools = make_tools_with_fixed_results(tmp_path, demonstrations, [0.7], ExperimentLimits(round_count=1))
    run_experiment(ScriptedModel(answers), tools, tmp_path, "과제")
    assert tools.find_best_candidate().name == "only_idea"
    assert (tmp_path / "best_candidate.txt").read_text() == "round_1/only_idea\n"


def test_task_prompt_does_not_reveal_human_reward() -> None:
    task = build_task_prompt(ExperimentLimits(), 6_000_000)
    assert "600만 스텝" in task
    assert "{" not in task.replace('{"calm": calm}', "")
    for word in ("tanh(", "오므릴수록", "weight_of"):
        assert word not in task


@pytest.fixture
def model_server() -> Iterator[tuple[str, list[dict[str, object]], list[dict[str, object]]]]:
    """Ollama의 /api/chat과 같은 형식으로, 미리 적어 둔 답을 돌려주는 서버. (주소, 받은 요청들, 돌려줄 답들)"""
    questions: list[dict[str, object]] = []
    answers: list[dict[str, object]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            questions.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            body = json.dumps(answers.pop(0)).encode("utf-8")
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *arguments: object) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}", questions, answers
    server.shutdown()
    thread.join()
    server.server_close()


def test_truncated_reply_is_requested_again_without_thinking(
    model_server: tuple[str, list[dict[str, object]], list[dict[str, object]]],
) -> None:
    server_url, questions, answers = model_server
    call = {"function": {"name": READ_TOOL_NAME, "arguments": {"name": "idea"}}}
    answers.append({"message": {"role": "assistant", "content": "", "thinking": "끝없이"}, "done_reason": "length"})
    answers.append({"message": {"role": "assistant", "content": None, "tool_calls": [call]}, "eval_count": 42})
    reply = LocalLanguageModel("some-model", server_url).generate_reply(
        [{"role": "user", "content": "물음"}], build_tool_descriptions()
    )
    assert reply.tool_calls == [ToolCall(READ_TOOL_NAME, {"name": "idea"})]
    assert reply.text == ""
    assert reply.token_count == 42
    assert [question["think"] for question in questions] == [True, False]
    assert questions[0]["options"]["seed"] != questions[1]["options"]["seed"]
    assert reply.to_message()["tool_calls"][0]["function"]["arguments"] == {"name": "idea"}


def test_unreachable_server_raises_error_with_url() -> None:
    model = LocalLanguageModel("some-model", "http://127.0.0.1:9")
    with pytest.raises(ModelRequestError, match="127.0.0.1:9"):
        model.generate_reply([], [])
