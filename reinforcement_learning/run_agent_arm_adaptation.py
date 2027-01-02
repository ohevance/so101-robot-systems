"""시뮬레이션에서 학습한 정책을 에이전트가 다른 팔에 맞춘다.

다른 팔에서 몇 번 실행해 보고, 시뮬레이션의 모터 값을 고치고, 그 시뮬레이션에서 정책을 추가로 학습시키는 일을 반복한다.

실제 팔에서 하기 전에, 모터 값을 알려 주지 않는 시뮬레이션의 팔(hidden_motor_arm.py)로 한다. 실제 팔의 기록에서 찾은
모터 값을 그 팔에 숨겨 두고, 에이전트의 시뮬레이션은 로봇 파일의 모터 값으로 시작한다.
팔을 움직이는 횟수의 한도는 실험을 시작하기 전에 정한다. 회차마다 10번이다.

--output 폴더에 저장하는 것:
    round_1/              에이전트가 고른 모터 값과, 그 값으로 바꾼 시뮬레이션에서 추가로 학습한 정책
    conversation.jsonl    주고받은 모든 메시지
    adaptation.csv        회차마다 한 줄: 다른 팔에서의 성공률, 두 팔의 차이, 팔을 움직인 시간

    python run_agent_arm_adaptation.py --scene <장면 json> --hidden-motors <모터 json> --candidate <고른 후보의 폴더> \
        --policy <policy.pt> --output <폴더>
"""

import argparse
import csv
import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy
from agent_conversation import ConversationRecord, run_round
from arm_adaptation_tools import (
    ASK_TOOL_NAME,
    MOTOR_VALUE_DESCRIPTIONS,
    MOTOR_VALUE_LIMITS,
    MOTORS_FILE_NAME,
    REPLAY_TOOL_NAME,
    SEARCH_TOOL_NAME,
    TRAIN_AGAIN_TOOL_NAME,
    AdaptationLimits,
    AdaptationRound,
    ArmAdaptationTools,
    to_agent_values,
)
from hidden_motor_arm import HiddenMotorArm
from local_language_model import DEFAULT_MODEL, LOCAL_SERVER_URL, LanguageModel, LocalLanguageModel
from motors_of_the_so101 import MOTORS_OF_THE_ROBOT_FILE, load_the_motors
from normalized_policy import load_policy
from real_table_environment import build_real_table, compute_success_rate, load_scene
from residual_action import ImitationWithResidual
from reward_experiment_tools import FINISH_TOOL_NAME, PERCENT, TRAINING_DIRECTORY_NAME
from run_agent_reward_experiment import CandidateTrainer, TrainingOptions
from train_candidate import DEFAULT_TRAINING_STEPS, POLICY_FILE_NAME

ADAPTATION_CSV_NAME = "adaptation.csv"
EPISODE_SEED = 20261231
# 회차의 에피소드에서 이 비율 이상 성공하면 실험을 끝내도 된다고 에이전트에게 알려 준다.
SUFFICIENT_SUCCESS_RATE = 0.9

ADAPTATION_TASK_PROMPT_TEMPLATE = """\
당신은 시뮬레이션에서 배운 정책을 다른 로봇 팔로 옮기는 연구원입니다.

[상황]
시뮬레이션의 팔에서 PPO로 배운 정책이 있습니다. 블록을 집어 상자에 넣습니다. 시뮬레이션에서는 잘합니다.
이 정책을 다른 팔에서 돌리면 잘 안 됩니다. 두 팔은 모양은 같고 모터가 다릅니다. 얼마나 다른지는 모릅니다.
다른 팔에서 알 수 있는 것은 보낸 명령, 잰 관절 각도, 블록이 어디까지 갔는지뿐입니다.

[모터를 나타내는 값] 시뮬레이션의 관절 여섯에 같은 값을 씁니다. 괄호는 넣을 수 있는 폭입니다.
{values}
제어기가 내는 힘 = stiffness × (명령 - 각도) - damping_of_the_controller × 속도. 2.94Nm를 넘지 못합니다.

[할 일] 회차는 {rounds}번입니다. 회차마다:
1. {ask}로 지금의 정책을 다른 팔에서 {trials}번 돌려 기록을 받습니다.
2. {replay}로 그 명령을 시뮬레이션에 그대로 주고, 모터의 값을 바꿔 가며 두 팔의 관절 각도가 같아지게 합니다.
   표에서 무엇이 다른지 보고 어느 값 때문인지 짐작하는 데 쓰세요. {replays}번까지 됩니다.
3. {search}로, 바꿀 값들의 이름을 적으면 도구가 스스로 되풀이하며 두 팔이 가장 같게 움직이는 값을 찾아 줍니다.
   {searches}번까지 됩니다.
4. 충분히 같아졌으면 {train}로, 그 값의 시뮬레이션에서 정책을 이어서 가르칩니다.
목표는 다른 팔에서 성공하는 횟수를 늘리는 것입니다. {trials}번 가운데 {enough}번 이상 성공하면 {finish}로 끝내도 됩니다.
까닭(reason)은 한국어로 짧게 적으세요. 한 번에 도구 하나씩 부르세요.
"""


def build_adaptation_task_prompt(limits: AdaptationLimits) -> str:
    value_lines = []
    for name, description in MOTOR_VALUE_DESCRIPTIONS.items():
        min_value, max_value = MOTOR_VALUE_LIMITS[name]
        value_lines.append(f"- {name}({min_value}~{max_value}): {description}")
    return ADAPTATION_TASK_PROMPT_TEMPLATE.format(
        values="\n".join(value_lines),
        rounds=limits.round_count,
        trials=limits.max_episodes_per_round,
        replays=limits.max_replays_per_round,
        searches=limits.max_searches_per_round,
        enough=round(SUFFICIENT_SUCCESS_RATE * limits.max_episodes_per_round),
        ask=ASK_TOOL_NAME,
        replay=REPLAY_TOOL_NAME,
        search=SEARCH_TOOL_NAME,
        train=TRAIN_AGAIN_TOOL_NAME,
        finish=FINISH_TOOL_NAME,
    )


def format_round_summary(adaptation_round: AdaptationRound) -> str:
    summary = f"- {adaptation_round.round_number}회차:"
    success_rate = adaptation_round.compute_arm_success_rate()
    if success_rate is not None:
        success_count = round(success_rate * len(adaptation_round.logs))
        summary += f" 다른 팔에서 {len(adaptation_round.logs)}번 가운데 {success_count}번 성공."
    if adaptation_round.replays:
        min_difference_deg = min(difference for _, difference in adaptation_round.replays)
        summary += f" 되풀이 {len(adaptation_round.replays)}번, 가장 작은 차이 {min_difference_deg:.2f}도."
    if adaptation_round.training_values is not None:
        summary += f" 가르친 값: {json.dumps(adaptation_round.training_values)}"
    return summary


def build_adaptation_round_prompt(tools: ArmAdaptationTools) -> str:
    lines = [
        f"이번이 {tools.round_number}회차입니다(모두 {tools.limits.round_count}회차).",
        f"시뮬레이션에 지금 든 값: {json.dumps(tools.current_values)}",
    ]
    previous_rounds = tools.rounds[:-1]
    if previous_rounds:
        lines.append("[지금까지 한 일]")
        lines.extend(format_round_summary(adaptation_round) for adaptation_round in previous_rounds)
    lines.append(f"먼저 {ASK_TOOL_NAME}를 불러 지금의 정책을 다른 팔에서 돌려 보세요.")
    return "\n".join(lines)


@dataclass(frozen=True)
class ContinuedTrainer:
    """이전 정책에서 시작해 추가로 학습시킨다. 폴더에 저장된 모터 값을 쓴다."""

    options: TrainingOptions

    def __call__(self, directory: Path, policy_path: Path) -> dict[str, object] | str:
        options = replace(self.options, motors=directory / MOTORS_FILE_NAME, initial_policy_path=policy_path)
        answer = CandidateTrainer(options)([directory])[0]
        if isinstance(answer, str):
            return answer
        return {**answer, "policy_path": str(directory / TRAINING_DIRECTORY_NAME / POLICY_FILE_NAME)}


def evaluate_success_rate_on_arm(arm: HiddenMotorArm, policy_path: Path) -> float:
    """평가 에피소드에서의 성공률. 에이전트에게는 보여 주지 않고 결과 표에만 적는다."""
    policy, _ = load_policy(policy_path)
    evaluation = ImitationWithResidual(None, policy, len(arm.evaluation_episodes))
    return compute_success_rate(arm.evaluate_hidden_from_agent(evaluation))


@dataclass(frozen=True)
class AdaptationRow:
    """결과 표의 한 줄. 정책이 바뀔 때마다 한 줄씩이다. 첫 줄은 다른 팔에 맞추기 전의 정책이다."""

    completed_trainings: int
    arm_moved_duration_s: float
    arm_success_rate: float
    min_difference_deg: float | None
    values: dict[str, float]


def save_adaptation_table(rows: list[AdaptationRow], path: Path) -> None:
    value_names = list(MOTOR_VALUE_LIMITS)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            ["completed_trainings", "arm_moved_duration_s", "arm_success_rate", "min_difference_deg", *value_names]
        )
        for row in rows:
            difference = ""
            if row.min_difference_deg is not None:
                difference = round(row.min_difference_deg, 3)
            values = [row.values[name] for name in value_names]
            success_rate = round(row.arm_success_rate, 4)
            writer.writerow(
                [row.completed_trainings, round(row.arm_moved_duration_s, 1), success_rate, difference, *values]
            )


def run_adaptation(model: LanguageModel, tools: ArmAdaptationTools, output: Path) -> list[AdaptationRow]:
    record = ConversationRecord(output)
    task = build_adaptation_task_prompt(tools.limits)
    record.add(0, "task", text=task)
    rows = [
        AdaptationRow(0, 0.0, evaluate_success_rate_on_arm(tools.arm, tools.policy_path), None, tools.current_values)
    ]
    episode_count = len(tools.arm.evaluation_episodes)
    first_percent = rows[0].arm_success_rate * PERCENT
    print(f"  맞추기 전: 다른 팔에서 에피소드 {episode_count}개 가운데 {first_percent:.1f}% 성공", flush=True)
    while tools.round_number < tools.limits.round_count and not tools.has_finished:
        tools.start_round()
        print(f"  회차 {tools.round_number} / {tools.limits.round_count}", flush=True)
        previous_policy_path = tools.policy_path
        run_round(model, tools, record, task, build_adaptation_round_prompt(tools))
        if tools.policy_path == previous_policy_path:
            continue
        min_difference_deg = None
        if tools.get_current_round().replays:
            min_difference_deg = min(difference for _, difference in tools.get_current_round().replays)
        success_rate = evaluate_success_rate_on_arm(tools.arm, tools.policy_path)
        rows.append(
            AdaptationRow(
                len(rows), tools.arm.moved_duration_s, success_rate, min_difference_deg, dict(tools.current_values)
            )
        )
        save_adaptation_table(rows, output / ADAPTATION_CSV_NAME)
        print(
            f"  {tools.round_number}회차 뒤: 다른 팔에서 에피소드 {episode_count}개 가운데 "
            f"{success_rate * PERCENT:.1f}% 성공",
            flush=True,
        )
    save_adaptation_table(rows, output / ADAPTATION_CSV_NAME)
    return rows


def approve_always(reason: str) -> bool:
    """모터 값을 숨긴 팔은 시뮬레이션이므로 바로 허락한다. 실제 팔에서는 사람이 팔 옆에서 답하는 함수로 바꾼다."""
    print(f"    팔을 움직이는 이유: {reason}", flush=True)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="에이전트가 정책을 다른 팔에 맞춘다.")
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--hidden-motors", type=Path, required=True, help="숨겨 둘 모터 값. 에이전트는 볼 수 없다")
    parser.add_argument("--candidate", type=Path, required=True, help="reward.py와 settings.json이 있는 폴더")
    parser.add_argument("--policy", type=Path, required=True, help="로봇 파일의 모터 값에서 학습한 policy.pt")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--address", default=LOCAL_SERVER_URL)
    parser.add_argument("--rounds", type=int, default=AdaptationLimits.round_count)
    parser.add_argument(
        "--steps", type=int, default=DEFAULT_TRAINING_STEPS, help="회차마다 추가로 학습하는 환경 스텝 수"
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--threads", type=int, default=1)
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)

    hidden_motors = load_the_motors(arguments.hidden_motors)
    # 책상의 배치는 관절 기록에서 추정한 것이다. 시범을 재생하는 데 숨겨 둔 모터 값을 쓰지만,
    # 에이전트에게는 보여 주지 않는다.
    real_table = build_real_table(load_scene(arguments.scene), hidden_motors)
    options = TrainingOptions(
        scene=arguments.scene,
        motors=arguments.hidden_motors,
        steps=arguments.steps,
        seed=arguments.seed,
        thread_count=arguments.threads,
        parallel_trainings=1,
    )
    tools = ArmAdaptationTools(
        directory=arguments.output,
        limits=AdaptationLimits(round_count=arguments.rounds),
        arm=HiddenMotorArm(real_table, hidden_motors),
        candidate_directory=arguments.candidate,
        policy_path=arguments.policy,
        current_values=to_agent_values(MOTORS_OF_THE_ROBOT_FILE),
        trainer=ContinuedTrainer(options),
        random_generator=numpy.random.default_rng(EPISODE_SEED + arguments.seed),
        approve=approve_always,
    )
    run_adaptation(LocalLanguageModel(arguments.model, arguments.address, arguments.seed), tools, arguments.output)


if __name__ == "__main__":
    main()
