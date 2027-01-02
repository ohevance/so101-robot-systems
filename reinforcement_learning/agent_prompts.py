"""에이전트에게 주는 프롬프트: 과제, 할 수 있는 일, 지금까지의 기록.

프롬프트에는 사람이 설계한 보상도, 사람이 실패하면서 알게 된 것도 적지 않는다. 에이전트가 스스로 찾아내는지 보려는
실험이기 때문이다. 알려 주는 것은 검사 결과의 표를 읽는 방법뿐이다. 처음에는 그것도 알려 주지 않았다(이유는
reward_along_demonstrations.py에 적었다).
회차마다 대화를 새로 시작하므로, 이전 회차에서 한 일은 기록의 표와 가장 좋았던 후보의 코드로 전달한다.

프롬프트와 표의 글은 실험을 실행했을 때의 글 그대로 둔다. 공개한 대화 기록(conversation.jsonl)에 그 글이 들어 있기
때문이다. 프롬프트에서는 후보(candidate)를 '안'이라고 불렀다.
"""

from candidate_environment import (
    REQUIRED_SETTINGS,
    SETTING_DESCRIPTIONS,
    SETTING_LIMITS,
    CandidateSettings,
)
from candidate_reward import ALLOWED_NUMPY_FUNCTIONS, MAX_TERM_COUNT, MAX_TERM_VALUE, REWARD_OBSERVATION_DESCRIPTIONS
from reward_along_demonstrations import PHASES
from reward_experiment_tools import (
    FAILURE_DESCRIPTIONS,
    PERCENT,
    TRAIN_TOOL_NAME,
    WRITE_TOOL_NAME,
    Candidate,
    ExperimentLimits,
    RewardExperimentTools,
    describe_candidate,
    get_success_rate,
    rank_progress,
)

TASK_PROMPT_TEMPLATE = """\
당신은 로봇 강화학습의 실험을 하는 연구원입니다. 보상과 환경의 설정을 코드로 쓰고, 학습을 돌리고, 결과를 읽고 고칩니다.

[과제]
책상에 놓인 로봇 팔(관절 다섯과 집게)이 한 변 3cm의 블록을 집어, 옆에 있는 상자에 넣습니다.
성공: 블록이 상자 안에 1초 이어서 있고, 집게가 블록에서 떨어져 있을 것.
블록의 자리와 방향은 시도마다 다릅니다. 팔은 접힌 자세 근처에서 시작합니다.

[배우는 법]
PPO로 배웁니다. 환경 256벌을 함께 돌리고, 안 하나에 {steps}만 스텝을 씁니다. 한 스텝은 1/30초입니다.
행동은 관절 여섯의 목표 각도를 한 스텝에 조금씩(팔은 0.05rad, 집게는 0.15rad까지) 옮기는 것입니다.
보상은 스텝마다 받고, 항들의 합입니다. 배우는 동안 합의 크기는 저절로 맞춰지므로, 항들 사이의 비가 중요합니다.
신경망과 PPO의 설정은 바꿀 수 없습니다.

[목표]
시도 100번에서 성공한 비율을 높이는 것입니다. 회차는 {rounds}번이고, 한 회차에 안을 {candidates}개까지 쓸 수 있습니다.
한 회차의 안들은 서로 다른 생각을 시험해야 합니다. 앞의 결과에서 본 것을 근거로 다음 안을 쓰세요.

[보상 함수]
- 함수 하나만 적습니다. def reward(seen): 로 시작하고, 항의 이름(영어)과 값을 짝지은 dict를 돌려줍니다.
- 항은 {most_terms}개까지입니다.
- seen의 값은 모두 환경마다 하나씩인 numpy 배열입니다. if, for, and, or 대신 numpy.where, numpy.logical_and를 씁니다.
- 쓸 수 있는 함수: {functions}
- 한 항의 값은 {largest_value}을 넘을 수 없습니다.
- 모양의 보기(좋은 보상이라는 뜻이 아닙니다):
def reward(seen):
    calm = -0.01 * seen.speed_of_the_joints
    return {{"calm": calm}}

[seen에 있는 값] 길이는 m, 각도는 rad입니다.
{values}

[환경의 설정] 앞의 둘은 꼭 적어야 합니다. 나머지는 적지 않으면 기본값입니다.
{settings}

[쓰자마자 하는 검사]
사람이 성공한 시범을 여덟 때로 나눕니다: {moments}.
때마다 그 자리에 가만히 있을 때 이 보상이 한 스텝에 주는 합을 셈합니다. 합은 앞의 때에서 뒤의 때로 갈수록 커져야 합니다.
보상은 스텝마다 받고, 성공한 뒤에도 에피소드가 끝날 때까지 받습니다. 그래서 정책은 합이 더 큰 때로 옮겨 가고, 다음 때의
합이 더 크지 않으면 그 앞에 머무릅니다. 커지지 않는 곳이 있는 안은 받지 않고, 어디인지와 줄어든 항을 알려 줍니다.

[차례]
1. {write}를 불러 안을 씁니다. 받지 못하면 까닭을 읽고 고쳐, 같은 이름으로 다시 부릅니다(한 안에 {writings}번까지).
2. 통과하면 표를 돌려받습니다. 뜻한 대로인지 보세요.
3. 안들을 다 썼으면 {train}을 부릅니다. 학습과 평가가 끝나면 이번 회차가 끝납니다.
까닭(reason)은 한국어로 짧게 적으세요. 한 번에 도구 하나씩 부르세요.
"""

FIRST_ROUND_PROMPT = "아직 해 본 것이 없습니다. 이번이 1회차입니다. 서로 다른 안을 써서 학습하세요."


def build_task_prompt(limits: ExperimentLimits, training_steps: int) -> str:
    observation_lines = [f"- {name}: {description}" for name, description in REWARD_OBSERVATION_DESCRIPTIONS.items()]
    default_settings = CandidateSettings()
    setting_lines = []
    for name, description in SETTING_DESCRIPTIONS.items():
        min_value, max_value = SETTING_LIMITS[name]
        setting_limits = f"{min_value}~{max_value}, 기본 {getattr(default_settings, name)}"
        if name in REQUIRED_SETTINGS:
            setting_limits = f"{min_value}~{max_value}, 꼭 적을 것"
        setting_lines.append(f"- {name}({setting_limits}): {description}")
    return TASK_PROMPT_TEMPLATE.format(
        steps=training_steps // 10_000,
        rounds=limits.round_count,
        candidates=limits.max_candidates_per_round,
        most_terms=MAX_TERM_COUNT,
        functions=", ".join(f"numpy.{name}" for name in ALLOWED_NUMPY_FUNCTIONS),
        largest_value=int(MAX_TERM_VALUE),
        values="\n".join(observation_lines),
        settings="\n".join(setting_lines),
        moments=", ".join(PHASES),
        writings=limits.max_writes_per_candidate,
        write=WRITE_TOOL_NAME,
        train=TRAIN_TOOL_NAME,
    )


def format_history_row(candidate: Candidate) -> str:
    result = candidate.result
    if result is None:
        return f"| {candidate.round_number} | {candidate.name} | 학습하지 못함 | - | - | - | {candidate.reason} |"
    failure_count_texts = [str(result["failure_counts"].get(progress, 0)) for progress in FAILURE_DESCRIPTIONS]
    return (
        f"| {candidate.round_number} | {candidate.name} | {get_success_rate(candidate) * PERCENT:.0f}% | "
        f"{' | '.join(failure_count_texts)} | {candidate.reason} |"
    )


def build_history_table(tools: RewardExperimentTools) -> str:
    """지금까지 쓴 모든 후보를 적은 표."""
    lines = [
        f"| 회차 | 안 | 성공 | {' | '.join(FAILURE_DESCRIPTIONS.values())} | 까닭 |",
        "|---|---|---|---|---|---|---|",
    ]
    for candidate in tools.candidates.values():
        if candidate.is_accepted:
            lines.append(format_history_row(candidate))
    return "\n".join(lines)


def build_round_prompt(tools: RewardExperimentTools) -> str:
    """회차를 시작할 때 주는 프롬프트: 기록의 표, 가장 좋았던 후보, 바로 앞 회차에서 그다음으로 좋았던 후보."""
    best_candidate = tools.find_best_candidate()
    if best_candidate is None and tools.round_number == 1:
        return FIRST_ROUND_PROMPT
    remaining_rounds = tools.limits.round_count - tools.round_number
    prompt_parts = [
        f"이번이 {tools.round_number}회차이고, 이 뒤로 {remaining_rounds}번 남았습니다.",
        f"[지금까지의 안]\n{build_history_table(tools)}",
    ]
    if best_candidate is not None:
        prompt_parts.append(f"[지금까지 가장 나은 안]\n{describe_candidate(best_candidate)}")
        last_round_candidates = [
            candidate
            for candidate in tools.get_trained_candidates()
            if candidate.round_number == find_last_trained_round(tools)
        ]
        others = [candidate for candidate in last_round_candidates if candidate is not best_candidate]
        if others:
            prompt_parts.append(f"[앞 회차의 다른 안 하나]\n{describe_candidate(max(others, key=rank_progress))}")
    prompt_parts.append("이 결과들에서 무엇이 막혔는지 먼저 생각하고, 그것을 고치는 서로 다른 안을 써서 학습하세요.")
    return "\n\n".join(prompt_parts)


def find_last_trained_round(tools: RewardExperimentTools) -> int:
    """학습까지 마친 회차 가운데 가장 나중의 회차."""
    return max(candidate.round_number for candidate in tools.get_trained_candidates())
