"""성공한 시범을 따라가는 동안 보상이 계속 커지는지 검사한다. 학습하기 전에 몇 초 만에 할 수 있는 검사다.

실제 팔의 시범을 시뮬레이션에서 재생한 것(demonstration_selection.py)을 여덟 단계로 나누고, 단계마다 보상의 항을
계산해서 시범들의 평균을 구한다. 보상은 스텝마다 받는다. 그래서 다음 단계의 합이 더 크지 않으면, 정책은 그 앞
단계에 머무르도록 학습된다. 각 단계에 머물러 있을 때 받는 보상을 비교하려는 것이므로, 속도와 명령과 시간은 0으로
두고 계산한다. 사람이 그 단계에서 얼마나 빨리 움직였는지는 보지 않는다.

처음에는 표만 돌려주고 그 의미는 알려 주지 않았다. 에이전트가 쓴 후보 13개 모두에, 블록을 쥔 뒤 상자까지 가는 동안
합이 작아지는 단계가 있었다. 에이전트는 표에서 그것을 알아차리지 못한 채 학습을 실행했고, 13개 모두 블록을 한 번도 쥐지
못했다.
그래서 지금은 합이 커지지 않는 단계와 그 원인이 된 항을 글로 알려 주고, 고칠 때까지 거부한다
(describe_non_growing_phases).

단계의 이름과 에이전트에게 돌려주는 글은 실험을 실행했을 때의 것 그대로 둔다. 글에서 '때'는 단계(phase)를 가리킨다.
"""

from dataclasses import dataclass, replace
from itertools import pairwise

import numpy
from candidate_reward import CandidateReward, RewardObservation, compute_reward_observation
from demonstration_replay import compute_actions_toward
from demonstration_selection import TrainingDemonstration
from so101_table_judgment import InnerLimitsOfTheBox

FAR_DISTANCE_M = 0.10
NEAR_DISTANCE_M = 0.05
AROUND_BLOCK_DISTANCE_M = 0.03
CLOSING_JAW_OPENING = 0.45
CARRIED_HEIGHT_M = 0.03

PHASE_FAR = "손이 블록에서 10cm 밖"
PHASE_APPROACHING = "손이 블록에서 5~10cm"
PHASE_NEAR = "손이 블록 5cm 안"
PHASE_CLOSING = "블록 둘레에서 집게를 오므림"
PHASE_GRASPED = "두 턱으로 쥠"
PHASE_CARRIED = "3cm 넘게 들고 감"
PHASE_ABOVE_BOX = "블록이 상자의 벽 사이 위"
PHASE_IN_BOX = "상자에 놓고 손을 뗌"
PHASES = (
    PHASE_FAR,
    PHASE_APPROACHING,
    PHASE_NEAR,
    PHASE_CLOSING,
    PHASE_GRASPED,
    PHASE_CARRIED,
    PHASE_ABOVE_BOX,
    PHASE_IN_BOX,
)
# 다음 단계의 합은 적어도 이만큼 커야 한다. 상자에 놓기 전까지의 단계들에서 합이 변한 범위에 대한 비율이다.
MIN_GROWTH_FRACTION = 0.01
MAX_NAMED_TERMS = 2


@dataclass(frozen=True)
class PhaseReward:
    """단계 하나에서, 항마다의 평균(한 스텝의 값)과 그 합."""

    phase: str
    terms: dict[str, float]

    def get_total(self) -> float:
        return sum(self.terms.values())


def classify_phases(reward_observation: RewardObservation) -> numpy.ndarray:
    """상태마다 PHASES의 몇 번째 단계에 있는지. 둘 이상의 단계에 해당하면 뒤의 단계로 본다."""
    distance = reward_observation.distance_from_the_hand_to_the_block
    is_grasped = (reward_observation.fixed_jaw_touches_the_block > 0) & (
        reward_observation.moving_jaw_touches_the_block > 0
    )
    is_closing = (distance < AROUND_BLOCK_DISTANCE_M) & (reward_observation.how_open_the_jaws_are < CLOSING_JAW_OPENING)
    is_in_phase = {
        PHASE_APPROACHING: distance < FAR_DISTANCE_M,
        PHASE_NEAR: distance < NEAR_DISTANCE_M,
        PHASE_CLOSING: is_closing,
        PHASE_GRASPED: is_grasped,
        PHASE_CARRIED: is_grasped & (reward_observation.height_of_the_block_above_the_desk > CARRIED_HEIGHT_M),
        PHASE_ABOVE_BOX: reward_observation.block_is_between_the_walls_of_the_box > 0,
        PHASE_IN_BOX: reward_observation.block_rests_in_the_box > 0,
    }
    phases = numpy.zeros(len(distance), dtype=numpy.int64)
    for index, phase in enumerate(PHASES):
        if phase in is_in_phase:
            phases = numpy.where(is_in_phase[phase], index, phases)
    return phases


def is_forward_step(phases: numpy.ndarray) -> numpy.ndarray:
    """시범의 스텝 가운데, 블록을 놓쳐서 다시 다가가는 스텝은 뺀다."""
    grasp_phase_index = PHASES.index(PHASE_GRASPED)
    has_been_grasped = numpy.cumsum(phases >= grasp_phase_index) > 0
    return ~has_been_grasped | (phases >= grasp_phase_index)


def make_stationary_observation(reward_observation: RewardObservation) -> RewardObservation:
    zeros = numpy.zeros(len(reward_observation.seconds_since_the_start))
    return replace(
        reward_observation, speed_of_the_joints=zeros, size_of_the_action=zeros, seconds_since_the_start=zeros
    )


def compute_rewards_along_demonstrations(
    reward: CandidateReward, demonstrations: list[TrainingDemonstration], box_limits: InnerLimitsOfTheBox
) -> list[PhaseReward]:
    values_by_phase: list[dict[str, list[float]]] = [{} for _ in PHASES]
    for demonstration in demonstrations:
        steps = numpy.arange(len(demonstration.observations))
        actions = compute_actions_toward(demonstration.desired_targets, demonstration.applied_targets)
        reward_observation = compute_reward_observation(demonstration.observations, actions, steps, box_limits)
        # 움직이는 동안의 값으로도 계산해 본다. 계산할 수 없는 코드(무한대가 나오는 코드 등)는 여기서 거부된다.
        reward.compute_terms(reward_observation)
        terms = reward.compute_terms(make_stationary_observation(reward_observation))
        phases = classify_phases(reward_observation)
        is_forward = is_forward_step(phases)
        for index, phase_values in enumerate(values_by_phase):
            is_in_phase = is_forward & (phases == index)
            if not is_in_phase.any():
                continue
            for name, values in terms.items():
                phase_values.setdefault(name, []).append(float(values[is_in_phase].mean()))
    rewards = []
    for phase, phase_values in zip(PHASES, values_by_phase, strict=True):
        term_means = {name: float(numpy.mean(values)) for name, values in phase_values.items()}
        rewards.append(PhaseReward(phase, term_means))
    return rewards


def compute_min_growth(rewards: list[PhaseReward]) -> float:
    totals_before_end = [reward.get_total() for reward in rewards[:-1]]
    return MIN_GROWTH_FRACTION * (max(totals_before_end) - min(totals_before_end))


def describe_non_growing_phases(rewards: list[PhaseReward]) -> list[str]:
    """합이 커지지 않는 단계마다 한 문장. 모든 단계에서 커지면 빈 목록이다."""
    min_growth = compute_min_growth(rewards)
    sentences = []
    for before, after in pairwise(rewards):
        if after.get_total() - before.get_total() > min_growth:
            continue
        sentences.append(
            f"- '{before.phase}'({before.get_total():.3f}) → '{after.phase}'({after.get_total():.3f}): "
            "합이 커지지 않아, "
            f"정책은 앞의 때에 머무릅니다. {describe_shrinking_terms(before, after)}"
        )
    return sentences


def describe_shrinking_terms(before: PhaseReward, after: PhaseReward) -> str:
    changes = {name: after.terms[name] - before.terms[name] for name in before.terms}
    shrinking_terms = sorted((name for name in changes if changes[name] < 0), key=changes.__getitem__)
    if not shrinking_terms:
        return "여기서 커지는 항이 없습니다."
    term_texts = [f"{name}({changes[name]:+.3f})" for name in shrinking_terms[:MAX_NAMED_TERMS]]
    return f"줄어드는 항: {', '.join(term_texts)}"


def format_reward_table(rewards: list[PhaseReward]) -> str:
    """에이전트에게 보여 줄 표."""
    term_names = list(rewards[0].terms)
    lines = [f"| 때 | 합 | {' | '.join(term_names)} |", f"|---|---|{'---|' * len(term_names)}"]
    for reward in rewards:
        cells = [f"{reward.terms.get(name, 0.0):.3f}" for name in term_names]
        lines.append(f"| {reward.phase} | {reward.get_total():.3f} | {' | '.join(cells)} |")
    return "\n".join(lines)
