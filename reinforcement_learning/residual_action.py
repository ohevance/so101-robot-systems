"""모방 정책의 출력에 더하는 작은 보정(residual).

강화학습으로는 이 보정만 학습하고, 모방 정책은 바꾸지 않는다(residual RL).

보정은 누적된다. 정책은 스텝마다 보정을 조금씩 늘리거나 줄인다(한 스텝에 팔의 관절은 0.02rad, 집게는 0.06rad까지).
누적된 보정을 모방 정책의 관절 목표에 더한 값이 팔이 실제로 따라갈 목표다.
스텝마다 보정을 새로 정하게 하면, 학습 중에 넣는 무작위 변화가 모터에서 평균되어 없어진다.
그러면 손이 제자리에서 떨기만 한다. 보정을 누적하면 손이 실제로 옆으로 움직여 볼 수 있다.

모방 정책이 새 명령 묶음(100스텝)을 출력하면 누적된 보정을 0으로 되돌린다.
새 명령 묶음은 보정 때문에 옮겨진 지금의 팔을 보고 만든 것이기 때문이다.

정책의 입력은 62개다: 관측 38개, 모방 정책의 목표(이번 스텝, 0.33초 뒤, 1초 뒤)와 지금 목표의 차이 18개,
누적된 보정 6개. 조금 뒤의 목표까지 입력에 넣는 이유는, 모방 정책이 곧 어디로 가고 언제 집게를 닫을지 알아야
미리 보정할 수 있기 때문이다.
모방 정책이 없으면(처음부터 학습하는 비교 실험) 정책의 출력을 그대로 환경의 명령(action)으로 쓴다.
"""

import numpy
from action_chunk_queue import ActionChunkQueue
from demonstration_replay import compute_actions_toward
from normalized_policy import NormalizedPolicy, make_policy
from real_table_environment import EvaluatedPolicy
from so101_pick_environments import HIGHEST_ACTION, LOWEST_ACTION, NUMBER_OF_JOINTS, NUMBER_OF_OBSERVED_VALUES

MAX_RESIDUAL_CHANGE_PER_STEP_RAD = numpy.array([0.02, 0.02, 0.02, 0.02, 0.02, 0.06])
MAX_RESIDUAL_RAD = numpy.array([0.3, 0.3, 0.3, 0.3, 0.3, 0.6])
LOOKAHEAD_STEPS = (0, 10, 30)
RESIDUAL_OBSERVATION_SIZE = NUMBER_OF_OBSERVED_VALUES + len(LOOKAHEAD_STEPS) * NUMBER_OF_JOINTS + NUMBER_OF_JOINTS
# 학습을 시작할 때 명령에 넣는 무작위 변화의 크기(표준편차). 보정은 누적되므로 작게 시작한다.
# 0.5로 시작하면 모방 정책이 원래 하던 동작까지 망가진다.
RESIDUAL_INITIAL_STANDARD_DEVIATION = 0.3
# 처음부터 학습하는 정책은 블록을 집어 상자에 넣는 다른 정책과 같은 값으로 시작한다
# (so101_pick_policy.py의 -0.5는 exp(-0.5) = 0.6이다).
FROM_SCRATCH_INITIAL_STANDARD_DEVIATION = 0.6


def make_residual_policy(*, has_imitation: bool = True) -> NormalizedPolicy:
    initial_standard_deviation = FROM_SCRATCH_INITIAL_STANDARD_DEVIATION
    if has_imitation:
        initial_standard_deviation = RESIDUAL_INITIAL_STANDARD_DEVIATION
    return make_policy(RESIDUAL_OBSERVATION_SIZE, float(numpy.log(initial_standard_deviation)))


class ResidualTargets:
    """환경마다, 모방 정책의 관절 목표와 거기에 누적된 보정을 저장한다. 학습과 평가가 함께 쓴다."""

    def __init__(self, imitation_queue: ActionChunkQueue | None, environment_count: int) -> None:
        self.imitation_queue = imitation_queue
        self.accumulated_residual_rad = numpy.zeros((environment_count, NUMBER_OF_JOINTS))
        self.imitation_targets = numpy.zeros((environment_count, NUMBER_OF_JOINTS))

    def reset(self, is_resetting: numpy.ndarray) -> None:
        """값이 참인 환경은 새 에피소드를 시작한다."""
        self.accumulated_residual_rad[is_resetting] = 0.0
        if self.imitation_queue is not None:
            self.imitation_queue.reset(is_resetting)

    def build_policy_observation(self, observations: numpy.ndarray, current_targets: numpy.ndarray) -> numpy.ndarray:
        """이번 스텝의 목표를 모방 정책에서 받고, 정책의 입력 62개를 만든다.

        두 번 불러도 명령 묶음의 스텝은 넘어가지 않는다.
        """
        lookahead_targets = [current_targets for _ in LOOKAHEAD_STEPS]
        if self.imitation_queue is not None:
            has_new_chunk = self.imitation_queue.refill(observations)
            self.accumulated_residual_rad[has_new_chunk] = 0.0
            lookahead_targets = [
                self.imitation_queue.get_targets_after(lookahead_steps) for lookahead_steps in LOOKAHEAD_STEPS
            ]
        self.imitation_targets = lookahead_targets[0]
        observation_parts = [observations]
        for targets in lookahead_targets:
            observation_parts.append(targets - current_targets)
        observation_parts.append(self.accumulated_residual_rad / MAX_RESIDUAL_RAD)
        return numpy.concatenate(observation_parts, axis=1).astype(numpy.float32)

    def compute_actions(self, residual_changes: numpy.ndarray, current_targets: numpy.ndarray) -> numpy.ndarray:
        """보정을 residual_changes만큼 바꾸고, 보정한 목표로 가는 명령(action)을 돌려준다.

        모방 정책의 명령 묶음에서 스텝을 하나 쓴다.
        """
        clipped_changes = numpy.clip(residual_changes, LOWEST_ACTION, HIGHEST_ACTION)
        if self.imitation_queue is None:
            return clipped_changes
        self.imitation_queue.advance()
        self.accumulated_residual_rad = numpy.clip(
            self.accumulated_residual_rad + clipped_changes * MAX_RESIDUAL_CHANGE_PER_STEP_RAD,
            -MAX_RESIDUAL_RAD,
            MAX_RESIDUAL_RAD,
        )
        return compute_actions_toward(self.imitation_targets + self.accumulated_residual_rad, current_targets)


class ImitationWithResidual(EvaluatedPolicy):
    """모방 정책만 쓰거나, 모방 정책에 보정을 더해서 쓰는 정책."""

    def __init__(
        self, imitation_queue: ActionChunkQueue | None, residual_policy: NormalizedPolicy | None, environment_count: int
    ) -> None:
        self.residual_policy = residual_policy
        self.residual_targets = ResidualTargets(imitation_queue, environment_count)

    def reset(self, is_resetting: numpy.ndarray) -> None:
        self.residual_targets.reset(is_resetting)

    def select_actions(self, observations: numpy.ndarray, current_targets: numpy.ndarray) -> numpy.ndarray:
        policy_observation = self.residual_targets.build_policy_observation(observations, current_targets)
        residual_changes = numpy.zeros_like(current_targets)
        if self.residual_policy is not None:
            residual_changes = self.residual_policy.select_deterministic_actions(policy_observation)
        return self.residual_targets.compute_actions(residual_changes, current_targets)
