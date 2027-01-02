"""한 번에 여러 스텝의 관절 목표를 출력하는 정책을, 환경마다 한 스텝씩 실행한다.

모방 정책(ACT)은 관측 하나를 받아 앞으로 100스텝(3.3초)의 관절 목표를 한꺼번에 출력한다.
이 묶음을 명령 묶음(action chunk)이라고 한다. 여기서는 환경마다 명령 묶음을 하나씩 저장해 두고
한 스텝씩 꺼내 쓴다. 이 파일은 LeRobot이 설치되어 있지 않아도 불러올 수 있다.
"""

import numpy
from so101_pick_environments import NUMBER_OF_JOINTS


class ActionChunkPolicy:
    """관측마다 앞으로 여러 스텝의 관절 목표(rad)를 출력하는 정책."""

    def __init__(self, chunk_steps: int) -> None:
        self.chunk_steps = chunk_steps

    def predict_chunks(self, observations: numpy.ndarray) -> numpy.ndarray:
        """출력의 모양은 (관측 수, 스텝 수, 관절 6개)다."""
        raise NotImplementedError


class ActionChunkQueue:
    """환경마다 명령 묶음 하나를 끝까지 쓰고, 다 쓰면 그때의 관측으로 새 명령 묶음을 받는다."""

    def __init__(self, policy: ActionChunkPolicy, environment_count: int) -> None:
        self.policy = policy
        chunk_steps = policy.chunk_steps
        self.chunks = numpy.zeros((environment_count, chunk_steps, NUMBER_OF_JOINTS))
        self.used_steps = numpy.full(environment_count, chunk_steps)

    def reset(self, is_resetting: numpy.ndarray) -> None:
        """값이 참인 환경은 다음 스텝에 새 명령 묶음을 받는다."""
        self.used_steps[is_resetting] = self.policy.chunk_steps

    def refill(self, observations: numpy.ndarray) -> numpy.ndarray:
        """명령 묶음을 다 쓴 환경에 새 명령 묶음을 준다. 새로 받은 환경의 값이 참이다."""
        is_exhausted = self.used_steps >= self.policy.chunk_steps
        if is_exhausted.any():
            self.chunks[is_exhausted] = self.policy.predict_chunks(observations[is_exhausted])
            self.used_steps[is_exhausted] = 0
        return is_exhausted

    def get_targets_after(self, lookahead_steps: int) -> numpy.ndarray:
        """환경마다, 지금부터 lookahead_steps 스텝 뒤의 관절 목표(rad).

        0이면 이번 스텝의 목표다. 명령 묶음의 끝을 넘으면 마지막 목표를 돌려준다.
        """
        step_indices = numpy.minimum(self.used_steps + lookahead_steps, self.policy.chunk_steps - 1)
        return self.chunks[numpy.arange(len(self.chunks)), step_indices]

    def advance(self) -> None:
        """이번 스텝의 목표를 다 썼으므로 다음 스텝으로 넘어간다."""
        self.used_steps += 1
