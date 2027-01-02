"""기록과 가장 비슷하게 움직이는 모터 값을 찾는다. 팔은 움직이지 않고, 시뮬레이션에서 재생만 반복한다.

지금까지 가장 좋았던 값을 조금 바꿔 보고, 두 팔의 차이가 줄어들면 그 값으로 옮겨 간다. 차이가 줄어들면 다음에는 더 크게
바꾸고, 줄어들지 않으면 더 작게 바꾼다((1+1) 진화 전략). 값마다 크기가 수백 배씩 다르므로(버티는 힘(강성)은 1에서
2,000까지) 로그를 취한 값을 바꾼다.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy

# 처음에는 값을 두세 배씩 바꾼다(로그를 취한 값의 표준편차).
INITIAL_STEP_SIZE = 1.0
MAX_STEP_SIZE = 2.0
MIN_STEP_SIZE = 0.02
STEP_GROWTH_ON_IMPROVEMENT = 1.5
STEP_SHRINK_ON_FAILURE = 0.9
# 0은 로그를 취할 수 없다. 값마다 허용 범위의 1,000분의 1을 더한 다음 로그를 취한다.
LOG_OFFSET_FRACTION = 0.001


@dataclass(frozen=True)
class SearchResult:
    """찾은 값과, 그 값을 썼을 때 두 팔의 차이(도)."""

    values: dict[str, float]
    difference_deg: float


def perturb_values(
    base_values: dict[str, float],
    names: Sequence[str],
    limits: dict[str, tuple[float, float]],
    step_size: float,
    random_generator: numpy.random.Generator,
) -> dict[str, float]:
    """names에 있는 값만 무작위로 바꾼다.

    로그를 취한 값에, 표준편차가 step_size인 무작위 값을 더한다. 바꾼 값은 허용 범위를 벗어나지 않는다.
    """
    perturbed_values = dict(base_values)
    for name in names:
        min_value, max_value = limits[name]
        log_offset = max_value * LOG_OFFSET_FRACTION
        logarithm = numpy.log(base_values[name] + log_offset) + step_size * random_generator.normal()
        perturbed_values[name] = float(numpy.clip(numpy.exp(logarithm) - log_offset, min_value, max_value))
    return perturbed_values


def search_matching_values(
    compute_difference: Callable[[dict[str, float]], float],
    initial_values: dict[str, float],
    names: Sequence[str],
    limits: dict[str, tuple[float, float]],
    replay_count: int,
    random_generator: numpy.random.Generator,
) -> SearchResult:
    """정해 둔 횟수만큼 반복하고, 차이가 가장 작았던 값을 돌려준다."""
    best_result = SearchResult(initial_values, compute_difference(initial_values))
    step_size = INITIAL_STEP_SIZE
    for _ in range(replay_count - 1):
        candidate_values = perturb_values(best_result.values, names, limits, step_size, random_generator)
        difference_deg = compute_difference(candidate_values)
        if difference_deg < best_result.difference_deg:
            best_result = SearchResult(candidate_values, difference_deg)
            step_size = min(step_size * STEP_GROWTH_ON_IMPROVEMENT, MAX_STEP_SIZE)
        else:
            step_size = max(step_size * STEP_SHRINK_ON_FAILURE, MIN_STEP_SIZE)
    return best_result
