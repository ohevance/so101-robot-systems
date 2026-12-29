"""저장해 둔 팔 뻗기 정책의 회귀 시험.

기준은 학습을 마친 날 그 정책을 평가해 저장소에 남긴 표다(results/2026-12-24/reach_ppo의
evaluation_of_the_reach_policy.csv). 같은 정책을 같은 목표들로 다시 평가해, 성공한 목표의 수와 마지막 오차의
평균이 기준에서 허용하는 만큼보다 나빠지지 않았는지 본다. 행동의 뜻, 관측, 목표의 좌표, 정책을 읽는 코드가
바뀌면 여기서 달라진다.

정책은 관측을 보고 행동을 정한다(닫힌 고리). PC가 다르면 계산의 마지막 자리가 달라 목표마다의 오차가 조금씩
다르므로, 목표 하나하나가 아니라 전체의 수와 평균을 견준다. 같은 이유로 이 묶음은 모터의 이득 같은 동역학의
변화에는 둔하다. 그런 변화는 과제 환경의 '다시 돌리기' 묶음이 잡는다.

마지막 자리가 달라지는 곳은 정책의 신경망을 계산하는 torch 안의 MKL이다. MKL은 CPU가 가진 명령어 집합에 따라 다른
코드를 고르고, 같은 관측에 대한 행동이 float32의 마지막 자리에서 달라진다. CPU의 명령어 집합과 MKL에 준 설정은
instruction_sets_of_the_processor.py 가 읽고, 회귀 시험의 화면에 함께 찍힌다.
"""

import csv
from dataclasses import dataclass
from pathlib import Path

from result_of_a_regression_check import ResultOfARegressionCheck
from so101_reach_environment import NUMBER_OF_TARGETS_IN_ONE_EPISODE
from so101_reach_policy import (
    NAME_OF_THE_POLICY_FILE,
    ResultOfOneTarget,
    environment_for_the_policy_of,
    evaluate_without_noise,
    load_the_policy,
)

FOLDER_OF_THE_REPOSITORY = Path(__file__).resolve().parent.parent
FOLDER_OF_THE_STORED_POLICY = FOLDER_OF_THE_REPOSITORY / "results" / "2026-12-24" / "reach_ppo"
NAME_OF_THE_STORED_TABLE = "evaluation_of_the_reach_policy.csv"
GROUP_OF_THE_STORED_POLICY = "저장된 정책"
COLUMN_OF_THE_DISTANCE_IN_CENTIMETERS = "distance_at_the_end_cm"
COLUMN_OF_THE_SUCCESS = "is_success"
WORD_OF_A_SUCCESS_IN_THE_TABLE = "1"
CENTIMETERS_PER_METER = 100.0


@dataclass(frozen=True)
class TolerancesOfTheReachPolicy:
    """기준보다 나빠져도 되는 만큼.

    정한 근거(2026-12-26에 잰 값): 학습한 PC에서 12월 24일에 잰 표와, 같은 정책을 다른 PC에서 다시 잰 값을 견줬다.
    목표 300개 가운데 성공한 수는 299개로 같았고, 평균 오차는 0.4389cm와 0.4406cm로 0.0017cm 달랐다.
    허용 값은 평균은 그 차이의 약 30배, 성공한 수는 목표의 1%로 뒀다. 직접 고른 값이다.

    다른 까닭도 쟀다. 저장된 표는 torch 안의 MKL이 AVX2의 코드를 쓸 때 나오는 값이다. AVX-512가 있는 CPU에서 MKL을
    AVX2까지로 묶고(MKL_ENABLE_INSTRUCTIONS=AVX2) 다시 만든 표는 저장된 표와 바이트까지 같았다. 묶지 않으면(AVX-512)
    평균이 0.4406cm, SSE4.2까지로 묶으면 0.4372cm였고, 성공한 수는 세 경우 모두 299개였다.
    """

    rise_of_the_mean_distance_in_centimeters: float = 0.05
    drop_of_the_number_of_successes: int = 3


@dataclass(frozen=True)
class NumbersOfAnEvaluation:
    """평가 하나를 견줄 때 쓰는 세 수."""

    number_of_targets: int
    number_of_successes: int
    mean_distance_in_centimeters: float


def numbers_of_the_stored_table(file_of_the_table: Path, number_of_targets: int) -> NumbersOfAnEvaluation:
    """저장된 표의 앞에서부터 목표 number_of_targets개의 성공한 수와 평균 오차.

    표의 줄이 그보다 적으면 ValueError를 낸다. 견줄 기준이 모자라면 통과로 볼 수 없기 때문이다.
    """
    with file_of_the_table.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if len(rows) < number_of_targets:
        message = f"{file_of_the_table}의 줄은 {len(rows)}개인데 목표 {number_of_targets}개를 견주려 했습니다."
        raise ValueError(message)
    number_of_successes = 0
    sum_of_the_distances = 0.0
    for row in rows[:number_of_targets]:
        sum_of_the_distances += float(row[COLUMN_OF_THE_DISTANCE_IN_CENTIMETERS])
        if row[COLUMN_OF_THE_SUCCESS] == WORD_OF_A_SUCCESS_IN_THE_TABLE:
            number_of_successes += 1
    return NumbersOfAnEvaluation(
        number_of_targets=number_of_targets,
        number_of_successes=number_of_successes,
        mean_distance_in_centimeters=sum_of_the_distances / number_of_targets,
    )


def numbers_of_the_results(results: list[ResultOfOneTarget]) -> NumbersOfAnEvaluation:
    """방금 평가한 결과들의 성공한 수와 평균 오차."""
    number_of_successes = 0
    sum_of_the_distances = 0.0
    for result in results:
        sum_of_the_distances += result.distance_at_the_end_in_meters * CENTIMETERS_PER_METER
        if result.is_success:
            number_of_successes += 1
    return NumbersOfAnEvaluation(
        number_of_targets=len(results),
        number_of_successes=number_of_successes,
        mean_distance_in_centimeters=sum_of_the_distances / len(results),
    )


def number_of_episodes_in_the_stored_table(folder_of_the_policy: Path = FOLDER_OF_THE_STORED_POLICY) -> int:
    """저장된 표에 든 에피소드의 수. 한 에피소드에 목표가 셋이다."""
    with (folder_of_the_policy / NAME_OF_THE_STORED_TABLE).open(newline="", encoding="utf-8") as file:
        number_of_rows = len(list(csv.DictReader(file)))
    return number_of_rows // NUMBER_OF_TARGETS_IN_ONE_EPISODE


def evaluate_the_stored_policy_again(folder_of_the_policy: Path, number_of_episodes: int) -> list[ResultOfOneTarget]:
    """저장된 정책을 읽어, 저장된 표를 만들 때와 같은 목표들 가운데 앞의 에피소드들로 다시 평가한다."""
    policy, facts_of_the_training = load_the_policy(folder_of_the_policy / NAME_OF_THE_POLICY_FILE)
    environment = environment_for_the_policy_of(facts_of_the_training)
    results = evaluate_without_noise(policy, environment, number_of_episodes)
    environment.close()
    return results


def checks_of_the_stored_policy(
    folder_of_the_policy: Path, number_of_episodes: int, tolerances: TolerancesOfTheReachPolicy
) -> list[ResultOfARegressionCheck]:
    """저장된 정책을 다시 평가해 성공한 수와 평균 오차를 저장된 표와 견준다."""
    now = numbers_of_the_results(evaluate_the_stored_policy_again(folder_of_the_policy, number_of_episodes))
    stored = numbers_of_the_stored_table(folder_of_the_policy / NAME_OF_THE_STORED_TABLE, now.number_of_targets)
    fewest_successes_allowed = stored.number_of_successes - tolerances.drop_of_the_number_of_successes
    largest_mean_allowed = stored.mean_distance_in_centimeters + tolerances.rise_of_the_mean_distance_in_centimeters
    return [
        ResultOfARegressionCheck(
            group=GROUP_OF_THE_STORED_POLICY,
            subject=f"성공한 목표의 수(목표 {now.number_of_targets}개)",
            baseline=f"{stored.number_of_successes}개, {fewest_successes_allowed}개 이상이면 통과",
            now=f"{now.number_of_successes}개",
            has_passed=now.number_of_successes >= fewest_successes_allowed,
        ),
        ResultOfARegressionCheck(
            group=GROUP_OF_THE_STORED_POLICY,
            subject=f"마지막 오차의 평균(목표 {now.number_of_targets}개)",
            baseline=f"{stored.mean_distance_in_centimeters:.4f}cm, {largest_mean_allowed:.4f}cm 이하면 통과",
            now=f"{now.mean_distance_in_centimeters:.4f}cm",
            has_passed=now.mean_distance_in_centimeters <= largest_mean_allowed,
        ),
    ]
