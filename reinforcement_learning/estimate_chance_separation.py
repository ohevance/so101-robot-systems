"""시드 5개씩의 두 묶음이 이만큼 나뉘는 일이, 두 알고리즘에 차이가 없어도 우연히 얼마나 자주 생기는지 계산한다.

두 알고리즘에 정말 차이가 없다면, 값 10개에 붙은 'PPO'와 'SAC'라는 이름은 의미가 없다. 이름을 무시하고 5개씩 다시
나누는 방법을 모두(252가지) 계산해 보고, 실제 결과만큼 또는 그보다 더 나뉘는 것이 몇 가지인지 센다. 그 비율이 작으면
우연으로 보기 어렵고, 크면 시드 5개로는 차이가 있다고 말할 수 없다(순열 검정).

- 나뉜 정도: 한 묶음의 순위(작은 값부터 1, 2, 3 …)를 더한 값이, 차이가 없을 때의 기댓값에서 떨어진 거리
- 값이 같으면 순위의 평균을 쓴다

실행: python estimate_chance_separation.py --title <무엇> --ppo <값 5개> --sac <값 5개>
"""

import argparse
from itertools import combinations

PERCENT = 100.0
MIN_DIFFERENCE = 1e-9


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="두 묶음이 우연히 이만큼 나뉘는 비율을 계산한다.")
    parser.add_argument("--title", required=True, help="무엇의 값인가")
    parser.add_argument("--ppo", type=float, nargs="+", required=True, help="PPO의 시드마다의 값")
    parser.add_argument("--sac", type=float, nargs="+", required=True, help="SAC의 시드마다의 값")
    return parser.parse_args()


def compute_ranks(values: list[float]) -> list[float]:
    """작은 값부터 1, 2, 3 …의 순위를 정한다. 값이 같으면 순위의 평균을 쓴다."""
    ranks = []
    for value in values:
        smaller = sum(1 for other in values if other < value)
        equal_count = sum(1 for other in values if other == value)
        ranks.append(smaller + (equal_count + 1) / 2.0)
    return ranks


def count_label_splits(first_values: list[float], second_values: list[float]) -> tuple[int, int]:
    """값들을 두 묶음으로 다시 나누는 방법의 수와, 그 가운데 실제 결과만큼 또는 그보다 더 나뉘는 것의 수를
    돌려준다."""
    ranks = compute_ranks(first_values + second_values)
    first_group_size = len(first_values)
    expected_rank_sum = first_group_size * (len(ranks) + 1) / 2.0
    observed_separation = abs(sum(ranks[:first_group_size]) - expected_rank_sum)
    split_count = 0
    as_separated_split_count = 0
    for chosen in combinations(range(len(ranks)), first_group_size):
        split_count += 1
        separation = abs(sum(ranks[index] for index in chosen) - expected_rank_sum)
        if separation >= observed_separation - MIN_DIFFERENCE:
            as_separated_split_count += 1
    return split_count, as_separated_split_count


def main() -> None:
    arguments = parse_arguments()
    split_count, as_separated_split_count = count_label_splits(arguments.ppo, arguments.sac)
    fraction = PERCENT * as_separated_split_count / split_count
    print(
        f"{arguments.title}: 두 묶음으로 나누는 방법 {split_count}가지 가운데,"
        f" 실제 결과만큼 또는 그보다 더 나뉘는 것 {as_separated_split_count}가지({fraction:.1f}%)"
    )


if __name__ == "__main__":
    main()
