"""시드 다섯 개씩의 두 묶음이 이만큼 갈리는 일이, 두 알고리즘이 같아도 우연히 얼마나 자주 나오는지 센다.

두 알고리즘이 정말 같다면, 열 개의 값에 붙은 'PPO'와 'SAC'라는 이름표는 뜻이 없다. 이름표를 섞어 다섯 개씩 다시 나누는
방법을 모두(252가지) 해 보고, 지금만큼 또는 지금보다 더 갈리는 것이 몇 가지인지 센다. 그 비율이 작으면 우연으로 보기
어렵고, 크면 시드 다섯 개로는 차이를 말할 수 없다.

- 갈린 정도: 한 묶음의 순위(작은 값부터 1, 2, 3 …)를 더한 값이, 두 묶음이 같을 때의 가운데값에서 떨어진 거리
- 값이 같으면 순위를 나눠 가진다

실행: python how_often_chance_would_separate_them.py --title <무엇> --ppo <값 다섯 개> --sac <값 다섯 개>
"""

import argparse
from itertools import combinations

PERCENT = 100.0
SMALLEST_DIFFERENCE = 1e-9


def parsed_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="두 묶음이 우연히 이만큼 갈리는 비율을 센다.")
    parser.add_argument("--title", required=True, help="무엇의 값인가")
    parser.add_argument("--ppo", type=float, nargs="+", required=True, help="PPO의 시드마다의 값")
    parser.add_argument("--sac", type=float, nargs="+", required=True, help="SAC의 시드마다의 값")
    return parser.parse_args()


def ranks_of(values: list[float]) -> list[float]:
    """작은 값부터 1, 2, 3 …의 순위를 매긴다. 값이 같은 것들은 순위의 평균을 나눠 가진다."""
    ranks = []
    for value in values:
        smaller = sum(1 for other in values if other < value)
        same = sum(1 for other in values if other == value)
        ranks.append(smaller + (same + 1) / 2.0)
    return ranks


def ways_to_share_the_names(first_values: list[float], second_values: list[float]) -> tuple[int, int]:
    """이름표를 섞어 다시 나누는 방법의 수와, 그 가운데 지금만큼 또는 더 갈리는 것의 수를 돌려준다."""
    ranks = ranks_of(first_values + second_values)
    size_of_the_first = len(first_values)
    sum_when_both_are_the_same = size_of_the_first * (len(ranks) + 1) / 2.0
    separation_now = abs(sum(ranks[:size_of_the_first]) - sum_when_both_are_the_same)
    ways = 0
    ways_that_separate_as_much = 0
    for chosen in combinations(range(len(ranks)), size_of_the_first):
        ways += 1
        separation = abs(sum(ranks[index] for index in chosen) - sum_when_both_are_the_same)
        if separation >= separation_now - SMALLEST_DIFFERENCE:
            ways_that_separate_as_much += 1
    return ways, ways_that_separate_as_much


def main() -> None:
    arguments = parsed_arguments()
    ways, ways_that_separate_as_much = ways_to_share_the_names(arguments.ppo, arguments.sac)
    share = PERCENT * ways_that_separate_as_much / ways
    print(
        f"{arguments.title}: 이름표를 섞는 방법 {ways}가지 가운데,"
        f" 지금만큼 또는 더 갈리는 것 {ways_that_separate_as_much}가지({share:.1f}%)"
    )


if __name__ == "__main__":
    main()
