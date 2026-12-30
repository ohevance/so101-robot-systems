"""시험에서 적어 둔 움직임(movements_for_the_video.npz)에서 손가락의 관절이 얼마나 빨리 움직이는지 잰다.

손의 모델에 모터의 가장 빠른 속도가 적혀 있지 않으면, 시뮬레이션의 손은 실물이 낼 수 없는 빠르기로도 움직인다.
배운 정책이 얼마나 빠른 손가락을 쓰는지 알아야, 실물의 손과 견줄 수 있다.

실행: python measure_the_speed_of_the_fingers.py --movements <movements_for_the_video.npz> --table <표.csv>
"""

import argparse
import csv
from pathlib import Path

import numpy
from cube_on_the_hand import SECONDS_OF_ONE_STEP

# 움직임의 한 줄은 [손의 관절들, 정육면체의 자리 3, 정육면체의 방향 4]의 순서다.
NUMBERS_OF_THE_CUBE = 7
HIGH_PERCENTILE = 95.0


def speeds_of_the_joints(movement: numpy.ndarray) -> numpy.ndarray:
    """스텝마다, 관절마다의 빠르기(rad/s). 첫 축은 스텝이고 끝 축은 [관절들, 정육면체]다."""
    angles = movement[..., :-NUMBERS_OF_THE_CUBE]
    return numpy.abs(numpy.diff(angles, axis=0)) / SECONDS_OF_ONE_STEP


def main() -> None:
    parser = argparse.ArgumentParser(description="손가락의 관절이 움직이는 빠르기를 잰다.")
    parser.add_argument("--movements", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    arguments = parser.parse_args()
    rows = []
    with numpy.load(arguments.movements) as movements:
        for policy in movements.files:
            speeds = speeds_of_the_joints(movements[policy])
            rows.append(
                {
                    "policy": policy,
                    "median_radians_per_second": round(float(numpy.median(speeds)), 2),
                    "ninety_fifth_percentile": round(float(numpy.percentile(speeds, HIGH_PERCENTILE)), 2),
                    "fastest": round(float(speeds.max()), 2),
                }
            )
    with arguments.table.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[표] 저장: {arguments.table}")


if __name__ == "__main__":
    main()
