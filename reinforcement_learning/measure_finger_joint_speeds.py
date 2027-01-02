"""평가할 때 기록한 움직임(movements_for_the_video.npz)에서, 손가락 관절이 얼마나 빨리 움직이는지 측정한다.

손의 모델에 모터의 최고 속도가 적혀 있지 않으면, 시뮬레이션의 손은 실제 손이 낼 수 없는 속도로도 움직인다. 학습한
정책이 손가락을 얼마나 빨리 움직이는지 알아야 실제 손과 비교할 수 있다.

실행: python measure_finger_joint_speeds.py --motions <movements_for_the_video.npz> --results-table <표.csv>
"""

import argparse
import csv
from pathlib import Path

import numpy
from cube_rotation_environment import CONTROL_PERIOD_S

# 움직임의 한 행은 [손의 관절들, 정육면체의 위치 3개, 정육면체의 방향 4개]의 순서다.
CUBE_POSE_SIZE = 7
HIGH_PERCENTILE = 95.0


def compute_joint_speeds(motion: numpy.ndarray) -> numpy.ndarray:
    """스텝마다, 관절마다의 속도(rad/s)를 계산한다. 첫 번째 축은 스텝이고 마지막 축은 관절이다."""
    joint_angles_rad = motion[..., :-CUBE_POSE_SIZE]
    return numpy.abs(numpy.diff(joint_angles_rad, axis=0)) / CONTROL_PERIOD_S


def main() -> None:
    parser = argparse.ArgumentParser(description="손가락 관절이 움직이는 속도를 측정한다.")
    parser.add_argument("--motions", type=Path, required=True)
    parser.add_argument("--results-table", type=Path, required=True)
    arguments = parser.parse_args()
    rows = []
    with numpy.load(arguments.motions) as motions:
        for policy in motions.files:
            speeds_radps = compute_joint_speeds(motions[policy])
            rows.append(
                {
                    "policy": policy,
                    "median_speed_radps": round(float(numpy.median(speeds_radps)), 2),
                    "speed_percentile_95_radps": round(float(numpy.percentile(speeds_radps, HIGH_PERCENTILE)), 2),
                    "max_speed_radps": round(float(speeds_radps.max()), 2),
                }
            )
    with arguments.results_table.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[표] 저장: {arguments.results_table}")


if __name__ == "__main__":
    main()
