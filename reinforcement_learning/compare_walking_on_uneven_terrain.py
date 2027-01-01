"""울퉁불퉁한 바닥에서 추가 학습한 보행 정책을 학습 전과 비교한다. 바닥의 높이 차이가 클수록 얼마나 넘어지는지 본다.

폴더 구조와 그래프를 읽는 방법은 compare_walking_with_action_delay.py와 같다. 울퉁불퉁한 바닥에서 학습하면서 이전에
학습한 것을 잃지 않았는지도 함께 판정한다(평평한 바닥, 평평한 바닥에서 지연 40ms).

실행: python compare_walking_on_uneven_terrain.py --baseline <walk_in_mujoco.csv> --evaluations <폴더> --output <폴더>
만드는 파일: walk_on_bumps.csv, falls_on_bumps.png
"""

from compare_walking_with_action_delay import BLUE, GRAY, GREEN, METHOD_BASELINE, Comparison, run_comparison
from evaluate_walking_in_mujoco import STIFF_CONTACT_CONDITION, TERRAIN_HEIGHTS_CM
from train_walking_on_uneven_terrain import METHOD_UNEVEN_TERRAIN
from train_walking_with_action_delay import METHOD_DELAY_WITH_ACTION_HISTORY

UNEVEN_TERRAIN_COMPARISON = Comparison(
    methods={
        METHOD_BASELINE: ("평평한 바닥에서만 학습(처음의 정책)", GRAY),
        METHOD_DELAY_WITH_ACTION_HISTORY: ("지연을 넣어 추가 학습", BLUE),
        METHOD_UNEVEN_TERRAIN: ("울퉁불퉁한 바닥에서 추가 학습", GREEN),
    },
    conditions=(STIFF_CONTACT_CONDITION, *(f"bumps_{height_cm}cm" for height_cm in TERRAIN_HEIGHTS_CM)),
    axis_values=(0.0, *map(float, TERRAIN_HEIGHTS_CM)),
    axis_label="바닥의 높이 차이(cm)",
    pass_conditions=(STIFF_CONTACT_CONDITION, "delay_2", "bumps_4cm", "bumps_8cm"),
    table_name="walk_on_bumps.csv",
    figure_name="falls_on_bumps.png",
)


if __name__ == "__main__":
    run_comparison(UNEVEN_TERRAIN_COMPARISON, "울퉁불퉁한 바닥에서 추가 학습한 보행 정책을 학습 전과 비교한다.")
