"""사람이 다섯 단계로 설계한 보상을, 에이전트가 쓰는 후보와 같은 형식으로 적은 것.

계산하는 값은 so101_pick_environments.py의 보상과 같다(테스트에서 비교한다). 형식을 맞춰 두면 에이전트의 후보와
같은 도구로 검사하고 학습시킬 수 있다. 에이전트가 고른 보상이 합격 기준에 못 미치면, 다른 팔에 맞추는 실험은
이 보상으로 학습한 정책에서 시작한다. 처음부터 과제를 못 하는 정책으로는, 다른 팔에 맞추는 일이 잘됐는지
평가할 수 없기 때문이다.

    python human_designed_reward.py --output <reward.py와 settings.json을 놓을 폴더>
"""

import argparse
from pathlib import Path

from candidate_environment import CandidateSettings, save_settings
from train_candidate import REWARD_FILE_NAME, SETTINGS_FILE_NAME

HUMAN_REWARD_CODE = """\
def reward(seen):
    held = seen.fixed_jaw_touches_the_block * seen.moving_jaw_touches_the_block
    over_the_box = seen.block_is_between_the_walls_of_the_box
    rests = seen.block_rests_in_the_box
    before_the_box = 1 - over_the_box
    height = seen.height_of_the_block_above_the_desk
    is_around = numpy.where(seen.distance_from_the_hand_to_the_block < 0.015, 1, 0)
    share_of_the_closing = numpy.where(held > 0, 1, 1 - seen.how_open_the_jaws_are)
    is_lifted = held * numpy.where(height > 0.015, 1, 0)
    near_the_box = 1 - numpy.tanh(seen.distance_from_the_block_to_above_the_box / 0.2)
    return {
        "coming_near": before_the_box * (1 - numpy.tanh(seen.distance_from_the_hand_to_the_block / 0.1)),
        "closing": before_the_box * is_around * share_of_the_closing,
        "grasping": before_the_box * held,
        "lifting": before_the_box * 2 * held * numpy.clip(height / 0.015, 0, 1),
        "carrying": before_the_box * 4 * is_lifted * near_the_box,
        "opening": over_the_box * (1 - rests) * (9 + 3 * seen.how_open_the_jaws_are),
        "success": 15 * rests,
        "effort": -0.01 * seen.size_of_the_action - 0.0005 * seen.speed_of_the_joints,
    }
"""
# 사람은 에피소드의 절반을 과제의 중간 상태에서 시작했다. 학습이 끝날 때까지 이 비율을 유지한다.
HUMAN_REWARD_SETTINGS = CandidateSettings(
    share_of_the_starts_in_the_middle_at_first=0.5, share_of_the_starts_in_the_middle_at_the_end=0.5
)


def write_human_candidate(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / REWARD_FILE_NAME).write_text(HUMAN_REWARD_CODE, encoding="utf-8")
    save_settings(HUMAN_REWARD_SETTINGS, directory / SETTINGS_FILE_NAME)


def main() -> None:
    parser = argparse.ArgumentParser(description="사람이 설계한 보상을 에이전트의 후보와 같은 형식의 파일로 저장한다.")
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    write_human_candidate(arguments.output)
    print(f"[사람이 설계한 보상] 저장: {arguments.output}")


if __name__ == "__main__":
    main()
