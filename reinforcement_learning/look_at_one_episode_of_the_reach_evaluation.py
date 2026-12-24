"""평가의 에피소드 하나를 다시 돌려, 손끝과 관절과 닿은 곳을 시간에 따라 적는다.

평가에서 빗나간 목표가 왜 빗나갔는지 보려고 쓴다. 평가와 같은 목표(정해 둔 시드), 같은 정책으로 탐색 잡음 없이 돌린다.
0.5초마다 한 줄을 찍는다: 지난 시간, 몇 번째 목표인지, 손끝에서 목표까지의 거리, 손끝의 자리, 관절 5개의 각도,
구동기에 준 관절 목표, 가장 빨리 도는 관절의 속도, 관절 목표가 범위의 끝에 닿은 관절, 서로 닿아 있는 것의 쌍
(팔의 몸체는 몸체의 이름으로, 책상은 desk로 찍는다).
--video를 주면 그 에피소드의 영상도 쓴다(평가의 영상과 같은 모양이다).

실행: python look_at_one_episode_of_the_reach_evaluation.py --folder <policy.pt가 있는 폴더>
      --episode <에피소드 번호(0부터)> [--video <영상 파일>]
"""

import argparse
from pathlib import Path

import numpy
from look_at_the_reach_policy import (
    EPISODES_OF_THE_EVALUATION,
    SECONDS_TO_WAIT_FOR_FFMPEG,
    SIZE_OF_THE_LABEL_TEXT,
    ffmpeg_that_writes,
    frame_of_the_video,
    lines_of_the_label,
)
from look_at_the_table_scene import camera_that_sees_the_whole_desk
from PIL import ImageFont
from so101_reach_environment import (
    KEY_OF_THE_TARGETS_IN_THE_OPTIONS,
    NAMES_OF_THE_REACHING_JOINTS,
    So101ReachEnvironment,
    build_the_model_of_the_reach_environment,
)
from so101_reach_policy import NAME_OF_PPO, NAME_OF_THE_POLICY_FILE, load_the_policy, targets_of_the_evaluation
from so101_table_environment import CONTROL_STEPS_PER_SECOND

CONTROL_STEPS_BETWEEN_LINES = CONTROL_STEPS_PER_SECOND // 2
CENTIMETERS_PER_METER = 100.0
CLOSEST_TO_THE_END_OF_A_RANGE_IN_RADIANS = 1e-6
INDEX_OF_THE_WORLD_BODY = 0


def parsed_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="평가의 에피소드 하나를 다시 돌려 시간에 따라 적는다.")
    parser.add_argument("--folder", type=Path, required=True, help="policy.pt가 있는 폴더")
    parser.add_argument("--episode", type=int, required=True, help="평가의 에피소드 번호(0부터)")
    parser.add_argument("--video", type=Path, default=None, help="주면 이 파일에 그 에피소드의 영상을 쓴다")
    return parser.parse_args()


def text_of_the_numbers(values: numpy.ndarray, digits: int) -> str:
    texts = []
    for value in values:
        texts.append(f"{value:+.{digits}f}")
    return "[" + " ".join(texts) + "]"


def joints_at_the_end_of_their_range(environment: So101ReachEnvironment) -> list[str]:
    """구동기에 준 관절 목표가 그 관절의 범위 끝에 닿아 있는 관절의 이름들."""
    names = []
    for index, name in enumerate(NAMES_OF_THE_REACHING_JOINTS):
        target = environment.targets_of_the_joints[index]
        at_the_low_end = target <= environment.lowest_targets[index] + CLOSEST_TO_THE_END_OF_A_RANGE_IN_RADIANS
        at_the_high_end = target >= environment.highest_targets[index] - CLOSEST_TO_THE_END_OF_A_RANGE_IN_RADIANS
        if at_the_low_end or at_the_high_end:
            names.append(name)
    return names


def name_of_what_touches(environment: So101ReachEnvironment, index_of_the_geom: int) -> str:
    """닿은 것의 이름. 팔의 몸체에 붙은 것이면 그 몸체의 이름이고, world에 붙은 것(책상)이면 그것 자신의 이름이다."""
    index_of_the_body = int(environment.model.geom_bodyid[index_of_the_geom])
    if index_of_the_body == INDEX_OF_THE_WORLD_BODY:
        return environment.model.geom(index_of_the_geom).name
    return environment.model.body(index_of_the_body).name


def pairs_in_contact(environment: So101ReachEnvironment) -> list[str]:
    """지금 서로 닿아 있는(파고든 깊이가 0 이상인) 것의 쌍들. 이름순이다."""
    pairs = set()
    for index in range(environment.data.ncon):
        contact = environment.data.contact[index]
        if contact.dist > 0.0:
            continue
        first_name = name_of_what_touches(environment, int(contact.geom1))
        second_name = name_of_what_touches(environment, int(contact.geom2))
        pairs.add(" - ".join(sorted([first_name, second_name])))
    return sorted(pairs)


def print_the_start(environment: So101ReachEnvironment, targets: numpy.ndarray) -> None:
    print("  관절의 순서: " + ", ".join(NAMES_OF_THE_REACHING_JOINTS))
    print("  관절 목표의 범위(rad): 아래 " + text_of_the_numbers(environment.lowest_targets, 3))
    print("                         위   " + text_of_the_numbers(environment.highest_targets, 3))
    for number_of_the_target, position in enumerate(targets):
        print(f"  목표 {number_of_the_target + 1}의 자리(m): " + text_of_the_numbers(position, 4))


def print_one_line(environment: So101ReachEnvironment, information: dict[str, object]) -> None:
    angles = environment.data.qpos[environment.addresses_of_the_joint_positions]
    names_at_the_end = joints_at_the_end_of_their_range(environment)
    pairs = pairs_in_contact(environment)
    text_of_the_end = "없음"
    if names_at_the_end:
        text_of_the_end = ", ".join(names_at_the_end)
    text_of_the_pairs = "없음"
    if pairs:
        text_of_the_pairs = "; ".join(pairs)
    print(
        f"  {information['seconds_of_this_episode']:5.2f}초 | 목표 {information['number_of_the_target'] + 1}"
        f" | 거리 {information['distance_in_meters'] * CENTIMETERS_PER_METER:6.2f} cm"
        f" | 손끝 {text_of_the_numbers(numpy.asarray(information['position_of_the_gripper']), 3)}"
        f" | 각도 {text_of_the_numbers(angles, 2)}"
        f" | 관절 목표 {text_of_the_numbers(environment.targets_of_the_joints, 2)}"
        f" | 가장 빠른 관절 {information['largest_speed_of_a_joint']:5.2f} rad/s"
        f" | 범위 끝: {text_of_the_end} | 닿은 곳: {text_of_the_pairs}"
    )


def main() -> None:
    arguments = parsed_arguments()
    policy, facts_of_the_training = load_the_policy(arguments.folder / NAME_OF_THE_POLICY_FILE)
    environment = So101ReachEnvironment(build_the_model_of_the_reach_environment())
    targets = targets_of_the_evaluation(EPISODES_OF_THE_EVALUATION)[arguments.episode]
    name_of_the_algorithm = str(facts_of_the_training.get("algorithm", NAME_OF_PPO))
    print(f"[정책] 학습의 기록: {facts_of_the_training}")
    print(f"[에피소드 {arguments.episode}] 평가와 같은 목표 3개, 탐색 잡음 없이")
    print_the_start(environment, targets)

    ffmpeg = None
    if arguments.video is not None:
        ffmpeg = ffmpeg_that_writes(arguments.video)
        overview = camera_that_sees_the_whole_desk(environment.model)
        font = ImageFont.load_default(size=SIZE_OF_THE_LABEL_TEXT)

    observation, _ = environment.reset(options={KEY_OF_THE_TARGETS_IN_THE_OPTIONS: targets})
    number_of_steps = 0
    episode_is_over = False
    while not episode_is_over:
        observation, _, terminated, truncated, information = environment.step(policy.action_without_noise(observation))
        episode_is_over = terminated or truncated
        number_of_steps += 1
        if number_of_steps % CONTROL_STEPS_BETWEEN_LINES == 0:
            print_one_line(environment, information)
        if ffmpeg is not None:
            lines = lines_of_the_label(name_of_the_algorithm, arguments.episode, information)
            ffmpeg.stdin.write(frame_of_the_video(environment, overview, font, lines).tobytes())

    if ffmpeg is not None:
        ffmpeg.stdin.close()
        exit_code_of_ffmpeg = ffmpeg.wait(timeout=SECONDS_TO_WAIT_FOR_FFMPEG)
        seconds_of_the_video = number_of_steps / CONTROL_STEPS_PER_SECOND
        print(f"[영상] {arguments.video.name}: {seconds_of_the_video:.1f}초, ffmpeg의 종료 코드 {exit_code_of_ffmpeg}")
    environment.close()


if __name__ == "__main__":
    main()
