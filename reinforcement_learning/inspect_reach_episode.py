"""평가의 에피소드 하나를 다시 실행해, 손끝과 관절과 닿은 곳을 시간 순서대로 출력한다.

평가에서 목표를 놓친 이유를 찾으려고 만들었다. 평가와 같은 목표(고정한 시드), 같은 정책으로 탐색 잡음 없이 실행한다.
0.5초마다 한 줄을 출력한다: 지난 시간, 몇 번째 목표인지, 손끝에서 목표까지의 거리, 손끝의 위치, 관절 5개의 각도,
구동기에 준 관절 목표, 가장 빠른 관절의 속도, 관절 목표가 범위의 끝에 닿은 관절, 서로 닿아 있는 것들
(팔의 부분은 그 이름으로, 책상은 desk로 출력한다).
--video를 주면 그 에피소드의 영상도 저장한다(평가의 영상과 같은 모양이다).

실행: python inspect_reach_episode.py --directory <policy.pt가 있는 폴더>
      --episode <에피소드 번호(0부터)> [--video <영상 파일>]
"""

import argparse
from pathlib import Path

import numpy
from check_table_scene import make_overview_camera
from evaluate_reach_policy import (
    EVALUATION_EPISODE_COUNT,
    FFMPEG_TIMEOUT_S,
    LABEL_FONT_SIZE,
    draw_video_frame,
    make_label_lines,
    start_ffmpeg_writer,
)
from PIL import ImageFont
from so101_reach_environment import (
    REACHING_JOINT_NAMES,
    TARGETS_OPTION_KEY,
    So101ReachEnvironment,
)
from so101_reach_policy import (
    NAME_OF_THE_POLICY_FILE,
    PPO_NAME,
    environment_for_the_policy_of,
    load_the_policy,
    targets_of_the_evaluation,
)
from so101_table_environment import CONTROL_STEPS_PER_SECOND

PRINT_INTERVAL_STEPS = CONTROL_STEPS_PER_SECOND // 2
CENTIMETERS_PER_METER = 100.0
RANGE_LIMIT_TOLERANCE_RAD = 1e-6
WORLD_BODY_ID = 0


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="평가의 에피소드 하나를 다시 실행해 시간 순서대로 출력한다.")
    parser.add_argument("--directory", type=Path, required=True, help="policy.pt가 있는 폴더")
    parser.add_argument("--episode", type=int, required=True, help="평가의 에피소드 번호(0부터)")
    parser.add_argument("--video", type=Path, default=None, help="에피소드의 영상을 저장할 파일")
    return parser.parse_args()


def format_numbers(values: numpy.ndarray, digit_count: int) -> str:
    texts = []
    for value in values:
        texts.append(f"{value:+.{digit_count}f}")
    return "[" + " ".join(texts) + "]"


def find_joints_at_limits(environment: So101ReachEnvironment) -> list[str]:
    """관절 목표가 그 관절의 범위 끝에 닿아 있는 관절의 이름들."""
    names = []
    for index, name in enumerate(REACHING_JOINT_NAMES):
        target = environment.joint_targets[index]
        is_at_lower_limit = target <= environment.lowest_targets[index] + RANGE_LIMIT_TOLERANCE_RAD
        is_at_upper_limit = target >= environment.highest_targets[index] - RANGE_LIMIT_TOLERANCE_RAD
        if is_at_lower_limit or is_at_upper_limit:
            names.append(name)
    return names


def get_contact_name(environment: So101ReachEnvironment, geom_id: int) -> str:
    """닿은 것의 이름. 팔의 부분이면 그 부분의 이름이고, world에 붙은 것(책상)이면 그 도형의 이름이다."""
    body_id = int(environment.model.geom_bodyid[geom_id])
    if body_id == WORLD_BODY_ID:
        return environment.model.geom(geom_id).name
    return environment.model.body(body_id).name


def find_contact_pairs(environment: So101ReachEnvironment) -> list[str]:
    """지금 서로 닿아 있는(파고든 깊이가 0 이상인) 것들의 쌍. 이름 순서다."""
    pairs = set()
    for index in range(environment.data.ncon):
        contact = environment.data.contact[index]
        if contact.dist > 0.0:
            continue
        first_name = get_contact_name(environment, int(contact.geom1))
        second_name = get_contact_name(environment, int(contact.geom2))
        pairs.add(" - ".join(sorted([first_name, second_name])))
    return sorted(pairs)


def print_episode_header(environment: So101ReachEnvironment, targets: numpy.ndarray) -> None:
    print("  관절의 순서: " + ", ".join(REACHING_JOINT_NAMES))
    print("  관절 목표의 범위(rad): 아래 " + format_numbers(environment.lowest_targets, 3))
    print("                         위   " + format_numbers(environment.highest_targets, 3))
    for target_index, position in enumerate(targets):
        print(f"  목표 {target_index + 1}의 위치(m): " + format_numbers(position, 4))


def print_step(environment: So101ReachEnvironment, information: dict[str, object]) -> None:
    angles = environment.data.qpos[environment.addresses_of_the_joint_positions]
    limit_joint_names = find_joints_at_limits(environment)
    pairs = find_contact_pairs(environment)
    limit_text = "없음"
    if limit_joint_names:
        limit_text = ", ".join(limit_joint_names)
    contact_text = "없음"
    if pairs:
        contact_text = "; ".join(pairs)
    print(
        f"  {information['episode_time_s']:5.2f}초 | 목표 {information['target_index'] + 1}"
        f" | 거리 {information['distance_m'] * CENTIMETERS_PER_METER:6.2f} cm"
        f" | 손끝 {format_numbers(numpy.asarray(information['gripper_position']), 3)}"
        f" | 각도 {format_numbers(angles, 2)}"
        f" | 관절 목표 {format_numbers(environment.joint_targets, 2)}"
        f" | 최대 관절 속도 {information['max_joint_speed_radps']:5.2f} rad/s"
        f" | 범위 끝: {limit_text} | 닿은 곳: {contact_text}"
    )


def main() -> None:
    arguments = parse_arguments()
    policy, training_facts = load_the_policy(arguments.directory / NAME_OF_THE_POLICY_FILE)
    environment = environment_for_the_policy_of(training_facts)
    targets = targets_of_the_evaluation(EVALUATION_EPISODE_COUNT)[arguments.episode]
    algorithm_name = str(training_facts.get("algorithm", PPO_NAME))
    print(f"[정책] 학습 기록: {training_facts}")
    print(f"[에피소드 {arguments.episode}] 평가와 같은 목표 3개, 탐색 잡음 없이")
    print_episode_header(environment, targets)

    ffmpeg = None
    if arguments.video is not None:
        ffmpeg = start_ffmpeg_writer(arguments.video)
        overview = make_overview_camera(environment.model)
        font = ImageFont.load_default(size=LABEL_FONT_SIZE)

    observation, _ = environment.reset(options={TARGETS_OPTION_KEY: targets})
    step_count = 0
    is_episode_over = False
    while not is_episode_over:
        observation, _, terminated, truncated, information = environment.step(policy.action_without_noise(observation))
        is_episode_over = terminated or truncated
        step_count += 1
        if step_count % PRINT_INTERVAL_STEPS == 0:
            print_step(environment, information)
        if ffmpeg is not None:
            lines = make_label_lines(algorithm_name, arguments.episode, information)
            ffmpeg.stdin.write(draw_video_frame(environment, overview, font, lines).tobytes())

    if ffmpeg is not None:
        ffmpeg.stdin.close()
        ffmpeg_exit_code = ffmpeg.wait(timeout=FFMPEG_TIMEOUT_S)
        video_duration_s = step_count / CONTROL_STEPS_PER_SECOND
        print(f"[영상] {arguments.video.name}: {video_duration_s:.1f}초, ffmpeg의 종료 코드 {ffmpeg_exit_code}")
    environment.close()


if __name__ == "__main__":
    main()
