"""SO-101의 손 움직임을 ALLEX 모델의 오른팔로 옮기고, 손끝 추적 오차와 한 스텝의 계산 시간을 잰다.

하는 일은 여덟이다.
  1. 두 팔의 어깨의 점과 길이의 비를 읽는다(look_at_the_arms_of_so101_and_allex.py와 같은 방법).
  2. 판정의 기준을 찍는다. 기준은 재기 전에 정한 것이고 근거를 함께 찍는다.
  3. 학습한 팔 뻗기 정책으로 시뮬레이션의 SO-101을 움직여, 제어 주기마다 손의 자리를 모은다.
  4. 그 자리를 옮겨 ALLEX의 오른팔이 역기구학으로 따라가게 한다. 방법 둘(손의 목표만 따름 / 팔을 몸에서 밀어내며 따름),
     길이의 비 둘(잰 비 / 1.0), 한 스텝에 고치는 횟수의 상한 넷을 모두 돌려 표로 찍는다.
  5. 기준과 견줘 판정을 찍는다. 판정에 쓰는 것은 '팔을 몸에서 밀어내며, 잰 비로, 상한 20번'이다.
  6. SO-101의 손이 닿는 범위의 가장자리에 있는 자세들을 따로 옮겨 본다.
  7. ALLEX의 팔이 닿을 수 없는 점들을 목표로 줘, 그 앞에서 팔이 멈추는지를 본다.
  8. 표 둘(csv), 수치의 그림 하나, 두 로봇을 나란히 그린 그림 하나와 영상 하나를 저장한다.

그림과 영상의 글은 영어로 적는다(한글 글꼴이 없는 PC에서도 같은 그림이 나오게).

사용:  python look_at_the_retargeting_from_so101_to_allex.py --policy <policy.pt> --output-folder <폴더>
"""

import argparse
import csv
import gc
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import mujoco
import numpy
from arms_of_so101_and_allex import (
    ARM_OF_SO101,
    FOLDER_OF_THE_ALLEX_MODEL,
    FOLDER_OF_THE_SO101_MODEL,
    NAME_OF_THE_ALLEX_FILE,
    NAME_OF_THE_SCENE_FILE,
    NAME_OF_THE_SO101_FILE,
    RIGHT_ARM_OF_ALLEX,
    addresses_of_the_joints,
    four_points_in_the_zero_pose,
    lengths_between_the_four_points,
    read_the_model,
)
from inverse_kinematics_of_an_arm import (
    NUMBER_OF_POSITION_VALUES,
    ArmThatFollowsAHandTarget,
    SettingsOfTheInverseKinematics,
)
from motions_of_the_so101_hand import (
    EpisodeOfTheSo101,
    MotionsOfTheReachPolicy,
    episodes_of_the_reach_policy,
    places_near_the_edge_of_the_reach,
    places_of_the_hand_in_random_poses,
)
from PIL import Image, ImageDraw, ImageFont
from retargeting_of_the_hand import (
    CENTIMETERS_PER_METER,
    MILLISECONDS_PER_SECOND,
    PERCENT,
    RecordOfTheFollowing,
    SummaryOfTheFollowing,
    WayToMoveTheHandTarget,
    bring_the_hand_to_the_first_target,
    empty_record,
    follow_the_motion,
    summary_of,
)

matplotlib.use("Agg")
from matplotlib import pyplot  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402

# 판정의 기준 둘. 재기 전에 정한 것이다.
# ① 손끝 추적 오차: 스텝의 95%에서 '팔 뻗기 과제의 기준 1.5cm × 길이의 비' 이하.
#    근거: 리타겟팅이 더하는 오차가 과제의 허용 오차보다 작아야, 리타겟팅 때문에 과제의 성패가 바뀌지 않는다.
#    팔 뻗기의 기준은 평균 오차 1.5cm이고, 움직임을 길이의 비만큼 키우므로 허용 오차도 그만큼 키운다.
# ② 한 스텝의 계산 시간: 가장 오래 걸린 스텝도 '제어 주기 33.3ms - 14.5ms' 이하.
#    근거: 조종과 기록의 루프는 30Hz로 돌고, 실제 팔로 잰 27,802주기에서 한 주기의 일이 가장 길었던 것이 14.5ms였다.
#    리타겟팅의 계산은 그 주기의 남은 시간 안에 끝나야 한다.
LARGEST_ERROR_OF_THE_REACH_TASK_IN_METERS = 0.015
CONTROL_STEPS_PER_SECOND = 30
LONGEST_WORK_OF_ONE_STEP_OF_THE_TELEOPERATION_IN_SECONDS = 0.0145

RATIO_THAT_COPIES_THE_MOTION_AS_IT_IS = 1.0
MOST_CORRECTIONS_TO_TRY = (1, 2, 5, 20)
MOST_CORRECTIONS_OF_THE_JUDGMENT = 20
STRENGTH_OF_THE_PUSH_AWAY = 3.0
NO_PUSH_AWAY = 0.0
NAME_OF_THE_WAY_WITHOUT_THE_PUSH = "hand only"
NAME_OF_THE_WAY_WITH_THE_PUSH = "hand and keep off the body"
# ALLEX의 오른팔이 따라가기를 시작하는 자세(라디안): 팔을 앞으로 들고 팔꿈치를 90도 굽힌 자세다.
# 모든 관절이 0인 자세는 팔을 곧게 내린 자세라서, 앞에 있는 목표로 가는 방향을 야코비안이 주지 못한다.
ANGLES_OF_ALLEX_TO_START_FROM = (-0.5, 0.0, 0.0, -1.57, 0.0, 0.0, 0.0)

DEFAULT_NUMBER_OF_EPISODES = 20
DEFAULT_EPISODES_IN_THE_VIDEO = 1
EPISODES_IN_THE_PANEL_OF_THE_DISTANCE = 3
RANDOM_POSES_FOR_THE_EDGE = 20_000
SEED_OF_THE_RANDOM_POSES = 20261225
SHARE_OF_THE_FARTHEST_THAT_COUNTS_AS_THE_EDGE = 0.9
MOST_PLACES_OF_THE_EDGE = 1_000
# 닿지 않는 목표: ALLEX의 어깨에서 팔 길이의 몇 배 떨어진 점들. 방향은 앞쪽 반구에서 무작위로 고른다.
TARGETS_OUT_OF_REACH = 200
SEED_OF_THE_TARGETS_OUT_OF_REACH = 20261225
TIMES_THE_LENGTH_OF_THE_ARM_OUT_OF_REACH = (1.05, 1.2, 2.0)
# 목표마다 '상한까지 고치기'를 이만큼 되풀이한 뒤(20번 × 5 = 100번), 한 번 더 고칠 때 손이 움직이는 거리를 잰다.
TIMES_TO_FOLLOW_A_TARGET_OUT_OF_REACH = 5
# 한 번 더 고칠 때 손이 이보다 많이 움직이면 '멈추지 않은 것'으로 센다(m).
MOVE_OF_THE_HAND_THAT_COUNTS_AS_NOT_AT_REST = 0.001

NAME_OF_THE_TABLE_OF_THE_WAYS = "retargeting_summary.csv"
NAME_OF_THE_TABLE_OF_THE_STEPS = "retargeting_steps.csv"
NAME_OF_THE_PICTURE_OF_THE_NUMBERS = "retargeting_errors_and_times.png"
NAME_OF_THE_PICTURE_OF_THE_MOMENTS = "retargeting_moments.png"
NAME_OF_THE_VIDEO = "retargeting_so101_to_allex.mp4"

# 그림: 두 로봇을 같은 쪽(앞 오른쪽 위)에서 본다. 카메라가 보는 점과 거리는 로봇마다 팔이 화면에 들어오게 정한 값이다.
WIDTH_OF_ONE_VIEW = 640
HEIGHT_OF_ONE_VIEW = 480
HEIGHT_OF_THE_BAND_OF_WORDS = 60
AZIMUTH_OF_THE_VIEW = 140.0
ELEVATION_OF_THE_VIEW_OF_SO101 = -30.0
DISTANCE_OF_THE_VIEW_OF_SO101 = 0.62
MIDDLE_OF_THE_VIEW_OF_SO101 = (0.15, 0.03, 0.10)
ELEVATION_OF_THE_VIEW_OF_ALLEX = -18.0
DISTANCE_OF_THE_VIEW_OF_ALLEX = 1.45
MIDDLE_OF_THE_VIEW_OF_ALLEX = (0.25, -0.10, 0.72)
COLOR_OF_THE_TARGET_BALL = (0.10, 0.75, 0.20, 0.8)
COLOR_OF_THE_BAND = (20, 20, 20)
COLOR_OF_THE_WORDS = (255, 255, 255)
SIZE_OF_THE_WORDS = 20
LEFT_EDGE_OF_THE_WORDS = 12
TOP_OF_THE_FIRST_LINE = 5
TOP_OF_THE_SECOND_LINE = 31
SECONDS_OF_THE_MOMENTS = (0.0, 1.0, 4.5, 9.0)
SECONDS_TO_WAIT_FOR_FFMPEG = 300
FRAMES_BETWEEN_TWO_LINES_OF_PROGRESS = 120

DOTS_PER_INCH = 150
SIZE_OF_THE_FIGURE_IN_INCHES = (12.0, 9.0)
BLUE = "#257de0"
ORANGE = "#f47230"
GREEN = "#00b894"
YELLOW = "#f2a600"
INK = "#191919"
GRAY_OF_THE_GRID = "#dddddd"
BARS_IN_THE_HISTOGRAM = 40


@dataclass(frozen=True)
class WayOfFollowing:
    """따라가는 방법 하나: 이름, 밀어내는 세기, 길이의 비, 한 스텝에 고치는 횟수의 상한."""

    name: str
    strength_of_the_push_away: float
    ratio_of_the_lengths: float
    most_corrections: int


def parsed_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SO-101의 손 움직임을 ALLEX의 오른팔로 옮겨 오차와 시간을 잰다")
    parser.add_argument("--policy", type=Path, required=True, help="학습한 팔 뻗기 정책 파일(policy.pt)")
    parser.add_argument("--output-folder", type=Path, required=True, help="표, 그림, 영상을 둘 폴더")
    parser.add_argument("--episodes", type=int, default=DEFAULT_NUMBER_OF_EPISODES, help="옮길 에피소드의 수")
    parser.add_argument(
        "--episodes-in-the-video", type=int, default=DEFAULT_EPISODES_IN_THE_VIDEO, help="영상에 담을 에피소드의 수"
    )
    parser.add_argument(
        "--without-views",
        action="store_true",
        help="두 로봇을 그린 그림과 영상을 만들지 않는다(표 둘과 수치의 그림만). 메모리가 모자랄 때 쓴다",
    )
    return parser.parse_args()


def largest_error_of_the_judgment(ratio_of_the_lengths: float) -> float:
    """판정 ①의 선(m): 팔 뻗기 과제의 기준에 길이의 비를 곱한 값."""
    return LARGEST_ERROR_OF_THE_REACH_TASK_IN_METERS * ratio_of_the_lengths


def longest_time_of_the_judgment() -> float:
    """판정 ②의 선(초): 제어 주기에서, 조종과 기록의 루프가 가장 오래 일한 시간을 뺀 값."""
    return 1.0 / CONTROL_STEPS_PER_SECOND - LONGEST_WORK_OF_ONE_STEP_OF_THE_TELEOPERATION_IN_SECONDS


def print_the_criteria(ratio_of_the_lengths: float) -> None:
    error_in_centimeters = largest_error_of_the_judgment(ratio_of_the_lengths) * CENTIMETERS_PER_METER
    time_in_milliseconds = longest_time_of_the_judgment() * MILLISECONDS_PER_SECOND
    print("[기준] 재기 전에 정한 판정의 기준")
    print(
        f"  ① 손끝 추적 오차: 스텝의 95%에서 {error_in_centimeters:.2f}cm 이하"
        f" (팔 뻗기 과제의 기준 {LARGEST_ERROR_OF_THE_REACH_TASK_IN_METERS * CENTIMETERS_PER_METER:.1f}cm"
        f" × 길이의 비 {ratio_of_the_lengths:.3f})"
    )
    print(
        f"  ② 한 스텝의 계산 시간: 가장 오래 걸린 스텝도 {time_in_milliseconds:.1f}ms 이하"
        f" (제어 주기 {MILLISECONDS_PER_SECOND / CONTROL_STEPS_PER_SECOND:.1f}ms"
        f" - 조종과 기록의 루프가 가장 오래 일한"
        f" {LONGEST_WORK_OF_ONE_STEP_OF_THE_TELEOPERATION_IN_SECONDS * MILLISECONDS_PER_SECOND:.1f}ms)"
    )
    print("  판정 밖에서 함께 보는 것: ALLEX의 팔이 몸의 다른 부분과 겹친 스텝의 수")


def read_the_two_shoulders_and_the_ratio(
    model_of_so101: mujoco.MjModel, model_of_allex: mujoco.MjModel
) -> WayToMoveTheHandTarget:
    points_of_so101 = four_points_in_the_zero_pose(model_of_so101, ARM_OF_SO101)
    points_of_allex = four_points_in_the_zero_pose(model_of_allex, RIGHT_ARM_OF_ALLEX)
    length_of_so101 = lengths_between_the_four_points(points_of_so101).total()
    length_of_allex = lengths_between_the_four_points(points_of_allex).total()
    way = WayToMoveTheHandTarget(
        shoulder_of_the_giving_robot=points_of_so101.shoulder,
        shoulder_of_the_receiving_robot=points_of_allex.shoulder,
        ratio_of_the_lengths=length_of_allex / length_of_so101,
    )
    print("[두 팔] 어깨의 점과 길이의 비 (모든 관절이 0인 자세)")
    print(f"  SO-101의 어깨의 점: {numpy.round(points_of_so101.shoulder, 4).tolist()} m")
    print(f"  ALLEX의 어깨의 점: {numpy.round(points_of_allex.shoulder, 4).tolist()} m")
    print(
        f"  팔의 길이: SO-101 {length_of_so101 * CENTIMETERS_PER_METER:.2f}cm,"
        f" ALLEX {length_of_allex * CENTIMETERS_PER_METER:.2f}cm, 길이의 비 {way.ratio_of_the_lengths:.3f}"
    )
    return way


def print_the_motion(episodes: list[EpisodeOfTheSo101]) -> None:
    all_places = []
    all_travels = []
    for episode in episodes:
        all_places.append(episode.places_of_the_hand)
        all_travels.append(numpy.linalg.norm(numpy.diff(episode.places_of_the_hand, axis=0), axis=1))
    places = numpy.concatenate(all_places)
    travels = numpy.concatenate(all_travels) * CENTIMETERS_PER_METER
    print(f"[움직임] 팔 뻗기 정책이 낸 SO-101의 손 움직임: 에피소드 {len(episodes)}개, 스텝 {len(travels):,}개")
    lowest_place = numpy.round(places.min(axis=0), 3).tolist()
    highest_place = numpy.round(places.max(axis=0), 3).tolist()
    print(f"  손이 지나간 범위(m): {lowest_place} ~ {highest_place}")
    print(
        f"  한 스텝에 손이 움직인 거리: 가운데값 {numpy.median(travels):.3f}cm,"
        f" 95번째 백분위수 {numpy.percentile(travels, 95):.2f}cm, 가장 큰 값 {travels.max():.2f}cm"
    )


def arm_of_allex_that_follows(model_of_allex: mujoco.MjModel, way: WayOfFollowing) -> ArmThatFollowsAHandTarget:
    settings = SettingsOfTheInverseKinematics(
        most_corrections_for_one_target=way.most_corrections, strength_of_the_push_away=way.strength_of_the_push_away
    )
    return ArmThatFollowsAHandTarget(model_of_allex, RIGHT_ARM_OF_ALLEX, settings)


def follow_all_the_episodes(
    model_of_allex: mujoco.MjModel,
    way: WayOfFollowing,
    shoulders: WayToMoveTheHandTarget,
    episodes: list[EpisodeOfTheSo101],
) -> RecordOfTheFollowing:
    arm = arm_of_allex_that_follows(model_of_allex, way)
    how_to_move_the_target = WayToMoveTheHandTarget(
        shoulders.shoulder_of_the_giving_robot, shoulders.shoulder_of_the_receiving_robot, way.ratio_of_the_lengths
    )
    record = empty_record()
    for episode in episodes:
        targets = how_to_move_the_target.target_of_the_receiving_hand(episode.places_of_the_hand)
        follow_the_motion(arm, targets, numpy.asarray(ANGLES_OF_ALLEX_TO_START_FROM), record)
    return record


def words_of_the_summary(summary: SummaryOfTheFollowing) -> str:
    return (
        f"{summary.mean_error:.3f} | {summary.high_end_of_the_error:.3f} | {summary.largest_error:.3f}"
        f" | {summary.middle_time:.3f} | {summary.high_end_of_the_time:.3f} | {summary.longest_time:.3f}"
        f" | {summary.mean_number_of_corrections:.2f} | {summary.steps_overlapping_the_body}"
        f" | {summary.deepest_overlap:.2f} | {summary.percent_of_steps_with_a_joint_at_its_limit:.1f}"
    )


def ways_to_try(ratio_of_the_lengths: float) -> list[WayOfFollowing]:
    ways = []
    for name, strength in (
        (NAME_OF_THE_WAY_WITHOUT_THE_PUSH, NO_PUSH_AWAY),
        (NAME_OF_THE_WAY_WITH_THE_PUSH, STRENGTH_OF_THE_PUSH_AWAY),
    ):
        for ratio in (ratio_of_the_lengths, RATIO_THAT_COPIES_THE_MOTION_AS_IT_IS):
            for most_corrections in MOST_CORRECTIONS_TO_TRY:
                ways.append(WayOfFollowing(name, strength, ratio, most_corrections))
    return ways


def follow_in_every_way(
    model_of_allex: mujoco.MjModel, shoulders: WayToMoveTheHandTarget, episodes: list[EpisodeOfTheSo101]
) -> dict[WayOfFollowing, RecordOfTheFollowing]:
    print("[따라가기] 방법, 길이의 비, 한 스텝에 고치는 횟수의 상한을 바꿔 가며 (오차와 깊이는 cm, 시간은 ms)")
    print(
        "  방법 | 비 | 상한 | 평균 오차 | 95% 오차 | 가장 큰 오차 | 시간의 가운데값 | 99% 시간 | 가장 긴 시간"
        " | 고친 횟수의 평균 | 몸과 겹친 스텝 | 가장 깊이 겹친 것 | 관절이 한계에 있던 스텝(%)"
    )
    records = {}
    for way in ways_to_try(shoulders.ratio_of_the_lengths):
        record = follow_all_the_episodes(model_of_allex, way, shoulders, episodes)
        records[way] = record
        print(
            f"  {way.name} | {way.ratio_of_the_lengths:.3f} | {way.most_corrections}"
            f" | {words_of_the_summary(summary_of(record))}"
        )
    return records


def way_of_the_judgment(ratio_of_the_lengths: float) -> WayOfFollowing:
    return WayOfFollowing(
        NAME_OF_THE_WAY_WITH_THE_PUSH, STRENGTH_OF_THE_PUSH_AWAY, ratio_of_the_lengths, MOST_CORRECTIONS_OF_THE_JUDGMENT
    )


def words_of_pass_or_fail(*, passed: bool) -> str:
    if passed:
        return "통과"
    return "통과하지 못함"


def print_the_judgment(summary: SummaryOfTheFollowing, ratio_of_the_lengths: float) -> None:
    line_of_the_error = largest_error_of_the_judgment(ratio_of_the_lengths) * CENTIMETERS_PER_METER
    line_of_the_time = longest_time_of_the_judgment() * MILLISECONDS_PER_SECOND
    error_passed = summary.high_end_of_the_error <= line_of_the_error
    time_passed = summary.longest_time <= line_of_the_time
    print(
        f"[판정] 팔을 몸에서 밀어내며, 길이의 비 {ratio_of_the_lengths:.3f}, 상한 {MOST_CORRECTIONS_OF_THE_JUDGMENT}번"
    )
    print(
        f"  ① 손끝 추적 오차의 95번째 백분위수 {summary.high_end_of_the_error:.3f}cm"
        f" (기준 {line_of_the_error:.2f}cm 이하): {words_of_pass_or_fail(passed=error_passed)}"
    )
    print(
        f"  ② 가장 오래 걸린 스텝 {summary.longest_time:.3f}ms"
        f" (기준 {line_of_the_time:.1f}ms 이하): {words_of_pass_or_fail(passed=time_passed)}"
    )
    print(
        f"  판정 밖: 몸과 겹친 스텝 {summary.steps_overlapping_the_body}개"
        f" / {summary.number_of_steps:,}개, 가장 깊이 겹친 것 {summary.deepest_overlap:.2f}cm"
    )
    print("  계산 시간은 이 PC에서 잰 값이다. 실제 리더 팔을 붙일 때 Jetson에서 다시 잰다.")


def follow_the_places_of_the_edge(
    model_of_so101: mujoco.MjModel, model_of_allex: mujoco.MjModel, shoulders: WayToMoveTheHandTarget
) -> None:
    """SO-101의 손이 닿는 범위의 가장자리에 있는 자리들을 하나씩 옮겨, ALLEX의 손이 거기에 이르는지 본다."""
    places = places_of_the_hand_in_random_poses(
        model_of_so101, ARM_OF_SO101, RANDOM_POSES_FOR_THE_EDGE, SEED_OF_THE_RANDOM_POSES
    )
    near_the_edge = places_near_the_edge_of_the_reach(
        places, shoulders.shoulder_of_the_giving_robot, SHARE_OF_THE_FARTHEST_THAT_COUNTS_AS_THE_EDGE
    )[:MOST_PLACES_OF_THE_EDGE]
    arm = arm_of_allex_that_follows(model_of_allex, way_of_the_judgment(shoulders.ratio_of_the_lengths))
    line_of_the_error = largest_error_of_the_judgment(shoulders.ratio_of_the_lengths)
    errors_in_front = []
    errors_behind = []
    overlapping = 0
    for place in near_the_edge:
        target = shoulders.target_of_the_receiving_hand(place)
        bring_the_hand_to_the_first_target(arm, target, numpy.asarray(ANGLES_OF_ALLEX_TO_START_FROM))
        error = arm.error_of_the_hand(target)
        if arm.nearest_distance_to_the_rest_of_the_body() < 0.0:
            overlapping += 1
        if place[0] >= shoulders.shoulder_of_the_giving_robot[0]:
            errors_in_front.append(error)
        else:
            errors_behind.append(error)
    print(
        f"[가장자리] SO-101의 무작위 자세 {RANDOM_POSES_FOR_THE_EDGE:,}개 가운데 손이 어깨에서 가장 먼 거리의"
        f" {SHARE_OF_THE_FARTHEST_THAT_COUNTS_AS_THE_EDGE * PERCENT:.0f}% 이상인 자리"
        f" {len(near_the_edge):,}개를 하나씩 옮김"
    )
    print("  어깨보다 앞인가 | 자리의 수 | 평균 오차(cm) | 95% 오차 | 가장 큰 오차 | 기준 안에 든 자리")
    for name, errors in (("앞", errors_in_front), ("뒤", errors_behind)):
        if len(errors) == 0:
            print(f"  {name} | 0 | - | - | - | -")
            continue
        centimeters = numpy.asarray(errors) * CENTIMETERS_PER_METER
        inside = int((numpy.asarray(errors) <= line_of_the_error).sum())
        print(
            f"  {name} | {len(errors)} | {centimeters.mean():.2f} | {numpy.percentile(centimeters, 95):.2f}"
            f" | {centimeters.max():.2f} | {inside}"
        )
    print(f"  몸과 겹친 자리: {overlapping}개")


def follow_the_targets_out_of_reach(model_of_allex: mujoco.MjModel, ratio_of_the_lengths: float) -> None:
    """ALLEX의 팔이 닿을 수 없는 점들을 목표로 줘, 그 앞에서 팔이 멈추는지를 본다.

    조종하는 사람은 로봇이 닿을 수 없는 곳으로도 손을 뻗는다. 그때 팔은 가장 가까운 자세에서 멈춰 있어야 한다.
    목표마다 시작 자세에서 100번 고친 뒤 한 번 더 고쳐, 손이 1mm 넘게 움직이면 멈추지 않은 것으로 센다.
    """
    points = four_points_in_the_zero_pose(model_of_allex, RIGHT_ARM_OF_ALLEX)
    length_of_the_arm = lengths_between_the_four_points(points).total()
    generator = numpy.random.default_rng(SEED_OF_THE_TARGETS_OUT_OF_REACH)
    directions = generator.normal(size=(TARGETS_OUT_OF_REACH, NUMBER_OF_POSITION_VALUES))
    directions[:, 0] = numpy.abs(directions[:, 0])
    directions = directions / numpy.linalg.norm(directions, axis=1, keepdims=True)
    print(
        f"[닿지 않는 목표] ALLEX의 어깨에서 팔 길이({length_of_the_arm * CENTIMETERS_PER_METER:.1f}cm)보다 먼 점"
        f" {TARGETS_OUT_OF_REACH}개(앞쪽 반구의 무작위 방향)를 목표로 줌"
    )
    print(
        "  방법 | 어깨에서의 거리(팔 길이의 배) | 남은 오차의 평균(cm) | 100번 고친 뒤에도 멈추지 않은 목표"
        " | 그때 손이 한 번에 움직인 가장 큰 거리(cm)"
    )
    ways = (
        WayOfFollowing(
            NAME_OF_THE_WAY_WITHOUT_THE_PUSH, NO_PUSH_AWAY, ratio_of_the_lengths, MOST_CORRECTIONS_OF_THE_JUDGMENT
        ),
        way_of_the_judgment(ratio_of_the_lengths),
    )
    for way in ways:
        arm = arm_of_allex_that_follows(model_of_allex, way)
        for times_the_length in TIMES_THE_LENGTH_OF_THE_ARM_OUT_OF_REACH:
            targets = points.shoulder + times_the_length * length_of_the_arm * directions
            errors = []
            moves_of_the_hand = []
            for target in targets:
                arm.put_the_joints_at(numpy.asarray(ANGLES_OF_ALLEX_TO_START_FROM))
                for _ in range(TIMES_TO_FOLLOW_A_TARGET_OUT_OF_REACH):
                    arm.follow(target)
                place_before = arm.place_of_the_hand()
                arm.put_the_joints_at(arm.angles_of_the_joints() + arm.change_of_the_angles_toward(target))
                moves_of_the_hand.append(float(numpy.linalg.norm(arm.place_of_the_hand() - place_before)))
                errors.append(arm.error_of_the_hand(target))
            not_at_rest = numpy.asarray(moves_of_the_hand) > MOVE_OF_THE_HAND_THAT_COUNTS_AS_NOT_AT_REST
            print(
                f"  {way.name} | {times_the_length:g} | {numpy.mean(errors) * CENTIMETERS_PER_METER:.1f}"
                f" | {int(not_at_rest.sum())} / {TARGETS_OUT_OF_REACH}"
                f" | {max(moves_of_the_hand) * CENTIMETERS_PER_METER:.2f}"
            )


def save_the_table_of_the_ways(records: dict[WayOfFollowing, RecordOfTheFollowing], file_of_the_table: Path) -> None:
    header = [
        "way",
        "ratio_of_the_lengths",
        "most_corrections",
        "steps",
        "mean_error_cm",
        "error_95th_percentile_cm",
        "largest_error_cm",
        "median_time_ms",
        "time_99th_percentile_ms",
        "longest_time_ms",
        "mean_corrections",
        "steps_overlapping_the_body",
        "deepest_overlap_cm",
        "percent_of_steps_with_a_joint_at_its_limit",
    ]
    with file_of_the_table.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        for way, record in records.items():
            summary = summary_of(record)
            writer.writerow(
                [
                    way.name,
                    f"{way.ratio_of_the_lengths:.4f}",
                    way.most_corrections,
                    summary.number_of_steps,
                    f"{summary.mean_error:.4f}",
                    f"{summary.high_end_of_the_error:.4f}",
                    f"{summary.largest_error:.4f}",
                    f"{summary.middle_time:.4f}",
                    f"{summary.high_end_of_the_time:.4f}",
                    f"{summary.longest_time:.4f}",
                    f"{summary.mean_number_of_corrections:.3f}",
                    summary.steps_overlapping_the_body,
                    f"{summary.deepest_overlap:.3f}",
                    f"{summary.percent_of_steps_with_a_joint_at_its_limit:.2f}",
                ]
            )
    print(f"  표 저장: {file_of_the_table}")


def save_the_table_of_the_steps(record: RecordOfTheFollowing, file_of_the_table: Path) -> None:
    header = [
        "step",
        "target_x_m",
        "target_y_m",
        "target_z_m",
        "hand_x_m",
        "hand_y_m",
        "hand_z_m",
        "error_cm",
        "time_ms",
        "corrections",
        "nearest_distance_to_the_body_cm",
        "joint_at_its_limit",
    ]
    with file_of_the_table.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        for number_of_the_step in range(record.number_of_steps()):
            target = record.targets_of_the_hand[number_of_the_step]
            hand = record.places_of_the_hand[number_of_the_step]
            writer.writerow(
                [
                    number_of_the_step,
                    f"{target[0]:.5f}",
                    f"{target[1]:.5f}",
                    f"{target[2]:.5f}",
                    f"{hand[0]:.5f}",
                    f"{hand[1]:.5f}",
                    f"{hand[2]:.5f}",
                    f"{record.errors[number_of_the_step] * CENTIMETERS_PER_METER:.4f}",
                    f"{record.seconds_of_the_calculation[number_of_the_step] * MILLISECONDS_PER_SECOND:.4f}",
                    record.numbers_of_corrections[number_of_the_step],
                    f"{record.nearest_distances_to_the_body[number_of_the_step] * CENTIMETERS_PER_METER:.3f}",
                    int(record.joint_at_its_limit[number_of_the_step]),
                ]
            )
    print(f"  표 저장: {file_of_the_table}")


def dress_the_panel(panel: Axes, title: str, label_of_x: str, label_of_y: str) -> None:
    panel.set_title(title, loc="left", fontsize=11, color=INK)
    panel.set_xlabel(label_of_x, fontsize=9, color=INK)
    panel.set_ylabel(label_of_y, fontsize=9, color=INK)
    panel.grid(visible=True, color=GRAY_OF_THE_GRID, linewidth=0.6)
    panel.spines["top"].set_visible(False)
    panel.spines["right"].set_visible(False)
    panel.tick_params(labelsize=8, colors=INK)


def seconds_of_the_first_episode(steps_of_one_episode: int) -> numpy.ndarray:
    return numpy.arange(1, steps_of_one_episode + 1) / CONTROL_STEPS_PER_SECOND


def draw_the_error_of_the_first_episode(
    panel: Axes, records: dict[WayOfFollowing, RecordOfTheFollowing], ratio: float, steps_of_one_episode: int
) -> None:
    seconds = seconds_of_the_first_episode(steps_of_one_episode)
    series = (
        (
            WayOfFollowing(NAME_OF_THE_WAY_WITH_THE_PUSH, STRENGTH_OF_THE_PUSH_AWAY, ratio, 1),
            ORANGE,
            "--",
            "at most 1 correction in a step",
        ),
        (way_of_the_judgment(ratio), BLUE, "-", f"at most {MOST_CORRECTIONS_OF_THE_JUDGMENT} corrections in a step"),
    )
    for way, color, style, words in series:
        errors = numpy.asarray(records[way].errors[:steps_of_one_episode]) * CENTIMETERS_PER_METER
        panel.plot(seconds, errors, color=color, linestyle=style, linewidth=1.6, label=words)
    # 범례는 곡선이 지나가지 않는 칸 위쪽에 둔다.
    panel.legend(fontsize=8, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.07), ncol=2)
    dress_the_panel(panel, "Tracking error of the hand, first episode", "seconds", "error (cm)")


def draw_the_error_by_the_most_corrections(
    panel: Axes, records: dict[WayOfFollowing, RecordOfTheFollowing], ratio: float
) -> None:
    series = (
        (NAME_OF_THE_WAY_WITH_THE_PUSH, STRENGTH_OF_THE_PUSH_AWAY, ratio, BLUE, "-", "o"),
        (NAME_OF_THE_WAY_WITHOUT_THE_PUSH, NO_PUSH_AWAY, ratio, ORANGE, "--", "s"),
        (
            NAME_OF_THE_WAY_WITH_THE_PUSH,
            STRENGTH_OF_THE_PUSH_AWAY,
            RATIO_THAT_COPIES_THE_MOTION_AS_IT_IS,
            GREEN,
            "-.",
            "^",
        ),
        (NAME_OF_THE_WAY_WITHOUT_THE_PUSH, NO_PUSH_AWAY, RATIO_THAT_COPIES_THE_MOTION_AS_IT_IS, YELLOW, ":", "D"),
    )
    places = list(range(len(MOST_CORRECTIONS_TO_TRY)))
    for name, strength, ratio_of_the_series, color, style, marker in series:
        high_ends = []
        for most_corrections in MOST_CORRECTIONS_TO_TRY:
            way = WayOfFollowing(name, strength, ratio_of_the_series, most_corrections)
            high_ends.append(summary_of(records[way]).high_end_of_the_error)
        panel.plot(
            places,
            high_ends,
            color=color,
            linestyle=style,
            marker=marker,
            markersize=6,
            linewidth=1.6,
            label=f"{name}, ratio {ratio_of_the_series:.3f}",
        )
    line_of_the_error = largest_error_of_the_judgment(ratio) * CENTIMETERS_PER_METER
    panel.axhline(line_of_the_error, color=INK, linewidth=0.9, linestyle="--")
    panel.text(
        places[-1], line_of_the_error, f"criterion {line_of_the_error:.2f} cm ", ha="right", va="bottom", fontsize=8
    )
    panel.set_yscale("log")
    panel.set_xticks(places)
    panel.set_xticklabels([str(most_corrections) for most_corrections in MOST_CORRECTIONS_TO_TRY])
    panel.legend(fontsize=8, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.07), ncol=2)
    dress_the_panel(panel, "95th percentile of the error", "most corrections in a step", "error (cm, log)")


def draw_the_times(panel: Axes, record: RecordOfTheFollowing) -> None:
    times = numpy.asarray(record.seconds_of_the_calculation) * MILLISECONDS_PER_SECOND
    panel.hist(times, bins=BARS_IN_THE_HISTOGRAM, color=BLUE, edgecolor="white", linewidth=0.5)
    panel.set_yscale("log")
    line_of_the_time = longest_time_of_the_judgment() * MILLISECONDS_PER_SECOND
    words = (
        f"median {numpy.median(times):.3f} ms, longest {times.max():.3f} ms\n"
        f"criterion {line_of_the_time:.1f} ms (off this axis)"
    )
    panel.text(0.97, 0.95, words, transform=panel.transAxes, ha="right", va="top", fontsize=8, color=INK)
    dress_the_panel(panel, "Time of the calculation of one step", "milliseconds", "steps (log)")


def draw_the_distance_to_the_body(
    panel: Axes, records: dict[WayOfFollowing, RecordOfTheFollowing], ratio: float, steps_of_one_episode: int
) -> None:
    seconds = numpy.arange(1, len(records[way_of_the_judgment(ratio)].errors) + 1) / CONTROL_STEPS_PER_SECOND
    series = (
        (
            WayOfFollowing(NAME_OF_THE_WAY_WITHOUT_THE_PUSH, NO_PUSH_AWAY, ratio, MOST_CORRECTIONS_OF_THE_JUDGMENT),
            ORANGE,
            "--",
        ),
        (way_of_the_judgment(ratio), BLUE, "-"),
    )
    number_of_steps_to_draw = min(len(seconds), EPISODES_IN_THE_PANEL_OF_THE_DISTANCE * steps_of_one_episode)
    for way, color, style in series:
        distances = numpy.asarray(records[way].nearest_distances_to_the_body) * CENTIMETERS_PER_METER
        panel.plot(
            seconds[:number_of_steps_to_draw],
            distances[:number_of_steps_to_draw],
            color=color,
            linestyle=style,
            linewidth=1.4,
            label=way.name,
        )
    panel.axhline(0.0, color=INK, linewidth=0.9)
    panel.legend(fontsize=8, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.07), ncol=2)
    # 정해 둔 거리보다 먼 것은 접촉으로 잡히지 않아, 그 거리가 그대로 찍힌다. 축의 글에 그 값을 적는다.
    farthest_that_is_measured = (
        SettingsOfTheInverseKinematics().distance_to_keep_from_the_rest_of_the_body * CENTIMETERS_PER_METER
    )
    dress_the_panel(
        panel,
        "Nearest distance between the arm and the rest of the body",
        f"seconds (first {EPISODES_IN_THE_PANEL_OF_THE_DISTANCE} episodes)",
        f"distance (cm, measured up to {farthest_that_is_measured:.0f}; below 0 = overlapping)",
    )


def save_the_picture_of_the_numbers(
    records: dict[WayOfFollowing, RecordOfTheFollowing],
    ratio: float,
    steps_of_one_episode: int,
    file_of_the_picture: Path,
) -> None:
    figure, panels = pyplot.subplots(2, 2, figsize=SIZE_OF_THE_FIGURE_IN_INCHES)
    draw_the_error_of_the_first_episode(panels[0][0], records, ratio, steps_of_one_episode)
    draw_the_error_by_the_most_corrections(panels[0][1], records, ratio)
    draw_the_times(panels[1][0], records[way_of_the_judgment(ratio)])
    draw_the_distance_to_the_body(panels[1][1], records, ratio, steps_of_one_episode)
    figure.suptitle("Hand of SO-101 moved to the right arm of ALLEX by inverse kinematics", fontsize=11, color=INK)
    figure.tight_layout()
    figure.savefig(file_of_the_picture, dpi=DOTS_PER_INCH)
    pyplot.close(figure)
    print(f"  그림 저장: {file_of_the_picture}")


class PainterOfTheTwoRobots:
    """SO-101과 ALLEX를 같은 방향에서 본 그림을 나란히 붙여 한 장으로 만든다."""

    def __init__(self, motions: MotionsOfTheReachPolicy, shoulders: WayToMoveTheHandTarget) -> None:
        self.model_of_so101 = motions.model_of_the_reach_environment
        self.index_of_the_target_ball_of_so101 = motions.index_of_the_target_ball
        self.model_of_allex = read_the_model(FOLDER_OF_THE_ALLEX_MODEL / NAME_OF_THE_SCENE_FILE)
        for model in (self.model_of_so101, self.model_of_allex):
            # 화면 밖에서 그릴 그림의 크기는 모델에 적힌 값을 넘지 못한다. 읽은 모델에서만 키운다.
            model.vis.global_.offwidth = max(model.vis.global_.offwidth, WIDTH_OF_ONE_VIEW)
            model.vis.global_.offheight = max(model.vis.global_.offheight, HEIGHT_OF_ONE_VIEW)
        self.data_of_so101 = mujoco.MjData(self.model_of_so101)
        self.data_of_allex = mujoco.MjData(self.model_of_allex)
        self.addresses_of_the_allex_arm = addresses_of_the_joints(self.model_of_allex, RIGHT_ARM_OF_ALLEX)
        self.painter_of_so101 = mujoco.Renderer(self.model_of_so101, height=HEIGHT_OF_ONE_VIEW, width=WIDTH_OF_ONE_VIEW)
        self.painter_of_allex = mujoco.Renderer(self.model_of_allex, height=HEIGHT_OF_ONE_VIEW, width=WIDTH_OF_ONE_VIEW)
        # ALLEX의 그림용 메시는 삼각형이 493만 개다. 그림자와 바닥의 반사를 그리면 같은 메시를 여러 번 그리게 되어
        # 한 장에 드는 시간이 약 2.6배가 된다(시험한 PC에서 1.82초와 0.69초). 영상은 수백 장이라 둘을 끈다.
        self.painter_of_allex.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
        self.painter_of_allex.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
        # SO-101 쪽도 그림자를 끈다. 켜면 팔에서 먼 책상 위에 그림자가 아닌 짧은 줄무늬가 찍힌다(시험한 PC에서 확인).
        self.painter_of_so101.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
        self.camera_of_so101 = self.camera_that_looks_at(
            MIDDLE_OF_THE_VIEW_OF_SO101, DISTANCE_OF_THE_VIEW_OF_SO101, ELEVATION_OF_THE_VIEW_OF_SO101
        )
        self.camera_of_allex = self.camera_that_looks_at(
            MIDDLE_OF_THE_VIEW_OF_ALLEX, DISTANCE_OF_THE_VIEW_OF_ALLEX, ELEVATION_OF_THE_VIEW_OF_ALLEX
        )
        # ALLEX 쪽의 목표 공은 SO-101 쪽의 공을 길이의 비만큼 키운 것이다.
        self.radius_of_the_target_ball_of_allex = motions.radius_of_the_target_ball * shoulders.ratio_of_the_lengths
        self.font = ImageFont.truetype(
            str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"), SIZE_OF_THE_WORDS
        )

    def camera_that_looks_at(
        self, middle: tuple[float, float, float], distance: float, elevation: float
    ) -> mujoco.MjvCamera:
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.lookat[:] = middle
        camera.distance = distance
        camera.azimuth = AZIMUTH_OF_THE_VIEW
        camera.elevation = elevation
        return camera

    def view_of_so101(self, pose_of_the_model: numpy.ndarray, place_of_the_target_ball: numpy.ndarray) -> numpy.ndarray:
        self.data_of_so101.qpos[:] = pose_of_the_model
        self.data_of_so101.mocap_pos[self.index_of_the_target_ball_of_so101] = place_of_the_target_ball
        mujoco.mj_forward(self.model_of_so101, self.data_of_so101)
        self.painter_of_so101.update_scene(self.data_of_so101, camera=self.camera_of_so101)
        return self.painter_of_so101.render()

    def view_of_allex(self, angles_of_the_arm: numpy.ndarray, target_of_the_hand: numpy.ndarray) -> numpy.ndarray:
        self.data_of_allex.qpos[self.addresses_of_the_allex_arm] = angles_of_the_arm
        mujoco.mj_forward(self.model_of_allex, self.data_of_allex)
        self.painter_of_allex.update_scene(self.data_of_allex, camera=self.camera_of_allex)
        scene = self.painter_of_allex.scene
        ball = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(
            ball,
            mujoco.mjtGeom.mjGEOM_SPHERE,
            numpy.array([self.radius_of_the_target_ball_of_allex, 0.0, 0.0]),
            target_of_the_hand,
            numpy.eye(3).flatten(),
            numpy.asarray(COLOR_OF_THE_TARGET_BALL, dtype=numpy.float32),
        )
        scene.ngeom += 1
        return self.painter_of_allex.render()

    def picture(
        self,
        pose_of_so101: numpy.ndarray,
        place_of_the_target_ball: numpy.ndarray,
        angles_of_allex: numpy.ndarray,
        target_of_allex: numpy.ndarray,
        words_under_so101: tuple[str, str],
        words_under_allex: tuple[str, str],
    ) -> Image.Image:
        """왼쪽에 SO-101, 오른쪽에 ALLEX, 그림마다 아래에 글 두 줄."""
        picture = Image.new(
            "RGB", (2 * WIDTH_OF_ONE_VIEW, HEIGHT_OF_ONE_VIEW + HEIGHT_OF_THE_BAND_OF_WORDS), COLOR_OF_THE_BAND
        )
        picture.paste(Image.fromarray(self.view_of_so101(pose_of_so101, place_of_the_target_ball)), (0, 0))
        picture.paste(Image.fromarray(self.view_of_allex(angles_of_allex, target_of_allex)), (WIDTH_OF_ONE_VIEW, 0))
        pen = ImageDraw.Draw(picture)
        for left_edge_of_the_view, words in ((0, words_under_so101), (WIDTH_OF_ONE_VIEW, words_under_allex)):
            left = left_edge_of_the_view + LEFT_EDGE_OF_THE_WORDS
            pen.text((left, HEIGHT_OF_ONE_VIEW + TOP_OF_THE_FIRST_LINE), words[0], COLOR_OF_THE_WORDS, self.font)
            pen.text((left, HEIGHT_OF_ONE_VIEW + TOP_OF_THE_SECOND_LINE), words[1], COLOR_OF_THE_WORDS, self.font)
        return picture

    def close(self) -> None:
        self.painter_of_so101.close()
        self.painter_of_allex.close()


def picture_of_the_step(
    painter: PainterOfTheTwoRobots,
    episode: EpisodeOfTheSo101,
    record: RecordOfTheFollowing,
    number_of_the_episode: int,
    number_of_the_step: int,
) -> Image.Image:
    """에피소드의 한 스텝의 그림. record에는 에피소드마다 첫 줄을 뺀 스텝들이 이어져 있다."""
    steps_of_one_episode = len(episode.places_of_the_hand) - 1
    place_in_the_record = number_of_the_episode * steps_of_one_episode + number_of_the_step
    error = record.errors[place_in_the_record] * CENTIMETERS_PER_METER
    seconds = (number_of_the_step + 1) / CONTROL_STEPS_PER_SECOND
    words_under_so101 = ("SO-101 driven by the reach policy", f"episode {number_of_the_episode + 1}   {seconds:5.2f} s")
    words_under_allex = ("Right arm of ALLEX following by inverse kinematics", f"error of the hand {error:.3f} cm")
    return painter.picture(
        episode.poses_of_the_model[number_of_the_step + 1],
        episode.places_of_the_target_ball[number_of_the_step + 1],
        record.angles_of_the_joints[place_in_the_record],
        record.targets_of_the_hand[place_in_the_record],
        words_under_so101,
        words_under_allex,
    )


def save_the_picture_of_the_moments(
    painter: PainterOfTheTwoRobots, episode: EpisodeOfTheSo101, record: RecordOfTheFollowing, file_of_the_picture: Path
) -> None:
    """첫 에피소드의 네 때의 그림을 위에서 아래로 붙인다."""
    pictures = []
    for seconds in SECONDS_OF_THE_MOMENTS:
        number_of_the_step = max(0, round(seconds * CONTROL_STEPS_PER_SECOND) - 1)
        pictures.append(picture_of_the_step(painter, episode, record, 0, number_of_the_step))
    height_of_one = pictures[0].height
    sheet = Image.new("RGB", (pictures[0].width, height_of_one * len(pictures)), COLOR_OF_THE_BAND)
    for number, picture in enumerate(pictures):
        sheet.paste(picture, (0, number * height_of_one))
    sheet.save(file_of_the_picture)
    print(f"  그림 저장: {file_of_the_picture}")


def ffmpeg_that_writes(file_of_the_video: Path) -> subprocess.Popen:
    """표준 입력으로 받은 RGB 그림들을 H.264 MP4로 쓰는 ffmpeg를 띄운다. 1초에 제어 주기와 같은 30장이다."""
    command = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{2 * WIDTH_OF_ONE_VIEW}x{HEIGHT_OF_ONE_VIEW + HEIGHT_OF_THE_BAND_OF_WORDS}",
        "-r",
        str(CONTROL_STEPS_PER_SECOND),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(file_of_the_video),
    ]
    return subprocess.Popen(command, stdin=subprocess.PIPE)


def save_the_video(
    painter: PainterOfTheTwoRobots,
    episodes: list[EpisodeOfTheSo101],
    record: RecordOfTheFollowing,
    file_of_the_video: Path,
) -> None:
    if shutil.which("ffmpeg") is None:
        print("  영상: ffmpeg가 없어 만들지 않았습니다(그림과 표는 그대로 있습니다).")
        return
    frames_to_draw = 0
    for episode in episodes:
        frames_to_draw += len(episode.places_of_the_hand) - 1
    print(f"  영상: {frames_to_draw}장을 그립니다. ALLEX의 메시가 커서 몇 분 걸립니다.", flush=True)
    ffmpeg = ffmpeg_that_writes(file_of_the_video)
    number_of_frames = 0
    started_at = time.monotonic()
    for number_of_the_episode, episode in enumerate(episodes):
        for number_of_the_step in range(len(episode.places_of_the_hand) - 1):
            picture = picture_of_the_step(painter, episode, record, number_of_the_episode, number_of_the_step)
            ffmpeg.stdin.write(numpy.asarray(picture).tobytes())
            number_of_frames += 1
            if number_of_frames % FRAMES_BETWEEN_TWO_LINES_OF_PROGRESS == 0:
                seconds_so_far = time.monotonic() - started_at
                print(f"    {number_of_frames}장 / {frames_to_draw}장, {seconds_so_far:.0f}초", flush=True)
    ffmpeg.stdin.close()
    exit_code_of_ffmpeg = ffmpeg.wait(timeout=SECONDS_TO_WAIT_FOR_FFMPEG)
    if exit_code_of_ffmpeg != 0:
        message = f"ffmpeg가 영상을 쓰지 못했습니다(종료 코드 {exit_code_of_ffmpeg})."
        raise RuntimeError(message)
    seconds = number_of_frames / CONTROL_STEPS_PER_SECOND
    megabytes = file_of_the_video.stat().st_size / 1e6
    print(f"  영상 저장: {file_of_the_video} ({number_of_frames}장, {seconds:.0f}초, {megabytes:.1f}MB)")


def main() -> None:
    arguments = parsed_arguments()
    arguments.output_folder.mkdir(parents=True, exist_ok=True)
    model_of_so101 = read_the_model(FOLDER_OF_THE_SO101_MODEL / NAME_OF_THE_SO101_FILE)
    model_of_allex = read_the_model(FOLDER_OF_THE_ALLEX_MODEL / NAME_OF_THE_ALLEX_FILE)
    shoulders = read_the_two_shoulders_and_the_ratio(model_of_so101, model_of_allex)
    print_the_criteria(shoulders.ratio_of_the_lengths)

    motions = episodes_of_the_reach_policy(arguments.policy, arguments.episodes, ARM_OF_SO101.name_of_the_hand_point)
    episodes = motions.episodes
    print_the_motion(episodes)
    records = follow_in_every_way(model_of_allex, shoulders, episodes)
    record_of_the_judgment = records[way_of_the_judgment(shoulders.ratio_of_the_lengths)]
    print_the_judgment(summary_of(record_of_the_judgment), shoulders.ratio_of_the_lengths)
    follow_the_places_of_the_edge(model_of_so101, model_of_allex, shoulders)
    follow_the_targets_out_of_reach(model_of_allex, shoulders.ratio_of_the_lengths)

    # ALLEX 모델 하나가 메모리를 약 3GB 쓴다. 그림을 그릴 모델을 읽기 전에 계산에 쓴 모델을 놓아준다.
    del model_of_allex
    gc.collect()

    print("[저장]")
    save_the_table_of_the_ways(records, arguments.output_folder / NAME_OF_THE_TABLE_OF_THE_WAYS)
    save_the_table_of_the_steps(record_of_the_judgment, arguments.output_folder / NAME_OF_THE_TABLE_OF_THE_STEPS)
    steps_of_one_episode = len(episodes[0].places_of_the_hand) - 1
    save_the_picture_of_the_numbers(
        records,
        shoulders.ratio_of_the_lengths,
        steps_of_one_episode,
        arguments.output_folder / NAME_OF_THE_PICTURE_OF_THE_NUMBERS,
    )
    if arguments.without_views:
        print("  두 로봇을 그린 그림과 영상은 만들지 않았습니다(--without-views).")
        return
    painter = PainterOfTheTwoRobots(motions, shoulders)
    save_the_picture_of_the_moments(
        painter, episodes[0], record_of_the_judgment, arguments.output_folder / NAME_OF_THE_PICTURE_OF_THE_MOMENTS
    )
    save_the_video(
        painter,
        episodes[: arguments.episodes_in_the_video],
        record_of_the_judgment,
        arguments.output_folder / NAME_OF_THE_VIDEO,
    )
    painter.close()


if __name__ == "__main__":
    main()
