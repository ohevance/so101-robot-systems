"""사람의 모션 캡처 파일(BVH)을 휴머노이드 G1의 동작으로 옮긴다.

  1. BVH를 읽어 1초에 50프레임으로 바꾼다.
  2. 사람의 발자국을 로봇의 다리 길이로 줄인다.
  3. 프레임마다 관절 각도를 찾는다(역기구학).
  4. 발바닥이 바닥에 잠기거나 뜬 만큼 발의 목표를 올리고 내려, 다시 찾는다.
  5. 떨림을 줄이고, 옮긴 동작을 잰다.

저장하는 것: <이름>.csv(1초에 50줄. 골반의 자리 3, 방향 4(x, y, z, w), 관절 각도 29)와 <이름>_check.json(잰 값).
csv의 꼴은 MuJoCo Playground의 csv_to_npz.py가 읽는 것과 같다.

실행: python move_a_motion_to_the_g1.py --motion <동작.bvh> --robot <g1_mjlab.xml> --output-folder <폴더>
      [--first-second 0] [--last-second 20]
"""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import mujoco
import numpy
from check_of_the_moved_motion import SolesOfTheG1, check_the_motion
from footsteps_of_a_person import (
    FRAMES_IN_A_SECOND,
    BodyOfTheRobot,
    Footsteps,
    at_even_times,
    footsteps_for,
    smoothed,
    turns_of_the_foot,
)
from human_motion_on_the_g1 import (
    NUMBER_OF_AXES,
    NUMBER_OF_VALUES_OF_THE_BASE,
    PARTS,
    G1ThatFollowsAPerson,
    GoalsOfAFrame,
    directions_of,
)
from motion_capture_file import MotionOfAPerson, read_the_motion

TIMES_TO_LIFT_THE_FEET = 2
FRAMES_TO_SMOOTH_THE_LIFT = 2.0
FRAMES_TO_SMOOTH_THE_POSES = 1.0
NAMES_OF_THE_FEET = ("LeftFoot", "RightFoot")


def body_of(robot: G1ThatFollowsAPerson) -> BodyOfTheRobot:
    """관절을 모두 0으로 두고 선 로봇에서 크기를 잰다."""
    places = robot.data.xpos
    left_foot, _ = robot.feet
    left_hip = robot.starts[0]
    lowest = SolesOfTheG1(robot).lowest_points(robot.data.qpos[None].copy())
    return BodyOfTheRobot(
        length_of_the_leg=float(robot.lengths[0] + robot.lengths[1]),
        half_width_of_the_hips=float(places[left_foot, 1]),
        height_of_the_ankle=float(places[left_foot, 2] - lowest[0, 0]),
        height_of_the_pelvis_above_the_hips=float(places[robot.pelvis, 2] - places[left_hip, 2]),
    )


def turns_of_the_parts(motion: MotionOfAPerson, footsteps: Footsteps) -> numpy.ndarray:
    """골반, 가슴, 두 발의 방향."""
    turns = []
    for part in PARTS:
        if part.name_of_the_person in NAMES_OF_THE_FEET:
            side = NAMES_OF_THE_FEET.index(part.name_of_the_person)
            turns.append(turns_of_the_foot(motion, side, footsteps.stands[:, side]))
        else:
            turns.append(motion.turn_of(part.name_of_the_person))
    return numpy.stack(turns, axis=1)


def poses_that_follow(
    robot: G1ThatFollowsAPerson, footsteps: Footsteps, directions: numpy.ndarray, turns: numpy.ndarray
) -> numpy.ndarray:
    """프레임마다 자세를 찾는다."""
    robot.stand_at(footsteps.pelvis[0], turns[0, 0])
    poses = []
    for frame in range(len(directions)):
        goals = GoalsOfAFrame(
            place_of_the_pelvis=footsteps.pelvis[frame],
            places_of_the_feet=footsteps.feet[frame],
            directions_of_the_limbs=directions[frame],
            turns_of_the_parts=turns[frame],
        )
        poses.append(robot.follow(goals))
    return numpy.array(poses)


def lifts_that_put_the_soles_on_the_ground(lowest: numpy.ndarray, stands: numpy.ndarray) -> numpy.ndarray:
    """디딘 발은 바닥에 닿게, 들린 발은 바닥에 잠기지 않게 올리는 높이."""
    lifts = numpy.zeros_like(lowest)
    frames = numpy.arange(len(lowest))
    for side in range(lowest.shape[1]):
        standing = stands[:, side]
        needed = -lowest[:, side]
        if standing.any():
            lifts[:, side] = numpy.interp(frames, frames[standing], needed[standing])
        lifts[:, side] = numpy.maximum(lifts[:, side], needed)
    return smoothed(lifts, FRAMES_TO_SMOOTH_THE_LIFT)


def lifted(footsteps: Footsteps, lifts: numpy.ndarray) -> Footsteps:
    """두 발의 목표와, 그 평균만큼 골반의 목표를 올린다."""
    feet = footsteps.feet.copy()
    pelvis = footsteps.pelvis.copy()
    feet[:, :, 2] += lifts
    pelvis[:, 2] += numpy.mean(lifts, axis=1)
    return replace(footsteps, feet=feet, pelvis=pelvis)


def without_trembling(poses: numpy.ndarray) -> numpy.ndarray:
    """앞뒤 프레임과 섞는다. 골반의 방향(쿼터니언)은 섞은 뒤 길이를 1로 맞춘다."""
    same_side = poses.copy()
    turns = same_side[:, NUMBER_OF_AXES:NUMBER_OF_VALUES_OF_THE_BASE]
    for frame in range(1, len(turns)):
        if numpy.dot(turns[frame - 1], turns[frame]) < 0.0:
            turns[frame] *= -1.0
    result = smoothed(same_side, FRAMES_TO_SMOOTH_THE_POSES)
    turns = result[:, NUMBER_OF_AXES:NUMBER_OF_VALUES_OF_THE_BASE]
    turns /= numpy.linalg.norm(turns, axis=1, keepdims=True)
    return result


def part_of(motion: MotionOfAPerson, first_second: float, last_second: float) -> MotionOfAPerson:
    """동작에서 쓸 구간만 남긴다."""
    first = round(first_second / motion.seconds_of_a_frame)
    last = len(motion.places)
    if last_second > 0.0:
        last = round(last_second / motion.seconds_of_a_frame)
    return replace(motion, places=motion.places[first:last], turns=motion.turns[first:last])


def save_the_poses(path: Path, poses: numpy.ndarray) -> None:
    """Playground의 csv_to_npz.py가 읽는 꼴(방향은 x, y, z, w의 차례)로 저장한다."""
    rows = poses.copy()
    rows[:, NUMBER_OF_AXES:NUMBER_OF_VALUES_OF_THE_BASE] = poses[:, [4, 5, 6, 3]]
    numpy.savetxt(path, rows, delimiter=",", fmt="%.6f")


def move_the_motion(robot: G1ThatFollowsAPerson, motion: MotionOfAPerson) -> tuple[numpy.ndarray, Footsteps]:
    """사람의 동작을 G1의 자세들로 바꾼다."""
    footsteps = footsteps_for(motion, body_of(robot))
    directions = directions_of(motion)
    turns = turns_of_the_parts(motion, footsteps)
    soles = SolesOfTheG1(robot)
    poses = poses_that_follow(robot, footsteps, directions, turns)
    for _ in range(TIMES_TO_LIFT_THE_FEET):
        lifts = lifts_that_put_the_soles_on_the_ground(soles.lowest_points(poses), footsteps.stands)
        footsteps = lifted(footsteps, lifts)
        poses = poses_that_follow(robot, footsteps, directions, turns)
    return without_trembling(poses), footsteps


def read_the_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="사람의 모션 캡처를 휴머노이드 G1의 동작으로 옮깁니다.")
    parser.add_argument("--motion", type=Path, required=True)
    parser.add_argument("--robot", type=Path, required=True)
    parser.add_argument("--output-folder", type=Path, required=True)
    parser.add_argument("--first-second", type=float, default=0.0)
    parser.add_argument("--last-second", type=float, default=0.0, help="0이면 끝까지")
    return parser.parse_args()


def main() -> None:
    arguments = read_the_arguments()
    robot = G1ThatFollowsAPerson(mujoco.MjModel.from_xml_path(str(arguments.robot)))
    motion = part_of(
        at_even_times(read_the_motion(arguments.motion), FRAMES_IN_A_SECOND),
        arguments.first_second,
        arguments.last_second,
    )
    poses, footsteps = move_the_motion(robot, motion)
    check = check_the_motion(robot, poses, footsteps, directions_of(motion), motion.seconds_of_a_frame)
    arguments.output_folder.mkdir(parents=True, exist_ok=True)
    name = arguments.motion.stem
    save_the_poses(arguments.output_folder / f"{name}.csv", poses)
    text = json.dumps(asdict(check), ensure_ascii=False, indent=2)
    (arguments.output_folder / f"{name}_check.json").write_text(text + "\n", encoding="utf-8")
    word = "못 미침"
    if check.passes:
        word = "통과"
    print(f"[옮김] {name}: {len(poses)}프레임, {check.seconds:.1f}초 | {word}")
    print(f"  디딘 발의 미끄러짐(가운데값) {check.slip_while_standing_in_centimeters_per_second:.1f}cm/s(기준 5 이하)")
    print(f"  바닥에 가장 깊이 잠긴 발바닥 {-check.deepest_sole_in_centimeters:.1f}cm(기준 2 이하)")
    print(f"  팔다리의 방향 차이(평균) {check.angle_between_the_limbs_in_degrees:.1f}도(기준 5 이하)")
    print(f"  가장 빠른 관절 {check.fastest_joint_in_radians_per_second:.1f}rad/s(기준 20 이하)")


if __name__ == "__main__":
    main()
