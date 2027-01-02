"""사람의 모션 캡처 파일(BVH)을 휴머노이드 G1의 동작으로 바꾼다.

  1. BVH 파일을 읽어서 1초에 50프레임으로 바꾼다.
  2. 사람의 발 위치를 로봇의 다리 길이에 맞춰 줄인다.
  3. 프레임마다 관절 각도를 찾는다(역기구학).
  4. 발바닥이 바닥을 뚫거나 바닥에서 뜬 만큼 발의 목표 높이를 고치고, 관절 각도를 다시 찾는다.
  5. 떨림을 줄이고, 바꾼 동작의 품질을 측정한다.

저장하는 파일은 두 가지다.
  <이름>.csv         1초에 50행. 골반의 위치 3개, 골반의 방향 4개(x, y, z, w), 관절 각도 29개.
                     MuJoCo Playground의 csv_to_npz.py가 읽는 형식이다.
  <이름>_check.json  측정한 값

실행: python retarget_motion_to_g1.py --motion <동작.bvh> --robot <g1_mjlab.xml> --output-directory <폴더>
      [--first-second 0] [--last-second 20]
"""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import mujoco
import numpy
from footstep_retargeting import (
    FRAME_RATE_HZ,
    Footsteps,
    RobotDimensions,
    compute_foot_rotations,
    compute_robot_footsteps,
    resample_motion,
    smooth_over_frames,
)
from g1_retargeting_solver import (
    AXIS_COUNT,
    BASE_POSE_SIZE,
    ORIENTATION_TARGETS,
    FrameTargets,
    G1RetargetingSolver,
    compute_limb_directions,
)
from motion_capture_file import HumanMotion, read_motion_file
from retargeted_motion_quality import G1SoleGeometry, measure_retargeted_motion

FOOT_LIFT_ROUNDS = 2
LIFT_SMOOTHING_WIDTH_FRAMES = 2.0
POSE_SMOOTHING_WIDTH_FRAMES = 1.0
HUMAN_FOOT_NAMES = ("LeftFoot", "RightFoot")


def measure_robot_dimensions(solver: G1RetargetingSolver) -> RobotDimensions:
    """관절 각도가 모두 0인 로봇에서 크기를 측정한다."""
    body_positions_m = solver.data.xpos
    left_foot_body_id, _ = solver.foot_body_ids
    left_hip_body_id = solver.limb_start_body_ids[0]
    sole_heights_m = G1SoleGeometry(solver).compute_min_heights_m(solver.data.qpos[None].copy())
    return RobotDimensions(
        leg_length_m=float(solver.limb_lengths_m[0] + solver.limb_lengths_m[1]),
        hip_half_width_m=float(body_positions_m[left_foot_body_id, 1]),
        ankle_height_m=float(body_positions_m[left_foot_body_id, 2] - sole_heights_m[0, 0]),
        pelvis_height_above_hips_m=float(
            body_positions_m[solver.pelvis_body_id, 2] - body_positions_m[left_hip_body_id, 2]
        ),
    )


def compute_target_body_rotations(motion: HumanMotion, footsteps: Footsteps) -> numpy.ndarray:
    """골반, 가슴, 두 발의 목표 방향을 계산한다."""
    rotations = []
    for orientation_target in ORIENTATION_TARGETS:
        if orientation_target.human_joint in HUMAN_FOOT_NAMES:
            side = HUMAN_FOOT_NAMES.index(orientation_target.human_joint)
            rotations.append(compute_foot_rotations(motion, side, footsteps.is_stance[:, side]))
        else:
            rotations.append(motion.get_rotation(orientation_target.human_joint))
    return numpy.stack(rotations, axis=1)


def solve_poses(
    solver: G1RetargetingSolver, footsteps: Footsteps, directions: numpy.ndarray, rotations: numpy.ndarray
) -> numpy.ndarray:
    """프레임마다 로봇의 자세를 찾는다."""
    solver.place_pelvis(footsteps.pelvis_positions_m[0], rotations[0, 0])
    poses = []
    for frame in range(len(directions)):
        targets = FrameTargets(
            pelvis_position_m=footsteps.pelvis_positions_m[frame],
            foot_positions_m=footsteps.foot_positions_m[frame],
            limb_directions=directions[frame],
            body_rotations=rotations[frame],
        )
        poses.append(solver.solve_frame(targets))
    return numpy.array(poses)


def compute_foot_lifts_m(sole_heights_m: numpy.ndarray, stance_flags: numpy.ndarray) -> numpy.ndarray:
    """발의 목표를 올릴 높이를 계산한다. 바닥을 딛고 있는 발은 바닥에 닿게 하고, 들고 있는 발은 바닥을 뚫지 않게
    한다."""
    lifts_m = numpy.zeros_like(sole_heights_m)
    frames = numpy.arange(len(sole_heights_m))
    for side in range(sole_heights_m.shape[1]):
        is_stance = stance_flags[:, side]
        needed_lifts_m = -sole_heights_m[:, side]
        if is_stance.any():
            lifts_m[:, side] = numpy.interp(frames, frames[is_stance], needed_lifts_m[is_stance])
        lifts_m[:, side] = numpy.maximum(lifts_m[:, side], needed_lifts_m)
    return smooth_over_frames(lifts_m, LIFT_SMOOTHING_WIDTH_FRAMES)


def lift_footsteps(footsteps: Footsteps, lifts_m: numpy.ndarray) -> Footsteps:
    """두 발의 목표를 올리고, 골반의 목표도 두 발의 평균만큼 올린다."""
    foot_positions_m = footsteps.foot_positions_m.copy()
    pelvis_positions_m = footsteps.pelvis_positions_m.copy()
    foot_positions_m[:, :, 2] += lifts_m
    pelvis_positions_m[:, 2] += numpy.mean(lifts_m, axis=1)
    return replace(footsteps, foot_positions_m=foot_positions_m, pelvis_positions_m=pelvis_positions_m)


def smooth_poses(poses: numpy.ndarray) -> numpy.ndarray:
    """앞뒤 프레임과 평균을 내서 떨림을 줄인다. 골반의 방향(쿼터니언)은 평균을 낸 뒤에 길이를 1로 맞춘다."""
    aligned_poses = poses.copy()
    quaternions = aligned_poses[:, AXIS_COUNT:BASE_POSE_SIZE]
    for frame in range(1, len(quaternions)):
        if numpy.dot(quaternions[frame - 1], quaternions[frame]) < 0.0:
            quaternions[frame] *= -1.0
    smoothed_poses = smooth_over_frames(aligned_poses, POSE_SMOOTHING_WIDTH_FRAMES)
    quaternions = smoothed_poses[:, AXIS_COUNT:BASE_POSE_SIZE]
    quaternions /= numpy.linalg.norm(quaternions, axis=1, keepdims=True)
    return smoothed_poses


def select_motion_interval(motion: HumanMotion, start_s: float, end_s: float) -> HumanMotion:
    """동작에서 쓸 구간만 남긴다."""
    first_frame = round(start_s / motion.frame_period_s)
    last_frame = len(motion.positions_m)
    if end_s > 0.0:
        last_frame = round(end_s / motion.frame_period_s)
    return replace(
        motion,
        positions_m=motion.positions_m[first_frame:last_frame],
        rotations=motion.rotations[first_frame:last_frame],
    )


def save_poses_as_csv(path: Path, poses: numpy.ndarray) -> None:
    """Playground의 csv_to_npz.py가 읽는 형식으로 저장한다. 방향은 x, y, z, w의 순서다."""
    rows = poses.copy()
    rows[:, AXIS_COUNT:BASE_POSE_SIZE] = poses[:, [4, 5, 6, 3]]
    numpy.savetxt(path, rows, delimiter=",", fmt="%.6f")


def retarget_motion(solver: G1RetargetingSolver, motion: HumanMotion) -> tuple[numpy.ndarray, Footsteps]:
    """사람의 동작을 G1의 자세들로 바꾼다."""
    footsteps = compute_robot_footsteps(motion, measure_robot_dimensions(solver))
    directions = compute_limb_directions(motion)
    rotations = compute_target_body_rotations(motion, footsteps)
    sole_geometry = G1SoleGeometry(solver)
    poses = solve_poses(solver, footsteps, directions, rotations)
    for _ in range(FOOT_LIFT_ROUNDS):
        lifts_m = compute_foot_lifts_m(sole_geometry.compute_min_heights_m(poses), footsteps.is_stance)
        footsteps = lift_footsteps(footsteps, lifts_m)
        poses = solve_poses(solver, footsteps, directions, rotations)
    return smooth_poses(poses), footsteps


def read_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="사람의 모션 캡처를 휴머노이드 G1의 동작으로 바꾼다.")
    parser.add_argument("--motion", type=Path, required=True)
    parser.add_argument("--robot", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--start-second", type=float, default=0.0)
    parser.add_argument("--end-second", type=float, default=0.0, help="0이면 동작의 끝까지")
    return parser.parse_args()


def main() -> None:
    arguments = read_arguments()
    solver = G1RetargetingSolver(mujoco.MjModel.from_xml_path(str(arguments.robot)))
    motion = select_motion_interval(
        resample_motion(read_motion_file(arguments.motion), FRAME_RATE_HZ),
        arguments.start_second,
        arguments.end_second,
    )
    poses, footsteps = retarget_motion(solver, motion)
    quality = measure_retargeted_motion(
        solver, poses, footsteps, compute_limb_directions(motion), motion.frame_period_s
    )
    arguments.output_directory.mkdir(parents=True, exist_ok=True)
    motion_name = arguments.motion.stem
    save_poses_as_csv(arguments.output_directory / f"{motion_name}.csv", poses)
    json_text = json.dumps(asdict(quality), ensure_ascii=False, indent=2)
    (arguments.output_directory / f"{motion_name}_check.json").write_text(json_text + "\n", encoding="utf-8")
    verdict = "기준에 못 미침"
    if quality.meets_criteria:
        verdict = "통과"
    print(f"[동작] {motion_name}: {len(poses)}프레임, {quality.duration_s:.1f}초 | {verdict}")
    print(f"  바닥을 딛고 있는 발이 미끄러진 속도(중앙값) {quality.stance_slip_cmps:.1f}cm/s(기준 5 이하)")
    print(f"  발바닥이 바닥 아래로 가장 깊이 내려간 깊이 {-quality.min_sole_height_cm:.1f}cm(기준 2 이하)")
    print(f"  사람과 로봇의 팔다리 방향의 차이(평균) {quality.limb_angle_error_deg:.1f}도(기준 5 이하)")
    print(f"  관절의 가장 빠른 속도 {quality.max_joint_speed_radps:.1f}rad/s(기준 20 이하)")


if __name__ == "__main__":
    main()
