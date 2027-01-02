"""ALLEX의 손이 정육면체를 받쳐 드는 자세를 시뮬레이션에서 탐색한다. allex_hand.py의 HOLDING_POSE를 이렇게 찾았다.

사람이 직접 정하기 어렵다. 손을 기울이는 각도 2개, 정육면체를 놓는 위치 2개, 관절 각도 15개가 함께 맞아야 한다. 하나만
벗어나도 정육면체가 미끄러져 떨어지거나, 떨어지지 않아도 손가락으로 돌릴 수 없다.

방법: 자세를 무작위로 새로 만들거나, 지금까지 점수가 높은 자세 10개 가운데 하나를 조금 바꾼다. 정해 둔 시간 동안
반복하고, 점수가 가장 높은 자세를 남긴다. 점수는 세 번의 시험으로 매긴다. 앞의 시험에서 기준에 못 미치면 다음 시험은
하지 않는다.
  1. 손가락끼리 서로 누르는 자세는 버린다.
  2. 가만히 있는 손에 정육면체를 무작위 방향으로 떨어뜨리고 4초 동안 확인한다. 떨어뜨리지 않고 버틴 시간의 비율을
     점수에 더한다. 에피소드의 10%보다 많이 떨어뜨리면 여기서 끝낸다.
  3. 손가락을 조금 흔들면서 8초 동안 확인한다. 버틴 시간의 비율을 점수에 더한다. 80% 이상 버텨야 다음 시험을 한다.
  4. 손가락을 크게 흔들면서 10초 동안 확인한다. 버틴 시간의 비율과, 2초 동안 정육면체가 돈 바퀴 수의 4배를 점수에
     더한다. 크게 흔들 때 정육면체가 많이 도는 자세는, 손가락의 힘이 정육면체에 잘 전달되는 자세다.

실행: python search_cube_holding_pose.py --output <찾은 자세들의 파일> [--minutes 10] [--seed 1]
"""

import argparse
import json
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import mujoco
import numpy
from allex_hand import FINGER_NAMES, CubeHoldingPose, load_allex_hand
from cube_rotation_environment import CONTROL_PERIOD_S, ParallelCubeRotationEnvironment
from hand_options import ALLEX_MODEL_PATH
from rotation_hand import RotationHand

MOTORS_PER_FINGER = 3
# 새 자세를 만들 때, 손을 기울이는 각도(rad)와 정육면체의 위치(m)는 이 범위에서 고르게 고르고, 관절 각도는
# 정규분포에서 고른다.
MAX_TILT_TOWARD_FINGERS_RAD = 0.5
MAX_TILT_TOWARD_THUMB_RAD = 0.7
CUBE_POSITION_RANGE_M = ((0.085, -0.025), (0.135, 0.025))
THUMB_ANGLE_MEANS_RAD = (-1.0, 0.6, 0.6)
THUMB_ANGLE_DEVIATIONS_RAD = (0.3, 0.25, 0.25)
FINGER_ANGLE_MEANS_RAD = (0.0, 0.8, 0.8)
# 네 손가락에 똑같이 더하는 변화의 표준편차, 그리고 손가락마다 따로 더하는 변화의 표준편차.
SHARED_FINGER_DEVIATIONS_RAD = (0.0, 0.2, 0.25)
SINGLE_FINGER_DEVIATIONS_RAD = (0.06, 0.06, 0.12)
# 손가락을 옆으로 이보다 많이 벌리지 않는다(rad). 많이 벌리면 손가락 사이로 정육면체가 빠진다.
MAX_FINGER_ABDUCTION_RAD = 0.2
# 점수가 높은 자세를 조금 바꿀 때의 변화량(표준편차).
TILT_PERTURBATION_RAD = 0.07
CUBE_POSITION_PERTURBATION_M = 0.006
ANGLE_PERTURBATION_RAD = 0.1
NEW_SAMPLE_PROBABILITY = 0.3
PERTURBED_POSE_COUNT = 10
KEPT_POSE_COUNT = 30

STEPS_PER_SHAKE = 10
ROTATION_WINDOW_STEPS = 40
SETTLING_STEPS = 20
MAX_STILL_DROP_RATE = 0.1
MIN_LIGHT_SHAKE_HOLDING_FRACTION = 0.8
REVOLUTION_WEIGHT = 4.0
MAX_SCORED_REVOLUTIONS = 0.5
PROGRESS_INTERVAL_S = 60.0
FAR_CUBE_POSITION_M = (0.0, 0.0, 5.0)


@dataclass(frozen=True)
class HoldingTest:
    """손가락을 흔들면서 정육면체를 떨어뜨리는지 확인하는 시험. amplitude는 명령의 최댓값에 대한 비율이다."""

    amplitude: float
    duration_s: float
    episode_count: int


STILL_TEST = HoldingTest(amplitude=0.0, duration_s=4.0, episode_count=16)
LIGHT_SHAKE_TEST = HoldingTest(amplitude=0.4, duration_s=8.0, episode_count=16)
STRONG_SHAKE_TEST = HoldingTest(amplitude=0.8, duration_s=10.0, episode_count=32)


@dataclass(frozen=True)
class HoldingResult:
    holding_fraction: float
    drop_rate: float
    # 2초 동안 정육면체가 돈 바퀴 수의 절댓값의 평균.
    revolutions_in_two_seconds: float


@dataclass(frozen=True)
class ScoredPose:
    score: float
    pose: CubeHoldingPose


class HoldingPoseSearch:
    def __init__(self, allex_model_path: Path, seed: int, thread_count: int | None) -> None:
        self.allex_model_path = allex_model_path
        self.thread_count = thread_count
        self.random_generator = numpy.random.default_rng(seed)
        self.min_angles_rad, self.max_angles_rad = load_allex_hand(allex_model_path).model.actuator_ctrlrange.T.copy()
        self.best_poses: list[ScoredPose] = []
        self.tried_pose_count = 0

    def propose_pose(self) -> CubeHoldingPose:
        if len(self.best_poses) < PERTURBED_POSE_COUNT or self.random_generator.random() < NEW_SAMPLE_PROBABILITY:
            return self.clip_to_ranges(self.sample_new_pose())
        base_pose = self.best_poses[int(self.random_generator.integers(PERTURBED_POSE_COUNT))].pose
        return self.clip_to_ranges(self.perturb_pose(base_pose))

    def sample_new_pose(self) -> CubeHoldingPose:
        thumb_angles_rad = self.random_generator.normal(THUMB_ANGLE_MEANS_RAD, THUMB_ANGLE_DEVIATIONS_RAD)
        shared_means_rad = self.random_generator.normal(FINGER_ANGLE_MEANS_RAD, SHARED_FINGER_DEVIATIONS_RAD)
        finger_angles_rad = self.random_generator.normal(
            shared_means_rad, SINGLE_FINGER_DEVIATIONS_RAD, (len(FINGER_NAMES) - 1, MOTORS_PER_FINGER)
        )
        return CubeHoldingPose(
            tilt_toward_fingers_rad=float(self.random_generator.uniform(0.0, MAX_TILT_TOWARD_FINGERS_RAD)),
            tilt_toward_thumb_rad=float(self.random_generator.uniform(0.0, MAX_TILT_TOWARD_THUMB_RAD)),
            cube_position_m=tuple(self.random_generator.uniform(*CUBE_POSITION_RANGE_M).tolist()),
            joint_angles_rad=(*thumb_angles_rad, *finger_angles_rad.ravel()),
        )

    def perturb_pose(self, pose: CubeHoldingPose) -> CubeHoldingPose:
        finger_tilt_change_rad, thumb_tilt_change_rad = self.random_generator.normal(0.0, TILT_PERTURBATION_RAD, 2)
        cube_position_m = self.random_generator.normal(pose.cube_position_m, CUBE_POSITION_PERTURBATION_M)
        return CubeHoldingPose(
            tilt_toward_fingers_rad=float(pose.tilt_toward_fingers_rad + finger_tilt_change_rad),
            tilt_toward_thumb_rad=float(pose.tilt_toward_thumb_rad + thumb_tilt_change_rad),
            cube_position_m=tuple(cube_position_m.tolist()),
            joint_angles_rad=tuple(self.random_generator.normal(pose.joint_angles_rad, ANGLE_PERTURBATION_RAD)),
        )

    def clip_to_ranges(self, pose: CubeHoldingPose) -> CubeHoldingPose:
        joint_angles_rad = numpy.clip(pose.joint_angles_rad, self.min_angles_rad, self.max_angles_rad)
        abduction_indices = slice(MOTORS_PER_FINGER, None, MOTORS_PER_FINGER)
        joint_angles_rad[abduction_indices] = numpy.clip(
            joint_angles_rad[abduction_indices], -MAX_FINGER_ABDUCTION_RAD, MAX_FINGER_ABDUCTION_RAD
        )
        return replace(pose, joint_angles_rad=tuple(joint_angles_rad.tolist()))

    def try_next_pose(self) -> None:
        pose = self.propose_pose()
        self.tried_pose_count += 1
        hand = load_allex_hand(self.allex_model_path, pose=pose)
        if is_hand_self_colliding(hand):
            return
        self.best_poses.append(ScoredPose(self.compute_score(hand), pose))
        self.best_poses.sort(key=get_score, reverse=True)
        del self.best_poses[KEPT_POSE_COUNT:]

    def compute_score(self, hand: RotationHand) -> float:
        still_result = self.run_holding_test(hand, STILL_TEST)
        if still_result.drop_rate > MAX_STILL_DROP_RATE:
            return still_result.holding_fraction
        light_shake = self.run_holding_test(hand, LIGHT_SHAKE_TEST)
        score = 1.0 + light_shake.holding_fraction
        if light_shake.holding_fraction < MIN_LIGHT_SHAKE_HOLDING_FRACTION:
            return score
        strong_shake = self.run_holding_test(hand, STRONG_SHAKE_TEST)
        revolutions = min(strong_shake.revolutions_in_two_seconds, MAX_SCORED_REVOLUTIONS)
        return score + 1.0 + strong_shake.holding_fraction + REVOLUTION_WEIGHT * revolutions

    def run_holding_test(self, hand: RotationHand, holding_test: HoldingTest) -> HoldingResult:
        """자세마다 같은 시작 상태에서, 같은 방법으로 흔들어서 시험한다."""
        environment = ParallelCubeRotationEnvironment(
            hand, holding_test.episode_count, seed=1, randomization_scale=0.0, thread_count=self.thread_count
        )
        shake_generator = numpy.random.default_rng(1)
        step_count = round(holding_test.duration_s / CONTROL_PERIOD_S)
        is_holding = numpy.ones(holding_test.episode_count, dtype=bool)
        held_steps = numpy.zeros(holding_test.episode_count)
        revolutions = numpy.full((step_count, holding_test.episode_count), numpy.nan)
        actions = numpy.zeros((holding_test.episode_count, hand.motor_count))
        for step in range(step_count):
            if step % STEPS_PER_SHAKE == 0:
                actions = holding_test.amplitude * shake_generator.uniform(-1.0, 1.0, actions.shape)
            step_result = environment.step(actions)
            is_holding &= ~step_result.is_dropped
            held_steps += is_holding
            revolutions[step, is_holding] = step_result.revolutions[is_holding]
        settled_revolutions = revolutions[SETTLING_STEPS:]
        window_revolutions = numpy.abs(
            settled_revolutions[ROTATION_WINDOW_STEPS:] - settled_revolutions[:-ROTATION_WINDOW_STEPS]
        )
        window_revolutions = window_revolutions[numpy.isfinite(window_revolutions)]
        return HoldingResult(
            holding_fraction=float(held_steps.mean() / step_count),
            drop_rate=float(1.0 - is_holding.mean()),
            revolutions_in_two_seconds=float(window_revolutions.sum() / max(len(window_revolutions), 1)),
        )


def get_score(scored_pose: ScoredPose) -> float:
    return scored_pose.score


def is_hand_self_colliding(hand: RotationHand) -> bool:
    """정육면체를 멀리 치운 처음 자세에서 접촉이 있는지 확인한다. 끝마디의 각도는 앞마디에 맞춰 계산한다."""
    model = hand.model
    data = mujoco.MjData(model)
    data.qpos[model.jnt_qposadr[model.actuator_trnid[:, 0]]] = hand.home_targets_rad
    for coupling_index in range(model.neq):
        follower = model.jnt_qposadr[model.eq_obj1id[coupling_index]]
        leader = model.jnt_qposadr[model.eq_obj2id[coupling_index]]
        data.qpos[follower] = numpy.polynomial.polynomial.polyval(data.qpos[leader], model.eq_data[coupling_index, :5])
    data.qpos[hand.joint_count : hand.joint_count + 3] = FAR_CUBE_POSITION_M
    mujoco.mj_forward(model, data)
    return data.ncon > 0


def format_numbers(numbers: Sequence[float]) -> str:
    return " ".join(f"{number:.2f}" for number in numbers)


def main() -> None:
    parser = argparse.ArgumentParser(description="ALLEX의 손이 정육면체를 받쳐 드는 자세를 탐색한다.")
    parser.add_argument("--model", type=Path, default=ALLEX_MODEL_PATH, help="ALLEX.xml")
    parser.add_argument("--output", type=Path, required=True, help="찾은 자세들을 저장할 파일(json)")
    parser.add_argument("--minutes", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--threads", type=int, default=None, help="물리를 계산할 CPU 스레드의 수")
    arguments = parser.parse_args()
    search = HoldingPoseSearch(arguments.model, arguments.seed, arguments.threads)
    start_time_s = time.monotonic()
    next_progress_time_s = PROGRESS_INTERVAL_S
    while time.monotonic() - start_time_s < arguments.minutes * 60.0:
        search.try_next_pose()
        if search.best_poses and time.monotonic() - start_time_s > next_progress_time_s:
            next_progress_time_s += PROGRESS_INTERVAL_S
            print(
                f"  {time.monotonic() - start_time_s:5.0f}초 | 시험한 자세 {search.tried_pose_count}개 | "
                f"가장 높은 점수 {search.best_poses[0].score:.2f}",
                flush=True,
            )
    found_poses = [asdict(scored_pose) for scored_pose in search.best_poses]
    arguments.output.write_text(json.dumps(found_poses, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    best_pose = search.best_poses[0]
    print(
        f"[자세] 점수 {best_pose.score:.2f}. 손가락 쪽으로 {best_pose.pose.tilt_toward_fingers_rad:.2f}rad, "
        f"엄지 쪽으로 {best_pose.pose.tilt_toward_thumb_rad:.2f}rad 기울임. 정육면체의 위치 "
        f"{format_numbers(best_pose.pose.cube_position_m)}m"
    )
    print(f"[자세] 관절 각도(rad): {format_numbers(best_pose.pose.joint_angles_rad)}")
    print(f"[자세] 저장: {arguments.output}")


if __name__ == "__main__":
    main()
