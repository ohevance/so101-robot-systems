"""시범을 따라가도록 학습한 정책이 기준 동작을 얼마나 잘 따라가는지 평가하고, 명령을 그대로 재생한 것과 비교한다.

기준 동작마다 처음부터 끝까지 따라가게 한다. 측정하는 값은 셋이다.
- 팔의 관절 다섯 개의 각도가 기준 동작과 다른 정도(도)
- 블록을 기준으로 한 손의 위치가 기준 동작과 떨어진 거리(cm)
- 블록이 상자 안에 1초 동안 연속으로 있었는지

모터 값은 두 가지 조건으로 평가한다. 하나는 기준 동작을 만들 때 쓴 모터 값 그대로다.
다른 하나는 관절마다, 값마다 0.67배에서 1.5배 사이에서 무작위로 고른
모터 값이다. 명령을 그대로 재생하면 모터 값이 달라진 만큼 기준 동작에서 벗어나지만,
정책은 벗어난 것을 관측해서 바로잡을 수 있다.

    python evaluate_demonstration_tracking.py --scene <장면 json> --motors <모터 json> \
        --tracking-policies <정책 폴더> \
        --output <결과 폴더>
"""

import argparse
import csv
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy
from demonstration_replay import compute_actions_toward
from demonstration_selection import TrainingDemonstration, collect_successful_demonstrations
from demonstration_tracking_environment import (
    DemonstrationTrackingEnvironment,
    ReferenceMotions,
    build_reference_motions,
    pad_with_last_value,
)
from evaluate_policies_on_real_table import find_seeds
from motors_of_the_so101 import MotorsOfTheTraining, MotorValues, load_the_motors
from normalized_policy import NormalizedPolicy, load_policy
from real_table_environment import RealTable, build_real_table, load_scene
from so101_table_environment import CONTROL_STEPS_THE_BLOCK_MUST_STAY_IN_THE_BOX
from train_tracking_policy_with_ppo import TRACKING_POLICY_FILE_NAME

RESULT_CSV_NAME = "following_of_the_demonstrations.csv"
REPLAY_NAME = "replay"
TRACKING_POLICY_NAME = "follower"
NOMINAL_MOTORS_NAME = "same"
RANDOMIZED_MOTORS_NAME = "shaken"
RANDOMIZED_MOTOR_SPREAD = 1.5
MAX_DELAY_PHYSICS_STEPS = 8
RANDOMIZED_MOTOR_SAMPLE_COUNT = 5
RANDOMIZED_MOTOR_SEED = 7
CENTIMETERS_PER_METER = 100.0
PERCENT = 100.0

# 환경을 받아 명령(action)을 돌려주는 함수. 둘째 인자는 기준 동작의 스텝 번호다.
ActionSource = Callable[[DemonstrationTrackingEnvironment, int], numpy.ndarray]


@dataclass(frozen=True)
class TrackingResultRow:
    method: str
    seed: int
    motors: str
    episodes: int
    joint_error_deg: float
    hand_error_cm: float
    success_rate: float


def track_to_end(
    environment: DemonstrationTrackingEnvironment, action_source: ActionSource
) -> tuple[float, float, float]:
    """모든 환경이 기준 동작을 하나씩 맡아 처음부터 끝까지 따라간다.

    관절 각도의 차이(도), 손 위치의 차이(cm), 블록을 상자에 넣은 비율을 돌려준다.
    """
    references = environment.references
    environment_count = environment.environment_count
    all_ids = numpy.arange(environment_count)
    reference_indices = all_ids % len(references.length_steps)
    environment.reset_to_reference_states(all_ids, reference_indices, numpy.zeros(environment_count, dtype=numpy.int64))
    environment.pick_environment.seen = environment.pick_environment.sensors_without_moving()
    length_steps = references.length_steps[reference_indices]
    joint_errors_rad = []
    hand_errors_m = []
    consecutive_steps = numpy.zeros(environment_count, dtype=numpy.int64)
    has_succeeded = numpy.zeros(environment_count, dtype=bool)
    for step in range(int(length_steps.max()) - 1):
        result = environment.step(action_source(environment, step))
        is_within_reference = step < length_steps - 1
        joint_errors_rad.append(result.joint_errors_rad[is_within_reference])
        hand_errors_m.append(result.hand_errors_m[is_within_reference])
        consecutive_steps = numpy.where(result.is_in_box & is_within_reference, consecutive_steps + 1, 0)
        has_succeeded |= consecutive_steps >= CONTROL_STEPS_THE_BLOCK_MUST_STAY_IN_THE_BOX
    all_joint_errors_rad = numpy.concatenate(joint_errors_rad)
    all_hand_errors_m = numpy.concatenate(hand_errors_m)
    return (
        float(numpy.rad2deg(all_joint_errors_rad.mean())),
        float(all_hand_errors_m.mean()) * CENTIMETERS_PER_METER,
        float(has_succeeded.mean()),
    )


def make_replay_actions(demonstrations: list[TrainingDemonstration], environment_count: int) -> ActionSource:
    """기준 동작을 만든 사람의 명령을 그대로 재생한다."""
    max_length_steps = max(len(demonstration.desired_targets) for demonstration in demonstrations)
    targets = numpy.stack(
        [pad_with_last_value(max_length_steps, demonstration.desired_targets) for demonstration in demonstrations]
    )
    demonstration_indices = numpy.arange(environment_count) % len(demonstrations)

    def replay_actions(environment: DemonstrationTrackingEnvironment, step: int) -> numpy.ndarray:
        return compute_actions_toward(
            targets[demonstration_indices, step], environment.pick_environment.targets_of_the_joints
        )

    return replay_actions


def make_policy_actions(policy: NormalizedPolicy) -> ActionSource:
    def select_policy_actions(environment: DemonstrationTrackingEnvironment, step: int) -> numpy.ndarray:
        del step
        return policy.select_deterministic_actions(environment.observations())

    return select_policy_actions


def make_tracking_environment(
    real_table: RealTable, references: ReferenceMotions, motors: MotorsOfTheTraining, sample_count: int
) -> DemonstrationTrackingEnvironment:
    """모터 값을 무작위로 고르는 시드가 같으므로, 비교하는 방법들은 모두 같은 모터 값에서 평가된다."""
    environment_count = len(references.length_steps) * sample_count
    return DemonstrationTrackingEnvironment(environment_count, RANDOMIZED_MOTOR_SEED, real_table, references, motors)


def build_motor_conditions(nominal_motors: MotorValues) -> dict[str, tuple[MotorsOfTheTraining, int]]:
    return {
        NOMINAL_MOTORS_NAME: (MotorsOfTheTraining(nominal_motors), 1),
        RANDOMIZED_MOTORS_NAME: (
            MotorsOfTheTraining(nominal_motors, RANDOMIZED_MOTOR_SPREAD, MAX_DELAY_PHYSICS_STEPS),
            RANDOMIZED_MOTOR_SAMPLE_COUNT,
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="시범을 따라가도록 학습한 정책과, 명령을 그대로 재생한 것을 비교한다.")
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--motors", type=Path, required=True)
    parser.add_argument("--tracking-policies", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)

    nominal_motors = load_the_motors(arguments.motors)
    scene = load_scene(arguments.scene)
    real_table = build_real_table(scene, nominal_motors)
    demonstrations = collect_successful_demonstrations(scene, nominal_motors)
    references = build_reference_motions(demonstrations)
    methods: list[tuple[str, int, NormalizedPolicy | None]] = [(REPLAY_NAME, 0, None)]
    for seed in find_seeds(arguments.tracking_policies, TRACKING_POLICY_FILE_NAME):
        policy, _ = load_policy(arguments.tracking_policies / f"seed_{seed}" / TRACKING_POLICY_FILE_NAME)
        methods.append((TRACKING_POLICY_NAME, seed, policy))
    result_rows = []
    for motors_name, (motors, sample_count) in build_motor_conditions(nominal_motors).items():
        for method, seed, policy in methods:
            environment = make_tracking_environment(real_table, references, motors, sample_count)
            if policy is None:
                action_source = make_replay_actions(demonstrations, environment.environment_count)
            else:
                action_source = make_policy_actions(policy)
            joint_error_deg, hand_error_cm, success_rate = track_to_end(environment, action_source)
            result_rows.append(
                TrackingResultRow(
                    method=method,
                    seed=seed,
                    motors=motors_name,
                    episodes=environment.environment_count,
                    joint_error_deg=round(joint_error_deg, 3),
                    hand_error_cm=round(hand_error_cm, 3),
                    success_rate=round(success_rate, 4),
                )
            )
            print(
                f"  모터 {motors_name} | {method} 시드 {seed}: 관절 각도의 차이 {joint_error_deg:.2f}도, "
                f"손 위치의 차이 {hand_error_cm:.2f}cm, "
                f"상자에 넣은 비율 {success_rate * PERCENT:.1f}%(에피소드 {environment.environment_count}개)",
                flush=True,
            )
    with (arguments.output / RESULT_CSV_NAME).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(TrackingResultRow.__dataclass_fields__), lineterminator="\n")
        writer.writeheader()
        for row in result_rows:
            writer.writerow(asdict(row))
    print(f"[시범 따라가기 평가] 저장: {arguments.output / RESULT_CSV_NAME}")


if __name__ == "__main__":
    main()
