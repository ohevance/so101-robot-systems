"""학습의 에피소드를 '블록 바로 위', '쥔 상태', '든 상태'에서도 시작할 수 있게, 과제의 중간 상태들을 만든다.

항상 처음부터 시작하면, 블록을 쥐고 들고 옮겨 놓는 뒤쪽 단계를 우연히 겪는 일이 드물어서 학습이 느리다.
그래서 미리 정한 동작(블록 위로 가기, 내려가기, 집게 닫기, 들기, 상자 위로 가기, 집게 벌리기)을 역기구학으로 만들어
시뮬레이션에서 실행하고, 끝까지 성공한 에피소드에서 지나간 상태들을 모은다. 정책이 이 동작을 따라 하는 것은 아니다.
시작하는 상태로만 쓴다.

집게가 블록에서 10cm 안으로 들어온 시점부터 블록이 상자에 들어가기 전까지의 상태를 모은다. 쥔 뒤의 상태만 모으면
쥐기 바로 앞의 상태가 빠져서, 뒤쪽 단계를 다 학습하고도 처음부터 시작하면 한 번도 성공하지 못하는 경우가 생긴다
(시드 1, 880만 스텝에서 0%).
"""

import math

import numpy
from motors_of_the_so101 import TrainingMotors
from so101_hand_follower import SettingsOfTheHandFollower, So101HandFollower
from so101_pick_environments import (
    HIGHEST_ACTION,
    JAW_INDEX,
    LARGEST_CHANGES_OF_THE_TARGETS_IN_ONE_STEP,
    LOWEST_ACTION,
    NUMBER_OF_JOINTS,
    So101PickEnvironments,
    StartingStates,
)

HEIGHT_ABOVE_BLOCK_M = 0.09
GRASP_HEIGHT_M = 0.018
# 집게의 두 턱이 맞닿는 방향. -90도이면 손목 카메라의 고정대가 상자의 반대쪽을 향한다.
JAW_DIRECTION = -math.pi / 2
OPEN_JAW_ANGLE_RAD = 1.2
CLOSED_JAW_ANGLE_RAD = -0.17
CLOSING_STEP_COUNT = 25
OPENING_STEP_COUNT = 20
FINAL_STEP_COUNT = 15
# 미리 정한 동작은 최대 폭에 이 비율을 곱한 만큼씩 움직인다. 빠르면 블록이 미끄러진다.
MAX_CHANGE_FRACTION = 0.8
DESCENT_HEIGHTS_M = (0.09, 0.06, 0.04, GRASP_HEIGHT_M)
MAX_COUNTED_DISTANCE_M = 0.10
# 정육면체는 90도 회전시키면 같은 모양이다.
QUARTER_TURN_RAD = math.pi / 2


def compute_min_equivalent_cube_yaw(yaw_rad: float) -> float:
    """블록이 45도보다 많이 회전해 있으면, 겉모양이 같은 가장 작은 각도로 바꾼다.

    그러면 손목을 덜 회전시켜도 된다.
    """
    if abs(yaw_rad) <= QUARTER_TURN_RAD / 2:
        return yaw_rad
    return (yaw_rad + QUARTER_TURN_RAD / 2) % QUARTER_TURN_RAD - QUARTER_TURN_RAD / 2


def targets_over(
    follower: So101HandFollower, position: tuple[float, float, float], yaw: float, angles_before: numpy.ndarray
) -> numpy.ndarray:
    """손이 그 위치에 가고 집게의 턱이 블록의 면과 나란해지는 관절 목표 6개. 집게의 목표는 직전 값 그대로다."""
    answer = follower.angles_that_put_the_hand_on(numpy.asarray(position), angles_before)
    targets = angles_before.copy()
    targets[: len(answer.angles_of_the_four_joints)] = answer.angles_of_the_four_joints
    targets[4] = follower.roll_that_turns_the_jaws_to(JAW_DIRECTION + yaw, targets)
    return targets


def make_attempt_path(
    follower: So101HandFollower,
    position: numpy.ndarray,
    yaw: float,
    start_joint_positions: numpy.ndarray,
    position_above_box: numpy.ndarray,
) -> numpy.ndarray:
    """에피소드 하나에서 스텝마다 보낼 관절 목표들. start_joint_positions는 팔의 시작 자세다."""
    max_changes = MAX_CHANGE_FRACTION * numpy.asarray(LARGEST_CHANGES_OF_THE_TARGETS_IN_ONE_STEP)
    current_positions = numpy.asarray(start_joint_positions, dtype=numpy.float64)
    path = []

    def move_to(goal: numpy.ndarray) -> None:
        nonlocal current_positions
        steps = max(1, math.ceil(float(numpy.max(numpy.abs(goal - current_positions) / max_changes))))
        for step in range(1, steps + 1):
            path.append(current_positions + (goal - current_positions) * step / steps)
        current_positions = goal

    def wait(step_count: int) -> None:
        for _ in range(step_count):
            path.append(current_positions.copy())

    forward, left = position
    guess = numpy.array([0.0, 0.0, 0.6, 1.0, 0.0, OPEN_JAW_ANGLE_RAD])
    for height in DESCENT_HEIGHTS_M:
        guess = targets_over(follower, (forward, left, height), yaw, guess)
        move_to(guess)
    closed = current_positions.copy()
    closed[JAW_INDEX] = CLOSED_JAW_ANGLE_RAD
    move_to(closed)
    wait(CLOSING_STEP_COUNT)
    is_lifted = targets_over(follower, (forward, left, position_above_box[2]), yaw, current_positions.copy())
    move_to(is_lifted)
    move_to(targets_over(follower, tuple(position_above_box), 0.0, current_positions.copy()))
    opened = current_positions.copy()
    opened[JAW_INDEX] = OPEN_JAW_ANGLE_RAD
    move_to(opened)
    wait(OPENING_STEP_COUNT + FINAL_STEP_COUNT)
    return numpy.asarray(path)


def make_starting_states(
    attempt_count: int, seed: int, motors: TrainingMotors | None = None
) -> tuple[StartingStates, float]:
    """실제 책상을 측정하기 전의 배치에서, 미리 만든 동작을 여러 번 실행한다."""
    return collect_scripted_motion_states(So101PickEnvironments(attempt_count, seed, motors=motors))


def collect_scripted_motion_states(environments: So101PickEnvironments) -> tuple[StartingStates, float]:
    """미리 만든 동작을 환경마다 한 번씩 실행해서, 성공한 에피소드가 지나간 상태들과 성공한 비율을 돌려준다."""
    attempt_count = environments.environment_count
    positions, yaws = environments.sample_block_positions(attempt_count)
    environment_indices = numpy.arange(attempt_count)
    environments.place_blocks(environment_indices, positions, yaws)
    environments.seen = environments.read_sensors_without_moving()
    follower = So101HandFollower(environments.model, SettingsOfTheHandFollower())
    paths = []
    for index in range(attempt_count):
        yaw_rad = compute_min_equivalent_cube_yaw(float(yaws[index]))
        start_joint_positions = environments.joint_targets[index]
        paths.append(
            make_attempt_path(
                follower, positions[index], yaw_rad, start_joint_positions, environments.position_above_box
            )
        )
    max_path_length = max(len(path) for path in paths)
    max_target_changes = numpy.asarray(LARGEST_CHANGES_OF_THE_TARGETS_IN_ONE_STEP)

    states = numpy.zeros((max_path_length, *environments.states.shape))
    targets = numpy.zeros((max_path_length, attempt_count, NUMBER_OF_JOINTS))
    is_on_path = numpy.zeros((max_path_length, attempt_count), dtype=bool)
    was_near_block = numpy.zeros(attempt_count, dtype=bool)
    is_in_box = numpy.zeros(attempt_count, dtype=bool)
    for step in range(max_path_length):
        # 시간이 다 되어 에피소드가 끝나고 새로 시작하는 일이 없게 한다.
        environments.completed_steps[:] = 0
        requested_positions = numpy.stack([path[min(step, len(path) - 1)] for path in paths])
        actions = numpy.clip(
            (requested_positions - environments.joint_targets) / max_target_changes, LOWEST_ACTION, HIGHEST_ACTION
        )
        result = environments.step(actions)
        states[step] = environments.states
        targets[step] = environments.joint_targets
        observed = environments.seen
        distances = numpy.linalg.norm(observed.block_positions - observed.gripper_positions, axis=1)
        was_near_block = was_near_block | (distances < MAX_COUNTED_DISTANCE_M)
        is_on_path[step] = was_near_block & ~environments.are_blocks_between_walls(observed)
        is_in_box = result.is_in_box
    chosen = is_on_path & is_in_box[None, :]
    return StartingStates(states[chosen], targets[chosen]), float(numpy.mean(is_in_box))
