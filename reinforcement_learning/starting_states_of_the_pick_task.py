"""학습의 에피소드를 '블록 바로 위', '쥔 상태', '든 상태'에서도 시작하게, 과제의 중간 상태들을 만든다.

처음부터만 시작하면, 블록을 쥐고 들고 옮겨 놓는 뒤의 단계를 우연히 겪는 일이 드물어 배우는 것이 느리다.
그래서 정해 둔 동작(블록 위로, 내려가기, 오므리기, 들기, 상자 위로, 벌리기)을 역기구학으로 만들어 시뮬레이션에서 돌리고,
끝까지 성공한 시도에서 지나간 상태들을 모아 둔다. 정책은 이 동작을 흉내 내지 않는다. 시작하는 자리로만 쓴다.

모으는 것은 집게가 블록에 10cm 안으로 들어온 때부터 블록이 상자에 들어가기 전까지의 상태다. 쥔 뒤의 상태만 모으면
쥐기 바로 앞이 비어, 뒤의 단계를 다 배우고도 처음부터는 한 번도 성공하지 못하는 학습이 나온다
(시드 1, 880만 스텝에서 0%).
"""

import math

import numpy
from motors_of_the_so101 import MotorsOfTheTraining
from so101_hand_follower import SettingsOfTheHandFollower, So101HandFollower
from so101_pick_environments import (
    HIGHEST_ACTION,
    INDEX_OF_THE_JAW,
    LARGEST_CHANGES_OF_THE_TARGETS_IN_ONE_STEP,
    LOWEST_ACTION,
    NUMBER_OF_JOINTS,
    So101PickEnvironments,
    StartingStates,
)

HEIGHT_ABOVE_THE_BLOCK = 0.09
HEIGHT_TO_GRASP = 0.018
# 턱이 맞물리는 방향. -90도면 손목 카메라의 받침이 상자의 반대쪽을 향한다.
DIRECTION_OF_THE_JAWS = -math.pi / 2
ANGLE_OF_THE_OPEN_JAW = 1.2
ANGLE_OF_THE_CLOSED_JAW = -0.17
STEPS_TO_CLOSE = 25
STEPS_TO_OPEN = 20
STEPS_AT_THE_END = 15
# 정해 둔 동작은 가장 빠른 폭의 이만큼으로 움직인다. 빠르면 블록이 미끄러진다.
SHARE_OF_THE_LARGEST_CHANGE = 0.8
HEIGHTS_ON_THE_WAY_DOWN = (0.09, 0.06, 0.04, HEIGHT_TO_GRASP)
DISTANCE_FROM_WHICH_THE_STATES_COUNT = 0.10
# 정육면체는 90도 회전시키면 같은 모양이다.
QUARTER_TURN_RAD = math.pi / 2


def compute_smallest_equivalent_cube_yaw(yaw_rad: float) -> float:
    """블록이 45도보다 많이 회전해 있으면, 같은 모양이 되는 가장 작은 각도로 바꾼다.

    그러면 손목을 덜 회전시켜도 된다.
    """
    if abs(yaw_rad) <= QUARTER_TURN_RAD / 2:
        return yaw_rad
    return (yaw_rad + QUARTER_TURN_RAD / 2) % QUARTER_TURN_RAD - QUARTER_TURN_RAD / 2


def targets_over(
    follower: So101HandFollower, place: tuple[float, float, float], turn: float, angles_before: numpy.ndarray
) -> numpy.ndarray:
    """손이 그 자리에 가고 턱이 블록의 면과 나란해지는 관절 목표 여섯 개. 집게는 앞의 값 그대로다."""
    answer = follower.angles_that_put_the_hand_on(numpy.asarray(place), angles_before)
    targets = angles_before.copy()
    targets[: len(answer.angles_of_the_four_joints)] = answer.angles_of_the_four_joints
    targets[4] = follower.roll_that_turns_the_jaws_to(DIRECTION_OF_THE_JAWS + turn, targets)
    return targets


def path_of_one_attempt(
    follower: So101HandFollower,
    place: numpy.ndarray,
    turn: float,
    start_joint_positions: numpy.ndarray,
    position_above_box: numpy.ndarray,
) -> numpy.ndarray:
    """한 번의 시도에서 스텝마다 보낼 관절 목표들. start_joint_positions는 팔의 시작 자세다."""
    largest_changes = SHARE_OF_THE_LARGEST_CHANGE * numpy.asarray(LARGEST_CHANGES_OF_THE_TARGETS_IN_ONE_STEP)
    now = numpy.asarray(start_joint_positions, dtype=numpy.float64)
    path = []

    def go_to(goal: numpy.ndarray) -> None:
        nonlocal now
        steps = max(1, math.ceil(float(numpy.max(numpy.abs(goal - now) / largest_changes))))
        for step in range(1, steps + 1):
            path.append(now + (goal - now) * step / steps)
        now = goal

    def wait(number_of_steps: int) -> None:
        for _ in range(number_of_steps):
            path.append(now.copy())

    forward, left = place
    guess = numpy.array([0.0, 0.0, 0.6, 1.0, 0.0, ANGLE_OF_THE_OPEN_JAW])
    for height in HEIGHTS_ON_THE_WAY_DOWN:
        guess = targets_over(follower, (forward, left, height), turn, guess)
        go_to(guess)
    closed = now.copy()
    closed[INDEX_OF_THE_JAW] = ANGLE_OF_THE_CLOSED_JAW
    go_to(closed)
    wait(STEPS_TO_CLOSE)
    lifted = targets_over(follower, (forward, left, position_above_box[2]), turn, now.copy())
    go_to(lifted)
    go_to(targets_over(follower, tuple(position_above_box), 0.0, now.copy()))
    opened = now.copy()
    opened[INDEX_OF_THE_JAW] = ANGLE_OF_THE_OPEN_JAW
    go_to(opened)
    wait(STEPS_TO_OPEN + STEPS_AT_THE_END)
    return numpy.asarray(path)


def make_the_starting_states(
    number_of_attempts: int, seed: int, motors: MotorsOfTheTraining | None = None
) -> tuple[StartingStates, float]:
    """실제 책상을 측정하기 전의 배치에서, 미리 만든 동작을 여러 번 실행한다."""
    return collect_scripted_motion_states(So101PickEnvironments(number_of_attempts, seed, motors=motors))


def collect_scripted_motion_states(environments: So101PickEnvironments) -> tuple[StartingStates, float]:
    """미리 만든 동작을 환경마다 한 번씩 실행해서, 성공한 시도가 지나간 상태들과 성공한 비율을 돌려준다."""
    number_of_attempts = environments.number_of_environments
    places, turns = environments.random_places_of_the_block(number_of_attempts)
    everything = numpy.arange(number_of_attempts)
    environments.put_the_blocks(everything, places, turns)
    environments.seen = environments.sensors_without_moving()
    follower = So101HandFollower(environments.model, SettingsOfTheHandFollower())
    paths = []
    for index in range(number_of_attempts):
        yaw_rad = compute_smallest_equivalent_cube_yaw(float(turns[index]))
        start_joint_positions = environments.targets_of_the_joints[index]
        paths.append(
            path_of_one_attempt(
                follower, places[index], yaw_rad, start_joint_positions, environments.position_above_box
            )
        )
    longest = max(len(path) for path in paths)
    changes = numpy.asarray(LARGEST_CHANGES_OF_THE_TARGETS_IN_ONE_STEP)

    states = numpy.zeros((longest, *environments.states.shape))
    targets = numpy.zeros((longest, number_of_attempts, NUMBER_OF_JOINTS))
    is_on_the_way = numpy.zeros((longest, number_of_attempts), dtype=bool)
    was_near = numpy.zeros(number_of_attempts, dtype=bool)
    is_in_the_box = numpy.zeros(number_of_attempts, dtype=bool)
    for step in range(longest):
        # 에피소드가 시간으로 끝나 새로 시작하지 않게 한다.
        environments.steps_done[:] = 0
        wanted = numpy.stack([path[min(step, len(path) - 1)] for path in paths])
        actions = numpy.clip((wanted - environments.targets_of_the_joints) / changes, LOWEST_ACTION, HIGHEST_ACTION)
        result = environments.step(actions)
        states[step] = environments.states
        targets[step] = environments.targets_of_the_joints
        seen = environments.seen
        distances = numpy.linalg.norm(seen.places_of_the_block - seen.places_of_the_gripper, axis=1)
        was_near = was_near | (distances < DISTANCE_FROM_WHICH_THE_STATES_COUNT)
        is_on_the_way[step] = was_near & ~environments.blocks_between_the_walls(seen)
        is_in_the_box = result.is_in_the_box
    chosen = is_on_the_way & is_in_the_box[None, :]
    return StartingStates(states[chosen], targets[chosen]), float(numpy.mean(is_in_the_box))
