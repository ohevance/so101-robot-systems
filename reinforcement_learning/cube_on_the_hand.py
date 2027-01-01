"""손으로 정육면체를 한 방향으로 계속 돌리는 과제(시뮬레이션). 여러 벌을 CPU의 스레드로 함께 돌린다.

과제의 규칙은 MuJoCo Playground가 공개한 LEAP 손의 과제(LeapCubeRotateZAxis)와 같다.
- 보상: 한 스텝 동안 정육면체가 위에서 볼 때 돌아간 각도(rad). 떨어뜨리면 벌을 받고 거기서 끝난다.
- 한 번은 25초, 1초에 20번 정한다. 관절의 각도에는 ±0.05rad의 잡음을 섞는다. 공개된 과제의 정책은 정육면체가 어디
  있는지 받지 않는다. 여기서는 받지 않는 정책과, 카메라로 본 만큼 받는 정책을 모두 배울 수 있다.
- 마찰, 무게, 모터의 값을 벌마다 바꾼다. 범위도 공개된 것과 같다.
손마다 다른 것(모델, 처음 자세, 정육면체의 크기)은 hand_of_the_task.py에 모았다.

보상에서 고친 것이 하나 있다. 공개된 과제는 스텝의 끝에 읽은 도는 빠르기를 보상으로 쓴다. 이 보상은 속일 수 있다. 모터의
힘이 센 ALLEX의 손은 정육면체를 빠르게 흔들어, 읽는 순간에만 한쪽으로 돌게 했다. 읽은 빠르기로는 25초에 2.2바퀴였지만
실제로는 0.1바퀴였다. 그래서 스텝의 앞과 뒤의 자세를 견주어 실제로 돌아간 각도를 센다.

정책이 받는 것 하나를 더했다. 박자(1초에 한 바퀴 도는 바늘의 가로와 세로)다. 손가락을 떼었다 짚는 일은 되풀이되는
움직임이다. 정육면체를 얹었을 때 가장 많이 밀리는 관절이 LEAP 손은 0.007rad, ALLEX의 손은 0.001rad뿐이다. 관절 각도의
잡음(±0.05rad)에 묻혀, 각도만으로는 지금이 떼었을 때인지 짚었을 때인지 알기 어렵다. 걷기를 배울 때 발의 박자를 주는
것과 같다. 로봇이 스스로 내는 값이라 실제 손에서도 언제나 안다.
"""

import copy
import os
from dataclasses import dataclass

import mujoco
import numpy
from hand_of_the_task import FRICTION_OF_THE_TIPS, NAME_OF_THE_CUBE, HandOfTheTask
from mujoco import rollout

SECONDS_OF_ONE_STEP = 0.05
STEPS_OF_AN_EPISODE = 500
STEPS_OF_A_BEAT = 20
NUMBER_OF_VALUES_OF_THE_BEAT = 2
# 행동 1이 처음 자세에서 옮기는 목표의 각도(rad).
LARGEST_CHANGE_OF_THE_POSE = 0.6
# 떨어뜨리면 받는 벌. 1초에 이만큼 거꾸로 돌린 것과 같다(rad/s).
PENALTY_OF_A_DROP = 100.0
NOISE_OF_THE_ANGLES = 0.05
# 카메라로 본 정육면체의 자리(m)와 기울기(rad)에 섞는 잡음.
NOISE_OF_THE_SEEN_PLACE = 0.005
NOISE_OF_THE_SEEN_DIRECTION = 0.05
NUMBER_OF_VALUES_OF_THE_SEEN_CUBE = 7
NUMBER_OF_QUARTER_TURNS = 4
SMALLEST_SIZE_OF_A_TURN = 1e-12
SPREAD_OF_THE_FIRST_POSE = 0.1
LARGEST_ERROR_OF_THE_PLACE = 0.01
# 1초에 한 바퀴보다 빠른 것은 세지 않는다. 힘이 센 손은 정육면체를 튕겨 1초에 세 바퀴 넘게 돌릴 수 있다. 그대로 세면,
# 떨어뜨리는 벌의 대부분을 떨어뜨리기 바로 앞의 빠른 회전으로 갚는다.
LARGEST_TURN_THAT_COUNTS = 2 * numpy.pi * SECONDS_OF_ONE_STEP

# 값이 다른 손의 수. 벌마다 하나씩 두면 메모리를 많이 쓴다(ALLEX의 손은 모델 하나가 7MB). 여러 벌이 나눠 쓴다.
NUMBER_OF_DIFFERENT_HANDS = 64


@dataclass(frozen=True)
class RewardOfTheTask:
    """보상을 세는 법. 기본값이 이 저장소가 쓰는 것이다. 하나씩 바꿔 가며 배워 보면 무엇이 얼마나 도왔는지 안다."""

    # 참이면 스텝의 앞과 뒤의 자세를 견주어 실제로 돌아간 각도를 센다. 거짓이면 공개된 과제처럼 스텝의 끝에 읽은 도는
    # 빠르기를 센다.
    counts_the_angle_really_turned: bool = True
    # 단위는 rad/s다. 0이면 떨어뜨려도 벌이 없고, 거기서 끝나기만 한다.
    penalty_of_a_drop: float = PENALTY_OF_A_DROP


REWARD_OF_THIS_REPOSITORY = RewardOfTheTask()


@dataclass(frozen=True)
class WhatHappenedInAStep:
    """한 스텝에서 벌마다 일어난 일."""

    rewards: numpy.ndarray
    was_dropped: numpy.ndarray
    time_is_up: numpy.ndarray
    turned: numpy.ndarray


def random_turns(random_numbers: numpy.random.Generator, number: int) -> numpy.ndarray:
    """어느 방향도 고르게 나오는 회전(쿼터니언)."""
    quaternions = random_numbers.normal(size=(number, 4))
    return quaternions / numpy.linalg.norm(quaternions, axis=1, keepdims=True)


def rotations_of(quaternions: numpy.ndarray) -> numpy.ndarray:
    """쿼터니언마다의 회전 행렬. 세로줄 셋이 정육면체의 세 축의 방향이다."""
    real, first, second, third = quaternions.T
    return numpy.stack(
        [
            numpy.stack(
                [
                    1.0 - 2.0 * (second**2 + third**2),
                    2.0 * (first * second - third * real),
                    2.0 * (first * third + second * real),
                ],
                axis=1,
            ),
            numpy.stack(
                [
                    2.0 * (first * second + third * real),
                    1.0 - 2.0 * (first**2 + third**2),
                    2.0 * (second * third - first * real),
                ],
                axis=1,
            ),
            numpy.stack(
                [
                    2.0 * (first * third - second * real),
                    2.0 * (second * third + first * real),
                    1.0 - 2.0 * (first**2 + second**2),
                ],
                axis=1,
            ),
        ],
        axis=1,
    )


def turned_seen_from_above(before: numpy.ndarray, after: numpy.ndarray) -> numpy.ndarray:
    """두 자세(쿼터니언) 사이에 세운 축을 돌아간 각도(rad). 앞의 자세에서 뒤의 자세로 가는 가장 짧은 회전에서 잰다."""
    real_before, axis_before = before[:, 0], before[:, 1:]
    real_after, axis_after = after[:, 0], after[:, 1:]
    real = real_after * real_before + numpy.sum(axis_after * axis_before, axis=1)
    axis = real_before[:, None] * axis_after - real_after[:, None] * axis_before - numpy.cross(axis_after, axis_before)
    axis *= numpy.where(real < 0.0, -1.0, 1.0)[:, None]
    size = numpy.linalg.norm(axis, axis=1)
    angle = 2.0 * numpy.arctan2(size, numpy.abs(real))
    return angle * axis[:, 2] / numpy.maximum(size, SMALLEST_SIZE_OF_A_TURN)


def directions_a_camera_can_tell(quaternions: numpy.ndarray, noise: numpy.ndarray) -> numpy.ndarray:
    """면이 모두 같은 정육면체를 보고 알 수 있는 방향: 위를 보는 면이 얼마나 기울었는가(2)와, 위에서 볼 때 모서리가
    어디를 보는가(2). 90도 돌리면 똑같아 보이므로, 모서리의 각도는 네 배 해서 바늘의 가로와 세로로 적는다.
    noise는 정육면체마다 세 개(rad)다."""
    axes = rotations_of(quaternions)
    trial = numpy.arange(len(axes))
    axis_up = numpy.argmax(numpy.abs(axes[:, 2, :]), axis=1)
    way_up = axes[trial, :, axis_up] * numpy.sign(axes[trial, 2, axis_up])[:, None]
    side = axes[trial, :, (axis_up + 1) % 3]
    angle_of_the_side = numpy.arctan2(side[:, 1], side[:, 0]) + noise[:, 2]
    needle = NUMBER_OF_QUARTER_TURNS * angle_of_the_side
    return numpy.stack(
        [way_up[:, 0] + noise[:, 0], way_up[:, 1] + noise[:, 1], numpy.cos(needle), numpy.sin(needle)], axis=1
    )


class HandsWithDifferentValues:
    """마찰, 무게, 모터의 값이 저마다 다른 손 여럿. 범위는 LEAP 손의 과제에 공개된 것과 같다."""

    def __init__(self, hand: HandOfTheTask, model: mujoco.MjModel, random_numbers: numpy.random.Generator) -> None:
        self.model = model
        self.random_numbers = random_numbers
        self.number_of_joints = hand.number_of_joints
        self.tips = list(hand.tips)
        self.cube = model.body(NAME_OF_THE_CUBE).id
        self.links = [body for body in range(1, model.nbody) if body != self.cube]
        self.width = 1.0
        self.scratch = mujoco.MjData(model)

    def around(self, middle: float, lowest: float, highest: float, number: int | None = None) -> numpy.ndarray:
        """가운데 값에서 벗어난 값. 폭이 1이면 lowest와 highest 사이 어디나 나오고, 0이면 언제나 가운데 값이다."""
        return middle + self.width * (self.random_numbers.uniform(lowest, highest, number) - middle)

    def another_hand(self) -> mujoco.MjModel:
        """움직임을 늦추는 힘이 LEAP 손의 모델에는 관절에, ALLEX의 모델에는 모터(kv)에 있다. 둘 다 바꾼다.

        무게를 바꾸면 거기서 나오는 상수도 다시 셈해야 한다(mj_setConst). 셈하지 않으면 접촉의 세기가 옛 무게를 따라,
        정육면체의 무게를 20%만 바꿔도 계산이 흩어져 가만히 있던 것이 튕겨 나간다.
        """
        hand = copy.copy(self.model)
        number_of_joints = self.number_of_joints
        joints = slice(0, number_of_joints)
        hand.geom_friction[self.tips, 0] = self.around(FRICTION_OF_THE_TIPS, 0.5, 1.0)
        times_of_the_cube = self.around(1.0, 0.8, 1.2)
        hand.body_mass[self.cube] *= times_of_the_cube
        hand.body_inertia[self.cube] *= times_of_the_cube
        hand.body_ipos[self.cube] += self.around(0.0, -0.005, 0.005, 3)
        hand.body_mass[self.links] *= self.around(1.0, 0.9, 1.1, len(self.links))
        hand.qpos0[joints] += self.around(0.0, -0.05, 0.05, number_of_joints)
        hand.dof_frictionloss[joints] *= self.around(1.0, 0.5, 2.0, number_of_joints)
        hand.dof_armature[joints] *= self.around(1.0, 1.0, 1.05, number_of_joints)
        hand.dof_damping[joints] *= self.around(1.0, 0.8, 1.2, number_of_joints)
        times_of_the_stiffness = self.around(1.0, 0.8, 1.2, hand.nu)
        hand.actuator_gainprm[:, 0] *= times_of_the_stiffness
        hand.actuator_biasprm[:, 1] *= times_of_the_stiffness
        hand.actuator_biasprm[:, 2] *= self.around(1.0, 0.8, 1.2, hand.nu)
        mujoco.mj_setConst(hand, self.scratch)
        return hand


class CubesOnTheHands:
    """같은 과제 여러 벌. 끝난 벌은 부르는 쪽에서 start_again으로 다시 시작시킨다."""

    def __init__(
        self,
        hand: HandOfTheTask,
        number: int,
        seed: int,
        *,
        width_of_the_values: float = 1.0,
        number_of_threads: int | None = None,
        reward: RewardOfTheTask = REWARD_OF_THIS_REPOSITORY,
    ) -> None:
        self.reward = reward
        self.hand = hand
        self.number = number
        self.home = numpy.array(hand.home)
        self.random_numbers = numpy.random.default_rng(seed)
        self.model = copy.copy(hand.model)
        self.model.opt.timestep = hand.seconds_of_a_physics_step
        self.physics_steps_of_one_step = round(SECONDS_OF_ONE_STEP / hand.seconds_of_a_physics_step)
        self.lowest_targets, self.highest_targets = self.model.actuator_ctrlrange.T.copy()
        self.values = HandsWithDifferentValues(hand, self.model, self.random_numbers)
        self.models: list[mujoco.MjModel] = []
        self.change_the_values(width_of_the_values)
        if number_of_threads is None:
            number_of_threads = len(os.sched_getaffinity(0))
        self.scratch_of_the_threads = [mujoco.MjData(self.model) for _ in range(number_of_threads)]

        # 상태의 배열은 [시간, qpos, qvel, ...]의 순서다.
        first_position = 1
        first_velocity = first_position + self.model.nq
        self.columns_of_the_motors = first_position + self.model.jnt_qposadr[self.model.actuator_trnid[:, 0]]
        self.columns_of_the_positions = slice(first_position, first_position + self.model.nq)
        self.columns_of_the_speeds = slice(first_velocity, first_velocity + hand.number_of_joints)
        self.first_column_of_the_cube = first_position + hand.number_of_joints
        size_of_the_state = mujoco.mj_stateSize(self.model, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        self.start_of_the_cube = numpy.array(hand.start_of_the_cube)
        self.states = numpy.zeros((number, size_of_the_state))
        self.last_actions = numpy.zeros((number, hand.number_of_motors))
        self.sensors = numpy.zeros((number, self.model.nsensordata))
        self.steps_done = numpy.zeros(number, dtype=numpy.int64)
        self.step_of_the_beat = numpy.zeros(number, dtype=numpy.int64)
        self.turns = numpy.zeros(number)
        self.start_again(numpy.arange(number))

    def change_the_values(self, width: float) -> None:
        """값이 다른 손들을 새로 뽑는다. 벌마다 그 가운데 하나를 쓴다. 폭이 0이면 모두 모델 그대로다."""
        self.values.width = width
        if width == 0.0:
            self.models = [self.model] * self.number
            return
        hands = [self.values.another_hand() for _ in range(min(NUMBER_OF_DIFFERENT_HANDS, self.number))]
        self.models = [hands[index % len(hands)] for index in range(self.number)]

    def start_again(self, indices: numpy.ndarray) -> None:
        """그 벌들을 처음으로 돌린다. 손의 자세는 조금씩 다르고, 정육면체는 아무 방향으로나 손 위에서 떨어진다."""
        number = len(indices)
        spread = SPREAD_OF_THE_FIRST_POSE * self.random_numbers.normal(size=(number, self.hand.number_of_motors))
        poses = numpy.clip(self.home + spread, self.lowest_targets, self.highest_targets)
        error = self.random_numbers.uniform(-LARGEST_ERROR_OF_THE_PLACE, LARGEST_ERROR_OF_THE_PLACE, (number, 3))
        states = numpy.zeros((number, self.states.shape[1]))
        states[:, self.columns_of_the_positions] = self.model.qpos0
        states[:, self.columns_of_the_motors] = poses
        first = self.first_column_of_the_cube
        states[:, first : first + 3] = self.start_of_the_cube + error
        states[:, first + 3 : first + 7] = random_turns(self.random_numbers, number)
        self.states[indices] = states
        self.last_actions[indices] = 0.0
        self.steps_done[indices] = 0
        self.step_of_the_beat[indices] = self.random_numbers.integers(0, STEPS_OF_A_BEAT, number)
        self.turns[indices] = 0.0

    def values_of(self, name: str) -> numpy.ndarray:
        sensor = self.model.sensor(name)
        first = int(sensor.adr[0])
        return self.sensors[:, first : first + int(sensor.dim[0])]

    def step(self, actions: numpy.ndarray) -> WhatHappenedInAStep:
        """행동(-1~1)은 처음 자세에서 얼마나 떨어진 곳을 목표로 삼을지다."""
        actions = numpy.clip(actions, -1.0, 1.0)
        targets = self.home + LARGEST_CHANGE_OF_THE_POSE * actions
        targets = numpy.clip(targets, self.lowest_targets, self.highest_targets)
        states, sensors = rollout.rollout(
            self.models,
            self.scratch_of_the_threads,
            self.states,
            numpy.repeat(targets[:, None], self.physics_steps_of_one_step, axis=1),
            persistent_pool=True,
        )
        first = self.first_column_of_the_cube
        turned = turned_seen_from_above(self.states[:, first + 3 : first + 7], states[:, -1, first + 3 : first + 7])
        # 물리의 계산이 흩어지면(손가락 사이에 끼여 튕겨 나갈 때) MuJoCo가 그 벌을 처음으로 되돌린다. 시계도 0이 된다.
        went_wrong = states[:, -1, 0] < self.states[:, 0]
        self.states = states[:, -1].copy()
        self.sensors = sensors[:, -1].copy()
        self.last_actions = actions
        self.steps_done += 1
        self.step_of_the_beat = (self.step_of_the_beat + 1) % STEPS_OF_A_BEAT
        turned = numpy.where(went_wrong, 0.0, turned)
        was_dropped = went_wrong | (self.states[:, first + 2] < self.hand.height_of_a_dropped_cube)
        self.turns += turned / (2 * numpy.pi)
        return WhatHappenedInAStep(
            rewards=self.turning_that_counts(turned)
            - self.reward.penalty_of_a_drop * SECONDS_OF_ONE_STEP * was_dropped,
            was_dropped=was_dropped,
            time_is_up=self.steps_done >= STEPS_OF_AN_EPISODE,
            turned=self.turns.copy(),
        )

    def turning_that_counts(self, turned: numpy.ndarray) -> numpy.ndarray:
        """보상으로 셀 회전(rad). turned는 이 스텝에 실제로 돌아간 각도다."""
        counted = turned
        if not self.reward.counts_the_angle_really_turned:
            counted = self.values_of("cube_angvel")[:, 2] * SECONDS_OF_ONE_STEP
        return numpy.clip(counted, -LARGEST_TURN_THAT_COUNTS, LARGEST_TURN_THAT_COUNTS)

    def what_the_policy_knows(self) -> numpy.ndarray:
        """정책이 받는 것: 잡음이 섞인 관절 각도, 바로 앞의 행동, 박자. 실제 손에서도 모두 안다.

        끝의 일곱은 카메라로 본 정육면체다. 보지 않고 배우는 정책에는 이것을 떼고 준다.
        """
        angles = self.states[:, self.columns_of_the_motors]
        noise = self.random_numbers.uniform(-NOISE_OF_THE_ANGLES, NOISE_OF_THE_ANGLES, angles.shape)
        needle = 2 * numpy.pi * self.step_of_the_beat[:, None] / STEPS_OF_A_BEAT
        beat = [numpy.sin(needle), numpy.cos(needle)]
        return numpy.concatenate([angles + noise, self.last_actions, *beat, self.seen_cube()], axis=1)

    def seen_cube(self) -> numpy.ndarray:
        """카메라로 본 정육면체: 처음 자리에서 얼마나 옮겨 갔는가(3), 어느 쪽을 보는가(4)."""
        first = self.first_column_of_the_cube
        shift = self.random_numbers.uniform(-NOISE_OF_THE_SEEN_PLACE, NOISE_OF_THE_SEEN_PLACE, (self.number, 3))
        turn = self.random_numbers.uniform(-NOISE_OF_THE_SEEN_DIRECTION, NOISE_OF_THE_SEEN_DIRECTION, (self.number, 3))
        places = self.states[:, first : first + 3] - self.start_of_the_cube + shift
        return numpy.concatenate(
            [places, directions_a_camera_can_tell(self.states[:, first + 3 : first + 7], turn)], axis=1
        )

    def what_only_the_simulation_knows(self) -> numpy.ndarray:
        """학습할 때 가치를 셈하는 신경망만 받는 것: 잡음 없는 관절, 정육면체의 자리와 방향과 빠르기, 손끝의 자리."""
        first = self.first_column_of_the_cube
        cube = self.states[:, first : first + 7].copy()
        cube[:, :3] -= self.start_of_the_cube
        tips = [self.values_of(name) - self.start_of_the_cube for name in self.hand.sensors_of_the_tips]
        return numpy.concatenate(
            [
                self.states[:, self.columns_of_the_motors],
                self.states[:, self.columns_of_the_speeds],
                cube,
                self.values_of("cube_linvel"),
                self.values_of("cube_angvel"),
                *tips,
            ],
            axis=1,
        )
