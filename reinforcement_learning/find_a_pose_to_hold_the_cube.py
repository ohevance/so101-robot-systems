"""ALLEX의 손이 정육면체를 받쳐 드는 자세를 시뮬레이션에서 찾는다. hand_of_allex.py의 POSE가 이렇게 나왔다.

사람이 손으로 정하기 어렵다. 손을 기울이는 각도 둘, 정육면체를 놓는 자리 둘, 관절 열다섯 개가 함께 맞아야 한다. 하나만
어긋나도 정육면체가 미끄러져 떨어지거나, 받치고는 있어도 손가락이 돌리지 못한다.

어떻게: 자세를 아무렇게나 뽑거나, 지금까지 나은 열 개 가운데 하나를 조금 고친다. 정해 둔 시간 동안 되풀이하고, 점수가
가장 큰 것을 남긴다. 점수는 세 번에 나누어 매긴다. 앞에서 떨어지면 뒤는 보지 않는다.
  1. 손가락끼리 서로 누르는 자세는 버린다.
  2. 가만히 있는 손에 정육면체를 아무 방향으로나 떨어뜨리고 4초를 본다. 버틴 시간의 몫을 더한다. 10%보다 많이 놓치면
     여기서 끝난다.
  3. 손가락을 조금 흔들며 8초를 본다. 버틴 시간의 몫을 더한다. 80% 넘게 버텨야 다음으로 간다.
  4. 손가락을 크게 흔들며 10초를 본다. 버틴 시간의 몫과, 2초 동안 정육면체가 돈 양의 네 배를 더한다. 크게 흔들 때 많이
     도는 자세는 손가락의 힘이 정육면체에 잘 전해지는 자세다.

실행: python find_a_pose_to_hold_the_cube.py --output <찾은 자세들의 파일> [--minutes 10] [--seed 1]
"""

import argparse
import json
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import mujoco
import numpy
from cube_on_the_hand import SECONDS_OF_ONE_STEP, CubesOnTheHands
from hand_of_allex import FINGERS, PoseToHoldTheCube, hand_of_allex
from hand_of_the_task import HandOfTheTask
from hands_to_choose import FILE_OF_ALLEX

MOTORS_OF_A_FINGER = 3
# 처음 뽑을 때: 손을 기울이는 각도(rad)와 정육면체의 자리(m)는 이 사이에서 고르게, 관절은 가운데와 흩어짐에서 뽑는다.
LARGEST_TILT_TOWARD_THE_FINGERS = 0.5
LARGEST_TILT_TOWARD_THE_THUMB = 0.7
NEAREST_AND_FARTHEST_PLACES = ((0.085, -0.025), (0.135, 0.025))
MIDDLE_OF_THE_THUMB = (-1.0, 0.6, 0.6)
SPREAD_OF_THE_THUMB = (0.3, 0.25, 0.25)
MIDDLE_OF_A_FINGER = (0.0, 0.8, 0.8)
# 네 손가락이 함께 다른 만큼, 그리고 손가락마다 따로 다른 만큼.
SPREAD_OF_ALL_FINGERS = (0.0, 0.2, 0.25)
SPREAD_OF_ONE_FINGER = (0.06, 0.06, 0.12)
# 손가락을 옆으로 이보다 많이 벌리지 않는다(rad). 벌리면 그 사이로 정육면체가 빠진다.
LARGEST_SPREAD_OF_THE_FINGERS = 0.2
# 나은 것을 고칠 때의 크기.
CHANGE_OF_THE_TILT = 0.07
CHANGE_OF_THE_PLACE = 0.006
CHANGE_OF_THE_ANGLES = 0.1
SHARE_OF_NEW_DRAWS = 0.3
NUMBER_TO_START_FROM = 10
NUMBER_TO_KEEP = 30

STEPS_A_SHAKE_IS_HELD = 10
STEPS_OF_TWO_SECONDS = 40
STEPS_FOR_THE_CUBE_TO_SETTLE = 20
LARGEST_SHARE_OF_DROPS_WHEN_STILL = 0.1
LEAST_SHARE_OF_THE_TIME_WHEN_SHAKEN_A_LITTLE = 0.8
WEIGHT_OF_THE_TURNS = 4.0
MOST_TURNS_THAT_COUNT = 0.5
SECONDS_BETWEEN_THE_LINES = 60.0
FAR_AWAY = (0.0, 0.0, 5.0)


@dataclass(frozen=True)
class Trial:
    """손가락을 흔들어 보는 일 하나. size는 행동의 가장 큰 값에 대한 몫이다."""

    size: float
    seconds: float
    number: int


STILL = Trial(size=0.0, seconds=4.0, number=16)
SHAKEN_A_LITTLE = Trial(size=0.4, seconds=8.0, number=16)
SHAKEN_A_LOT = Trial(size=0.8, seconds=10.0, number=32)


@dataclass(frozen=True)
class WhatTheHandHeld:
    share_of_the_time: float
    share_of_drops: float
    # 2초 동안 돈 바퀴 수의 크기(방향은 보지 않는다)의 평균.
    turns_in_two_seconds: float


@dataclass(frozen=True)
class FoundPose:
    score: float
    pose: PoseToHoldTheCube


class SearchOfAPose:
    def __init__(self, file_of_allex: Path, seed: int, number_of_threads: int | None) -> None:
        self.file_of_allex = file_of_allex
        self.number_of_threads = number_of_threads
        self.random_numbers = numpy.random.default_rng(seed)
        self.lowest, self.highest = hand_of_allex(file_of_allex).model.actuator_ctrlrange.T.copy()
        self.best: list[FoundPose] = []
        self.number_tried = 0

    def another_pose(self) -> PoseToHoldTheCube:
        if len(self.best) < NUMBER_TO_START_FROM or self.random_numbers.random() < SHARE_OF_NEW_DRAWS:
            return self.within_the_ranges(self.drawn_anew())
        start = self.best[int(self.random_numbers.integers(NUMBER_TO_START_FROM))].pose
        return self.within_the_ranges(self.changed_a_little(start))

    def drawn_anew(self) -> PoseToHoldTheCube:
        thumb = self.random_numbers.normal(MIDDLE_OF_THE_THUMB, SPREAD_OF_THE_THUMB)
        middle = self.random_numbers.normal(MIDDLE_OF_A_FINGER, SPREAD_OF_ALL_FINGERS)
        fingers = self.random_numbers.normal(middle, SPREAD_OF_ONE_FINGER, (len(FINGERS) - 1, MOTORS_OF_A_FINGER))
        return PoseToHoldTheCube(
            toward_the_fingers=float(self.random_numbers.uniform(0.0, LARGEST_TILT_TOWARD_THE_FINGERS)),
            toward_the_thumb=float(self.random_numbers.uniform(0.0, LARGEST_TILT_TOWARD_THE_THUMB)),
            place_of_the_cube=tuple(self.random_numbers.uniform(*NEAREST_AND_FARTHEST_PLACES).tolist()),
            angles=(*thumb, *fingers.ravel()),
        )

    def changed_a_little(self, pose: PoseToHoldTheCube) -> PoseToHoldTheCube:
        tilt_of_the_fingers, tilt_of_the_thumb = self.random_numbers.normal(0.0, CHANGE_OF_THE_TILT, 2)
        place = self.random_numbers.normal(pose.place_of_the_cube, CHANGE_OF_THE_PLACE)
        return PoseToHoldTheCube(
            toward_the_fingers=float(pose.toward_the_fingers + tilt_of_the_fingers),
            toward_the_thumb=float(pose.toward_the_thumb + tilt_of_the_thumb),
            place_of_the_cube=tuple(place.tolist()),
            angles=tuple(self.random_numbers.normal(pose.angles, CHANGE_OF_THE_ANGLES)),
        )

    def within_the_ranges(self, pose: PoseToHoldTheCube) -> PoseToHoldTheCube:
        angles = numpy.clip(pose.angles, self.lowest, self.highest)
        sideways = slice(MOTORS_OF_A_FINGER, None, MOTORS_OF_A_FINGER)
        angles[sideways] = numpy.clip(angles[sideways], -LARGEST_SPREAD_OF_THE_FINGERS, LARGEST_SPREAD_OF_THE_FINGERS)
        return replace(pose, angles=tuple(angles.tolist()))

    def try_a_pose(self) -> None:
        pose = self.another_pose()
        self.number_tried += 1
        hand = hand_of_allex(self.file_of_allex, pose=pose)
        if fingers_press_on_each_other(hand):
            return
        self.best.append(FoundPose(self.score_of(hand), pose))
        self.best.sort(key=score_of_the_found, reverse=True)
        del self.best[NUMBER_TO_KEEP:]

    def score_of(self, hand: HandOfTheTask) -> float:
        still = self.hold_the_cube(hand, STILL)
        if still.share_of_drops > LARGEST_SHARE_OF_DROPS_WHEN_STILL:
            return still.share_of_the_time
        a_little = self.hold_the_cube(hand, SHAKEN_A_LITTLE)
        score = 1.0 + a_little.share_of_the_time
        if a_little.share_of_the_time < LEAST_SHARE_OF_THE_TIME_WHEN_SHAKEN_A_LITTLE:
            return score
        a_lot = self.hold_the_cube(hand, SHAKEN_A_LOT)
        turns = min(a_lot.turns_in_two_seconds, MOST_TURNS_THAT_COUNT)
        return score + 1.0 + a_lot.share_of_the_time + WEIGHT_OF_THE_TURNS * turns

    def hold_the_cube(self, hand: HandOfTheTask, trial: Trial) -> WhatTheHandHeld:
        """모든 자세를 같은 시작, 같은 흔들기로 본다."""
        environments = CubesOnTheHands(
            hand, trial.number, seed=1, width_of_the_values=0.0, number_of_threads=self.number_of_threads
        )
        shakes = numpy.random.default_rng(1)
        number_of_steps = round(trial.seconds / SECONDS_OF_ONE_STEP)
        still_holding = numpy.ones(trial.number, dtype=bool)
        steps_held = numpy.zeros(trial.number)
        turns = numpy.full((number_of_steps, trial.number), numpy.nan)
        actions = numpy.zeros((trial.number, hand.number_of_motors))
        for step in range(number_of_steps):
            if step % STEPS_A_SHAKE_IS_HELD == 0:
                actions = trial.size * shakes.uniform(-1.0, 1.0, actions.shape)
            happened = environments.step(actions)
            still_holding &= ~happened.was_dropped
            steps_held += still_holding
            turns[step, still_holding] = happened.turned[still_holding]
        settled = turns[STEPS_FOR_THE_CUBE_TO_SETTLE:]
        moved = numpy.abs(settled[STEPS_OF_TWO_SECONDS:] - settled[:-STEPS_OF_TWO_SECONDS])
        moved = moved[numpy.isfinite(moved)]
        return WhatTheHandHeld(
            share_of_the_time=float(steps_held.mean() / number_of_steps),
            share_of_drops=float(1.0 - still_holding.mean()),
            turns_in_two_seconds=float(moved.sum() / max(len(moved), 1)),
        )


def score_of_the_found(found: FoundPose) -> float:
    return found.score


def fingers_press_on_each_other(hand: HandOfTheTask) -> bool:
    """정육면체를 멀리 치우고, 처음 자세에서 닿은 곳이 있는지 본다. 끝마디는 앞마디를 따라 굽힌다."""
    model = hand.model
    data = mujoco.MjData(model)
    data.qpos[model.jnt_qposadr[model.actuator_trnid[:, 0]]] = hand.home
    for coupling in range(model.neq):
        follower = model.jnt_qposadr[model.eq_obj1id[coupling]]
        leader = model.jnt_qposadr[model.eq_obj2id[coupling]]
        data.qpos[follower] = numpy.polynomial.polynomial.polyval(data.qpos[leader], model.eq_data[coupling, :5])
    data.qpos[hand.number_of_joints : hand.number_of_joints + 3] = FAR_AWAY
    mujoco.mj_forward(model, data)
    return data.ncon > 0


def words_of_the_angles(angles: Sequence[float]) -> str:
    return " ".join(f"{angle:.2f}" for angle in angles)


def main() -> None:
    parser = argparse.ArgumentParser(description="ALLEX의 손이 정육면체를 받쳐 드는 자세를 찾는다.")
    parser.add_argument("--model", type=Path, default=FILE_OF_ALLEX, help="ALLEX.xml")
    parser.add_argument("--output", type=Path, required=True, help="찾은 자세들을 적을 파일(json)")
    parser.add_argument("--minutes", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--threads", type=int, default=None, help="물리를 셈할 CPU 스레드의 수")
    arguments = parser.parse_args()
    search = SearchOfAPose(arguments.model, arguments.seed, arguments.threads)
    start = time.monotonic()
    seconds_of_the_next_line = SECONDS_BETWEEN_THE_LINES
    while time.monotonic() - start < arguments.minutes * 60.0:
        search.try_a_pose()
        if search.best and time.monotonic() - start > seconds_of_the_next_line:
            seconds_of_the_next_line += SECONDS_BETWEEN_THE_LINES
            print(
                f"  {time.monotonic() - start:5.0f}초 | 해 본 자세 {search.number_tried}개 | "
                f"가장 큰 점수 {search.best[0].score:.2f}",
                flush=True,
            )
    found = [asdict(one) for one in search.best]
    arguments.output.write_text(json.dumps(found, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    best = search.best[0]
    print(
        f"[자세] 점수 {best.score:.2f}. 손가락 쪽으로 {best.pose.toward_the_fingers:.2f}, 엄지 쪽으로 "
        f"{best.pose.toward_the_thumb:.2f}rad. 정육면체의 자리 {words_of_the_angles(best.pose.place_of_the_cube)}m"
    )
    print(f"[자세] 관절: {words_of_the_angles(best.pose.angles)}")
    print(f"[자세] 저장: {arguments.output}")


if __name__ == "__main__":
    main()
