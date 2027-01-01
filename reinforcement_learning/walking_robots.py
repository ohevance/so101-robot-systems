"""Isaac Lab에서 배운 보행 정책 셋과 그 로봇: 관절의 차례, 시작 자세, 모터의 값, 받은 명령의 폭.

값은 모두 학습한 때의 설정(runs/<학습>/params/env.yaml)과 콘솔에 찍힌 관절의 표(console.txt)에서 옮겼다. 관절의 차례가
하나만 달라도 정책은 넘어진다. 표와 같은지는 테스트가 확인한다.

로봇의 모델은 학습에 쓴 것(Isaac Lab의 USD)이 아니라 MuJoCo Menagerie의 것이다. 무게, 충돌 모양, 관절의 마찰, 모터가 낼
수 있는 힘이 조금씩 다르다. 그래서 다른 시뮬레이터이면서 다른 사람이 만든 모델에서 걷는지를 보게 된다.
"""

from dataclasses import dataclass
from pathlib import Path

FOLDER_OF_THE_ROBOTS = Path(__file__).resolve().parent / "external" / "walking_robots"
FOLDER_OF_THE_RESULTS = Path(__file__).resolve().parents[1] / "results"
FIRST_RUNS = FOLDER_OF_THE_RESULTS / "2026-12-26" / "locomotion" / "runs"
SECOND_RUNS = FOLDER_OF_THE_RESULTS / "2026-12-27" / "go2_locomotion" / "runs"
FILE_OF_AN_EXPORTED_POLICY = Path("exported") / "policy.pt"

FASTEST_COMMAND = 1.0
NOTHING_BESIDE = (0.0, 0.0)


@dataclass(frozen=True)
class WalkingRobot:
    """정책 하나가 배운 로봇. 관절마다의 값은 정책이 아는 차례대로다."""

    name: str
    file_of_the_scene: Path
    file_of_the_policy: Path
    folder_of_the_training: Path
    joints: tuple[str, ...]
    start_angles: tuple[float, ...]
    stiffness: tuple[float, ...]
    damping: tuple[float, ...]
    strongest_torques: tuple[float, ...]
    height_at_the_start: float
    # 정책이 1을 내면 시작 자세에서 이만큼(rad) 떨어진 곳이 목표가 된다.
    size_of_an_action: float
    body_of_the_base: str
    body_that_must_not_touch: str
    speeds_forward: tuple[float, float]
    speeds_sideways: tuple[float, float]


def values_of(joints: tuple[str, ...], values: dict[str, float], otherwise: float = 0.0) -> tuple[float, ...]:
    """관절마다, 이름에 그 말이 든 첫 값."""
    found = []
    for joint in joints:
        value = otherwise
        for word, value_of_the_word in values.items():
            if word in joint:
                value = value_of_the_word
                break
        found.append(value)
    return tuple(found)


def names_on_both_sides(parts: tuple[str, ...], ending: str = "") -> tuple[str, ...]:
    names = []
    for side in ("left", "right"):
        names.extend(f"{side}_{part}{ending}" for part in parts)
    return tuple(names)


LEGS_OF_H1 = ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")
ARMS_OF_H1 = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")
JOINTS_OF_H1 = (*names_on_both_sides(LEGS_OF_H1), "torso", *names_on_both_sides(ARMS_OF_H1))
UNITREE_H1 = WalkingRobot(
    name="h1",
    file_of_the_scene=FOLDER_OF_THE_ROBOTS / "unitree_h1" / "scene.xml",
    file_of_the_policy=FIRST_RUNS / "h1_video" / FILE_OF_AN_EXPORTED_POLICY,
    folder_of_the_training=FIRST_RUNS / "h1_train",
    joints=JOINTS_OF_H1,
    start_angles=values_of(
        JOINTS_OF_H1, {"hip_pitch": -0.28, "knee": 0.79, "ankle": -0.52, "shoulder_pitch": 0.28, "elbow": 0.52}
    ),
    stiffness=values_of(
        JOINTS_OF_H1, {"hip_pitch": 200.0, "hip": 150.0, "ankle": 20.0, "torso": 200.0, "knee": 200.0}, 40.0
    ),
    damping=values_of(JOINTS_OF_H1, {"hip": 5.0, "knee": 5.0, "torso": 5.0, "ankle": 4.0}, 10.0),
    strongest_torques=values_of(JOINTS_OF_H1, {"ankle": 100.0}, 300.0),
    height_at_the_start=1.05,
    size_of_an_action=0.5,
    body_of_the_base="pelvis",
    body_that_must_not_touch="torso_link",
    speeds_forward=(0.0, FASTEST_COMMAND),
    speeds_sideways=NOTHING_BESIDE,
)

LEGS_OF_G1 = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
ARMS_OF_G1 = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow_pitch", "elbow_roll")
# 손가락의 관절은 이름이 번호다.
FINGERS_OF_G1 = ("five", "six", "three", "four", "zero", "one", "two")
JOINTS_OF_G1 = (
    *names_on_both_sides(LEGS_OF_G1, "_joint"),
    "torso_joint",
    *names_on_both_sides((*ARMS_OF_G1, *FINGERS_OF_G1), "_joint"),
)
UNITREE_G1 = WalkingRobot(
    name="g1",
    file_of_the_scene=FOLDER_OF_THE_ROBOTS / "unitree_g1" / "scene.xml",
    file_of_the_policy=FIRST_RUNS / "g1_video" / FILE_OF_AN_EXPORTED_POLICY,
    folder_of_the_training=FIRST_RUNS / "g1_train",
    joints=JOINTS_OF_G1,
    start_angles=values_of(
        JOINTS_OF_G1,
        {
            "hip_pitch": -0.2,
            "knee": 0.42,
            "ankle_pitch": -0.23,
            "elbow_pitch": 0.87,
            "shoulder_pitch": 0.35,
            "left_shoulder_roll": 0.16,
            "right_shoulder_roll": -0.16,
            "left_one": 1.0,
            "right_one": -1.0,
            "left_two": 0.52,
            "right_two": -0.52,
        },
    ),
    stiffness=values_of(
        JOINTS_OF_G1, {"hip_pitch": 200.0, "hip": 150.0, "ankle": 20.0, "torso": 200.0, "knee": 200.0}, 40.0
    ),
    damping=values_of(JOINTS_OF_G1, {"hip": 5.0, "knee": 5.0, "torso": 5.0, "ankle": 2.0}, 10.0),
    strongest_torques=values_of(JOINTS_OF_G1, {"ankle": 20.0}, 300.0),
    height_at_the_start=0.74,
    size_of_an_action=0.5,
    body_of_the_base="pelvis",
    body_that_must_not_touch="torso_link",
    speeds_forward=(0.0, FASTEST_COMMAND),
    speeds_sideways=(-0.5, 0.5),
)


def names_on_four_legs(parts: tuple[str, ...]) -> tuple[str, ...]:
    """앞의 왼쪽, 앞의 오른쪽, 뒤의 왼쪽, 뒤의 오른쪽 다리의 차례다."""
    names = []
    for leg in ("FL", "FR", "RL", "RR"):
        names.extend(f"{leg}_{part}_joint" for part in parts)
    return tuple(names)


JOINTS_OF_GO2 = names_on_four_legs(("hip", "thigh", "calf"))
UNITREE_GO2 = WalkingRobot(
    name="go2",
    file_of_the_scene=FOLDER_OF_THE_ROBOTS / "unitree_go2" / "scene.xml",
    file_of_the_policy=SECOND_RUNS / "as_is_seed_1_longer_video" / FILE_OF_AN_EXPORTED_POLICY,
    folder_of_the_training=SECOND_RUNS / "as_is_seed_1_longer_train",
    joints=JOINTS_OF_GO2,
    start_angles=values_of(
        JOINTS_OF_GO2,
        {
            "FL_hip": 0.1,
            "RL_hip": 0.1,
            "FR_hip": -0.1,
            "RR_hip": -0.1,
            "FL_thigh": 0.8,
            "FR_thigh": 0.8,
            "RL_thigh": 1.0,
            "RR_thigh": 1.0,
            "calf": -1.5,
        },
    ),
    stiffness=values_of(JOINTS_OF_GO2, {}, 25.0),
    damping=values_of(JOINTS_OF_GO2, {}, 0.5),
    strongest_torques=values_of(JOINTS_OF_GO2, {"calf": 45.43}, 23.7),
    height_at_the_start=0.4,
    size_of_an_action=0.25,
    body_of_the_base="base",
    body_that_must_not_touch="base",
    speeds_forward=(-FASTEST_COMMAND, FASTEST_COMMAND),
    speeds_sideways=(-FASTEST_COMMAND, FASTEST_COMMAND),
)

WALKING_ROBOTS = {robot.name: robot for robot in (UNITREE_H1, UNITREE_G1, UNITREE_GO2)}
