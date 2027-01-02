"""Isaac Lab에서 학습한 보행 정책 세 개와 그 로봇의 정보: 관절의 순서, 기본 자세, 모터 설정값, 걸으라고 준 속도의 범위.

값은 모두 학습할 때의 설정 파일(runs/<학습>/params/env.yaml)과 콘솔에 출력된 관절 표(console.txt)에서 가져왔다.
관절의 순서가 하나만 달라도 로봇은 넘어진다. 이 값들이 표와 같은지는 테스트가 확인한다.

로봇 모델은 학습에 쓴 것(Isaac Lab의 USD)이 아니라 MuJoCo Menagerie의 모델이다. 무게, 충돌 모양, 관절의 마찰,
모터의 최대 힘이 조금씩 다르다. 그래서 시뮬레이터도 다르고 모델을 만든 곳도 다른 조건에서 걷는지를 확인하게 된다.
"""

from dataclasses import dataclass
from pathlib import Path

ROBOT_MODEL_DIRECTORY = Path(__file__).resolve().parent / "external" / "walking_robots"
RESULTS_DIRECTORY = Path(__file__).resolve().parents[1] / "results"
LOCOMOTION_RUNS_DIRECTORY = RESULTS_DIRECTORY / "2026-12-26" / "locomotion" / "runs"
GO2_RUNS_DIRECTORY = RESULTS_DIRECTORY / "2026-12-27" / "go2_locomotion" / "runs"
EXPORTED_POLICY_PATH = Path("exported") / "policy.pt"

MAX_COMMAND_SPEED_MPS = 1.0
NO_LATERAL_VELOCITY = (0.0, 0.0)


@dataclass(frozen=True)
class WalkingRobot:
    """정책 하나가 학습한 로봇. 관절마다의 값은 정책이 학습할 때의 관절 순서대로 적는다."""

    name: str
    scene_path: Path
    policy_path: Path
    training_directory: Path
    joint_names: tuple[str, ...]
    default_joint_positions: tuple[float, ...]
    joint_stiffness: tuple[float, ...]
    joint_damping: tuple[float, ...]
    torque_limits: tuple[float, ...]
    initial_base_height_m: float
    # 정책이 명령(action)으로 1을 내면, 기본 자세에서 이만큼(rad) 움직인 각도가 관절의 목표가 된다.
    action_scale: float
    base_body_name: str
    trunk_body_name: str
    forward_velocity_range_mps: tuple[float, float]
    lateral_velocity_range_mps: tuple[float, float]
    # 발의 이름. 두 발 로봇은 발 부분의 몸체(body) 이름이고, 네 발 로봇은 다리 끝에 달린 공 모양(geom)의 이름이다.
    foot_names: tuple[str, ...]


def make_per_joint_values(
    joint_names: tuple[str, ...], values_by_keyword: dict[str, float], default: float = 0.0
) -> tuple[float, ...]:
    """관절마다 값을 하나씩 정한다.

    values_by_keyword의 키워드 가운데 관절 이름에 들어 있는 첫 번째 것의 값을 쓰고, 해당하는 키워드가 없으면
    default를 쓴다.
    """
    resolved = []
    for joint in joint_names:
        value = default
        for keyword, keyword_value in values_by_keyword.items():
            if keyword in joint:
                value = keyword_value
                break
        resolved.append(value)
    return tuple(resolved)


def make_left_right_names(parts: tuple[str, ...], suffix: str = "") -> tuple[str, ...]:
    names = []
    for side in ("left", "right"):
        names.extend(f"{side}_{part}{suffix}" for part in parts)
    return tuple(names)


H1_LEG_JOINTS = ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")
H1_ARM_JOINTS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")
H1_JOINT_NAMES = (*make_left_right_names(H1_LEG_JOINTS), "torso", *make_left_right_names(H1_ARM_JOINTS))
UNITREE_H1 = WalkingRobot(
    name="h1",
    scene_path=ROBOT_MODEL_DIRECTORY / "unitree_h1" / "scene.xml",
    policy_path=LOCOMOTION_RUNS_DIRECTORY / "h1_video" / EXPORTED_POLICY_PATH,
    training_directory=LOCOMOTION_RUNS_DIRECTORY / "h1_train",
    joint_names=H1_JOINT_NAMES,
    default_joint_positions=make_per_joint_values(
        H1_JOINT_NAMES, {"hip_pitch": -0.28, "knee": 0.79, "ankle": -0.52, "shoulder_pitch": 0.28, "elbow": 0.52}
    ),
    joint_stiffness=make_per_joint_values(
        H1_JOINT_NAMES, {"hip_pitch": 200.0, "hip": 150.0, "ankle": 20.0, "torso": 200.0, "knee": 200.0}, 40.0
    ),
    joint_damping=make_per_joint_values(H1_JOINT_NAMES, {"hip": 5.0, "knee": 5.0, "torso": 5.0, "ankle": 4.0}, 10.0),
    torque_limits=make_per_joint_values(H1_JOINT_NAMES, {"ankle": 100.0}, 300.0),
    initial_base_height_m=1.05,
    action_scale=0.5,
    base_body_name="pelvis",
    trunk_body_name="torso_link",
    forward_velocity_range_mps=(0.0, MAX_COMMAND_SPEED_MPS),
    lateral_velocity_range_mps=NO_LATERAL_VELOCITY,
    foot_names=("left_ankle_link", "right_ankle_link"),
)

G1_LEG_JOINTS = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
G1_ARM_JOINTS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow_pitch", "elbow_roll")
# G1의 손가락 관절은 이름이 숫자(zero, one, two …)로 되어 있다.
G1_FINGER_JOINTS = ("five", "six", "three", "four", "zero", "one", "two")
G1_JOINT_NAMES = (
    *make_left_right_names(G1_LEG_JOINTS, "_joint"),
    "torso_joint",
    *make_left_right_names((*G1_ARM_JOINTS, *G1_FINGER_JOINTS), "_joint"),
)
UNITREE_G1 = WalkingRobot(
    name="g1",
    scene_path=ROBOT_MODEL_DIRECTORY / "unitree_g1" / "scene.xml",
    policy_path=LOCOMOTION_RUNS_DIRECTORY / "g1_video" / EXPORTED_POLICY_PATH,
    training_directory=LOCOMOTION_RUNS_DIRECTORY / "g1_train",
    joint_names=G1_JOINT_NAMES,
    default_joint_positions=make_per_joint_values(
        G1_JOINT_NAMES,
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
    joint_stiffness=make_per_joint_values(
        G1_JOINT_NAMES, {"hip_pitch": 200.0, "hip": 150.0, "ankle": 20.0, "torso": 200.0, "knee": 200.0}, 40.0
    ),
    joint_damping=make_per_joint_values(G1_JOINT_NAMES, {"hip": 5.0, "knee": 5.0, "torso": 5.0, "ankle": 2.0}, 10.0),
    torque_limits=make_per_joint_values(G1_JOINT_NAMES, {"ankle": 20.0}, 300.0),
    initial_base_height_m=0.74,
    action_scale=0.5,
    base_body_name="pelvis",
    trunk_body_name="torso_link",
    forward_velocity_range_mps=(0.0, MAX_COMMAND_SPEED_MPS),
    lateral_velocity_range_mps=(-0.5, 0.5),
    foot_names=("left_ankle_roll_link", "right_ankle_roll_link"),
)


def make_quadruped_joint_names(parts: tuple[str, ...]) -> tuple[str, ...]:
    """네 다리의 관절 이름. 순서는 앞 왼쪽(FL), 앞 오른쪽(FR), 뒤 왼쪽(RL), 뒤 오른쪽(RR)이다."""
    names = []
    for leg in ("FL", "FR", "RL", "RR"):
        names.extend(f"{leg}_{part}_joint" for part in parts)
    return tuple(names)


GO2_JOINT_NAMES = make_quadruped_joint_names(("hip", "thigh", "calf"))
UNITREE_GO2 = WalkingRobot(
    name="go2",
    scene_path=ROBOT_MODEL_DIRECTORY / "unitree_go2" / "scene.xml",
    policy_path=GO2_RUNS_DIRECTORY / "as_is_seed_1_longer_video" / EXPORTED_POLICY_PATH,
    training_directory=GO2_RUNS_DIRECTORY / "as_is_seed_1_longer_train",
    joint_names=GO2_JOINT_NAMES,
    default_joint_positions=make_per_joint_values(
        GO2_JOINT_NAMES,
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
    joint_stiffness=make_per_joint_values(GO2_JOINT_NAMES, {}, 25.0),
    joint_damping=make_per_joint_values(GO2_JOINT_NAMES, {}, 0.5),
    torque_limits=make_per_joint_values(GO2_JOINT_NAMES, {"calf": 45.43}, 23.7),
    initial_base_height_m=0.4,
    action_scale=0.25,
    base_body_name="base",
    trunk_body_name="base",
    forward_velocity_range_mps=(-MAX_COMMAND_SPEED_MPS, MAX_COMMAND_SPEED_MPS),
    lateral_velocity_range_mps=(-MAX_COMMAND_SPEED_MPS, MAX_COMMAND_SPEED_MPS),
    foot_names=("FL", "FR", "RL", "RR"),
)

WALKING_ROBOTS = {robot.name: robot for robot in (UNITREE_H1, UNITREE_G1, UNITREE_GO2)}
