"""팔이 도는 동안의 메시지를 MCAP 하나에 남긴다. 다시 돌려 보고 살피는 데 드는 것을 모두 넣는다.

실행: ros2 launch so101_bringup record.launch.py output:=<새 폴더> [with_pictures:=false]

카메라의 장면까지 남겨야 정책의 판단을 다시 해 볼 수 있다. 장면을 빼면 크기가 100분의 1쯤이 되고, 제어기가 규칙을
지켰는지는 그대로 볼 수 있다. Ctrl+C를 누르면 파일을 닫고 끝난다.
"""

from launch import LaunchContext, LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration

TOPICS = [
    "/arm_controller/report",
    "/arm_controller/targets",
    "/inference_of_the_policy/decisions",
    "/inference_of_the_policy/policy",
    "/simulation/judgment",
    "/simulation/state",
    "/supervisor_of_the_arm/state",
    "/task_of_the_arm/progress",
]
TOPICS_OF_THE_PICTURES = ["/cameras/top/image_raw", "/cameras/wrist/image_raw"]


def recorder(context: LaunchContext) -> list[ExecuteProcess]:
    topics = list(TOPICS)
    if context.perform_substitution(LaunchConfiguration("with_pictures")) == "true":
        topics += TOPICS_OF_THE_PICTURES
    command = ["ros2", "bag", "record", "--storage", "mcap", "--storage-preset-profile", "zstd_fast"]
    command += ["--output", context.perform_substitution(LaunchConfiguration("output"))]
    command += ["--disable-keyboard-controls", "--topics", *topics]
    return [ExecuteProcess(cmd=command, output="screen")]


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription(
        [
            DeclareLaunchArgument("output"),
            DeclareLaunchArgument("with_pictures", default_value="true", choices=["true", "false"]),
            OpaqueFunction(function=recorder),
        ]
    )
