"""SO-101 한 대를 ros2_control로 움직인다. 실제 팔과 시뮬레이션의 다른 점은 port와 시뮬레이션 노드뿐이다.

시뮬레이션: ros2 launch so101_bringup arm.launch.py policy:=/경로/student.pt
실제 팔:   ros2 launch so101_bringup arm.launch.py is_simulated:=false port:=/dev/ttyACM0 policy:=/경로/student.pt

시뮬레이션의 카메라는 simulated_cameras에 적은 대로 찍고 도착한다(config의 cameras_in_step.yaml이나 usb_cameras.yaml).
도착한 때를 시각으로 적는 카메라면, 찾은 지연을 delays_of_the_cameras로 준다.

감독(supervisor_of_the_arm)이 정책을 읽히고 모두 멀쩡해지면 READY가 된다. 정책은 감독에게 부탁해야 움직인다.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, RegisterEventHandler
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import (
    Command,
    EnvironmentVariable,
    FindExecutable,
    LaunchConfiguration,
    PathJoinSubstitution,
    PythonExpression,
)
from launch_ros.actions import LifecycleNode, Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackagePrefix, FindPackageShare

SECONDS_TO_WAIT_FOR_THE_CONTROLLERS = "30"
CAMERAS_OF_THE_SIMULATION = "cameras_in_step.yaml"
DELAYS_OF_THE_CAMERAS = "no_delays_of_the_cameras.yaml"
# is_simulated의 값마다 쓰는 보정 값. 실제 팔의 파일에는 로봇 파일의 0도와의 차이가 더해져 있다(결정 기록 0022).
CALIBRATIONS = "{'true': 'follower_calibration.json', 'false': 'real_arm_calibration.json'}"


def settings_file(name: str) -> PathJoinSubstitution:
    return PathJoinSubstitution([FindPackageShare("so101_bringup"), "config", name])


def calibration_for(is_simulated: LaunchConfiguration) -> PythonExpression:
    return PythonExpression([CALIBRATIONS, "['", is_simulated, "'.lower()]"])


def generate_launch_description() -> LaunchDescription:
    port = LaunchConfiguration("port")
    calibration = LaunchConfiguration("calibration")
    file_of_the_robot = PathJoinSubstitution([FindPackageShare("so101_description"), "urdf", "so101.urdf.xacro"])
    robot_description = ParameterValue(
        Command(
            [
                FindExecutable(name="xacro"),
                " ",
                file_of_the_robot,
                " port:=",
                port,
                " calibration:=",
                calibration,
            ]
        ),
        value_type=str,
    )
    settings_of_the_controllers = settings_file("controllers.yaml")
    simulation = Node(
        package="so101_nodes",
        executable="simulation_of_the_arm.py",
        parameters=[LaunchConfiguration("simulated_cameras"), {"port": port, "calibration": calibration}],
        condition=IfCondition(LaunchConfiguration("is_simulated")),
        # 화면이 없는 PC에서도 카메라의 장면을 그린다.
        additional_env={"MUJOCO_GL": EnvironmentVariable("MUJOCO_GL", default_value="egl")},
        output="screen",
    )
    state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        parameters=[{"robot_description": robot_description}],
    )
    control = Node(
        package="controller_manager",
        executable="ros2_control_node",
        parameters=[settings_of_the_controllers],
        output="screen",
    )
    controllers = Node(
        package="controller_manager",
        executable="spawner",
        arguments=[
            "joint_state_broadcaster",
            "arm_controller",
            # 불러와 준비만 한다. 켜는 것은 감독이 한다.
            "--inactive",
            "--controller-manager-timeout",
            SECONDS_TO_WAIT_FOR_THE_CONTROLLERS,
        ],
        output="screen",
    )
    inference = LifecycleNode(
        package="so101_nodes",
        executable="inference_of_the_policy.py",
        name="inference_of_the_policy",
        namespace="",
        # 죽거나 굳으면 다시 켠다.
        prefix=[
            PathJoinSubstitution([FindPackagePrefix("so101_nodes"), "lib", "so101_nodes", "keep_the_node_alive.py"]),
            " --",
        ],
        parameters=[
            settings_of_the_controllers,
            LaunchConfiguration("delays_of_the_cameras"),
            {
                "policy": LaunchConfiguration("policy"),
                "looks_ahead": ParameterValue(LaunchConfiguration("looks_ahead"), value_type=bool),
                "motors": LaunchConfiguration("motors"),
            },
        ],
        output="screen",
    )
    supervisor = Node(
        package="so101_supervisor",
        executable="supervisor_of_the_arm",
        parameters=[settings_file("supervisor.yaml")],
        output="screen",
    )
    mover = Node(package="so101_nodes", executable="mover_of_the_arm.py", output="screen")
    # 제어하는 프로세스가 끝나면 나머지도 끝낸다. 모터를 다루는 쪽이 없는데 정책만 도는 일이 없게 한다.
    stop_with_the_control = RegisterEventHandler(
        OnProcessExit(target_action=control, on_exit=[EmitEvent(event=Shutdown(reason="ros2_control이 끝났다"))])
    )
    return LaunchDescription(
        [
            DeclareLaunchArgument("port", default_value="/tmp/so101_follower"),
            DeclareLaunchArgument("is_simulated", default_value="true"),
            DeclareLaunchArgument(
                "calibration",
                default_value=PathJoinSubstitution(
                    [
                        FindPackageShare("so101_description"),
                        "config",
                        calibration_for(LaunchConfiguration("is_simulated")),
                    ]
                ),
            ),
            DeclareLaunchArgument("policy", default_value=""),
            DeclareLaunchArgument("looks_ahead", default_value="true"),
            DeclareLaunchArgument("motors", default_value=""),
            DeclareLaunchArgument("simulated_cameras", default_value=settings_file(CAMERAS_OF_THE_SIMULATION)),
            DeclareLaunchArgument("delays_of_the_cameras", default_value=settings_file(DELAYS_OF_THE_CAMERAS)),
            simulation,
            state_publisher,
            control,
            controllers,
            inference,
            supervisor,
            mover,
            stop_with_the_control,
        ]
    )
