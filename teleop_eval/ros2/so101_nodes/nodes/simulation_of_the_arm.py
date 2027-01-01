#!/usr/bin/env python3
"""실제 팔, 카메라 두 대, 책상 대신 도는 노드.

모터는 가짜 직렬 포트로 이어진다(ROS를 거치지 않는다). 드라이버는 이 포트를 실제 팔의 포트처럼 연다.
카메라는 저마다 1초에 30번 찍는다. 보통은 두 대가 같은 순간에 찍고 바로 도착한다.

  /cameras/top/image_raw, camera_info       sensor_msgs/Image, CameraInfo
  /cameras/wrist/image_raw, camera_info     위와 같다
  /simulation/judgment                      블록의 자리와 판정(평가에만 쓴다)
  /simulation/state                         자세 전부(기록에서 장면을 다시 그릴 때만 쓴다)
  /simulation/place_the_block               블록을 새로 놓는 서비스
  /simulation/break_something               장치 하나를 고장 내는 서비스(고장 처리를 시험할 때만 쓴다)

실제 USB 카메라를 흉내 내려면 아래를 준다.
  the_wrist_camera_is_behind_ms       손목 카메라가 위쪽 카메라보다 이만큼 늦게 찍는다
  top_picture_travels_ms, wrist_picture_travels_ms   찍힌 그림이 도착하는 데 걸리는 시간
  stamps_tell_the_arrival             찍힌 때가 아니라 도착한 때를 시각으로 적는다
"""

import array
import math
import queue
import signal
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import FrameType

import mujoco
import numpy
import rclpy
from arm_in_real_time import ArmInRealTime, MomentOfTheScene, PlaceForTheBlock
from calibration_of_the_arm import CalibrationOfTheArm, load_the_calibration
from geometry_msgs.msg import Point
from numpy.typing import NDArray
from pictures_of_the_pick_task import NAME_OF_THE_WRIST_CAMERA, PicturesOfThePickTask
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.publisher import Publisher
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from so101_interfaces.msg import BlockJudgment, StateOfTheSimulation
from so101_interfaces.srv import BreakSomething, PlaceTheBlock
from so101_table_scene import NAME_OF_THE_TOP_CAMERA, position_of_the_block
from stand_in_motors import TEMPERATURE_IN_CELSIUS, StandInMotors

PICTURES_PER_SECOND = 30
MESSAGES_KEPT = 10
FRAME_OF_THE_TOP_CAMERA = "top_camera_optical"
FRAME_OF_THE_WRIST_CAMERA = "wrist_camera_optical"
NUMBER_OF_COLORS = 3
MILLISECONDS_IN_A_SECOND = 1000.0
# 고장 낼 모터와, 뜨거운 모터가 말하는 온도. 실제 모터는 70도가 되면 스스로 힘을 뺀다(12월 12일에 읽은 표의 13번지).
MOTOR_THAT_FALLS_SILENT = 3
MOTOR_THAT_GETS_HOT = 2
TEMPERATURE_OF_A_HOT_MOTOR = 66
LONGEST_FAULT_SECONDS = 60.0


def message_from(picture: NDArray[numpy.uint8], stamp: Time, frame: str) -> Image:
    message = Image()
    message.header.stamp = stamp.to_msg()
    message.header.frame_id = frame
    message.height, message.width, _ = picture.shape
    message.encoding = "rgb8"
    message.step = message.width * NUMBER_OF_COLORS
    message.data = array.array("B", picture.tobytes())
    return message


def lens_of(model: mujoco.MjModel, name: str, height: int, width: int) -> CameraInfo:
    """왜곡이 없는 바늘구멍 카메라의 값. 가로와 세로의 초점 거리가 같다."""
    half_of_the_view = math.radians(float(model.camera(name).fovy[0])) / 2
    focal_length = height / 2 / math.tan(half_of_the_view)
    center_across, center_down = width / 2, height / 2
    lens = CameraInfo(height=height, width=width, distortion_model="plumb_bob")
    lens.d = [0.0] * 5
    lens.k = [focal_length, 0.0, center_across, 0.0, focal_length, center_down, 0.0, 0.0, 1.0]
    lens.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    lens.p = [focal_length, 0.0, center_across, 0.0, 0.0, focal_length, center_down, 0.0, 0.0, 0.0, 1.0, 0.0]
    return lens


class StayInTheBox:
    """블록이 상자 안에 이어서 있은 시간을 물리의 시계로 센다. 블록을 새로 놓으면 처음부터 센다."""

    def __init__(self) -> None:
        self._number_of_the_placement = 0
        self._time_it_went_in: float | None = None

    def seconds(self, *, is_in_the_box: bool, moment: MomentOfTheScene) -> float:
        if moment.number_of_the_placement != self._number_of_the_placement:
            self._number_of_the_placement = moment.number_of_the_placement
            self._time_it_went_in = None
        if not is_in_the_box:
            self._time_it_went_in = None
            return 0.0
        if self._time_it_went_in is None:
            self._time_it_went_in = moment.seconds_of_the_physics
        return moment.seconds_of_the_physics - self._time_it_went_in


@dataclass(frozen=True)
class HabitsOfTheCameras:
    seconds_the_wrist_is_behind: float
    seconds_the_top_picture_travels: float
    seconds_the_wrist_picture_travels: float
    stamps_tell_the_arrival: bool


class SimulationNode(Node):
    """세계를 ROS의 토픽과 서비스로 보여 준다."""

    def __init__(self) -> None:
        super().__init__("simulation_of_the_arm")
        self.port = self.declare_parameter("port", "/tmp/so101_follower").value
        self.calibration = load_the_calibration(Path(self.declare_parameter("calibration", "").value))
        self.habits = HabitsOfTheCameras(
            seconds_the_wrist_is_behind=self._seconds_in("the_wrist_camera_is_behind_ms"),
            seconds_the_top_picture_travels=self._seconds_in("top_picture_travels_ms"),
            seconds_the_wrist_picture_travels=self._seconds_in("wrist_picture_travels_ms"),
            stamps_tell_the_arrival=self.declare_parameter("stamps_tell_the_arrival", value=False).value,
        )
        self._judgment = self.create_publisher(BlockJudgment, "/simulation/judgment", MESSAGES_KEPT)
        self._state = self.create_publisher(StateOfTheSimulation, "/simulation/state", MESSAGES_KEPT)
        self._stay = StayInTheBox()

    def _seconds_in(self, name_of_the_milliseconds: str) -> float:
        return self.declare_parameter(name_of_the_milliseconds, 0.0).value / MILLISECONDS_IN_A_SECOND

    def let_others_place_the_block_in(self, world: ArmInRealTime) -> None:
        def place(request: PlaceTheBlock.Request, response: PlaceTheBlock.Response) -> PlaceTheBlock.Response:
            wanted = PlaceForTheBlock(request.forward, request.left, request.turn)
            if not numpy.all(numpy.isfinite([wanted.forward, wanted.left, wanted.turn])):
                response.why_not = "자리에 유한하지 않은 값이 있다"
                return response
            response.number_of_the_placement = world.place_the_block(wanted)
            response.is_done = True
            return response

        self.create_service(PlaceTheBlock, "/simulation/place_the_block", place)

    def let_others_break(self, faults: "FaultsOfTheWorld") -> None:
        def break_it(request: BreakSomething.Request, response: BreakSomething.Response) -> BreakSomething.Response:
            if not 0.0 < request.seconds <= LONGEST_FAULT_SECONDS:
                response.why_not = f"고장은 0초보다 길고 {LONGEST_FAULT_SECONDS:.0f}초까지다: {request.seconds}"
                return response
            if not faults.is_known(request.what):
                response.why_not = f"모르는 고장이다: {request.what}"
                return response
            faults.happen(request.what, request.seconds)
            response.is_done = True
            return response

        self.create_service(BreakSomething, "/simulation/break_something", break_it)

    def tell_the_judgment(self, moment: MomentOfTheScene, stamp: Time) -> None:
        judgment = moment.judgment()
        message = BlockJudgment()
        message.header.stamp = stamp.to_msg()
        message.is_in_the_box = judgment.block_is_in_the_box()
        message.is_between_the_walls = judgment.is_between_the_walls
        message.is_below_the_rim = judgment.is_below_the_rim
        message.is_released_by_the_arm = judgment.is_released_by_the_arm
        message.seconds_in_the_box = self._stay.seconds(is_in_the_box=message.is_in_the_box, moment=moment)
        forward, left, height = position_of_the_block(moment.data)
        message.place_of_the_block = Point(x=forward, y=left, z=height)
        message.number_of_the_placement = moment.number_of_the_placement
        self._judgment.publish(message)

    def show_the_state(self, moment: MomentOfTheScene, stamp: Time) -> None:
        message = StateOfTheSimulation()
        message.header.stamp = stamp.to_msg()
        message.positions = moment.data.qpos.tolist()
        message.number_of_the_placement = moment.number_of_the_placement
        self._state.publish(message)


class WayOfThePictures:
    """카메라 한 대에서 PC까지의 길. 도착하는 데 시간이 걸리면 스레드 하나가 그만큼 늦게 낸다."""

    def __init__(self, node: Node, name: str, lens: CameraInfo, seconds_on_the_way: float) -> None:
        self.is_broken = False
        # 그림마다 찍힌 때부터 시각을 적은 때까지 실제로 걸린 시간. 기록에서 찾은 지연이 맞는지 견줄 때 쓴다.
        self.milliseconds_they_took: list[float] = []
        self._node = node
        self._lens = lens
        self._seconds_on_the_way = seconds_on_the_way
        self._stamps_tell_the_arrival = node.habits.stamps_tell_the_arrival
        self._pictures: Publisher = node.create_publisher(Image, f"/cameras/{name}/image_raw", MESSAGES_KEPT)
        self._lenses: Publisher = node.create_publisher(CameraInfo, f"/cameras/{name}/camera_info", MESSAGES_KEPT)
        self._on_their_way: queue.SimpleQueue[tuple[float, Image] | None] = queue.SimpleQueue()
        self._thread = threading.Thread(target=self._deliver_in_time, name=f"way of the {name}", daemon=True)
        self._thread.start()

    def send(self, picture: Image, taken_at: float) -> None:
        """taken_at은 그림이 찍힌 때(단조 시계의 초)다. 그림을 그리는 데 걸린 시간도 오는 시간에 든다."""
        if self._seconds_on_the_way > 0.0:
            self._on_their_way.put((taken_at, picture))
        else:
            self._deliver(picture)

    def close(self) -> None:
        self._on_their_way.put(None)
        self._thread.join()

    def _deliver_in_time(self) -> None:
        while True:
            next_one = self._on_their_way.get()
            if next_one is None:
                return
            taken_at, picture = next_one
            time.sleep(max(0.0, taken_at + self._seconds_on_the_way - time.monotonic()))
            self._deliver(picture)
            self.milliseconds_they_took.append((time.monotonic() - taken_at) * MILLISECONDS_IN_A_SECOND)

    def _deliver(self, picture: Image) -> None:
        if self.is_broken:
            return
        if self._stamps_tell_the_arrival:
            picture.header.stamp = self._node.get_clock().now().to_msg()
        self._pictures.publish(picture)
        self._lens.header = picture.header
        self._lenses.publish(self._lens)


class CamerasOfTheWorld:
    """정한 주기로 세계를 복사해 그리고 낸다. 그리는 도구는 만든 스레드에서만 쓸 수 있다."""

    def __init__(self, node: SimulationNode, world: ArmInRealTime) -> None:
        self._node = node
        self._world = world
        self._moment = MomentOfTheScene(world.model)
        self._pictures = PicturesOfThePickTask(world.model)
        self.way_of_the_top = self._way("top", NAME_OF_THE_TOP_CAMERA, node.habits.seconds_the_top_picture_travels)
        self.way_of_the_wrist = self._way(
            "wrist", NAME_OF_THE_WRIST_CAMERA, node.habits.seconds_the_wrist_picture_travels
        )

    def show_until(self, should_stop: threading.Event) -> None:
        time_of_the_next_picture = time.monotonic()
        while not should_stop.is_set():
            self._take_both()
            time_of_the_next_picture = max(time_of_the_next_picture + 1.0 / PICTURES_PER_SECOND, time.monotonic())
            time.sleep(max(0.0, time_of_the_next_picture - time.monotonic()))
        self._pictures.close()
        for name, way in [("위쪽", self.way_of_the_top), ("손목", self.way_of_the_wrist)]:
            way.close()
            if len(way.milliseconds_they_took) > 0:
                milliseconds = float(numpy.median(way.milliseconds_they_took))
                self._node.get_logger().info(f"{name} 카메라의 그림이 오는 데 걸린 시간: 가운데 {milliseconds:.1f}ms")

    def _way(self, name: str, name_in_the_model: str, seconds_on_the_way: float) -> WayOfThePictures:
        renderer = self._renderer_of(name_in_the_model)
        lens = lens_of(self._world.model, name_in_the_model, renderer.height, renderer.width)
        return WayOfThePictures(self._node, name, lens, seconds_on_the_way)

    def _renderer_of(self, name_in_the_model: str) -> mujoco.Renderer:
        if name_in_the_model == NAME_OF_THE_TOP_CAMERA:
            return self._pictures.renderer_of_the_top
        return self._pictures.renderer_of_the_wrist

    def _take_both(self) -> None:
        taken_at = time.monotonic()
        stamp = self._look_at_the_world()
        # 그림보다 판정이 먼저 나가야, 그림을 그리는 시간이 판정을 늦추지 않는다.
        self._node.tell_the_judgment(self._moment, stamp)
        self._node.show_the_state(self._moment, stamp)
        top_picture = self._picture_through(NAME_OF_THE_TOP_CAMERA)
        self.way_of_the_top.send(message_from(top_picture, stamp, FRAME_OF_THE_TOP_CAMERA), taken_at)
        seconds_behind = self._node.habits.seconds_the_wrist_is_behind
        if seconds_behind > 0.0:
            time.sleep(max(0.0, taken_at + seconds_behind - time.monotonic()))
            taken_at = time.monotonic()
            stamp = self._look_at_the_world()
        wrist_picture = self._picture_through(NAME_OF_THE_WRIST_CAMERA)
        self.way_of_the_wrist.send(message_from(wrist_picture, stamp, FRAME_OF_THE_WRIST_CAMERA), taken_at)

    def _look_at_the_world(self) -> Time:
        """지금의 세계를 복사하고, 그 시각을 돌려준다."""
        self._world.copy_into(self._moment)
        return self._node.get_clock().now()

    def _picture_through(self, name_in_the_model: str) -> NDArray[numpy.uint8]:
        renderer = self._renderer_of(name_in_the_model)
        renderer.update_scene(self._moment.data, name_in_the_model, self._pictures.options)
        return renderer.render()


class FaultsOfTheWorld:
    """장치를 고장 내고, 정한 시간이 지나면 고친다."""

    def __init__(self, motors: StandInMotors, cameras: CamerasOfTheWorld, calibration: CalibrationOfTheArm) -> None:
        self._silent_motor = calibration.ids[MOTOR_THAT_FALLS_SILENT - 1]
        self._hot_motor = calibration.ids[MOTOR_THAT_GETS_HOT - 1]
        self._motors = motors
        self._cameras = cameras
        self._ways_to_break: dict[int, Callable[[], None]] = {
            BreakSomething.Request.TOP_CAMERA: self._break_the_top_camera,
            BreakSomething.Request.WRIST_CAMERA: self._break_the_wrist_camera,
            BreakSomething.Request.ONE_MOTOR: self._silence_a_motor,
            BreakSomething.Request.CABLE: motors.unplug,
            BreakSomething.Request.HOT_MOTOR: self._heat_a_motor,
        }
        self._ways_to_mend: dict[int, Callable[[], None]] = {
            BreakSomething.Request.TOP_CAMERA: self._mend_the_top_camera,
            BreakSomething.Request.WRIST_CAMERA: self._mend_the_wrist_camera,
            BreakSomething.Request.ONE_MOTOR: self._let_the_motor_answer,
            BreakSomething.Request.CABLE: motors.plug_in,
            BreakSomething.Request.HOT_MOTOR: self._cool_the_motor,
        }

    def is_known(self, what: int) -> bool:
        return what in self._ways_to_break

    def happen(self, what: int, seconds: float) -> None:
        self._ways_to_break[what]()
        mending = threading.Timer(seconds, self._ways_to_mend[what])
        mending.daemon = True
        mending.start()

    def _break_the_top_camera(self) -> None:
        self._cameras.way_of_the_top.is_broken = True

    def _mend_the_top_camera(self) -> None:
        self._cameras.way_of_the_top.is_broken = False

    def _break_the_wrist_camera(self) -> None:
        self._cameras.way_of_the_wrist.is_broken = True

    def _mend_the_wrist_camera(self) -> None:
        self._cameras.way_of_the_wrist.is_broken = False

    def _silence_a_motor(self) -> None:
        self._motors.silence(self._silent_motor)

    def _let_the_motor_answer(self) -> None:
        self._motors.let_it_answer_again(self._silent_motor)

    def _heat_a_motor(self) -> None:
        self._motors.change_the_temperature(self._hot_motor, TEMPERATURE_OF_A_HOT_MOTOR)

    def _cool_the_motor(self) -> None:
        self._motors.change_the_temperature(self._hot_motor, TEMPERATURE_IN_CELSIUS)


def answer_the_services(executor: SingleThreadedExecutor) -> None:
    try:
        executor.spin()
    except ExternalShutdownException:
        # Ctrl+C로 끝낼 때다.
        return


def main() -> int:
    rclpy.init()
    node = SimulationNode()
    should_stop = threading.Event()

    def stop(_number: int, _frame: FrameType | None) -> None:
        should_stop.set()

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    with StandInMotors(node.port, node.calibration.ids) as motors:
        world = ArmInRealTime(node.calibration, motors)
        cameras = CamerasOfTheWorld(node, world)
        node.let_others_place_the_block_in(world)
        node.let_others_break(FaultsOfTheWorld(motors, cameras, node.calibration))
        executor = SingleThreadedExecutor()
        executor.add_node(node)
        services = threading.Thread(target=answer_the_services, args=(executor,), daemon=True)
        services.start()
        world.start()
        node.get_logger().info(f"준비됨: 모터는 {node.port}, 카메라 두 대는 1초에 {PICTURES_PER_SECOND}번")
        cameras.show_until(should_stop)
        world.stop()
        node.get_logger().info(f"끝냄. 계산이 밀려 버린 물리 스텝: {world.steps_given_up}")
    executor.shutdown()
    rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
