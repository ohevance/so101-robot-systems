"""다른 노드의 소식을 들으며 부탁하는 노드의 바탕. 시험하고 재는 노드들이 여기에 구독과 서비스를 더해 쓴다."""

from collections.abc import Callable

from rclpy.client import Client
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node

NANOSECONDS_IN_A_SECOND = 1_000_000_000
SECONDS_TO_WAIT_FOR_THE_OTHERS = 60.0


class WorkCannotGoOnError(RuntimeError):
    """다른 노드가 없거나, 답하지 않거나, 부탁을 들어주지 않아 일을 이어 갈 수 없다."""


class NodeThatAsksOthers(Node):
    def __init__(self, name: str) -> None:
        super().__init__(name)
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self)

    def now_ns(self) -> int:
        return self.get_clock().now().nanoseconds

    def seconds(self) -> float:
        return self.now_ns() / NANOSECONDS_IN_A_SECOND

    def listen_until(self, is_done: Callable[[], bool], longest_seconds: float) -> bool:
        """그 일이 될 때까지 오는 메시지를 받는다. 시간이 다 되면 거짓이다."""
        deadline = self.seconds() + longest_seconds
        while not is_done():
            seconds_left = deadline - self.seconds()
            if seconds_left <= 0.0:
                return False
            self._executor.spin_once(timeout_sec=seconds_left)
        return True

    def listen_for(self, seconds: float) -> None:
        self.listen_until(never, seconds)

    def answer_from(self, client: Client, request: object) -> object:
        if not client.wait_for_service(timeout_sec=SECONDS_TO_WAIT_FOR_THE_OTHERS):
            raise WorkCannotGoOnError(f"{client.srv_name}이 없습니다")
        answer = client.call_async(request)
        if not self.listen_until(answer.done, SECONDS_TO_WAIT_FOR_THE_OTHERS):
            raise WorkCannotGoOnError(f"{client.srv_name}이 답하지 않습니다")
        return answer.result()


def never() -> bool:
    return False
