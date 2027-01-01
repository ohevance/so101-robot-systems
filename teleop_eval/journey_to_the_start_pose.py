"""팔을 시작 자세로 되돌린다. 가다가 걸리면 관절 하나를 조금 움직여 풀고 다시 간다. 판단만 하고 보내는 일은 하지 않는다.

물고 있는 것이 있으면 정책이 아는 자리에 내려놓고 온다. 물고 있는지는 집게로 안다. 다물라는 목표만큼 다물리지 않았으면
사이에 무엇이 있는 것이다.

보통은 손을 위로 들고 시작 자세로 가면 된다(way_to_the_start_pose). 그런데 2026-12-30에 실패한 시도의 끝에서, 벌린
집게가 상자의 모서리를 감싼 채 끼어 위로 들리지 않은 일이 있었다. 양쪽 벽을 미는 힘 때문에 마찰이 커져 빠지지 않는다.
온 길로 되돌아가도 빠지지 않았다(그 길 내내 끼어 있었다). 관절 하나를 조금 움직여 미는 방향을 바꾸면 빠진다.

걸렸는지는 보낸 목표와 잰 자리의 차이로 안다. 막힌 채 계속 밀면 모터가 뜨거워지고, 풀리는 순간에 팔이 튄다.
"""

from collections import deque

import mujoco
import numpy
from numpy.typing import NDArray
from so101_table_scene import NAMES_OF_THE_ARM_JOINTS
from way_to_the_start_pose import way_that_puts_down_what_is_held, way_to_the_start_pose

# 목표와 잰 자리의 차이가 이보다 큰 채로(rad) 이만큼 이어지면(목표의 수) 걸린 것이다. 목표는 0.02초마다 하나다.
LARGEST_LAG = 0.25
TARGETS_BEHIND_WHEN_STUCK = 15
INDEX_OF_THE_GRIPPER = NAMES_OF_THE_ARM_JOINTS.index("gripper")
# 집게가 목표보다 이만큼(rad) 넘게 덜 다물려 있으면 무엇을 물고 있는 것이다. 빈손이면 0.02rad 안으로 따라온다.
LEAST_SQUEEZE = 0.1
# 걸렸을 때 차례로 해 보는 작은 움직임(rad). 낀 자세 49가지에서 견줘, 가장 오래 걸린 것이 가장 짧은 차례로 놓았다.
# 팔꿈치를 펴면 손이 들리고, 손목을 돌리면 감싼 모서리에서 집게가 빠진다.
SMALL_MOVEMENTS = (
    ("elbow_flex", 0.35),
    ("wrist_roll", 0.35),
    ("wrist_roll", -0.35),
    ("shoulder_pan", -0.35),
    ("shoulder_pan", 0.35),
    ("shoulder_lift", -0.35),
    ("wrist_flex", 0.35),
    ("wrist_flex", -0.35),
    ("gripper", 0.35),
    ("gripper", -0.35),
)


class ArmIsStuckError(RuntimeError):
    """작은 움직임을 모두 해 보아도 팔이 빠지지 않는다. 사람이 봐야 한다."""


class JourneyToTheStartPose:
    def __init__(
        self,
        model: mujoco.MjModel,
        measured: NDArray[numpy.float64],
        targets_of_the_motors: NDArray[numpy.float64],
        largest_step: float,
    ) -> None:
        """measured는 방금 잰 자리(rad), targets_of_the_motors는 지금 모터가 지키는 목표(rad)다.

        largest_step은 이웃한 두 목표가 떨어질 수 있는 가장 큰 폭(rad)이다.
        """
        self.small_movements_tried = 0
        self._model = model
        self._largest_step = largest_step
        # 보내던 목표가 아니라 잰 자리에서 시작한다. 벽을 밀고 있었다면 미는 힘부터 풀린다.
        self._targets = numpy.array(measured, dtype=numpy.float64)
        self._targets_behind = 0
        grip = float(targets_of_the_motors[INDEX_OF_THE_GRIPPER])
        self.holds_something = measured[INDEX_OF_THE_GRIPPER] - grip > LEAST_SQUEEZE
        if self.holds_something:
            # 집게만은 물고 있던 목표를 잇는다. 잰 자리를 목표로 주면 무는 힘이 없어져 놓친다.
            self._targets[INDEX_OF_THE_GRIPPER] = grip
            self._way = deque(way_that_puts_down_what_is_held(model, self._targets, grip))
        else:
            self._way = deque(way_to_the_start_pose(model, self._targets))

    def has_sent_everything(self) -> bool:
        return len(self._way) == 0

    def next_targets(self, measured: NDArray[numpy.float64]) -> NDArray[numpy.float64]:
        """0.02초마다 부른다. measured는 방금 잰 자리다. 길을 다 갔으면 시작 자세를 되풀이해 낸다."""
        if self._is_stuck_at(measured):
            self._free_the_arm_from(measured)
        if len(self._way) > 0:
            change = self._way[0] - self._targets
            if numpy.max(numpy.abs(change)) <= self._largest_step:
                self._targets = self._way.popleft()
            else:
                self._targets = self._targets + numpy.clip(change, -self._largest_step, self._largest_step)
        return self._targets

    def _is_stuck_at(self, measured: NDArray[numpy.float64]) -> bool:
        lags = numpy.abs(self._targets - measured)
        # 집게가 덜 다물리는 것은 무엇을 물어서다. 벌리려는데 벌어지지 않을 때만 걸린 것이다.
        lags[INDEX_OF_THE_GRIPPER] = self._targets[INDEX_OF_THE_GRIPPER] - measured[INDEX_OF_THE_GRIPPER]
        if numpy.max(lags) > LARGEST_LAG:
            self._targets_behind += 1
        else:
            self._targets_behind = 0
        return self._targets_behind >= TARGETS_BEHIND_WHEN_STUCK

    def _free_the_arm_from(self, measured: NDArray[numpy.float64]) -> None:
        if self.small_movements_tried == len(SMALL_MOVEMENTS):
            raise ArmIsStuckError(f"팔이 걸려 빠지지 않습니다. 관절의 각도(rad): {numpy.round(measured, 3)}")
        name_of_the_joint, change = SMALL_MOVEMENTS[self.small_movements_tried]
        self.small_movements_tried += 1
        self._targets_behind = 0
        self._targets = numpy.array(measured, dtype=numpy.float64)
        after_the_movement = self._targets.copy()
        after_the_movement[NAMES_OF_THE_ARM_JOINTS.index(name_of_the_joint)] += change
        self._way = deque([after_the_movement, *way_to_the_start_pose(self._model, after_the_movement)])
