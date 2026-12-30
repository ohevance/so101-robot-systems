"""시뮬레이션의 팔을 책상 위의 카메라로 본 윤곽을 만든다.

실제 팔은 플라스틱이 보라색이고 모터와 전선이 검은색이다. 그래서 로봇 파일의 부품을 플라스틱과 모터로 갈라,
플라스틱과 책상이 맞닿은 윤곽만 쓴다. 사진에서는 보라색이 끝나는 곳이 그 윤곽이다. 플라스틱과 모터의 경계는
그늘과 전선 때문에 사진에서 흐리고, 나사 구멍은 몇 픽셀뿐이라 쓰지 않는다.

손목 카메라의 받침은 로봇 파일에 든 것과 실제로 단 것의 모양이 조금 다르다. 그래서 그 뒤의 것을 가리게 그리기는 하지만,
받침 자신의 윤곽은 쓰지 않는다.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import mujoco
import numpy
from camera_over_the_desk import HEIGHT_OF_A_PICTURE, WIDTH_OF_A_PICTURE, CameraOverTheDesk
from so101_table_scene import FILE_OF_THE_SO101_MODEL, NAMES_OF_THE_ARM_JOINTS

NAME_OF_THE_CAMERA = "over the desk"
BODY_OF_THE_CAMERA_MOUNT = "camera_mount"
# 손목의 회전(wrist_roll)과 함께 도는 부품들. 손목이 어느 쪽으로 돌아가 있는지 알기 전에는 윤곽을 쓰지 않는다.
BODIES_THAT_TURN_WITH_THE_ROLL = ("gripper", "moving_jaw_so101_v1")
# 로봇 파일에서 모터의 재질의 이름에 들어 있는 말. 나머지 재질은 모두 플라스틱이다.
WORD_IN_THE_NAMES_OF_THE_MOTORS = "sts3215"
GROUP_OF_THE_VISIBLE_PARTS = 2
NOTHING = -1

# 이보다 많으면 고르게 덜어 낸다.
MOST_POINTS_OF_AN_OUTLINE = 250
# 사진의 가장자리에서 이만큼(픽셀) 안쪽의 윤곽만 쓴다. 사진 밖으로 잘린 곳은 윤곽이 아니다.
MARGIN_OF_THE_PICTURE = 4
# 윤곽의 바깥쪽을 정할 때, 둘레의 이만큼(픽셀)을 고르게 섞어 본다.
RADIUS_OF_THE_SMOOTHING = 3
LEAST_LENGTH_OF_A_NORMAL = 1e-3
# 윤곽의 점의 둘레에서 책상이 차지하는 몫. 곧은 윤곽에서는 절반에 가깝고, 나사 구멍에서는 2할이 안 된다.
LEAST_SHARE_OF_THE_DESK_AROUND = 0.3


@dataclass(frozen=True)
class OutlineOfTheArm:
    """윤곽의 점들. 부품에 붙은 자리(부품의 좌표, m)를 적어 두어, 팔이나 카메라가 움직이면 픽셀을 다시 셈할 수 있다."""

    places_on_the_bodies: numpy.ndarray
    bodies: numpy.ndarray
    pixels: numpy.ndarray
    normals: numpy.ndarray


class ArmInThePictures:
    """시뮬레이션의 팔 하나. 관절 각도와 카메라를 주면 윤곽을 돌려준다."""

    def __init__(self) -> None:
        specification = mujoco.MjSpec.from_file(str(FILE_OF_THE_SO101_MODEL))
        specification.worldbody.add_camera(name=NAME_OF_THE_CAMERA)
        self.model = specification.compile()
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=HEIGHT_OF_A_PICTURE, width=WIDTH_OF_A_PICTURE)
        self.leave_out_the_outlines_of(())
        self.is_plastic = numpy.zeros(self.model.ngeom, dtype=bool)
        for number in range(self.model.ngeom):
            geom = self.model.geom(number)
            if geom.group[0] == GROUP_OF_THE_VISIBLE_PARTS:
                material = self.model.material(geom.matid[0]).name
                self.is_plastic[number] = WORD_IN_THE_NAMES_OF_THE_MOTORS not in material
        self.option = mujoco.MjvOption()
        self.option.geomgroup[:] = 0
        self.option.geomgroup[GROUP_OF_THE_VISIBLE_PARTS] = 1

    def leave_out_the_outlines_of(self, names_of_the_bodies: Sequence[str]) -> None:
        """그 부품들과 손목 카메라의 받침의 윤곽은 쓰지 않는다. 뒤의 것을 가리게 그리기는 한다."""
        names = (BODY_OF_THE_CAMERA_MOUNT, *names_of_the_bodies)
        self.bodies_left_out = [self.model.body(name).id for name in names]

    def close(self) -> None:
        self.renderer.close()

    def bend_to(self, angles: numpy.ndarray) -> None:
        self.data.qpos[: len(NAMES_OF_THE_ARM_JOINTS)] = angles
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_camlight(self.model, self.data)

    def parts_seen_by(self, camera: CameraOverTheDesk, angles: numpy.ndarray) -> numpy.ndarray:
        """픽셀마다 보이는 부품(geom)의 번호. 아무것도 없으면 NOTHING이다."""
        camera.put_into(self.model, NAME_OF_THE_CAMERA)
        self.bend_to(angles)
        self.renderer.update_scene(self.data, NAME_OF_THE_CAMERA, self.option)
        self.renderer.enable_segmentation_rendering()
        seen = self.renderer.render()
        self.renderer.disable_segmentation_rendering()
        is_a_part = seen[..., 1] == mujoco.mjtObj.mjOBJ_GEOM
        return numpy.where(is_a_part, seen[..., 0], NOTHING)

    def plastic_in(self, parts: numpy.ndarray) -> numpy.ndarray:
        """픽셀마다, 플라스틱이 보이는가."""
        return (parts != NOTHING) & self.is_plastic[parts]

    def depths_seen_now(self) -> numpy.ndarray:
        """마지막으로 그린 장면에서 픽셀마다의 깊이(m). 카메라가 보는 쪽으로 잰 거리다."""
        self.renderer.enable_depth_rendering()
        depths = self.renderer.render().copy()
        self.renderer.disable_depth_rendering()
        return depths

    def outline(self, camera: CameraOverTheDesk, angles: numpy.ndarray) -> OutlineOfTheArm:
        parts = self.parts_seen_by(camera, angles)
        depths = self.depths_seen_now()
        rows, columns, normals = edges_between(self.plastic_in(parts), parts == NOTHING)
        is_used = ~numpy.isin(self.model.geom_bodyid[parts[rows, columns]], self.bodies_left_out)
        rows, columns, normals = rows[is_used], columns[is_used], normals[is_used]
        step = max(1, len(rows) // MOST_POINTS_OF_AN_OUTLINE)
        rows, columns, normals = rows[::step], columns[::step], normals[::step]
        pixels = numpy.column_stack([columns, rows]).astype(numpy.float64)
        bodies = self.model.geom_bodyid[parts[rows, columns]]
        from_the_bodies = camera.points_at(pixels, depths[rows, columns]) - self.data.xpos[bodies]
        axes = self.data.xmat[bodies].reshape(-1, 3, 3)
        places = numpy.einsum("nji,nj->ni", axes, from_the_bodies)
        return OutlineOfTheArm(places, bodies, pixels, normals)

    def pixels_of(self, outline: OutlineOfTheArm, camera: CameraOverTheDesk, angles: numpy.ndarray) -> numpy.ndarray:
        """같은 윤곽의 점들이, 그 각도의 팔에서 그 카메라에 찍히는 픽셀. 그림을 그리지 않아 빠르다."""
        self.data.qpos[: len(NAMES_OF_THE_ARM_JOINTS)] = angles
        mujoco.mj_kinematics(self.model, self.data)
        axes = self.data.xmat[outline.bodies].reshape(-1, 3, 3)
        points = numpy.einsum("nij,nj->ni", axes, outline.places_on_the_bodies) + self.data.xpos[outline.bodies]
        return camera.pixels_of(points)


def edges_between(
    is_there: numpy.ndarray, is_the_desk: numpy.ndarray
) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    """책상과 맞닿은 물건의 픽셀의 행과 열, 그리고 책상 쪽을 향한 길이 1의 방향(가로, 세로)."""
    is_next_to_the_desk = (
        numpy.roll(is_the_desk, 1, axis=0)
        | numpy.roll(is_the_desk, -1, axis=0)
        | numpy.roll(is_the_desk, 1, axis=1)
        | numpy.roll(is_the_desk, -1, axis=1)
    )
    share_of_the_desk = smoothed(is_the_desk.astype(numpy.float64))
    is_an_edge = is_there & is_next_to_the_desk & (share_of_the_desk > LEAST_SHARE_OF_THE_DESK_AROUND)
    is_an_edge[:MARGIN_OF_THE_PICTURE] = False
    is_an_edge[-MARGIN_OF_THE_PICTURE:] = False
    is_an_edge[:, :MARGIN_OF_THE_PICTURE] = False
    is_an_edge[:, -MARGIN_OF_THE_PICTURE:] = False
    down, across = numpy.gradient(smoothed(share_of_the_desk))
    rows, columns = numpy.nonzero(is_an_edge)
    normals = numpy.column_stack([across[rows, columns], down[rows, columns]])
    lengths = numpy.linalg.norm(normals, axis=1)
    is_clear = lengths > LEAST_LENGTH_OF_A_NORMAL
    return rows[is_clear], columns[is_clear], normals[is_clear] / lengths[is_clear, None]


def smoothed(values: numpy.ndarray) -> numpy.ndarray:
    """픽셀마다, 둘레의 네모 안의 평균."""
    width = 2 * RADIUS_OF_THE_SMOOTHING + 1
    for axis in (0, 1):
        margins = [(0, 0), (0, 0)]
        margins[axis] = (RADIUS_OF_THE_SMOOTHING + 1, RADIUS_OF_THE_SMOOTHING)
        sums = numpy.cumsum(numpy.pad(values, margins, mode="edge"), axis=axis)
        last = numpy.take(sums, range(width, sums.shape[axis]), axis=axis)
        first = numpy.take(sums, range(sums.shape[axis] - width), axis=axis)
        values = (last - first) / width
    return values
