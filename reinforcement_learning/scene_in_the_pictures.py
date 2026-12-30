"""실제 책상의 사진 여러 장에서, 시뮬레이션의 책상을 사진과 같게 만드는 값들을 찾는다(Real2Sim).

찾는 것
  - 카메라: 초점 거리, 자리, 방향.
  - 관절의 영점: 실제 팔이 읽은 각도에 얼마를 더해야 로봇 파일의 각도가 되는가. LeRobot의 영점은 사람이 팔을 가운데
    자세로 놓고 정한 것이라, 로봇 파일의 영점과 몇 도씩 다르다. 받침의 회전(shoulder_pan)은 찾지 않는다. 받침과 카메라를
    함께 돌리면 사진이 같아서, 사진으로는 정할 수 없다. 그래서 받침이 읽은 각도를 그대로 팔의 앞으로 삼는다.
  - 카메라의 지연: 사진이 관절의 기록보다 몇 스텝 늦은 순간의 것인가.
  - 상자와 블록의 자리와 방향.

찾는 법(윤곽 맞추기)
  1. 지금의 값으로 팔, 상자, 블록의 윤곽을 그린다.
  2. 윤곽의 점마다, 사진에서 그 색이 끝나는 곳까지의 거리를 바깥쪽 방향으로 잰다.
  3. 그 거리들이 가장 작아지게 값들을 함께 고친다(가우스-뉴턴). 전선에 가려져 크게 어긋난 점은 가볍게 본다.
  4. 1~3을 되풀이한다.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy
from arm_in_the_pictures import ArmInThePictures, OutlineOfTheArm
from brick_on_the_desk import (
    BLOCK,
    BOX,
    OutlineOfABrick,
    PlaceOnTheDesk,
    SizeOfABrick,
    outline_of,
    pixels_of_the_outline,
)
from camera_over_the_desk import NUMBERS_OF_A_CAMERA, CameraOverTheDesk
from colors_in_a_picture import (
    BRIGHTEST_OF_THE_BOX,
    LEAST_SHARE_OF_PURPLE,
    LEAST_SHARE_OF_RED,
    darkness,
    distances_to_the_edges,
    is_inside_the_picture,
    share_of_purple,
    share_of_red,
    values_at,
)
from joint_records_of_the_follower import JointRecord
from motors_of_the_so101 import NUMBER_OF_MOTORS

NUMBERS_OF_A_PLACE = 3
NUMBERS_OF_THE_COLORS = 3
INDEX_OF_THE_FIRST_ZERO = 1
NUMBERS_OF_THE_ZEROS = NUMBER_OF_MOTORS - INDEX_OF_THE_FIRST_ZERO
# 값들을 한 줄로 적는 차례: 카메라, 영점 다섯, 지연, 색의 경계의 치우침 셋, 상자, 블록들.
FIRST_ZERO = NUMBERS_OF_A_CAMERA
DELAY = FIRST_ZERO + NUMBERS_OF_THE_ZEROS
FIRST_COLOR = DELAY + 1
FIRST_OF_THE_BOX = FIRST_COLOR + NUMBERS_OF_THE_COLORS
FIRST_OF_THE_BLOCKS = FIRST_OF_THE_BOX + NUMBERS_OF_A_PLACE
PURPLE, RED, DARK = 0, 1, 2

# 값마다의 크기. 이 크기의 1/1,000만큼 바꿔 기울기를 잰다.
SIZE_OF_THE_FOCAL_LENGTH = 100.0
SIZE_OF_AN_ANGLE = 0.1
SIZE_OF_A_LENGTH = 0.05
SIZE_OF_THE_DELAY = 1.0
SHARE_OF_THE_SIZE_TO_TRY = 1e-3

# 찾기 전에 아는 것. 사진이 정하지 못하는 값만 이것이 정하고, 사진이 정하는 값에는 거의 영향이 없다.
SPREAD_OF_THE_ZEROS = float(numpy.deg2rad(5.0))
SPREAD_OF_THE_DELAY = 3.0
SPREAD_OF_THE_COLOR_EDGES = 1.0
# 사람은 블록을 책상과 나란히 놓았다. 사진 밖으로 잘려 방향이 보이지 않는 블록은 이것이 방향을 정한다.
SPREAD_OF_THE_TURN_OF_A_BLOCK = float(numpy.deg2rad(5.0))

# 어긋남이 '가운데값의 4배쯤'을 넘는 점은 쓰지 않는다(Tukey의 biweight).
LEAST_SPREAD_OF_THE_DISTANCES = 0.7
SPREADS_FROM_THE_MEDIAN = 1.4826
SPREADS_THAT_COUNT = 4.0
FEWEST_POINTS_OF_A_PICTURE = 20
# 블록의 바로 바깥이 팔의 색이면, 팔에 가려진 것이지 블록의 끝이 아니다.
PIXELS_BEYOND_THE_EDGE = 3.0
MARGIN_OF_THE_PICTURE = 3.0
FIRST_STEP = 0

NAMES_OF_THE_ZEROS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


@dataclass(frozen=True)
class PictureOfTheDesk:
    """에피소드의 그 스텝에 찍은 사진과, 거기서 셈한 색의 몫."""

    number_of_the_episode: int
    step: int
    purple: numpy.ndarray
    red: numpy.ndarray
    dark: numpy.ndarray


def picture_of_the_desk(number_of_the_episode: int, step: int, pixels: numpy.ndarray) -> PictureOfTheDesk:
    return PictureOfTheDesk(
        number_of_the_episode, step, share_of_purple(pixels), share_of_red(pixels), darkness(pixels)
    )


@dataclass(frozen=True)
class SceneInThePictures:
    """사진에서 찾은 값들. zeros는 관절 여섯의 순서로, 읽은 각도에 더할 각도(rad)다."""

    camera: CameraOverTheDesk
    zeros: tuple[float, ...]
    steps_of_the_delay: float
    place_of_the_box: PlaceOnTheDesk
    places_of_the_blocks: dict[int, PlaceOnTheDesk]
    # 색이 끝나는 곳이 실제 윤곽보다 바깥에 있는 만큼(픽셀). 팔, 블록, 상자.
    edges_of_the_colors: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def as_numbers(self) -> numpy.ndarray:
        numbers = [
            self.camera.as_numbers(),
            self.zeros[INDEX_OF_THE_FIRST_ZERO:],
            [self.steps_of_the_delay],
            self.edges_of_the_colors,
            self.place_of_the_box.as_numbers(),
        ]
        numbers.extend(place.as_numbers() for place in self.places_of_the_blocks.values())
        return numpy.concatenate(numbers)

    def with_numbers(self, numbers: numpy.ndarray) -> "SceneInThePictures":
        values = numbers.tolist()
        places = {}
        for order, episode in enumerate(self.places_of_the_blocks):
            first = FIRST_OF_THE_BLOCKS + order * NUMBERS_OF_A_PLACE
            places[episode] = PlaceOnTheDesk(*values[first : first + NUMBERS_OF_A_PLACE])
        return SceneInThePictures(
            camera=self.camera.with_numbers(numbers[:NUMBERS_OF_A_CAMERA]),
            zeros=(self.zeros[0], *values[FIRST_ZERO:DELAY]),
            steps_of_the_delay=values[DELAY],
            place_of_the_box=PlaceOnTheDesk(*values[FIRST_OF_THE_BOX:FIRST_OF_THE_BLOCKS]),
            places_of_the_blocks=places,
            edges_of_the_colors=tuple(values[FIRST_COLOR:FIRST_OF_THE_BOX]),
        )

    def angles_in(self, picture: PictureOfTheDesk, records: dict[int, JointRecord]) -> numpy.ndarray:
        """그 사진이 찍힌 순간의 관절 각도(로봇 파일의 각도). 스텝과 스텝의 사이는 이어서 셈한다."""
        measured = records[picture.number_of_the_episode].measured
        moment = min(max(picture.step - self.steps_of_the_delay, 0.0), len(measured) - 1.0)
        before = int(moment)
        after = min(before + 1, len(measured) - 1)
        share = moment - before
        return (1.0 - share) * measured[before] + share * measured[after] + numpy.asarray(self.zeros)


def sizes_of_the_numbers(scene: SceneInThePictures) -> numpy.ndarray:
    """값마다의 크기. 단위가 다른 값들을 같은 자로 다루려는 것이다."""
    of_a_place = [SIZE_OF_A_LENGTH, SIZE_OF_A_LENGTH, SIZE_OF_AN_ANGLE]
    sizes = [SIZE_OF_THE_FOCAL_LENGTH] + [SIZE_OF_AN_ANGLE] * 3 + [SIZE_OF_A_LENGTH] * 3
    sizes += [SIZE_OF_AN_ANGLE] * NUMBERS_OF_THE_ZEROS + [SIZE_OF_THE_DELAY] + [1.0] * NUMBERS_OF_THE_COLORS
    sizes += of_a_place * (1 + len(scene.places_of_the_blocks))
    return numpy.array(sizes)


@dataclass(frozen=True)
class Misfit:
    """사진 한 장에서 물건 하나의 어긋남.

    distances는 점마다, 지금의 윤곽에서 색이 끝나는 곳까지 바깥쪽으로 잰 거리(픽셀)다.
    pixels_with는 값들을 바꾼 장면에서 같은 점들이 찍히는 픽셀을 돌려준다.
    """

    distances: numpy.ndarray
    normals: numpy.ndarray
    pixels: numpy.ndarray
    pixels_with: Callable[[SceneInThePictures], numpy.ndarray]
    numbers_that_matter: list[int]
    index_of_the_color: int


class SearchOfTheScene:
    """사진들과 관절의 기록을 갖고, 장면의 값들을 고쳐 간다."""

    def __init__(self, arm: ArmInThePictures, records: list[JointRecord]) -> None:
        self.arm = arm
        self.records = {record.number_of_the_episode: record for record in records}

    def misfit_of_the_arm(self, picture: PictureOfTheDesk, scene: SceneInThePictures, reach: float) -> Misfit:
        outline = self.arm.outline(scene.camera, scene.angles_in(picture, self.records))
        distances = distances_to_the_edges(
            picture.purple, LEAST_SHARE_OF_PURPLE, outline.pixels, outline.normals, reach
        )
        is_found = numpy.isfinite(distances)
        kept = OutlineOfTheArm(
            outline.places_on_the_bodies[is_found],
            outline.bodies[is_found],
            outline.pixels[is_found],
            outline.normals[is_found],
        )

        def pixels_with(changed: SceneInThePictures) -> numpy.ndarray:
            return self.arm.pixels_of(kept, changed.camera, changed.angles_in(picture, self.records))

        numbers = list(range(FIRST_COLOR))
        return Misfit(distances[is_found], kept.normals, kept.pixels, pixels_with, numbers, PURPLE)

    def misfit_of_the_box(self, picture: PictureOfTheDesk, scene: SceneInThePictures, reach: float) -> Misfit:
        numbers = [*range(NUMBERS_OF_A_CAMERA), *range(FIRST_OF_THE_BOX, FIRST_OF_THE_BLOCKS)]

        def place_in(changed: SceneInThePictures) -> PlaceOnTheDesk:
            return changed.place_of_the_box

        return self.misfit_of_a_brick(picture, scene, reach, (BOX, place_in, numbers, DARK))

    def misfit_of_the_block(self, picture: PictureOfTheDesk, scene: SceneInThePictures, reach: float) -> Misfit:
        episode = picture.number_of_the_episode
        first = FIRST_OF_THE_BLOCKS + list(scene.places_of_the_blocks).index(episode) * NUMBERS_OF_A_PLACE
        numbers = [*range(NUMBERS_OF_A_CAMERA), *range(first, first + NUMBERS_OF_A_PLACE)]

        def place_in(changed: SceneInThePictures) -> PlaceOnTheDesk:
            return changed.places_of_the_blocks[episode]

        return self.misfit_of_a_brick(picture, scene, reach, (BLOCK, place_in, numbers, RED))

    def misfit_of_a_brick(
        self,
        picture: PictureOfTheDesk,
        scene: SceneInThePictures,
        reach: float,
        brick: tuple[SizeOfABrick, Callable[[SceneInThePictures], PlaceOnTheDesk], list[int], int],
    ) -> Misfit:
        size, place_in, numbers, index_of_the_color = brick
        outline = outline_of(size, place_in(scene), scene.camera)
        shares, least_share = picture.red, LEAST_SHARE_OF_RED
        if index_of_the_color == DARK:
            shares, least_share = picture.dark, -BRIGHTEST_OF_THE_BOX
        distances = distances_to_the_edges(shares, least_share, outline.pixels, outline.normals, reach)
        beyond = outline.pixels + outline.normals * (numpy.nan_to_num(distances)[:, None] + PIXELS_BEYOND_THE_EDGE)
        is_used = (
            numpy.isfinite(distances)
            & is_inside_the_picture(beyond, shares.shape, MARGIN_OF_THE_PICTURE)
            & (values_at(picture.purple, beyond) < LEAST_SHARE_OF_PURPLE)
        )
        kept = OutlineOfABrick(
            outline.first_corners[is_used],
            outline.second_corners[is_used],
            outline.shares[is_used],
            outline.pixels[is_used],
            outline.normals[is_used],
        )

        def pixels_with(changed: SceneInThePictures) -> numpy.ndarray:
            return pixels_of_the_outline(kept, size, place_in(changed), changed.camera)

        return Misfit(distances[is_used], kept.normals, kept.pixels, pixels_with, numbers, index_of_the_color)

    def misfits_in(
        self, picture: PictureOfTheDesk, scene: SceneInThePictures, reach: float, numbers_to_change: numpy.ndarray
    ) -> list[Misfit]:
        """사진 한 장에서 견줄 것들. 상자와 블록은 팔이 움직이기 전의 첫 사진에서만 본다.

        카메라와 영점을 바꾸지 않을 때는 팔을 견줄 까닭이 없다. 팔을 그리는 데 시간이 가장 많이 든다.
        """
        misfits = []
        if numbers_to_change[:FIRST_COLOR].any():
            misfits.append(self.misfit_of_the_arm(picture, scene, reach))
        if picture.step == FIRST_STEP and picture.number_of_the_episode in scene.places_of_the_blocks:
            misfits.append(self.misfit_of_the_box(picture, scene, reach))
            misfits.append(self.misfit_of_the_block(picture, scene, reach))
        return misfits

    def improve(
        self,
        scene: SceneInThePictures,
        pictures: list[PictureOfTheDesk],
        what_is_known: SceneInThePictures,
        reach: float,
        numbers_to_change: numpy.ndarray,
    ) -> SceneInThePictures:
        """값들을 한 번 고친다. numbers_to_change가 참인 값만 바꾼다. 사진에 나오지 않는 블록은 그대로 둔다."""
        numbers = scene.as_numbers()
        sizes = sizes_of_the_numbers(scene)
        matrix = numpy.diag(strengths_of_what_is_known(scene) * sizes**2)
        vector = strengths_of_what_is_known(scene) * sizes * (what_is_known.as_numbers() - numbers)
        for picture in pictures:
            for misfit in self.misfits_in(picture, scene, reach, numbers_to_change):
                if len(misfit.distances) < FEWEST_POINTS_OF_A_PICTURE:
                    continue
                slopes = slopes_of(misfit, scene, sizes)
                distances = misfit.distances - numbers[FIRST_COLOR + misfit.index_of_the_color]
                weights = weights_of(distances)
                matrix += slopes.T @ (weights[:, None] * slopes)
                vector += slopes.T @ (weights * distances)
        is_seen = numpy.diag(matrix) > 0.0
        chosen = numpy.flatnonzero(numbers_to_change & is_seen)
        change = numpy.zeros_like(numbers)
        change[chosen] = numpy.linalg.solve(matrix[numpy.ix_(chosen, chosen)], vector[chosen])
        return scene.with_numbers(numbers + change * sizes)


def slopes_of(misfit: Misfit, scene: SceneInThePictures, sizes: numpy.ndarray) -> numpy.ndarray:
    """값마다, 그 값을 제 크기만큼 키우면 윤곽의 점들이 바깥쪽으로 얼마나 가는가(픽셀)."""
    numbers = scene.as_numbers()
    slopes = numpy.zeros((len(misfit.distances), len(numbers)))
    for index in misfit.numbers_that_matter:
        changed = numbers.copy()
        changed[index] += SHARE_OF_THE_SIZE_TO_TRY * sizes[index]
        moved = misfit.pixels_with(scene.with_numbers(changed)) - misfit.pixels
        slopes[:, index] = (moved * misfit.normals).sum(axis=1) / SHARE_OF_THE_SIZE_TO_TRY
    slopes[:, FIRST_COLOR + misfit.index_of_the_color] = 1.0
    return slopes


def weights_of(distances: numpy.ndarray) -> numpy.ndarray:
    """크게 어긋난 점은 가볍게 본다. 어긋남의 흩어짐이 큰 사진의 점들도 가볍게 본다."""
    spread = max(LEAST_SPREAD_OF_THE_DISTANCES, SPREADS_FROM_THE_MEDIAN * float(numpy.median(numpy.abs(distances))))
    shares = distances / (SPREADS_THAT_COUNT * spread)
    return numpy.clip(1.0 - shares**2, 0.0, None) ** 2 / spread**2


def strengths_of_what_is_known(scene: SceneInThePictures) -> numpy.ndarray:
    """값마다, 찾기 전에 아는 것을 얼마나 믿는가(흩어짐의 제곱의 역수). 0이면 모르는 것이다."""
    strengths = numpy.zeros(len(scene.as_numbers()))
    strengths[FIRST_ZERO:DELAY] = 1.0 / SPREAD_OF_THE_ZEROS**2
    strengths[DELAY] = 1.0 / SPREAD_OF_THE_DELAY**2
    strengths[FIRST_COLOR:FIRST_OF_THE_BOX] = 1.0 / SPREAD_OF_THE_COLOR_EDGES**2
    strengths[FIRST_OF_THE_BLOCKS + 2 :: NUMBERS_OF_A_PLACE] = 1.0 / SPREAD_OF_THE_TURN_OF_A_BLOCK**2
    return strengths


def save_the_scene(scene: SceneInThePictures, path: Path, facts: dict[str, object]) -> None:
    degrees = numpy.rad2deg(scene.zeros).round(3).tolist()
    contents = {
        "camera": {
            "focal_length_in_pixels": round(scene.camera.focal_length, 2),
            "turn": [round(value, 6) for value in scene.camera.turn],
            "shift_in_meters": [round(value, 6) for value in scene.camera.shift],
            "width": scene.camera.width,
            "height": scene.camera.height,
        },
        "degrees_to_add_to_the_measured_angles": dict(zip(NAMES_OF_THE_ZEROS, degrees, strict=True)),
        "steps_of_the_delay": round(scene.steps_of_the_delay, 3),
        "edges_of_the_colors_in_pixels": [round(value, 3) for value in scene.edges_of_the_colors],
        "place_of_the_box": numbers_of_a_place(scene.place_of_the_box),
        "places_of_the_blocks": {
            str(episode): numbers_of_a_place(place) for episode, place in scene.places_of_the_blocks.items()
        },
        "facts": facts,
    }
    path.write_text(json.dumps(contents, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def numbers_of_a_place(place: PlaceOnTheDesk) -> dict[str, float]:
    return {
        "forward": round(place.forward, 5),
        "left": round(place.left, 5),
        "turn_in_degrees": round(float(numpy.rad2deg(place.turn)), 2),
    }


def place_from(numbers: dict[str, float]) -> PlaceOnTheDesk:
    return PlaceOnTheDesk(numbers["forward"], numbers["left"], float(numpy.deg2rad(numbers["turn_in_degrees"])))


def load_the_scene(path: Path) -> SceneInThePictures:
    contents = json.loads(path.read_text(encoding="utf-8"))
    camera = contents["camera"]
    zeros = contents["degrees_to_add_to_the_measured_angles"]
    return SceneInThePictures(
        camera=CameraOverTheDesk(
            camera["focal_length_in_pixels"],
            tuple(camera["turn"]),
            tuple(camera["shift_in_meters"]),
            camera["width"],
            camera["height"],
        ),
        zeros=tuple(float(numpy.deg2rad(zeros[name])) for name in NAMES_OF_THE_ZEROS),
        steps_of_the_delay=contents["steps_of_the_delay"],
        place_of_the_box=place_from(contents["place_of_the_box"]),
        places_of_the_blocks={
            int(episode): place_from(numbers) for episode, numbers in contents["places_of_the_blocks"].items()
        },
        edges_of_the_colors=tuple(contents["edges_of_the_colors_in_pixels"]),
    )


def without_the_blocks(scene: SceneInThePictures) -> SceneInThePictures:
    return replace(scene, places_of_the_blocks={})
