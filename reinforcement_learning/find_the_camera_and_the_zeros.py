"""실제 책상의 사진과 관절의 기록에서 카메라의 자리, 관절의 영점, 블록과 상자의 자리를 찾는다(Real2Sim).

재기 전에 정한 기준
  1. 값을 찾는 데 쓰지 않은 사진에서, 시뮬레이션의 팔의 윤곽과 사진의 팔의 윤곽이 어긋난 거리의 가운데값이 3픽셀 이하다.
     이 카메라에서 3픽셀은 책상에서 2.5mm쯤이고, 집게와 블록 사이의 여유(한쪽에 1cm쯤)보다 훨씬 작다.
  2. 답을 아는 사진(시뮬레이션이 그린 것)에서 같은 방법으로 찾은 영점의 오차가 1도 이하, 블록의 자리의 오차가 3mm 이하다
     (tests/test_camera_and_zeros.py).

차례
  1. 카메라의 자리를 어림한다. 자리와 방향의 격자에서, 보라색과 시뮬레이션의 팔이 가장 많이 겹치는 카메라를 고른다.
  2. 손목의 회전(wrist_roll)은 90도씩 네 가지를 견줘 고른다. 영점이 몇 도가 아니라 90도 다를 수 있다.
  3. 찾는 쪽의 사진으로 모든 값을 함께 맞춘다. 처음에는 멀리(40픽셀)까지, 나중에는 가까이(10픽셀)만 본다.
  4. 확인하는 쪽의 사진에서 어긋난 거리를 잰다. 카메라와 영점은 그대로 두고 블록의 자리만 사진마다 찾는다.

사진의 이름은 <카메라>_episode_<번호>_step_<스텝>.jpg다. 이 데이터셋에서는 두 카메라의 이름이 서로 바뀌어 있다.
위에서 내려다본 것이 wrist, 손목에서 본 것이 top이다.

실행: python find_the_camera_and_the_zeros.py --pictures <사진의 폴더> --output <결과 폴더>
"""

import argparse
import csv
import itertools
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy
from arm_in_the_pictures import BODIES_THAT_TURN_WITH_THE_ROLL, ArmInThePictures
from brick_on_the_desk import BLOCK, BOX, PlaceOnTheDesk, outline_of
from camera_over_the_desk import CameraOverTheDesk, camera_that_looks_at
from colors_in_a_picture import (
    BRIGHTEST_OF_THE_BOX,
    LEAST_SHARE_OF_PURPLE,
    LEAST_SHARE_OF_RED,
    distances_to_the_edges,
)
from joint_records_of_the_follower import LIMITS_OF_THE_REAL_JAW, JointRecord, records_of_the_real_arm
from PIL import Image
from scene_in_the_pictures import (
    FIRST_OF_THE_BLOCKS,
    FIRST_STEP,
    FIRST_ZERO,
    NAMES_OF_THE_ZEROS,
    PictureOfTheDesk,
    SceneInThePictures,
    SearchOfTheScene,
    picture_of_the_desk,
    save_the_scene,
)

NAME_OF_THE_CAMERA_FROM_ABOVE = "wrist"
PATTERN_OF_A_NAME = re.compile(r"(?P<camera>\w+?)_episode_(?P<episode>\d+)_step_(?P<step>\d+)")
NAME_OF_THE_SCENE_FILE = "scene_of_the_pictures.json"
NAME_OF_THE_TABLE = "misfits_of_the_pictures.csv"

LARGEST_MISFIT_IN_PIXELS = 3.0

# 카메라의 자리를 어림할 때 견주는 값들(m, 픽셀). 카메라는 받침의 위쪽에서 책상의 가운데를 본다.
DISTANCES_AHEAD_TO_TRY = (-0.10, 0.0)
HEIGHTS_TO_TRY = (0.35, 0.45, 0.55)
PLACES_LOOKED_AT_AHEAD_TO_TRY = (0.28, 0.36)
PLACES_LOOKED_AT_TO_THE_LEFT_TO_TRY = (-0.06, 0.0, 0.06, 0.12)
FOCAL_LENGTHS_TO_TRY = (550.0, 650.0)
ROLLS_TO_TRY_IN_DEGREES = (0.0, 90.0, 180.0, -90.0)
PICTURES_TO_GUESS_WITH = 6

# 물건의 자리를 어림할 때 견주는 격자(m).
STEP_OF_THE_PLACES = 0.01
NEAREST_PLACE, FARTHEST_PLACE = 0.18, 0.42
FARTHEST_TO_THE_LEFT, FARTHEST_TO_THE_RIGHT = 0.32, -0.28
REACH_FOR_A_PLACE = 12.0
FEWEST_RED_PIXELS = 60

REACHES_WITHOUT_THE_GRIPPER = (40.0, 40.0, 30.0, 20.0)
REACHES_WITH_EVERYTHING = (20.0, 20.0, 15.0, 15.0, 10.0)
MOST_ROUNDS_MORE = 15
SMALL_CHANGE_OF_A_ZERO = float(numpy.deg2rad(0.1))
SMALL_CHANGE_OF_THE_FOCAL_LENGTH = 1.0
REACHES_FOR_THE_BLOCKS = (10.0, 10.0, 10.0, 10.0)
REACH_OF_THE_CHECK = 20.0
# 값들을 한 줄로 적을 때, 손목의 회전과 집게의 영점의 자리.
ZERO_OF_THE_ROLL = FIRST_ZERO + 3
ZERO_OF_THE_JAW = FIRST_ZERO + 4
INDEX_OF_THE_ROLL = 4


@dataclass(frozen=True)
class ResultOfAPicture:
    """사진 한 장에서, 팔의 윤곽이 어긋난 거리의 가운데값(픽셀)과 겹친 몫."""

    picture: PictureOfTheDesk
    misfit_of_the_arm: float
    overlap_of_the_arm: float


def read_the_pictures(
    folder: Path, name_of_the_camera: str, numbers_of_the_episodes: set[int]
) -> list[PictureOfTheDesk]:
    pictures = []
    for path in sorted(folder.glob("*.jpg")):
        name = PATTERN_OF_A_NAME.fullmatch(path.stem)
        if name is None or name["camera"] != name_of_the_camera or int(name["episode"]) not in numbers_of_the_episodes:
            continue
        with Image.open(path) as image:
            pixels = numpy.asarray(image.convert("RGB"))
        pictures.append(picture_of_the_desk(int(name["episode"]), int(name["step"]), pixels))
    return pictures


def halves_by_episode(pictures: list[PictureOfTheDesk]) -> tuple[list[PictureOfTheDesk], list[PictureOfTheDesk]]:
    """에피소드를 번갈아 둘로 나눈다. 앞의 것은 찾는 데, 뒤의 것은 확인하는 데 쓴다.

    팔이 움직이는 사진은 몇몇 에피소드에만 있어서, 그 에피소드들끼리 따로 번갈아 나눈다.
    """
    moving = sorted({picture.number_of_the_episode for picture in pictures if picture.step != FIRST_STEP})
    still = sorted({picture.number_of_the_episode for picture in pictures} - set(moving))
    to_find = set(moving[0::2]) | set(still[0::2])
    return (
        [picture for picture in pictures if picture.number_of_the_episode in to_find],
        [picture for picture in pictures if picture.number_of_the_episode not in to_find],
    )


def overlap_of_the_arm(search: SearchOfTheScene, scene: SceneInThePictures, picture: PictureOfTheDesk) -> float:
    """시뮬레이션의 팔이 보이는 곳과 사진의 보라색이 겹친 넓이 / 둘 가운데 하나라도 있는 넓이."""
    parts = search.arm.parts_seen_by(scene.camera, scene.angles_in(picture, search.records))
    is_drawn = search.arm.plastic_in(parts)
    is_purple = picture.purple >= LEAST_SHARE_OF_PURPLE
    return float((is_drawn & is_purple).sum() / max((is_drawn | is_purple).sum(), 1))


def average_overlap(search: SearchOfTheScene, scene: SceneInThePictures, pictures: Sequence[PictureOfTheDesk]) -> float:
    return float(numpy.mean([overlap_of_the_arm(search, scene, picture) for picture in pictures]))


def some_of(pictures: list[PictureOfTheDesk], number: int) -> list[PictureOfTheDesk]:
    """팔이 움직이는 사진 가운데 몇 장을 고르게 고른다."""
    moving = [picture for picture in pictures if picture.step != FIRST_STEP]
    places = numpy.linspace(0, len(moving) - 1, min(number, len(moving))).astype(int)
    return [moving[place] for place in places]


def cameras_to_try() -> list[CameraOverTheDesk]:
    cameras = []
    for ahead, height, ahead_of_the_look, left_of_the_look, focal_length in itertools.product(
        DISTANCES_AHEAD_TO_TRY,
        HEIGHTS_TO_TRY,
        PLACES_LOOKED_AT_AHEAD_TO_TRY,
        PLACES_LOOKED_AT_TO_THE_LEFT_TO_TRY,
        FOCAL_LENGTHS_TO_TRY,
    ):
        position, place_looked_at = (ahead, 0.0, height), (ahead_of_the_look, left_of_the_look, 0.0)
        cameras.append(camera_that_looks_at(position, place_looked_at, focal_length))
    return cameras


def guess_the_camera(search: SearchOfTheScene, pictures: list[PictureOfTheDesk]) -> SceneInThePictures:
    """영점은 0으로 두고, 격자의 카메라 가운데 팔이 가장 많이 겹치는 것을 고른다."""
    chosen = some_of(pictures, PICTURES_TO_GUESS_WITH)
    zeros = (0.0,) * len(search.arm.data.qpos)
    nowhere = PlaceOnTheDesk(0.0, 0.0, 0.0)
    scenes = [SceneInThePictures(camera, zeros, 0.0, nowhere, {}) for camera in cameras_to_try()]
    overlaps = [average_overlap(search, scene, chosen) for scene in scenes]
    best = int(numpy.argmax(overlaps))
    print(f"      카메라 {len(scenes)}가지 가운데 {best + 1}번째에서 팔이 {overlaps[best]:.2f} 겹침", flush=True)
    return scenes[best]


def improved(
    search: SearchOfTheScene,
    scene: SceneInThePictures,
    pictures: list[PictureOfTheDesk],
    reaches: Sequence[float],
    numbers_to_change: numpy.ndarray,
) -> SceneInThePictures:
    """적어 준 거리만큼씩 보며 고친 뒤, 마지막 거리에서 값이 거의 바뀌지 않을 때까지 더 고친다.

    더 고칠 때는 셈한 것의 절반만 고친다. 다 고치면 집게의 영점이 1.1도와 2.1도 사이를 끝없이 오간다.
    """
    what_is_known = scene
    for number, reach in enumerate((*reaches, *reaches[-1:] * MOST_ROUNDS_MORE)):
        before = scene
        scene = search.improve(scene, pictures, what_is_known, reach, numbers_to_change)
        if number >= len(reaches):
            scene = halfway_between(before, scene)
        print(
            f"      {reach:.0f}픽셀까지 봄 | 초점 거리 {scene.camera.focal_length:.0f}픽셀, "
            f"더할 각도 {numpy.rad2deg(scene.zeros[1:]).round(1).tolist()}도, 지연 {scene.steps_of_the_delay:.1f}스텝",
            flush=True,
        )
        if reach == reaches[-1] and is_almost_the_same(before, scene):
            break
    return scene


def halfway_between(before: SceneInThePictures, after: SceneInThePictures) -> SceneInThePictures:
    return before.with_numbers((before.as_numbers() + after.as_numbers()) / 2)


def is_almost_the_same(before: SceneInThePictures, after: SceneInThePictures) -> bool:
    """한 번 고쳐도 영점과 카메라가 거의 그대로인가."""
    largest_change = float(numpy.max(numpy.abs(numpy.subtract(after.zeros, before.zeros))))
    change_of_the_focal_length = abs(after.camera.focal_length - before.camera.focal_length)
    return largest_change < SMALL_CHANGE_OF_A_ZERO and change_of_the_focal_length < SMALL_CHANGE_OF_THE_FOCAL_LENGTH


def everything_in(scene: SceneInThePictures) -> numpy.ndarray:
    return numpy.ones(len(scene.as_numbers()), dtype=bool)


def everything_but_the_gripper(scene: SceneInThePictures) -> numpy.ndarray:
    """손목의 회전과 집게의 영점은 아직 모른다. 그대로 두고, 집게의 윤곽도 보지 않고, 나머지를 먼저 찾는다."""
    numbers = everything_in(scene)
    numbers[[ZERO_OF_THE_ROLL, ZERO_OF_THE_JAW]] = False
    return numbers


def only_the_blocks(scene: SceneInThePictures) -> numpy.ndarray:
    numbers = numpy.zeros(len(scene.as_numbers()), dtype=bool)
    numbers[FIRST_OF_THE_BLOCKS:] = True
    return numbers


def with_the_roll(scene: SceneInThePictures, degrees: float) -> SceneInThePictures:
    zeros = list(scene.zeros)
    zeros[INDEX_OF_THE_ROLL] = float(numpy.deg2rad(degrees))
    return replace(scene, zeros=tuple(zeros))


def choose_the_roll(
    search: SearchOfTheScene, scene: SceneInThePictures, pictures: list[PictureOfTheDesk]
) -> SceneInThePictures:
    """손목을 90도씩 돌려 가며, 팔이 가장 많이 겹치는 것을 고른다. 손목 카메라의 받침이 어느 쪽에 있는지가 가른다."""
    moving = [picture for picture in pictures if picture.step != FIRST_STEP]
    best_scene, best_overlap = scene, -1.0
    for degrees in ROLLS_TO_TRY_IN_DEGREES:
        turned = with_the_roll(scene, degrees)
        overlap = average_overlap(search, turned, moving)
        print(f"      손목에 {degrees:4.0f}도를 더하면 팔이 {overlap:.3f} 겹침", flush=True)
        if overlap > best_overlap:
            best_scene, best_overlap = turned, overlap
    return best_scene


def places_to_try() -> list[PlaceOnTheDesk]:
    places = []
    for forward in numpy.arange(NEAREST_PLACE, FARTHEST_PLACE, STEP_OF_THE_PLACES):
        for left in numpy.arange(FARTHEST_TO_THE_RIGHT, FARTHEST_TO_THE_LEFT, STEP_OF_THE_PLACES):
            places.append(PlaceOnTheDesk(float(forward), float(left), 0.0))
    return places


def guess_the_place_of_the_box(picture: PictureOfTheDesk, camera: CameraOverTheDesk) -> PlaceOnTheDesk:
    """격자의 자리 가운데, 상자의 윤곽이 사진에서 어두운 곳의 끝과 가장 잘 맞는 자리."""
    best_place = PlaceOnTheDesk(0.0, 0.0, 0.0)
    best_agreement = -1.0
    for place in places_to_try():
        outline = outline_of(BOX, place, camera)
        distances = distances_to_the_edges(
            picture.dark, -BRIGHTEST_OF_THE_BOX, outline.pixels, outline.normals, REACH_FOR_A_PLACE
        )
        misses = numpy.nan_to_num(numpy.abs(distances), nan=REACH_FOR_A_PLACE)
        agreement = float(numpy.mean(1.0 - misses / REACH_FOR_A_PLACE))
        if agreement > best_agreement:
            best_place, best_agreement = place, agreement
    return best_place


def guess_the_place_of_the_block(
    picture: PictureOfTheDesk, camera: CameraOverTheDesk, place_of_the_box: PlaceOnTheDesk
) -> PlaceOnTheDesk | None:
    """빨간 픽셀들이 놓인 곳의 가운데. 앞의 시범에서 상자에 넣은 블록은 뺀다. 빨간 곳이 거의 없으면 None이다."""
    rows, columns = numpy.nonzero(picture.red >= LEAST_SHARE_OF_RED)
    points = camera.points_on_the_desk(numpy.column_stack([columns, rows]).astype(numpy.float64), BLOCK.height / 2)
    is_on_the_desk = (
        (points[:, 0] > NEAREST_PLACE)
        & (points[:, 0] < FARTHEST_PLACE)
        & (points[:, 1] > FARTHEST_TO_THE_RIGHT)
        & (points[:, 1] < FARTHEST_TO_THE_LEFT)
    )
    is_in_the_box = (numpy.abs(points[:, 0] - place_of_the_box.forward) < BOX.length_ahead / 2) & (
        numpy.abs(points[:, 1] - place_of_the_box.left) < BOX.length_to_the_side / 2
    )
    kept = points[is_on_the_desk & ~is_in_the_box]
    if len(kept) < FEWEST_RED_PIXELS:
        return None
    forward, left, _ = numpy.median(kept, axis=0)
    return PlaceOnTheDesk(float(forward), float(left), 0.0)


def with_the_things_on_the_desk(scene: SceneInThePictures, pictures: list[PictureOfTheDesk]) -> SceneInThePictures:
    """팔이 움직이기 전의 사진들에서 상자와 블록의 자리를 어림해 더한다."""
    first_pictures = [picture for picture in pictures if picture.step == FIRST_STEP]
    place_of_the_box = guess_the_place_of_the_box(first_pictures[0], scene.camera)
    places = {}
    for picture in first_pictures:
        place = guess_the_place_of_the_block(picture, scene.camera, place_of_the_box)
        if place is not None:
            places[picture.number_of_the_episode] = place
    return replace(scene, place_of_the_box=place_of_the_box, places_of_the_blocks=places)


def find_the_scene(search: SearchOfTheScene, pictures: list[PictureOfTheDesk]) -> SceneInThePictures:
    """찾는 쪽의 사진만으로 모든 값을 찾는다."""
    print("[1] 카메라의 자리를 어림합니다.", flush=True)
    scene = guess_the_camera(search, pictures)
    print(
        f"      받침에서 앞으로 {scene.camera.position()[0]:.2f}m, 높이 {scene.camera.position()[2]:.2f}m", flush=True
    )
    moving = [picture for picture in pictures if picture.step != FIRST_STEP]
    search.arm.leave_out_the_outlines_of(BODIES_THAT_TURN_WITH_THE_ROLL)
    scene = improved(search, scene, moving, REACHES_WITHOUT_THE_GRIPPER, everything_but_the_gripper(scene))
    search.arm.leave_out_the_outlines_of(())
    print("[2] 손목의 회전을 고릅니다.", flush=True)
    scene = choose_the_roll(search, scene, pictures)
    print("[3] 모든 값을 함께 맞춥니다.", flush=True)
    scene = with_the_things_on_the_desk(scene, pictures)
    return improved(search, scene, pictures, REACHES_WITH_EVERYTHING, everything_in(scene))


def places_in_other_pictures(
    search: SearchOfTheScene, scene: SceneInThePictures, pictures: list[PictureOfTheDesk]
) -> SceneInThePictures:
    """카메라와 영점은 그대로 두고, 사진마다 블록의 자리만 찾는다."""
    first_pictures = [picture for picture in pictures if picture.step == FIRST_STEP]
    places = {}
    for picture in first_pictures:
        place = guess_the_place_of_the_block(picture, scene.camera, scene.place_of_the_box)
        if place is not None:
            places[picture.number_of_the_episode] = place
    scene = replace(scene, places_of_the_blocks=places)
    for reach in REACHES_FOR_THE_BLOCKS:
        scene = search.improve(scene, first_pictures, scene, reach, only_the_blocks(scene))
    return scene


def results_of(
    search: SearchOfTheScene, scene: SceneInThePictures, pictures: list[PictureOfTheDesk]
) -> list[ResultOfAPicture]:
    """사진마다의 어긋남. 가려져서 색의 끝을 찾지 못한 점은 가장 크게 어긋난 것으로 센다."""
    results = []
    for picture in pictures:
        outline = search.arm.outline(scene.camera, scene.angles_in(picture, search.records))
        distances = distances_to_the_edges(
            picture.purple, LEAST_SHARE_OF_PURPLE, outline.pixels, outline.normals, REACH_OF_THE_CHECK
        )
        misses = numpy.nan_to_num(numpy.abs(distances), nan=REACH_OF_THE_CHECK)
        overlap = overlap_of_the_arm(search, scene, picture)
        results.append(ResultOfAPicture(picture, float(numpy.median(misses)), overlap))
    return results


def median_misfit(results: list[ResultOfAPicture]) -> float:
    return float(numpy.median([result.misfit_of_the_arm for result in results]))


def median_overlap(results: list[ResultOfAPicture]) -> float:
    return float(numpy.median([result.overlap_of_the_arm for result in results]))


def save_the_table(groups: dict[str, list[ResultOfAPicture]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["used", "episode", "step", "misfit_of_the_arm_in_pixels", "overlap_of_the_arm"])
        for name, results in groups.items():
            for result in results:
                picture = result.picture
                misfit, overlap = round(result.misfit_of_the_arm, 2), round(result.overlap_of_the_arm, 4)
                writer.writerow([name, picture.number_of_the_episode, picture.step, misfit, overlap])


def moving_ones(results: list[ResultOfAPicture]) -> list[ResultOfAPicture]:
    return [result for result in results if result.picture.step != FIRST_STEP]


def records_to_look_at() -> list[JointRecord]:
    return records_of_the_real_arm(LIMITS_OF_THE_REAL_JAW)


def main() -> None:
    parser = argparse.ArgumentParser(description="실제 책상의 사진에서 카메라의 자리와 관절의 영점을 찾는다.")
    parser.add_argument("--pictures", type=Path, required=True, help="사진(.jpg)이 있는 폴더")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--camera", default=NAME_OF_THE_CAMERA_FROM_ABOVE, help="위에서 본 카메라의 이름")
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)

    records = records_to_look_at()
    numbers = {record.number_of_the_episode for record in records}
    pictures = read_the_pictures(arguments.pictures, arguments.camera, numbers)
    to_find, to_check = halves_by_episode(pictures)
    print(f"사진 {len(pictures)}장: 찾는 쪽 {len(to_find)}장, 확인하는 쪽 {len(to_check)}장")
    search = SearchOfTheScene(ArmInThePictures(), records)
    scene = find_the_scene(search, to_find)
    print("[4] 블록의 자리를 사진마다 찾고, 확인하는 쪽에서 어긋남을 잽니다.", flush=True)
    scene = places_in_other_pictures(search, scene, pictures)

    found, checked = results_of(search, scene, to_find), results_of(search, scene, to_check)
    without_zeros = replace(scene, zeros=(0.0,) * len(scene.zeros))
    before = results_of(search, without_zeros, to_check)
    groups = {"to find": found, "to check": checked, "to check, without the zeros": before}
    save_the_table(groups, arguments.output / NAME_OF_THE_TABLE)
    misfit = median_misfit(moving_ones(checked))
    facts = {
        "pictures_used_to_find": len(to_find),
        "pictures_kept_to_check": len(to_check),
        "misfit_in_the_pictures_to_find_in_pixels": round(median_misfit(moving_ones(found)), 2),
        "misfit_in_the_pictures_to_check_in_pixels": round(misfit, 2),
        "misfit_without_the_zeros_in_pixels": round(median_misfit(moving_ones(before)), 2),
        "overlap_in_the_pictures_to_check": round(median_overlap(moving_ones(checked)), 3),
        "overlap_without_the_zeros": round(median_overlap(moving_ones(before)), 3),
        "largest_misfit_set_before_in_pixels": LARGEST_MISFIT_IN_PIXELS,
    }
    save_the_scene(scene, arguments.output / NAME_OF_THE_SCENE_FILE, facts)
    say_the_results(scene, facts)
    print(f"[저장] {arguments.output}")


def say_the_results(scene: SceneInThePictures, facts: dict[str, object]) -> None:
    camera = scene.camera
    ahead, left, height = camera.position()
    degrees = numpy.rad2deg(camera.vertical_field_of_view())
    print(f"[카메라] 초점 거리 {camera.focal_length:.0f}픽셀(위아래로 {degrees:.1f}도)")
    print(f"  자리: 받침에서 앞으로 {ahead * 100:.1f}cm, 왼쪽으로 {left * 100:.1f}cm, 높이 {height * 100:.1f}cm")
    print(f"  지연: {scene.steps_of_the_delay:.2f}스텝({scene.steps_of_the_delay * 1000 / 30:.0f}ms)")
    for name, zero in zip(NAMES_OF_THE_ZEROS, scene.zeros, strict=True):
        print(f"[영점] {name}: 읽은 각도에 {numpy.rad2deg(zero):+.1f}도를 더한다")
    box = scene.place_of_the_box
    print(
        f"[상자] 앞으로 {box.forward * 100:.1f}cm, 왼쪽으로 {box.left * 100:.1f}cm, "
        f"{numpy.rad2deg(box.turn):.1f}도 돌아감 | [블록] 자리를 찾은 에피소드 {len(scene.places_of_the_blocks)}개"
    )
    misfit = facts["misfit_in_the_pictures_to_check_in_pixels"]
    verdict = "떨어짐"
    if misfit <= LARGEST_MISFIT_IN_PIXELS:
        verdict = "통과"
    print(
        f"[판정] 찾는 데 쓰지 않은 사진에서 팔의 윤곽의 어긋남 {misfit}픽셀"
        f"(기준 {LARGEST_MISFIT_IN_PIXELS}픽셀 이하) | {verdict}"
    )
    print(
        f"  영점을 더하지 않으면 {facts['misfit_without_the_zeros_in_pixels']}픽셀. "
        f"겹친 몫은 {facts['overlap_without_the_zeros']} → {facts['overlap_in_the_pictures_to_check']}"
    )


if __name__ == "__main__":
    main()
