"""사진에서 값을 찾는 방법이 맞는지, 답을 아는 사진으로 확인한다.

실제 사진에서 찾은 장면을 답으로 삼아, 같은 순간들의 사진을 시뮬레이션으로 그린다. 그 사진들에 같은 방법을 처음부터
써서, 찾은 값이 답과 얼마나 다른지 잰다. 찾는 쪽은 답을 받지 않는다.

기준(재기 전에 정함): 영점의 오차가 1도 이하, 블록의 자리의 오차(가운데값)가 3mm 이하.

실행: python check_the_search_with_known_answers.py --scene <scene_of_the_pictures.json>
      --moments <misfits_of_the_pictures.csv> --output <결과 폴더>
"""

import argparse
import csv
from pathlib import Path

import numpy
from arm_in_the_pictures import ArmInThePictures
from brick_on_the_desk import PlaceOnTheDesk
from find_the_camera_and_the_zeros import find_the_scene, records_to_look_at
from pictures_with_a_known_answer import PainterOfTheDesk
from scene_in_the_pictures import NAMES_OF_THE_ZEROS, SceneInThePictures, SearchOfTheScene, load_the_scene

NAME_OF_THE_TABLE = "search_with_known_answers.csv"
NAME_OF_THE_PICTURES_TO_FIND_WITH = "to find"
LARGEST_ERROR_OF_A_ZERO_IN_DEGREES = 1.0
LARGEST_ERROR_OF_A_BLOCK_IN_MILLIMETERS = 3.0
MILLIMETERS_PER_METER = 1000.0


def moments_in(path: Path) -> list[tuple[int, int]]:
    """실제 사진에서 값을 찾는 데 쓴 사진들의 (에피소드, 스텝)."""
    with path.open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    return [(int(row["episode"]), int(row["step"])) for row in rows if row["used"] == NAME_OF_THE_PICTURES_TO_FIND_WITH]


def millimeters_between(first: PlaceOnTheDesk, second: PlaceOnTheDesk) -> float:
    return float(numpy.hypot(first.forward - second.forward, first.left - second.left)) * MILLIMETERS_PER_METER


def degrees_between(first: float, second: float) -> float:
    """두 각도의 차이. 한 바퀴를 넘는 차이는 접는다."""
    return abs(float(numpy.rad2deg(numpy.angle(numpy.exp(1j * (first - second))))))


def compared(answer: SceneInThePictures, found: SceneInThePictures) -> list[dict[str, object]]:
    """값마다 답과 찾은 것과 그 차이. 블록은 모두의 가운데값을 적는다."""
    rows = []
    for name, right, seen in zip(NAMES_OF_THE_ZEROS, answer.zeros, found.zeros, strict=True):
        difference = degrees_between(right, seen)
        rows.append(row_of(f"zero of {name} (degrees)", numpy.rad2deg(right), numpy.rad2deg(seen), difference))
    away = float(numpy.linalg.norm(answer.camera.position() - found.camera.position())) * MILLIMETERS_PER_METER
    rows.append(row_of("place of the camera (mm)", 0.0, away, away))
    cosine = float(answer.camera.direction() @ found.camera.direction())
    turned = float(numpy.rad2deg(numpy.arccos(numpy.clip(cosine, -1.0, 1.0))))
    rows.append(row_of("direction of the camera (degrees)", 0.0, turned, turned))
    right, seen = answer.camera.focal_length, found.camera.focal_length
    rows.append(row_of("focal length (pixels)", right, seen, abs(right - seen)))
    right, seen = answer.steps_of_the_delay, found.steps_of_the_delay
    rows.append(row_of("delay (steps)", right, seen, abs(right - seen)))
    away = millimeters_between(answer.place_of_the_box, found.place_of_the_box)
    rows.append(row_of("place of the box (mm)", 0.0, away, away))
    distances, turns = [], []
    for episode, place in found.places_of_the_blocks.items():
        distances.append(millimeters_between(answer.places_of_the_blocks[episode], place))
        turns.append(degrees_between(answer.places_of_the_blocks[episode].turn, place.turn))
    rows.append(row_of("places of the blocks, median (mm)", 0.0, *([float(numpy.median(distances))] * 2)))
    rows.append(row_of("places of the blocks, largest (mm)", 0.0, *([max(distances)] * 2)))
    rows.append(row_of("turns of the blocks, median (degrees)", 0.0, *([float(numpy.median(turns))] * 2)))
    return rows


def row_of(name: str, answer: float, found: float, difference: float) -> dict[str, object]:
    return {
        "value": name,
        "answer": round(float(answer), 3),
        "found": round(float(found), 3),
        "difference": round(float(difference), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="답을 아는 사진으로, 값을 찾는 방법을 확인한다.")
    parser.add_argument("--scene", type=Path, required=True, help="답으로 삼을 장면(scene_of_the_pictures.json)")
    parser.add_argument("--moments", type=Path, required=True, help="사진을 그릴 순간들(misfits_of_the_pictures.csv)")
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)

    records = records_to_look_at()
    answer = load_the_scene(arguments.scene)
    painter = PainterOfTheDesk(answer, records)
    pictures = [painter.picture(episode, step) for episode, step in moments_in(arguments.moments)]
    painter.close()
    print(f"답을 아는 사진 {len(pictures)}장을 그렸습니다. 같은 방법으로 처음부터 찾습니다.", flush=True)
    found = find_the_scene(SearchOfTheScene(ArmInThePictures(), records), pictures)

    rows = compared(answer, found)
    with (arguments.output / NAME_OF_THE_TABLE).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(f"  {row['value']}: 답 {row['answer']}, 찾은 것 {row['found']}, 차이 {row['difference']}")
    # 받침의 회전은 찾지 않는다.
    largest_error_of_a_zero = max(row["difference"] for row in rows[1 : len(NAMES_OF_THE_ZEROS)])
    error_of_a_block = next(row["difference"] for row in rows if row["value"] == "places of the blocks, median (mm)")
    print(
        f"[판정] 영점의 오차 가장 큰 것 {largest_error_of_a_zero}도(기준 {LARGEST_ERROR_OF_A_ZERO_IN_DEGREES}도 이하)"
    )
    print(f"       블록의 자리의 오차 {error_of_a_block}mm(기준 {LARGEST_ERROR_OF_A_BLOCK_IN_MILLIMETERS}mm 이하)")


if __name__ == "__main__":
    main()
