"""LeRobot 데이터셋(v3.0)에서 관절의 숫자만 꺼내 작은 파일 하나로 만든다. 영상은 읽지 않는다.

꺼내는 것은 스텝마다의 명령(action)과 잰 각도(observation.state), 그리고 그 스텝이 든 에피소드의 번호다.
단위는 데이터셋 그대로다: 팔의 관절은 도, 집게는 0(닫힘)에서 100(열림).

parquet 파일을 읽는 pyarrow가 있어야 한다. 저장소의 다른 코드는 이 패키지를 쓰지 않는다.

실행: python take_the_joint_records_out_of_a_dataset.py --dataset <데이터셋 폴더> --output <만들 npz 파일>
"""

import argparse
import json
from pathlib import Path

import numpy

COLUMN_OF_THE_COMMANDS = "action"
COLUMN_OF_THE_MEASURED_ANGLES = "observation.state"
COLUMN_OF_THE_EPISODE = "episode_index"


def columns_of_the_dataset(dataset: Path) -> dict[str, numpy.ndarray]:
    """필요한 세 열을 파일의 순서대로 이어 붙인다."""
    from pyarrow import parquet

    names = [COLUMN_OF_THE_COMMANDS, COLUMN_OF_THE_MEASURED_ANGLES, COLUMN_OF_THE_EPISODE]
    parts: dict[str, list[numpy.ndarray]] = {name: [] for name in names}
    for file in sorted((dataset / "data").rglob("*.parquet")):
        table = parquet.read_table(file, columns=names)
        for name in names:
            parts[name].append(numpy.array(table[name].to_pylist()))
    columns = {}
    for name in names:
        columns[name] = numpy.concatenate(parts[name])
    return columns


def main() -> None:
    parser = argparse.ArgumentParser(description="데이터셋에서 관절의 명령과 각도만 꺼낸다.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()

    information = json.loads((arguments.dataset / "meta" / "info.json").read_text(encoding="utf-8"))
    columns = columns_of_the_dataset(arguments.dataset)
    if len(columns[COLUMN_OF_THE_EPISODE]) != information["total_frames"]:
        raise SystemExit("데이터셋에 적힌 장면의 수와 읽은 줄의 수가 다릅니다.")
    numpy.savez_compressed(
        arguments.output,
        commands=columns[COLUMN_OF_THE_COMMANDS].astype(numpy.float32),
        measured=columns[COLUMN_OF_THE_MEASURED_ANGLES].astype(numpy.float32),
        numbers_of_the_episodes=columns[COLUMN_OF_THE_EPISODE].astype(numpy.int16),
        steps_per_second=information["fps"],
        joints=numpy.array(information["features"][COLUMN_OF_THE_COMMANDS]["names"]),
    )
    number_of_episodes = len(set(columns[COLUMN_OF_THE_EPISODE].tolist()))
    print(f"에피소드 {number_of_episodes}개, 장면 {information['total_frames']:,}개를 {arguments.output}에 적었습니다.")


if __name__ == "__main__":
    main()
