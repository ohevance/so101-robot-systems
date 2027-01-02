"""LeRobot 데이터셋(v3.0)에서 관절의 값만 꺼내 작은 파일 하나로 만든다. 영상은 읽지 않는다.

꺼내는 것은 스텝마다의 명령(action)과 측정한 각도(observation.state), 그리고 그 스텝이 속한 에피소드의 번호다.
단위는 데이터셋 그대로다: 팔의 관절은 도, 집게는 0(닫힘)에서 100(열림).

parquet 파일을 읽는 pyarrow가 있어야 한다. 저장소의 다른 코드는 이 패키지를 쓰지 않는다.

실행: python extract_joint_records.py --dataset <데이터셋 폴더> --output <만들 npz 파일>
"""

import argparse
import json
from pathlib import Path

import numpy

COMMAND_COLUMN = "action"
MEASURED_POSITION_COLUMN = "observation.state"
EPISODE_COLUMN = "episode_index"


def read_dataset_columns(dataset: Path) -> dict[str, numpy.ndarray]:
    """필요한 세 열을 파일의 순서대로 이어 붙인다."""
    from pyarrow import parquet

    names = [COMMAND_COLUMN, MEASURED_POSITION_COLUMN, EPISODE_COLUMN]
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
    columns = read_dataset_columns(arguments.dataset)
    if len(columns[EPISODE_COLUMN]) != information["total_frames"]:
        raise SystemExit("데이터셋에 적힌 프레임의 수와 읽은 줄의 수가 다릅니다.")
    numpy.savez_compressed(
        arguments.output,
        commands=columns[COMMAND_COLUMN].astype(numpy.float32),
        measured=columns[MEASURED_POSITION_COLUMN].astype(numpy.float32),
        episode_indices=columns[EPISODE_COLUMN].astype(numpy.int16),
        steps_per_second=information["fps"],
        joints=numpy.array(information["features"][COMMAND_COLUMN]["names"]),
    )
    episode_count = len(set(columns[EPISODE_COLUMN].tolist()))
    print(f"에피소드 {episode_count}개, 프레임 {information['total_frames']:,}개를 {arguments.output}에 저장했습니다.")


if __name__ == "__main__":
    main()
