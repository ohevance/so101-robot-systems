"""조종한 시도 하나의 기록을 파일로 쓰고 읽는다.

시도 하나가 파일 하나다(attempt_0001.npz). 성공하지 못한 시도와 도중에 버린 시도도 남긴다.
폴더의 attempts.csv에는 시도마다 한 줄이 있다. 파일과 표가 서로 맞는지는 check_the_recorded_attempts.py가 본다.

한 스텝(1/30초)에 남기는 것
  seconds_of_the_simulation   그 스텝이 끝났을 때의 시뮬레이션 시간(초). 스텝마다 1/30초씩 는다
  seconds_on_the_clock        그 스텝을 끝낸 때의 실제 시간(초). 세션을 시작한 때가 0이다
  commands                    손의 명령 다섯 값(앞, 왼쪽, 위, 돌리기, 그리퍼). -1, 0, 1 가운데 하나다
  targets_of_the_joints       관절 여섯 개의 목표 각도(rad)
  actions                     환경에 준 행동 여섯 값(-1에서 1). 목표 각도를 관절의 범위에 맞춰 옮긴 것이다
  positions, velocities       스텝이 끝났을 때의 qpos와 qvel. 팔의 관절과 블록이 모두 들어 있다
  observations                환경이 돌려준 관측
  is_between_the_walls, is_below_the_rim, is_released_by_the_arm   그 스텝의 판정을 이루는 세 조건
시도의 시작 상태(start_positions, start_velocities)와 사실들(facts: 자리 번호, 결과, 버전 등)도 함께 남긴다.

카메라의 그림은 남기지 않는다. positions가 있으면 같은 장면을 다시 그릴 수 있다(look_at_the_recorded_attempts.py).
"""

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy

OUTCOME_SUCCESS = "success"
OUTCOME_TIME_OVER = "time_over"
OUTCOME_GIVEN_UP = "given_up"
OUTCOME_STOPPED = "stopped"
OUTCOMES = (OUTCOME_SUCCESS, OUTCOME_TIME_OVER, OUTCOME_GIVEN_UP, OUTCOME_STOPPED)

NAME_OF_THE_TABLE_OF_ATTEMPTS = "attempts.csv"
COLUMNS_OF_THE_TABLE_OF_ATTEMPTS = (
    "number_of_the_attempt",
    "number_of_the_place",
    "outcome",
    "number_of_steps",
    "seconds_of_the_trial",
    "clock_when_the_first_step_ended",
    "clock_when_the_last_step_ended",
    "file",
)
KEY_OF_THE_FACTS = "facts"
NAMES_OF_THE_ARRAYS_OF_EVERY_STEP = (
    "seconds_of_the_simulation",
    "seconds_on_the_clock",
    "commands",
    "targets_of_the_joints",
    "actions",
    "positions",
    "velocities",
    "observations",
    "is_between_the_walls",
    "is_below_the_rim",
    "is_released_by_the_arm",
)
NAMES_OF_THE_ARRAYS_OF_THE_START = ("start_positions", "start_velocities")


def name_of_the_file_of_attempt(number_of_the_attempt: int) -> str:
    """시도 번호로 파일 이름을 만든다. 1번이면 attempt_0001.npz다."""
    return f"attempt_{number_of_the_attempt:04d}.npz"


@dataclass
class RecordOfAnAttempt:
    """시도 하나의 기록. 스텝마다 한 줄씩 늘어나는 목록들과, 시작 상태, 사실들."""

    facts: dict[str, object]
    start_positions: numpy.ndarray
    start_velocities: numpy.ndarray
    seconds_of_the_simulation: list[float] = field(default_factory=list)
    seconds_on_the_clock: list[float] = field(default_factory=list)
    commands: list[tuple[int, ...]] = field(default_factory=list)
    targets_of_the_joints: list[numpy.ndarray] = field(default_factory=list)
    actions: list[numpy.ndarray] = field(default_factory=list)
    positions: list[numpy.ndarray] = field(default_factory=list)
    velocities: list[numpy.ndarray] = field(default_factory=list)
    observations: list[numpy.ndarray] = field(default_factory=list)
    is_between_the_walls: list[bool] = field(default_factory=list)
    is_below_the_rim: list[bool] = field(default_factory=list)
    is_released_by_the_arm: list[bool] = field(default_factory=list)

    def number_of_steps(self) -> int:
        return len(self.seconds_of_the_simulation)

    def arrays(self) -> dict[str, numpy.ndarray]:
        """파일에 쓸 배열들. 스텝이 하나도 없어도 열의 수는 맞춘다."""
        number_of_positions = len(self.start_positions)
        number_of_velocities = len(self.start_velocities)
        return {
            "start_positions": numpy.asarray(self.start_positions, dtype=numpy.float64),
            "start_velocities": numpy.asarray(self.start_velocities, dtype=numpy.float64),
            "seconds_of_the_simulation": numpy.asarray(self.seconds_of_the_simulation, dtype=numpy.float64),
            "seconds_on_the_clock": numpy.asarray(self.seconds_on_the_clock, dtype=numpy.float64),
            "commands": numpy.asarray(self.commands, dtype=numpy.int8).reshape(self.number_of_steps(), -1),
            "targets_of_the_joints": numpy.asarray(self.targets_of_the_joints, dtype=numpy.float64).reshape(
                self.number_of_steps(), -1
            ),
            "actions": numpy.asarray(self.actions, dtype=numpy.float32).reshape(self.number_of_steps(), -1),
            "positions": numpy.asarray(self.positions, dtype=numpy.float64).reshape(
                self.number_of_steps(), number_of_positions
            ),
            "velocities": numpy.asarray(self.velocities, dtype=numpy.float64).reshape(
                self.number_of_steps(), number_of_velocities
            ),
            "observations": numpy.asarray(self.observations, dtype=numpy.float32).reshape(self.number_of_steps(), -1),
            "is_between_the_walls": numpy.asarray(self.is_between_the_walls, dtype=bool),
            "is_below_the_rim": numpy.asarray(self.is_below_the_rim, dtype=bool),
            "is_released_by_the_arm": numpy.asarray(self.is_released_by_the_arm, dtype=bool),
        }


@dataclass(frozen=True)
class AttemptReadFromAFile:
    """파일에서 읽은 시도 하나. arrays의 이름은 이 파일의 머리글에 적은 것과 같다."""

    file: Path
    facts: dict[str, object]
    arrays: dict[str, numpy.ndarray]

    def number_of_steps(self) -> int:
        return int(len(self.arrays["seconds_of_the_simulation"]))


def save_the_record(record: RecordOfAnAttempt, folder: Path) -> Path:
    """기록을 폴더에 attempt_번호.npz로 쓰고 그 파일을 돌려준다."""
    folder.mkdir(parents=True, exist_ok=True)
    number_of_the_attempt = int(record.facts["number_of_the_attempt"])
    file = folder / name_of_the_file_of_attempt(number_of_the_attempt)
    text_of_the_facts = json.dumps(record.facts, ensure_ascii=False, sort_keys=True)
    numpy.savez_compressed(file, **record.arrays(), **{KEY_OF_THE_FACTS: numpy.array(text_of_the_facts)})
    return file


def load_the_attempt(file: Path) -> AttemptReadFromAFile:
    """attempt_번호.npz 하나를 읽는다. 숫자와 글만 읽고, 파이썬 객체(pickle)는 읽지 않는다."""
    arrays = {}
    with numpy.load(file, allow_pickle=False) as contents:
        facts = json.loads(str(contents[KEY_OF_THE_FACTS]))
        for name in NAMES_OF_THE_ARRAYS_OF_THE_START + NAMES_OF_THE_ARRAYS_OF_EVERY_STEP:
            arrays[name] = contents[name]
    return AttemptReadFromAFile(file=file, facts=facts, arrays=arrays)


def line_of_the_table_for(record: RecordOfAnAttempt, file: Path) -> dict[str, object]:
    """attempts.csv에 쓸 한 줄."""
    clock_when_the_first_step_ended = ""
    clock_when_the_last_step_ended = ""
    if record.number_of_steps() > 0:
        clock_when_the_first_step_ended = f"{record.seconds_on_the_clock[0]:.4f}"
        clock_when_the_last_step_ended = f"{record.seconds_on_the_clock[-1]:.4f}"
    seconds_of_the_trial = record.number_of_steps() / float(record.facts["control_steps_per_second"])
    return {
        "number_of_the_attempt": record.facts["number_of_the_attempt"],
        "number_of_the_place": record.facts["number_of_the_place"],
        "outcome": record.facts["outcome"],
        "number_of_steps": record.number_of_steps(),
        "seconds_of_the_trial": f"{seconds_of_the_trial:.3f}",
        "clock_when_the_first_step_ended": clock_when_the_first_step_ended,
        "clock_when_the_last_step_ended": clock_when_the_last_step_ended,
        "file": file.name,
    }


def add_a_line_to_the_table(folder: Path, line: dict[str, object]) -> None:
    """attempts.csv의 끝에 한 줄을 더한다. 파일이 없으면 머리 줄부터 쓴다."""
    file_of_the_table = folder / NAME_OF_THE_TABLE_OF_ATTEMPTS
    table_is_new = not file_of_the_table.exists()
    with file_of_the_table.open("a", newline="", encoding="utf-8") as opened_file:
        writer = csv.DictWriter(opened_file, fieldnames=COLUMNS_OF_THE_TABLE_OF_ATTEMPTS)
        if table_is_new:
            writer.writeheader()
        writer.writerow(line)


def lines_of_the_table(folder: Path) -> list[dict[str, str]]:
    """attempts.csv의 줄들을 읽는다. 파일이 없으면 빈 목록이다."""
    file_of_the_table = folder / NAME_OF_THE_TABLE_OF_ATTEMPTS
    if not file_of_the_table.exists():
        return []
    with file_of_the_table.open(newline="", encoding="utf-8") as opened_file:
        return list(csv.DictReader(opened_file))


def files_of_the_attempts(folder: Path) -> list[Path]:
    """폴더의 attempt_*.npz를 번호 순서로 돌려준다."""
    return sorted(folder.glob("attempt_*.npz"))
