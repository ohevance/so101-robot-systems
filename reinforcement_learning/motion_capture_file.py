"""모션 캡처 파일(BVH)을 읽고, 프레임마다 몸의 점들이 어디에 있고 어느 쪽을 보는지 셈한다.

BVH는 두 부분이다. 앞은 뼈대다: 관절의 이름, 부모, 부모에서의 거리, 움직이는 축. 뒤는 프레임마다 그 축들의 값이다.
카네기멜런 대학의 모션 캡처(mocap.cs.cmu.edu)를 BVH로 바꾼 파일은 첫 프레임이 T자로 선 자세다(양팔을 옆으로 폄).

파일에 적힌 빠르기를 그대로 믿지 않는다. 원래의 파일(AMC)에는 1초에 몇 장인지가 없어, BVH로 바꾼 사람이 모든 파일에
120장이라고 적었다. 그런데 대학의 목록에는 60장으로 찍은 것도 있다. 그런 동작은 두 배 빠르게 재생된다. 그래서 목록에서
확인한 빠르기를 아래에 적어 두고, 그것이 있으면 파일의 것 대신 쓴다.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy

AXES = "XYZ"
WORD_OF_A_POSITION = "position"
WORD_OF_A_ROTATION = "rotation"
WORDS_THAT_START_A_JOINT = ("ROOT", "JOINT")

# 파일의 축: 위가 Y, 앞이 Z, 왼쪽이 X. 로봇의 축: 위가 Z, 앞이 X, 왼쪽이 Y.
FROM_THE_FILE_TO_THE_ROBOT = numpy.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

# 이 데이터의 길이 1은 1/0.45인치다. 1인치는 0.0254m다.
METERS_OF_ONE_UNIT = 0.0254 / 0.45

# 피험자마다 1초에 찍은 장수. 대학의 목록(mocap.cs.cmu.edu/search.php?subjectnumber=61 등)의 framerate다.
PICTURES_IN_A_SECOND_OF_THE_SUBJECTS = {"13": 120.0, "36": 120.0, "61": 60.0}


@dataclass(frozen=True)
class JointOfTheSkeleton:
    """뼈대의 관절 하나. 부모가 없으면 parent는 -1이다."""

    name: str
    parent: int
    offset: numpy.ndarray
    channels: tuple[str, ...]


@dataclass(frozen=True)
class MotionOfAPerson:
    """places[프레임, 관절]은 자리(m), turns[프레임, 관절]은 T자로 선 자세에서 돌아간 만큼(회전 행렬). 로봇의 축이다."""

    names: tuple[str, ...]
    places: numpy.ndarray
    turns: numpy.ndarray
    seconds_of_a_frame: float

    def place_of(self, name: str) -> numpy.ndarray:
        return self.places[:, self.names.index(name)]

    def turn_of(self, name: str) -> numpy.ndarray:
        return self.turns[:, self.names.index(name)]


class ReaderOfTheSkeleton:
    """파일의 앞부분(HIERARCHY)을 낱말로 읽어 관절의 목록을 만든다."""

    def __init__(self, words: list[str]) -> None:
        self.words = words
        self.joints: list[JointOfTheSkeleton] = []
        self.next_word = 0

    def take(self) -> str:
        word = self.words[self.next_word]
        self.next_word += 1
        return word

    def take_numbers(self, count: int) -> numpy.ndarray:
        numbers = []
        for _ in range(count):
            numbers.append(float(self.take()))
        return numpy.array(numbers)

    def read(self) -> list[JointOfTheSkeleton]:
        parents = [-1]
        while self.next_word < len(self.words):
            word = self.take()
            if word in WORDS_THAT_START_A_JOINT:
                self.read_a_joint(parents[-1])
                parents.append(len(self.joints) - 1)
            elif word == "End":
                self.pass_the_end_of_a_limb()
            elif word == "}":
                parents.pop()
        return self.joints

    def read_a_joint(self, parent: int) -> None:
        """이름 { OFFSET x y z CHANNELS n 축들."""
        name = self.take()
        self.take()
        self.take()
        offset = self.take_numbers(len(AXES))
        self.take()
        number_of_channels = int(self.take())
        channels = []
        for _ in range(number_of_channels):
            channels.append(self.take())
        self.joints.append(JointOfTheSkeleton(name, parent, offset, tuple(channels)))

    def pass_the_end_of_a_limb(self) -> None:
        """Site { OFFSET x y z }. 뼈의 끝점은 쓰지 않는다."""
        while self.take() != "}":
            pass


def rotations_about(axis: str, degrees: numpy.ndarray) -> numpy.ndarray:
    """축 하나를 도는 회전 행렬을 프레임마다 만든다."""
    radians = numpy.radians(degrees)
    matrices = numpy.zeros((len(degrees), len(AXES), len(AXES)))
    itself = AXES.index(axis)
    first = (itself + 1) % len(AXES)
    second = (itself + 2) % len(AXES)
    matrices[:, itself, itself] = 1.0
    matrices[:, first, first] = numpy.cos(radians)
    matrices[:, second, second] = numpy.cos(radians)
    matrices[:, first, second] = -numpy.sin(radians)
    matrices[:, second, first] = numpy.sin(radians)
    return matrices


def moves_of_a_joint(joint: JointOfTheSkeleton, values: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
    """(부모에서 본 자리, 부모에서 본 방향). 회전은 파일에 적힌 차례로 곱한다."""
    places = numpy.tile(joint.offset, (len(values), 1))
    turns = numpy.tile(numpy.eye(len(AXES)), (len(values), 1, 1))
    for column, channel in enumerate(joint.channels):
        axis = channel[0]
        if channel.endswith(WORD_OF_A_POSITION):
            places[:, AXES.index(axis)] += values[:, column]
        elif channel.endswith(WORD_OF_A_ROTATION):
            turns = turns @ rotations_about(axis, values[:, column])
    return places, turns


def places_and_turns(joints: list[JointOfTheSkeleton], values: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
    """뿌리(골반)에서 끝까지 차례로 더해, 모든 관절의 자리와 방향을 파일의 축으로 셈한다."""
    places = numpy.zeros((len(values), len(joints), len(AXES)))
    turns = numpy.zeros((len(values), len(joints), len(AXES), len(AXES)))
    first_column = 0
    for number, joint in enumerate(joints):
        last_column = first_column + len(joint.channels)
        place, turn = moves_of_a_joint(joint, values[:, first_column:last_column])
        first_column = last_column
        if joint.parent < 0:
            places[:, number] = place
            turns[:, number] = turn
            continue
        turn_of_the_parent = turns[:, joint.parent]
        places[:, number] = places[:, joint.parent] + numpy.einsum("fij,fj->fi", turn_of_the_parent, place)
        turns[:, number] = turn_of_the_parent @ turn
    return places, turns


def seconds_between_the_pictures(path: Path, written_in_the_file: float) -> float:
    """목록에서 확인한 피험자면 그 빠르기, 아니면 파일에 적힌 것. 파일의 이름은 '피험자_번호'다."""
    subject = path.stem.partition("_")[0]
    if subject in PICTURES_IN_A_SECOND_OF_THE_SUBJECTS:
        return 1.0 / PICTURES_IN_A_SECOND_OF_THE_SUBJECTS[subject]
    return written_in_the_file


def read_the_motion(path: Path) -> MotionOfAPerson:
    """BVH 파일 하나를 읽는다. 첫 프레임(T자로 선 자세)도 들어 있다."""
    hierarchy, motion = path.read_text(encoding="utf-8", errors="replace").split("MOTION")
    joints = ReaderOfTheSkeleton(hierarchy.split()).read()
    lines = motion.strip().splitlines()
    seconds_of_a_frame = seconds_between_the_pictures(path, float(lines[1].split(":")[1]))
    rows = []
    for line in lines[2:]:
        rows.append([float(word) for word in line.split()])
    places, turns = places_and_turns(joints, numpy.array(rows))
    axes = FROM_THE_FILE_TO_THE_ROBOT
    turns_from_the_first_pose = turns @ turns[:1].transpose(0, 1, 3, 2)
    return MotionOfAPerson(
        names=tuple(joint.name for joint in joints),
        places=places @ axes.T * METERS_OF_ONE_UNIT,
        turns=axes @ turns_from_the_first_pose @ axes.T,
        seconds_of_a_frame=seconds_of_a_frame,
    )
