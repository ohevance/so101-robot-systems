"""명령에서 이름으로 손을 고른다: --hand leap 또는 --hand allex."""

import argparse
from pathlib import Path

from hand_of_allex import hand_of_allex
from hand_of_leap import FILE_OF_LEAP, hand_of_leap
from hand_of_the_task import HandOfTheTask

LEAP = "leap"
ALLEX = "allex"
FILE_OF_ALLEX = (
    Path(__file__).resolve().parent.parent / "teleop_eval" / "external" / "allex_model" / "mjcf" / "ALLEX.xml"
)


def add_the_options_of_the_hand(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--hand", choices=[LEAP, ALLEX], required=True, help="정육면체를 돌릴 손")
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="손의 모델 파일(leap_rh_mjx.xml 또는 ALLEX.xml). 주지 않으면 받아 두는 스크립트가 넣는 자리에서 찾는다",
    )


def hand_that_was_asked_for(arguments: argparse.Namespace, *, with_the_looks: bool = False) -> HandOfTheTask:
    build = hand_of_allex
    file_of_the_model = FILE_OF_ALLEX
    if arguments.hand == LEAP:
        build = hand_of_leap
        file_of_the_model = FILE_OF_LEAP
    if arguments.model is not None:
        file_of_the_model = arguments.model
    return build(file_of_the_model, with_the_looks=with_the_looks)
