"""명령줄 옵션으로 손을 고른다: --hand leap 또는 --hand allex."""

import argparse
from pathlib import Path

from allex_hand import load_allex_hand
from leap_hand import LEAP_MODEL_PATH, load_leap_hand
from rotation_hand import RotationHand

HAND_LEAP = "leap"
HAND_ALLEX = "allex"
ALLEX_MODEL_PATH = (
    Path(__file__).resolve().parent.parent / "teleop_eval" / "external" / "allex_model" / "mjcf" / "ALLEX.xml"
)


def add_hand_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--hand", choices=[HAND_LEAP, HAND_ALLEX], required=True, help="정육면체를 돌릴 손")
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="손의 모델 파일(leap_rh_mjx.xml 또는 ALLEX.xml). 주지 않으면 내려받기 스크립트가 저장한 폴더에서 찾는다",
    )


def load_selected_hand(arguments: argparse.Namespace, *, has_visuals: bool = False) -> RotationHand:
    load_hand = load_allex_hand
    model_path = ALLEX_MODEL_PATH
    if arguments.hand == HAND_LEAP:
        load_hand = load_leap_hand
        model_path = LEAP_MODEL_PATH
    if arguments.model is not None:
        model_path = arguments.model
    return load_hand(model_path, has_visuals=has_visuals)
