"""명령에 적은 이름=값으로 학습의 설정값(하이퍼파라미터)을 바꾼다.

설정값은 dataclass 하나에 모여 있다(ppo.py의 SettingsOfPpo, sac.py의 SettingsOfSac).
여기서는 적어 준 것만 바꾼 새 설정을 만든다. 없는 이름이거나 값을 읽을 수 없으면 멈춘다.
잘못 적은 이름을 모른 체하면, 기본값으로 학습한 결과를 값을 바꾼 결과로 적게 된다.

학습에 쓴 설정값은 결과 폴더의 settings.json에 남긴다. 무엇의 설정값인지(알고리즘)마다, 기본값과 다른 것은 changed에,
모두는 values에 적는다.
"""

import argparse
import dataclasses
import json
from collections.abc import Iterable
from pathlib import Path
from typing import TypeVar, get_type_hints

NAME_OF_THE_FILE_OF_THE_SETTINGS = "settings.json"
WORDS_FOR_TRUE_AND_FALSE = {"true": True, "false": False}

Settings = TypeVar("Settings")


def add_the_argument_of_the_settings(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--setting",
        dest="changes_of_the_settings",
        action="append",
        default=[],
        metavar="이름=값",
        help="기본값과 다르게 할 알고리즘의 설정값 하나. 여러 번 적을 수 있다(예: --setting discount=0.9)",
    )


def add_the_argument_of_the_task(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--task",
        dest="changes_of_the_task",
        action="append",
        default=[],
        metavar="이름=값",
        help="기본값과 다르게 할 과제의 설정값 하나. 여러 번 적을 수 있다(예: --task weight_of_being_near=0)",
    )


def arguments_for_the_training(changes_of_the_settings: Iterable[str], changes_of_the_task: Iterable[str]) -> list[str]:
    """바꿀 것들을, 학습 스크립트의 명령에 적는 꼴로 늘어놓는다."""
    arguments = []
    for change in changes_of_the_settings:
        arguments.extend(["--setting", change])
    for change in changes_of_the_task:
        arguments.extend(["--task", change])
    return arguments


def value_read_from(text: str, type_of_the_value: object) -> bool | int | float:
    """글자를 설정값의 종류에 맞춰 읽는다. 참과 거짓은 true와 false로만 적는다."""
    if type_of_the_value is bool:
        if text not in WORDS_FOR_TRUE_AND_FALSE:
            raise ValueError(f"true나 false로 적어야 합니다: {text}")
        return WORDS_FOR_TRUE_AND_FALSE[text]
    if type_of_the_value is int:
        return int(text)
    return float(text)


def settings_with_the_changes(default_settings: Settings, changes: list[str]) -> Settings:
    """기본 설정에서, '이름=값'으로 적어 준 것만 바꾼 새 설정."""
    types_of_the_values = get_type_hints(type(default_settings))
    new_values = {}
    for change in changes:
        name, equal_sign, text = change.partition("=")
        if equal_sign == "":
            raise ValueError(f"이름=값의 꼴이 아닙니다: {change}")
        if name not in types_of_the_values:
            raise ValueError(f"없는 설정값입니다: {name}. 있는 것: {', '.join(types_of_the_values)}")
        new_values[name] = value_read_from(text, types_of_the_values[name])
    return dataclasses.replace(default_settings, **new_values)


def values_that_were_changed(default_settings: Settings, settings: Settings) -> dict[str, dict[str, object]]:
    """기본값과 다른 설정값마다, 기본값과 새 값."""
    default_values = dataclasses.asdict(default_settings)
    changed_values = {}
    for name, value in dataclasses.asdict(settings).items():
        if value != default_values[name]:
            changed_values[name] = {"default": default_values[name], "value": value}
    return changed_values


def line_about_the_settings(default_settings: Settings, settings: Settings) -> str:
    """화면에 적을 한 줄: 기본값과 다른 것만, 기본값과 함께."""
    parts = []
    for name, values in values_that_were_changed(default_settings, settings).items():
        parts.append(f"{name} {values['value']}(기본값 {values['default']})")
    if not parts:
        return "설정값: 모두 기본값"
    return "설정값: " + ", ".join(parts) + ", 나머지는 기본값"


def record_of_the_settings(default_settings: Settings, settings: Settings) -> dict[str, object]:
    return {"changed": values_that_were_changed(default_settings, settings), "values": dataclasses.asdict(settings)}


def save_the_records_of_the_settings(records: dict[str, dict[str, object]], folder: Path) -> None:
    """무엇의 설정값인지를 이름으로 한 기록들을 파일 하나에 적는다."""
    text = json.dumps(records, ensure_ascii=False, indent=2)
    (folder / NAME_OF_THE_FILE_OF_THE_SETTINGS).write_text(text + "\n", encoding="utf-8")
