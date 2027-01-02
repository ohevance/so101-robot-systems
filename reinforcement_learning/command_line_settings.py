"""명령에 적은 이름=값으로 학습의 설정값(하이퍼파라미터)을 바꾼다.

설정값은 dataclass 하나에 모여 있다(ppo.py의 PpoSettings, sac.py의 SacSettings).
여기서는 명령에 적은 것만 바꾼 새 설정을 만든다. 없는 이름이거나 값을 읽을 수 없으면 멈춘다.
잘못 적은 이름을 그냥 넘기면, 기본값으로 학습한 결과를 값을 바꾼 결과로 잘못 기록하게 된다.

학습에 쓴 설정값은 결과 폴더의 settings.json에 저장한다. 알고리즘과 과제마다, 기본값과 다른 것은 changed에,
모든 설정값은 values에 적는다.
"""

import argparse
import dataclasses
import json
from collections.abc import Iterable
from pathlib import Path
from typing import TypeVar, get_type_hints

SETTINGS_FILE_NAME = "settings.json"
BOOLEAN_VALUES = {"true": True, "false": False}

Settings = TypeVar("Settings")


def add_settings_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--setting",
        dest="setting_changes",
        action="append",
        default=[],
        metavar="이름=값",
        help="기본값과 다르게 할 알고리즘의 설정값 하나. 여러 번 적을 수 있다(예: --setting discount=0.9)",
    )


def add_task_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--task",
        dest="task_changes",
        action="append",
        default=[],
        metavar="이름=값",
        help="기본값과 다르게 할 과제의 설정값 하나. 여러 번 적을 수 있다(예: --task nearness_weight=0)",
    )


def make_training_arguments(setting_changes: Iterable[str], task_changes: Iterable[str]) -> list[str]:
    """바꿀 설정들을, 학습 스크립트의 명령에 적는 형식으로 만든다."""
    arguments = []
    for change in setting_changes:
        arguments.extend(["--setting", change])
    for change in task_changes:
        arguments.extend(["--task", change])
    return arguments


def parse_setting_value(text: str, value_type: object) -> bool | int | float:
    """글자를 설정값의 자료형에 맞춰 읽는다. 참과 거짓은 true와 false로만 적는다."""
    if value_type is bool:
        if text not in BOOLEAN_VALUES:
            raise ValueError(f"true나 false로 적어야 합니다: {text}")
        return BOOLEAN_VALUES[text]
    if value_type is int:
        return int(text)
    return float(text)


def apply_setting_changes(default_settings: Settings, setting_changes: list[str]) -> Settings:
    """기본 설정에서, '이름=값'으로 적은 것만 바꾼 새 설정."""
    value_types = get_type_hints(type(default_settings))
    new_values = {}
    for change in setting_changes:
        name, equal_sign, text = change.partition("=")
        if equal_sign == "":
            raise ValueError(f"이름=값의 형식이 아닙니다: {change}")
        if name not in value_types:
            raise ValueError(f"없는 설정값입니다: {name}. 있는 것: {', '.join(value_types)}")
        new_values[name] = parse_setting_value(text, value_types[name])
    return dataclasses.replace(default_settings, **new_values)


def find_changed_settings(default_settings: Settings, settings: Settings) -> dict[str, dict[str, object]]:
    """기본값과 다른 설정값마다, 기본값과 새 값."""
    default_values = dataclasses.asdict(default_settings)
    changed_values = {}
    for name, value in dataclasses.asdict(settings).items():
        if value != default_values[name]:
            changed_values[name] = {"default": default_values[name], "value": value}
    return changed_values


def describe_settings(default_settings: Settings, settings: Settings) -> str:
    """화면에 출력할 한 줄: 기본값과 다른 것만 기본값과 함께 적는다."""
    parts = []
    for name, values in find_changed_settings(default_settings, settings).items():
        parts.append(f"{name} {values['value']}(기본값 {values['default']})")
    if not parts:
        return "설정값: 모두 기본값"
    return "설정값: " + ", ".join(parts) + ", 나머지는 기본값"


def make_settings_record(default_settings: Settings, settings: Settings) -> dict[str, object]:
    return {"changed": find_changed_settings(default_settings, settings), "values": dataclasses.asdict(settings)}


def save_settings_records(records: dict[str, dict[str, object]], directory: Path) -> None:
    """알고리즘과 과제의 설정값들을 파일 하나에 저장한다."""
    text = json.dumps(records, ensure_ascii=False, indent=2)
    (directory / SETTINGS_FILE_NAME).write_text(text + "\n", encoding="utf-8")
