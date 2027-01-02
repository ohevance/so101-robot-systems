"""명령에서 설정값을 바꾸는 것(reinforcement_learning/command_line_settings.py)의 테스트."""

import dataclasses
import json
from pathlib import Path

import command_line_settings
import pytest


@dataclasses.dataclass(frozen=True)
class TestSettings:
    learning_rate: float = 3e-4
    epoch_count: int = 10
    is_learning_rate_annealed: bool = True
    fixed_entropy_coefficient: float | None = None


def test_only_named_settings_are_changed_with_correct_types() -> None:
    setting_changes = ["epoch_count=3", "is_learning_rate_annealed=false", "fixed_entropy_coefficient=0.2"]
    settings = command_line_settings.apply_setting_changes(TestSettings(), setting_changes)
    assert settings == TestSettings(3e-4, 3, is_learning_rate_annealed=False, fixed_entropy_coefficient=0.2)
    assert isinstance(settings.epoch_count, int)


def test_no_change_gives_default_settings() -> None:
    assert command_line_settings.apply_setting_changes(TestSettings(), []) == TestSettings()


@pytest.mark.parametrize(
    "change",
    [
        "learning_rat=1e-3",
        "learning_rate",
        "learning_rate=fast",
        "epoch_count=2.5",
        "is_learning_rate_annealed=0",
    ],
)
def test_invalid_setting_name_or_value_is_rejected(change: str) -> None:
    with pytest.raises(ValueError):
        command_line_settings.apply_setting_changes(TestSettings(), [change])


def test_description_names_only_changed_settings() -> None:
    default_settings = TestSettings()
    settings = command_line_settings.apply_setting_changes(default_settings, ["learning_rate=1e-3"])
    line = command_line_settings.describe_settings(default_settings, settings)
    assert line == "설정값: learning_rate 0.001(기본값 0.0003), 나머지는 기본값"
    unchanged_description = command_line_settings.describe_settings(default_settings, default_settings)
    assert unchanged_description == "설정값: 모두 기본값"


def test_saved_file_contains_changed_and_all_values(tmp_path: Path) -> None:
    default_settings = TestSettings()
    settings = command_line_settings.apply_setting_changes(default_settings, ["epoch_count=20"])
    record = command_line_settings.make_settings_record(default_settings, settings)
    command_line_settings.save_settings_records({"PPO": record}, tmp_path)
    settings_file = tmp_path / command_line_settings.SETTINGS_FILE_NAME
    record_read_back = json.loads(settings_file.read_text(encoding="utf-8"))["PPO"]
    assert record_read_back["changed"] == {"epoch_count": {"default": 10, "value": 20}}
    assert record_read_back["values"] == dataclasses.asdict(settings)
