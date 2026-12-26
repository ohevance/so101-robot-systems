"""명령에서 설정값을 바꾸는 것(reinforcement_learning/settings_from_the_command.py)의 테스트."""

import dataclasses
import json
from pathlib import Path

import pytest
import settings_from_the_command


@dataclasses.dataclass(frozen=True)
class SettingsOfTheTest:
    learning_rate: float = 3e-4
    number_of_epochs: int = 10
    learning_rate_goes_down_to_zero: bool = True
    fixed_entropy_coefficient: float | None = None


def test_only_the_named_settings_are_changed_and_read_as_their_own_kind_of_value() -> None:
    changes = ["number_of_epochs=3", "learning_rate_goes_down_to_zero=false", "fixed_entropy_coefficient=0.2"]
    settings = settings_from_the_command.settings_with_the_changes(SettingsOfTheTest(), changes)
    assert settings == SettingsOfTheTest(3e-4, 3, learning_rate_goes_down_to_zero=False, fixed_entropy_coefficient=0.2)
    assert isinstance(settings.number_of_epochs, int)


def test_no_change_gives_the_default_settings() -> None:
    assert settings_from_the_command.settings_with_the_changes(SettingsOfTheTest(), []) == SettingsOfTheTest()


@pytest.mark.parametrize(
    "change",
    [
        "learning_rat=1e-3",
        "learning_rate",
        "learning_rate=fast",
        "number_of_epochs=2.5",
        "learning_rate_goes_down_to_zero=0",
    ],
)
def test_a_wrong_name_or_a_wrong_value_stops_instead_of_training_with_the_defaults(change: str) -> None:
    with pytest.raises(ValueError):
        settings_from_the_command.settings_with_the_changes(SettingsOfTheTest(), [change])


def test_the_line_names_only_what_differs_from_the_defaults() -> None:
    default_settings = SettingsOfTheTest()
    settings = settings_from_the_command.settings_with_the_changes(default_settings, ["learning_rate=1e-3"])
    line = settings_from_the_command.line_about_the_settings(default_settings, settings)
    assert line == "설정값: learning_rate 0.001(기본값 0.0003), 나머지는 기본값"
    line_without_changes = settings_from_the_command.line_about_the_settings(default_settings, default_settings)
    assert line_without_changes == "설정값: 모두 기본값"


def test_the_saved_file_tells_the_changed_values_and_all_values(tmp_path: Path) -> None:
    default_settings = SettingsOfTheTest()
    settings = settings_from_the_command.settings_with_the_changes(default_settings, ["number_of_epochs=20"])
    record = settings_from_the_command.record_of_the_settings(default_settings, settings)
    settings_from_the_command.save_the_records_of_the_settings({"PPO": record}, tmp_path)
    file_of_the_settings = tmp_path / settings_from_the_command.NAME_OF_THE_FILE_OF_THE_SETTINGS
    record_read_back = json.loads(file_of_the_settings.read_text(encoding="utf-8"))["PPO"]
    assert record_read_back["changed"] == {"number_of_epochs": {"default": 10, "value": 20}}
    assert record_read_back["values"] == dataclasses.asdict(settings)
