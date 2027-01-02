"""설정을 하나씩 바꿔 볼 목록과, 그 목록을 순서대로 학습하는 스크립트의 테스트.

테스트하는 파일: reinforcement_learning/training_variants.py, train_variants.py

PyTorch, matplotlib, MuJoCo, Gymnasium 가운데 하나라도 없는 곳에서는 건너뛴다.
"""

import dataclasses
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("torch")
pytest.importorskip("matplotlib")
pytest.importorskip("mujoco")
pytest.importorskip("gymnasium")

import command_line_settings  # noqa: E402  위와 같은 이유다.
import ppo  # noqa: E402  위의 것이 없으면 건너뛰어야 해서 그 뒤에 불러온다.
import sac  # noqa: E402  위와 같은 이유다.
import so101_reach_environment as reach  # noqa: E402  위와 같은 이유다.
import train_variants as training  # noqa: E402  위와 같은 이유다.
import training_variants  # noqa: E402  위와 같은 이유다.

DEFAULT_SETTINGS = {"ppo": ppo.PpoSettings(), "sac": sac.SacSettings()}
TEST_SEEDS = [1, 2, 3]


@pytest.mark.parametrize("algorithm", ["ppo", "sac"])
def test_every_variant_changes_exactly_one_setting(algorithm: str) -> None:
    default_settings = DEFAULT_SETTINGS[algorithm]
    default_values = dataclasses.asdict(default_settings)
    for variant in training_variants.ALGORITHM_VARIANTS[algorithm]:
        settings = command_line_settings.apply_setting_changes(default_settings, [variant.format_change()])
        changed_names = []
        for name, value in dataclasses.asdict(settings).items():
            if value != default_values[name]:
                changed_names.append(name)
        assert changed_names == [variant.setting_name]


def test_every_task_variant_changes_the_task() -> None:
    for variant in training_variants.TASK_VARIANTS:
        task = command_line_settings.apply_setting_changes(reach.DEFAULT_TASK, variant.changes)
        changed_values = command_line_settings.find_changed_settings(reach.DEFAULT_TASK, task)
        assert len(changed_values) == len(variant.changes)
        assert variant.make_training_arguments()[0] == "--task"


@pytest.mark.parametrize("variant_kind", ["ppo", "sac", "task"])
def test_every_variant_has_its_own_directory(variant_kind: str) -> None:
    variants = training_variants.ALL_VARIANTS[variant_kind]
    directory_names = [variant.get_directory_name() for variant in variants]
    assert len(set(directory_names)) == len(variants)


def make_test_trainings(output: Path) -> training.VariantTrainings:
    variant = training_variants.SettingVariant("discount", "0.9")
    variant_trainings = training.VariantTrainings(output / "script.py", variant, output, TEST_SEEDS)
    for directory in variant_trainings.seed_directories:
        directory.mkdir(parents=True)
    return variant_trainings


def test_variant_is_finished_when_every_seed_has_evaluation_table(tmp_path: Path) -> None:
    variant_trainings = make_test_trainings(tmp_path)
    assert not variant_trainings.is_finished()
    for directory in variant_trainings.seed_directories:
        (directory / training.EVALUATION_TABLE_NAME).write_text("table", encoding="utf-8")
    assert variant_trainings.is_finished()


def test_only_seeds_with_policy_and_without_table_are_evaluated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    variant_trainings = make_test_trainings(tmp_path)
    evaluated_seed, waiting_seed, _failed_seed = variant_trainings.seed_directories
    for directory in (evaluated_seed, waiting_seed):
        (directory / training.NAME_OF_THE_POLICY_FILE).write_text("policy", encoding="utf-8")
    (evaluated_seed / training.EVALUATION_TABLE_NAME).write_text("table", encoding="utf-8")
    evaluated_directories = []
    monkeypatch.setattr(training, "evaluate_saved_policy", evaluated_directories.append)
    variant_trainings.evaluate()
    assert evaluated_directories == [waiting_seed]


def test_scripts_that_are_started_exist() -> None:
    scripts = {training.MULTIPLE_SEED_SCRIPT, training.EVALUATION_SCRIPT, *training.TRAINING_SCRIPTS.values()}
    assert all(script.is_file() for script in scripts)
