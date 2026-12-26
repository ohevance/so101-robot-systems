"""하나씩 바꿔 볼 것들의 목록과, 그것을 차례로 학습하는 도구의 테스트.

보는 파일: reinforcement_learning/variants_of_the_trainings.py, train_the_variants.py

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

import ppo  # noqa: E402  위의 것이 없으면 건너뛰어야 해서 그 뒤에 불러온다.
import sac  # noqa: E402  위와 같은 이유다.
import settings_from_the_command  # noqa: E402  위와 같은 이유다.
import so101_reach_environment as reach  # noqa: E402  위와 같은 이유다.
import train_the_variants as training  # noqa: E402  위와 같은 이유다.
import variants_of_the_trainings  # noqa: E402  위와 같은 이유다.

DEFAULT_SETTINGS = {"ppo": ppo.SettingsOfPpo(), "sac": sac.SettingsOfSac()}
SEEDS_OF_THE_TEST = [1, 2, 3]


@pytest.mark.parametrize("algorithm", ["ppo", "sac"])
def test_every_variant_changes_exactly_one_setting_of_its_algorithm(algorithm: str) -> None:
    default_settings = DEFAULT_SETTINGS[algorithm]
    default_values = dataclasses.asdict(default_settings)
    for variant in variants_of_the_trainings.VARIANTS_OF_THE_ALGORITHMS[algorithm]:
        settings = settings_from_the_command.settings_with_the_changes(default_settings, [variant.change()])
        names_that_differ = []
        for name, value in dataclasses.asdict(settings).items():
            if value != default_values[name]:
                names_that_differ.append(name)
        assert names_that_differ == [variant.name_of_the_setting]


def test_every_variant_of_the_task_changes_the_task() -> None:
    for variant in variants_of_the_trainings.VARIANTS_OF_THE_TASK:
        task = settings_from_the_command.settings_with_the_changes(reach.DEFAULT_TASK, variant.changes)
        changed_values = settings_from_the_command.values_that_were_changed(reach.DEFAULT_TASK, task)
        assert len(changed_values) == len(variant.changes)
        assert variant.arguments_of_the_training()[0] == "--task"


@pytest.mark.parametrize("what", ["ppo", "sac", "task"])
def test_every_variant_has_its_own_folder(what: str) -> None:
    variants = variants_of_the_trainings.ALL_VARIANTS[what]
    names_of_the_folders = [variant.name_of_the_folder() for variant in variants]
    assert len(set(names_of_the_folders)) == len(variants)


def trainings_of_the_test(output: Path) -> training.TrainingsOfOneVariant:
    variant = variants_of_the_trainings.VariantOfTheSettings("discount", "0.9")
    trainings = training.TrainingsOfOneVariant(output / "script.py", variant, output, SEEDS_OF_THE_TEST)
    for folder in trainings.folders_of_the_seeds:
        folder.mkdir(parents=True)
    return trainings


def test_a_variant_is_finished_when_every_seed_has_its_table_of_the_evaluation(tmp_path: Path) -> None:
    trainings = trainings_of_the_test(tmp_path)
    assert not trainings.is_finished()
    for folder in trainings.folders_of_the_seeds:
        (folder / training.NAME_OF_THE_TABLE_OF_THE_EVALUATION).write_text("table", encoding="utf-8")
    assert trainings.is_finished()


def test_only_seeds_with_a_policy_and_without_a_table_are_evaluated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trainings = trainings_of_the_test(tmp_path)
    evaluated_seed, waiting_seed, _seed_that_failed = trainings.folders_of_the_seeds
    for folder in (evaluated_seed, waiting_seed):
        (folder / training.NAME_OF_THE_POLICY_FILE).write_text("policy", encoding="utf-8")
    (evaluated_seed / training.NAME_OF_THE_TABLE_OF_THE_EVALUATION).write_text("table", encoding="utf-8")
    folders_that_were_evaluated = []
    monkeypatch.setattr(training, "evaluate_the_policy_in", folders_that_were_evaluated.append)
    trainings.evaluate()
    assert folders_that_were_evaluated == [waiting_seed]
