"""손의 과제에서 하나씩 바꾸고 배운 것을 그대로 배운 것과 바르게 견주는지 확인한다. 로봇 모델이 없어도 돈다."""

import csv
import sys
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("torch")
pytest.importorskip("mujoco")
pytest.importorskip("matplotlib")

FOLDER_OF_THE_REPOSITORY = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(FOLDER_OF_THE_REPOSITORY / "reinforcement_learning"))

import compare_the_parts_of_the_hand_task  # noqa: E402  위의 것이 없으면 건너뛰어야 해서 그 뒤에 불러온다.
from compare_the_parts_of_the_hand_task import (  # noqa: E402  위와 같은 이유다.
    AS_IT_IS,
    NAME_OF_THE_COMPARISON,
    NAME_OF_THE_PICTURE,
    first_moment_within_the_criteria,
    results_of,
    row_of,
)
from train_a_hand_with_ppo import NAME_OF_THE_LOG  # noqa: E402  위와 같은 이유다.
from try_the_hand_policies import (  # noqa: E402  위와 같은 이유다.
    CONDITION_AS_IT_IS,
    CONDITION_FINER_PHYSICS,
    CONDITION_RANDOMIZED,
    NAME_OF_THE_TABLE,
)

CONDITIONS = (CONDITION_AS_IT_IS, CONDITION_FINER_PHYSICS, CONDITION_RANDOMIZED)


def moment(million_steps: int, turns: float, share_of_drops: float) -> dict[str, str]:
    return {
        "steps": str(million_steps * 1_000_000),
        "median_turns_without_noise": str(turns),
        "share_of_drops_without_noise": str(share_of_drops),
    }


def write_the_table(rows: list[dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def put_the_results(folder: Path, way: str, turns_of_the_seeds: list[float]) -> None:
    """시드마다 500만 스텝에서 절반, 1,000만 스텝에서 끝의 바퀴 수에 닿은 것으로 적는다."""
    rows = []
    for seed, turns in enumerate(turns_of_the_seeds, start=1):
        name = f"{way}_seed_{seed}"
        write_the_table(
            [moment(5, turns / 2, 0.0), moment(10, turns, 0.0)], folder / "policies" / name / NAME_OF_THE_LOG
        )
        for condition in CONDITIONS:
            rows.append(
                {
                    "policy": name,
                    "condition": condition,
                    "median_turns": str(turns),
                    "share_of_drops": str(0.01 * seed),
                    "passes": str(turns >= 2.0),
                }
            )
    write_the_table(rows, folder / NAME_OF_THE_TABLE)


def test_both_criteria_have_to_be_met_at_the_same_moment() -> None:
    log = [moment(2, 2.5, 0.3), moment(4, 1.9, 0.0), moment(6, 2.0, 0.1), moment(8, 5.0, 0.0)]
    assert first_moment_within_the_criteria(log) == 6.0
    assert first_moment_within_the_criteria(log[:2]) == float("inf")


def test_the_seeds_are_told_by_their_middle_and_the_drops_by_the_worst(tmp_path: Path) -> None:
    put_the_results(tmp_path, "no_beat", [1.0, 3.0, 8.0])
    row = row_of("leap", "no_beat", results_of(tmp_path, "no_beat"))
    assert (row.seeds, row.seeds_that_pass, row.turns) == (3, 2, 3.0)
    assert row.worst_share_of_drops == pytest.approx(0.03)
    # 셋은 1,000만 스텝에 3바퀴, 500만 스텝에 4바퀴, 그리고 끝까지 닿지 못함이다. 가운데는 1,000만이다.
    assert row.million_steps_until_the_criteria == 10.0
    assert results_of(tmp_path, "no_penalty") is None


def test_the_policy_at_the_end_is_told_apart_from_the_one_that_was_kept(tmp_path: Path) -> None:
    """떨어뜨려서 남지 못한 정책도, 끝까지 배운 뒤에 얼마나 돌리고 떨어뜨렸는지는 적힌다."""
    put_the_results(tmp_path, "no_penalty", [0.2, 0.1])
    # 배우는 동안의 기록: 끝에는 두 바퀴를 넘게 돌리지만 열에 둘, 셋을 떨어뜨린다. 남긴 정책은 초반의 것이다.
    for seed, share_of_drops in ((1, 0.2), (2, 0.3)):
        log = [moment(2, 0.1 * seed, 0.0), moment(30, 2.0 + seed, share_of_drops)]
        write_the_table(log, tmp_path / "policies" / f"no_penalty_seed_{seed}" / NAME_OF_THE_LOG)
    row = row_of("leap", "no_penalty", results_of(tmp_path, "no_penalty"))
    assert (row.turns, row.seeds_that_pass) == (pytest.approx(0.15), 0)
    assert row.turns_at_the_end == 3.5
    assert row.worst_share_of_drops_at_the_end == pytest.approx(0.3)


def test_nothing_is_said_when_most_of_the_seeds_never_get_there(tmp_path: Path) -> None:
    put_the_results(tmp_path, "read_speed", [0.1, 0.2, 3.0])
    assert row_of("allex", "read_speed", results_of(tmp_path, "read_speed")).million_steps_until_the_criteria is None


def test_the_table_and_the_picture_are_made(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    put_the_results(tmp_path / "before" / "leap", AS_IT_IS, [3.0, 5.0])
    put_the_results(tmp_path / "changed" / "leap", "no_curriculum", [1.0, 2.5])
    options = ["--as-it-is", tmp_path / "before", "--changed", tmp_path / "changed", "--output", tmp_path / "output"]
    monkeypatch.setattr(sys, "argv", ["compare", *map(str, options)])
    compare_the_parts_of_the_hand_task.main()
    with (tmp_path / "output" / NAME_OF_THE_COMPARISON).open(encoding="utf-8") as file:
        ways = [row["way"] for row in csv.DictReader(file)]
    assert ways == [AS_IT_IS, "no_curriculum"]
    assert (tmp_path / "output" / NAME_OF_THE_PICTURE).stat().st_size > 0
