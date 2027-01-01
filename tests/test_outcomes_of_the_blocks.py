from pathlib import Path

from outcomes_of_the_blocks import OutcomeOfABlock, blocks_with_a_fault, read_the_outcomes, text_of_the_outcomes

NEVER = 0


def outcomes_with(attempts_of_each: list[int]) -> list[OutcomeOfABlock]:
    """블록마다 몇 번 만에 넣었는지로 결과를 만든다. NEVER는 세 번을 해도 넣지 못한 블록이다."""
    outcomes = []
    for block, attempts in enumerate(attempts_of_each, start=1):
        if attempts == NEVER:
            outcomes.append(OutcomeOfABlock(block, is_in_the_box=False, attempts=3, seconds=130.0))
        else:
            outcomes.append(OutcomeOfABlock(block, is_in_the_box=True, attempts=attempts, seconds=10.0 + block))
    return outcomes


def test_the_summary_says_how_many_tries_it_took() -> None:
    lines = text_of_the_outcomes(outcomes_with([1, 1, 2, 1]), broken_blocks=[]).splitlines()
    assert lines == [
        "고장이 없던 블록: 4개 가운데 4개를 넣음",
        "  정책이 1번 움직여 넣음: 3개",
        "  정책이 2번 움직여 넣음: 1개",
        "  블록 하나에 걸린 시간: 가운데 12.5초, 가장 긴 것 14.0초",
        "상자에 넣음: 4/4 (기준 95%) [지킴]",
    ]


def test_the_blocks_with_a_fault_are_counted_apart() -> None:
    lines = text_of_the_outcomes(outcomes_with([1, 2, 1, NEVER]), broken_blocks={2, 4}).splitlines()
    assert lines[0] == "고장이 없던 블록: 2개 가운데 2개를 넣음"
    assert "도중에 고장이 난 블록: 2개 가운데 1개를 넣음" in lines
    assert lines[-1] == "상자에 넣음: 3/4 (기준 95%) [못 지킴]"


def test_nothing_in_the_box_at_all() -> None:
    lines = text_of_the_outcomes(outcomes_with([NEVER, NEVER]), broken_blocks=[]).splitlines()
    assert lines == ["고장이 없던 블록: 2개 가운데 0개를 넣음", "상자에 넣음: 0/2 (기준 95%) [못 지킴]"]


def test_the_tables_of_the_nodes_are_read(tmp_path: Path) -> None:
    table = tmp_path / "blocks.csv"
    table.write_text("block,is_in_the_box,attempts,seconds\n1,1,2,17.25\n2,0,3,131.5\n", encoding="utf-8")
    assert read_the_outcomes(table) == [
        OutcomeOfABlock(block=1, is_in_the_box=True, attempts=2, seconds=17.25),
        OutcomeOfABlock(block=2, is_in_the_box=False, attempts=3, seconds=131.5),
    ]
    table = tmp_path / "broken.csv"
    table.write_text("block,fault,seconds_after_the_policy_woke\n2,policy_dies,1.25\n", encoding="utf-8")
    assert blocks_with_a_fault(table) == {2}
