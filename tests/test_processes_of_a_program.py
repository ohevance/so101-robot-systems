"""프로세스를 프로그램의 이름으로 찾는 부분의 테스트. 가짜 /proc을 만들어 준다."""

from pathlib import Path

from processes_of_a_program import process_ids_of


def add_a_process(folder: Path, process_id: int, *words: str) -> None:
    place = folder / str(process_id)
    place.mkdir()
    (place / "cmdline").write_bytes(b"\0".join(word.encode() for word in words) + b"\0")


def test_only_the_program_itself_is_found(tmp_path: Path) -> None:
    add_a_process(tmp_path, 7, "python3", "/install/inference.py", "--ros-args")
    add_a_process(tmp_path, 5, "python3", "/install/inference.py")
    # 지켜보는 쪽은 그 이름을 인자로 받았을 뿐이다.
    add_a_process(tmp_path, 6, "python3", "/install/keep_the_node_alive.py", "--", "/install/inference.py")
    add_a_process(tmp_path, 8, "bash")
    (tmp_path / "meminfo").write_text("프로세스가 아니다", encoding="utf-8")
    assert process_ids_of("inference.py", tmp_path) == [5, 7]


def test_a_process_that_ended_meanwhile_is_passed_by(tmp_path: Path) -> None:
    (tmp_path / "9").mkdir()
    assert process_ids_of("inference.py", tmp_path) == []
