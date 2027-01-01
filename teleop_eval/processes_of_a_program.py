"""이 PC에서 도는 프로세스를 프로그램의 이름으로 찾는다. 리눅스의 /proc을 읽는다."""

from pathlib import Path

FOLDER_OF_THE_PROCESSES = Path("/proc")
# "python3 프로그램.py 인자..."에서 프로그램이 놓이는 자리.
PLACE_OF_THE_PROGRAM = 1


def process_ids_of(program: str, folder: Path = FOLDER_OF_THE_PROCESSES) -> list[int]:
    """Python으로 그 프로그램을 돌리는 프로세스들. 프로그램의 이름을 인자로만 받은 프로세스(지켜보는 쪽)는 아니다."""
    process_ids = []
    for entry in folder.iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            words = (entry / "cmdline").read_bytes().split(b"\0")
        except OSError:
            # 목록을 읽는 사이에 끝난 프로세스다.
            continue
        if len(words) > PLACE_OF_THE_PROGRAM and Path(words[PLACE_OF_THE_PROGRAM].decode()).name == program:
            process_ids.append(int(entry.name))
    return sorted(process_ids)
