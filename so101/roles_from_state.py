"""Reads the newest state result on this PC and prints which board belongs to which arm.

Output: two lines, 'follower <name under /dev/serial/by-id>' and 'leader <name>'. The arm is told apart by the
supply voltage its motors report: the follower runs on 12 V, the leader on 5 V.
"""

from __future__ import annotations

import glob
import json
import os
import sys

EXPECTED_MOTOR_IDS = [1, 2, 3, 4, 5, 6]
EXIT_CODE_WHEN_ROLES_ARE_NOT_KNOWN = 1


def newest_state_file(results_folder: str) -> str | None:
    state_files = sorted(glob.glob(os.path.join(results_folder, "state_*.json")))
    if len(state_files) == 0:
        return None
    return state_files[-1]


def board_of_each_arm(state: dict) -> tuple[dict, list[str]]:
    """Returns ({'follower': by_id, 'leader': by_id}, problems)."""
    boards: dict = {}
    problems = []
    for port in state.get("ports", []):
        arm = port.get("arm_by_supply_voltage")
        if arm is None:
            continue
        if port.get("ids_that_answer_a_ping") != EXPECTED_MOTOR_IDS:
            problems.append(f"{arm}: motors that answered were {port.get('ids_that_answer_a_ping')}")
            continue
        name_under_by_id = port.get("by_id")
        if name_under_by_id is None or name_under_by_id == "":
            problems.append(f"{arm}: the board has no name under /dev/serial/by-id")
            continue
        if arm in boards:
            problems.append(f"two boards look like the {arm} arm")
            continue
        boards[arm] = name_under_by_id
    for arm in ("follower", "leader"):
        if arm not in boards and not any(problem.startswith(arm) for problem in problems):
            problems.append(f"{arm}: no board with this arm's supply voltage was read")
    return boards, problems


def main() -> None:
    state_path = newest_state_file(sys.argv[1])
    if state_path is None:
        print("no state result yet")
        sys.exit(EXIT_CODE_WHEN_ROLES_ARE_NOT_KNOWN)
    with open(state_path, encoding="utf-8") as state_file:
        state = json.load(state_file)
    boards, problems = board_of_each_arm(state)
    if len(problems) > 0 or set(boards) != {"follower", "leader"}:
        message = "the two arms were not both read"
        if len(problems) > 0:
            message = "; ".join(problems)
        print(message)
        sys.exit(EXIT_CODE_WHEN_ROLES_ARE_NOT_KNOWN)
    print(f"follower {boards['follower']}")
    print(f"leader {boards['leader']}")


if __name__ == "__main__":
    main()
