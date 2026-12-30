"""내보낸 ONNX 정책이 이 컴퓨터에서도 같은 행동을 내는지, 얼마나 빨리 내는지 확인한다.

PyTorch는 쓰지 않는다. numpy와 onnxruntime만 있으면 되므로, 실제 팔을 움직이는 Jetson에서도 그대로 돌린다.
정책마다 폴더가 하나씩 있고, 그 안에 정책(policy.onnx)과 견줄 답(observations_and_actions.npz)이 들어 있다.
답은 PyTorch의 정책이 시도를 돌리며 받은 관측과 그때 낸 행동이다. export_the_policies_to_onnx.py가 만든다.

기준은 재기 전에 정했다.
  1. 같은 관측에서 두 행동의 가장 큰 차이가 0.0001 이하다. 행동 1은 한 스텝에 목표를 옮기는 가장 큰 폭(몇 도)이므로,
     0.0001은 모터가 각도를 읽는 한 칸(0.088도)의 100분의 1보다 작다.
  2. 행동 하나를 내는 시간이, 100번 가운데 99번은 3.3ms 이하다. 명령은 33ms마다 하나이고, 그 10분의 1이다.
     나머지는 카메라와 모터의 몫이다.

실행: python check_the_onnx_policies.py --folder <정책 폴더들이 든 폴더> --table <적을 표 파일>
"""

import argparse
import csv
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy
import onnxruntime

NAME_OF_THE_ONNX_FILE = "policy.onnx"
NAME_OF_THE_ANSWERS = "observations_and_actions.npz"
NAME_OF_THE_ACTION = "action"
WHERE_TO_CALCULATE = ("CPUExecutionProvider",)
LARGEST_DIFFERENCE_OF_THE_ACTIONS = 1e-4
LONGEST_TIME_IN_MILLISECONDS = 3.3
CALLS_BEFORE_THE_CLOCK_COUNTS = 50
PERCENTILE_OF_THE_SLOW_CALLS = 99.0
MILLISECONDS_IN_A_SECOND = 1000.0


@dataclass(frozen=True)
class ResultOfTheCheck:
    """정책 하나가 이 컴퓨터에서 낸 결과."""

    name: str
    observations_compared: int
    largest_difference: float
    median_milliseconds: float
    milliseconds_of_99_percent: float

    def is_the_same(self) -> bool:
        return self.largest_difference <= LARGEST_DIFFERENCE_OF_THE_ACTIONS

    def is_fast_enough(self) -> bool:
        return self.milliseconds_of_99_percent <= LONGEST_TIME_IN_MILLISECONDS


def session_of(file_of_the_policy: Path) -> onnxruntime.InferenceSession:
    """정책을 읽는다. 스레드는 하나만 쓴다. 나머지 코어는 카메라와 모터의 몫이다."""
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return onnxruntime.InferenceSession(str(file_of_the_policy), options, providers=list(WHERE_TO_CALCULATE))


def check_the_policy(folder: Path) -> ResultOfTheCheck:
    """적어 둔 관측을 하나씩 넣어, 행동을 견주고 걸린 시간을 잰다. 처음 몇 번은 느리므로 시간에서 뺀다."""
    session = session_of(folder / NAME_OF_THE_ONNX_FILE)
    with numpy.load(folder / NAME_OF_THE_ANSWERS) as answers:
        expected_actions = answers[NAME_OF_THE_ACTION]
        inputs = {name: answers[name] for name in answers.files if name != NAME_OF_THE_ACTION}
    largest_difference = 0.0
    milliseconds = []
    for index in range(len(expected_actions)):
        one_observation = {name: values[index : index + 1] for name, values in inputs.items()}
        start = time.perf_counter()
        action = session.run([NAME_OF_THE_ACTION], one_observation)[0][0]
        milliseconds.append((time.perf_counter() - start) * MILLISECONDS_IN_A_SECOND)
        largest_difference = max(largest_difference, float(numpy.abs(action - expected_actions[index]).max()))
    counted = milliseconds[CALLS_BEFORE_THE_CLOCK_COUNTS:]
    return ResultOfTheCheck(
        name=folder.name,
        observations_compared=len(expected_actions),
        largest_difference=largest_difference,
        median_milliseconds=float(numpy.median(counted)),
        milliseconds_of_99_percent=float(numpy.percentile(counted, PERCENTILE_OF_THE_SLOW_CALLS)),
    )


def word_of(*, passes: bool) -> str:
    if passes:
        return "통과"
    return "떨어짐"


def say_the_check(result: ResultOfTheCheck) -> None:
    print(
        f"  {result.name}: 관측 {result.observations_compared}개에서 행동의 가장 큰 차이 "
        f"{result.largest_difference:.1e}(기준 {LARGEST_DIFFERENCE_OF_THE_ACTIONS:.0e} 이하, "
        f"{word_of(passes=result.is_the_same())}) | 행동 하나에 가운데값 {result.median_milliseconds:.3f}ms, "
        f"100번 가운데 99번은 {result.milliseconds_of_99_percent:.3f}ms 이하(기준 {LONGEST_TIME_IN_MILLISECONDS}ms, "
        f"{word_of(passes=result.is_fast_enough())})",
        flush=True,
    )


def folders_with_a_policy(folder: Path) -> list[Path]:
    return sorted(path.parent for path in folder.glob(f"*/{NAME_OF_THE_ONNX_FILE}"))


def main() -> None:
    parser = argparse.ArgumentParser(description="ONNX 정책이 이 컴퓨터에서도 같은 행동을 내는지 확인한다.")
    parser.add_argument("--folder", type=Path, required=True, help="정책 폴더들이 든 폴더")
    parser.add_argument("--table", type=Path, required=True)
    arguments = parser.parse_args()
    folders = folders_with_a_policy(arguments.folder)
    if not folders:
        raise SystemExit(f"정책이 없습니다: {arguments.folder}")
    print(f"[확인] ONNX 정책 {len(folders)}개, onnxruntime {onnxruntime.__version__}, CPU 스레드 하나")
    results = []
    for folder in folders:
        result = check_the_policy(folder)
        results.append(result)
        say_the_check(result)
    with arguments.table.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(asdict(results[0])), lineterminator="\n")
        writer.writeheader()
        for result in results:
            writer.writerow(asdict(result))
    print(f"[표] 저장: {arguments.table}")


if __name__ == "__main__":
    main()
