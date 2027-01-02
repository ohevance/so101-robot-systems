"""ONNX로 내보낸 정책이 이 컴퓨터에서도 같은 명령(action)을 내는지, 명령 하나를 계산하는 데 얼마나 걸리는지 확인한다.

PyTorch는 쓰지 않는다. numpy와 onnxruntime만 있으면 되므로, 실제 팔을 움직이는 Jetson에서도 그대로 실행할 수 있다.
정책마다 폴더가 하나씩 있다. 폴더에는 정책(policy.onnx)과 비교할 정답(observations_and_actions.npz)이 들어 있다.
정답은 PyTorch 정책으로 에피소드를 실행하면서 기록한 관측과 명령이다. export_policies_to_onnx.py가 만든다.

합격 기준(측정하기 전에 정했다)
  1. 같은 관측을 넣었을 때 두 명령의 차이가 가장 큰 곳에서도 0.0001 이하다. 명령의 값 1은 한 스텝에 관절 목표를 옮길
     수 있는 최대 폭(몇 도)이므로, 0.0001은 모터가 각도를 읽는 최소 단위(0.088도)의 100분의 1보다 작다.
  2. 명령 하나를 계산하는 시간이 100번 가운데 99번은 3.3ms 이하다. 명령은 33ms마다 하나씩 보내므로 그 10분의 1이다.
     나머지 시간은 카메라와 모터가 쓴다.

실행: python check_onnx_policies.py --directory <정책 폴더들이 있는 폴더> --table <결과 표를 저장할 파일>
"""

import argparse
import csv
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy
import onnxruntime

ONNX_FILE_NAME = "policy.onnx"
EXPECTED_ACTIONS_NAME = "observations_and_actions.npz"
ACTION_NAME = "action"
EXECUTION_PROVIDERS = ("CPUExecutionProvider",)
MAX_ACTION_DIFFERENCE = 1e-4
MAX_INFERENCE_TIME_MS = 3.3
WARMUP_CALL_COUNT = 50
SLOW_CALL_PERCENTILE = 99.0
MILLISECONDS_PER_SECOND = 1000.0


@dataclass(frozen=True)
class CheckResult:
    """정책 하나를 이 컴퓨터에서 확인한 결과."""

    name: str
    observations_compared: int
    max_difference: float
    median_duration_ms: float
    slow_call_time_ms: float

    def is_same(self) -> bool:
        return self.max_difference <= MAX_ACTION_DIFFERENCE

    def is_fast_enough(self) -> bool:
        return self.slow_call_time_ms <= MAX_INFERENCE_TIME_MS


def open_session(policy_file: Path) -> onnxruntime.InferenceSession:
    """정책을 읽는다. CPU 스레드는 하나만 쓴다. 나머지 코어는 카메라와 모터를 처리하는 데 쓴다."""
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return onnxruntime.InferenceSession(str(policy_file), options, providers=list(EXECUTION_PROVIDERS))


def check_policy(directory: Path) -> CheckResult:
    """저장해 둔 관측을 하나씩 넣어 명령을 비교하고, 걸린 시간을 측정한다. 처음 몇 번은 느리므로 시간 계산에서
    뺀다."""
    session = open_session(directory / ONNX_FILE_NAME)
    with numpy.load(directory / EXPECTED_ACTIONS_NAME) as answers:
        expected_actions = answers[ACTION_NAME]
        inputs = {name: answers[name] for name in answers.files if name != ACTION_NAME}
    max_difference = 0.0
    durations_ms = []
    for index in range(len(expected_actions)):
        single_observation = {name: values[index : index + 1] for name, values in inputs.items()}
        start = time.perf_counter()
        action = session.run([ACTION_NAME], single_observation)[0][0]
        durations_ms.append((time.perf_counter() - start) * MILLISECONDS_PER_SECOND)
        max_difference = max(max_difference, float(numpy.abs(action - expected_actions[index]).max()))
    counted = durations_ms[WARMUP_CALL_COUNT:]
    return CheckResult(
        name=directory.name,
        observations_compared=len(expected_actions),
        max_difference=max_difference,
        median_duration_ms=float(numpy.median(counted)),
        slow_call_time_ms=float(numpy.percentile(counted, SLOW_CALL_PERCENTILE)),
    )


def format_verdict(*, is_passing: bool) -> str:
    if is_passing:
        return "통과"
    return "기준에 못 미침"


def print_check(result: CheckResult) -> None:
    print(
        f"  {result.name}: 관측 {result.observations_compared}개 | 명령의 최대 차이 "
        f"{result.max_difference:.1e}(기준 {MAX_ACTION_DIFFERENCE:.0e} 이하, "
        f"{format_verdict(is_passing=result.is_same())}) | "
        f"명령 하나를 계산하는 시간: 중앙값 {result.median_duration_ms:.3f}ms, "
        f"100번 가운데 99번은 {result.slow_call_time_ms:.3f}ms 이하(기준 {MAX_INFERENCE_TIME_MS}ms, "
        f"{format_verdict(is_passing=result.is_fast_enough())})",
        flush=True,
    )


def find_policy_directories(directory: Path) -> list[Path]:
    return sorted(path.parent for path in directory.glob(f"*/{ONNX_FILE_NAME}"))


def main() -> None:
    parser = argparse.ArgumentParser(description="ONNX 정책이 이 컴퓨터에서도 같은 명령을 계산하는지 확인한다.")
    parser.add_argument("--directory", type=Path, required=True, help="정책 폴더들이 있는 폴더")
    parser.add_argument("--table", type=Path, required=True)
    arguments = parser.parse_args()
    directories = find_policy_directories(arguments.directory)
    if not directories:
        raise SystemExit(f"정책이 없습니다: {arguments.directory}")
    print(f"[확인] ONNX 정책 {len(directories)}개, onnxruntime {onnxruntime.__version__}, CPU 스레드 하나")
    results = []
    for directory in directories:
        result = check_policy(directory)
        results.append(result)
        print_check(result)
    with arguments.table.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(asdict(results[0])), lineterminator="\n")
        writer.writeheader()
        for result in results:
            writer.writerow(asdict(result))
    print(f"[표] 저장: {arguments.table}")


if __name__ == "__main__":
    main()
