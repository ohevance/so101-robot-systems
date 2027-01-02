"""언어 모델이 도구를 호출할 수 있는지, 얼마나 빠른지 미리 확인한다. 실험을 시작하기 전에 한 번 실행한다.

python check_language_model_tool_calls.py --model qwen3.5:9b --address http://127.0.0.1:11434
"""

import argparse
import json
import urllib.request

from local_language_model import DEFAULT_MODEL, LOCAL_SERVER_URL, LocalLanguageModel, ModelReply
from reward_experiment_tools import make_tool_description

QUESTION = "블록이 책상에서 4cm 떠 있고, 두 턱이 모두 블록에 닿아 있습니다. 도구를 불러 지금의 단계를 알려 주세요."
TEST_TOOL_NAME = "tell_the_stage"
STAGES = ("reaching", "grasping", "carrying")
RIGHT_STAGE = "carrying"
MAX_TRIES = 3
BYTES_PER_GIGABYTE = 1e9


def ask_once(model: LocalLanguageModel) -> ModelReply:
    stage = {"type": "string", "enum": list(STAGES), "description": "다가가는 중, 쥐는 중, 들고 옮기는 중 가운데 하나"}
    description = make_tool_description(
        TEST_TOOL_NAME, "로봇 팔의 일이 어느 단계인지 알려 준다.", {"stage": stage}, ["stage"]
    )
    return model.generate_reply([{"role": "user", "content": QUESTION}], [description])


def describe_memory_use(server_url: str) -> str:
    """모델이 GPU 메모리에 모두 올라갔는지. 올라가지 못한 부분은 CPU가 계산해서 느려진다."""
    with urllib.request.urlopen(f"{server_url}/api/ps", timeout=30) as response:
        models = json.loads(response.read()).get("models", [])
    if not models:
        return "메모리: 알 수 없음"
    total_gb = models[0].get("size", 0) / BYTES_PER_GIGABYTE
    gpu_gb = models[0].get("size_vram", 0) / BYTES_PER_GIGABYTE
    return f"메모리: 전체 {total_gb:.1f}GB 가운데 GPU에 {gpu_gb:.1f}GB"


def main() -> None:
    parser = argparse.ArgumentParser(description="언어 모델이 도구를 호출하는지 확인한다.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--address", default=LOCAL_SERVER_URL)
    arguments = parser.parse_args()
    model = LocalLanguageModel(arguments.model, arguments.address)
    for number in range(1, MAX_TRIES + 1):
        reply = ask_once(model)
        speed = reply.token_count / max(reply.duration_s, 0.1)
        print(f"  {number}번째 요청: {reply.duration_s:.0f}초, 초당 토큰 {speed:.0f}개", flush=True)
        if reply.tool_calls and reply.tool_calls[0].name == TEST_TOOL_NAME:
            stage = reply.tool_calls[0].arguments.get("stage")
            is_right = stage == RIGHT_STAGE
            print(
                f"  도구를 호출했습니다: {stage} (정답 여부: {is_right}). {describe_memory_use(arguments.address)}",
                flush=True,
            )
            return
    raise RuntimeError(f"언어 모델이 {MAX_TRIES}번 요청해도 도구를 호출하지 않았습니다. 마지막 답: {reply.text[:200]}")


if __name__ == "__main__":
    main()
