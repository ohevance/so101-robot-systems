"""에이전트와 대화하는 회차 하나: 메시지를 보내고, 에이전트가 호출한 도구를 실행해 결과를 돌려주는 일을 반복한다.

보상을 설계하는 실험이든 다른 팔에 맞추는 실험이든 순서는 같고, 쓰는 도구만 다르다.
주고받은 메시지는 모두 파일에 이어서 기록한다.
"""

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Protocol

from local_language_model import LanguageModel, Message, ToolCall, make_tool_result_message

CONVERSATION_FILE_NAME = "conversation.jsonl"
MAX_REMINDERS_PER_ROUND = 3
MAX_PRINTED_REASON_LENGTH = 200
REMINDER = "글만 적으면 아무 일도 일어나지 않습니다. 도구 가운데 하나를 부르세요."


class RoundTools(Protocol):
    """대화를 진행하는 데 필요한 도구 쪽의 기능."""

    round_number: int
    is_round_over: bool

    def get_tool_descriptions(self) -> list[Message]:
        """모델에게 알려 줄 도구의 이름과 인자."""
        ...

    def run_tool(self, tool_call: ToolCall) -> str:
        """도구를 실행하고, 에이전트에게 보여 줄 결과를 글로 돌려준다."""
        ...

    def get_max_calls_per_round(self) -> int: ...

    def end_round(self) -> str:
        """에이전트가 스스로 끝내지 않은 회차를 마무리한다. 마무리하면서 한 일을 글로 돌려준다."""
        ...


class ConversationRecord:
    """주고받은 메시지를 하나씩 파일에 이어서 기록한다. 도중에 멈춰도 그때까지의 기록이 남는다."""

    def __init__(self, directory: Path) -> None:
        self.path = directory / CONVERSATION_FILE_NAME
        self.start_time_s = time.monotonic()

    def add(self, round_number: int, kind: str, **contents: object) -> None:
        elapsed_s = round(time.monotonic() - self.start_time_s, 1)
        line = {"round": round_number, "elapsed_s": elapsed_s, "kind": kind, **contents}
        with self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(line, ensure_ascii=False) + "\n")


def run_round(model: LanguageModel, tools: RoundTools, record: ConversationRecord, task: str, question: str) -> None:
    """회차 하나를 진행한다.

    에이전트가 회차를 끝내는 도구를 호출하면 끝난다. 도구를 호출하지 않고 글만 쓰면 정해 둔 횟수까지 다시 알려 준다.
    """
    round_number = tools.round_number
    messages: list[Message] = [{"role": "system", "content": task}, {"role": "user", "content": question}]
    record.add(round_number, "question", text=question)
    reminder_count = 0
    call_count = 0
    while not tools.is_round_over and call_count < tools.get_max_calls_per_round():
        reply = model.generate_reply(messages, tools.get_tool_descriptions())
        record.add(round_number, "reply", **asdict(reply))
        messages.append(reply.to_message())
        if not reply.tool_calls:
            reminder_count += 1
            if reminder_count > MAX_REMINDERS_PER_ROUND:
                break
            messages.append({"role": "user", "content": REMINDER})
            continue
        for tool_call in reply.tool_calls:
            call_count += 1
            print(f"    {tool_call.name}: {get_call_reason(tool_call)}", flush=True)
            tool_result = tools.run_tool(tool_call)
            record.add(round_number, "tool", name=tool_call.name, answer=tool_result)
            print(f"      → {get_first_line(tool_result)}", flush=True)
            messages.append(make_tool_result_message(tool_call.name, tool_result))
            if tools.is_round_over:
                break
    if not tools.is_round_over:
        record.add(round_number, "tool", name="the round was ended", answer=tools.end_round())


def get_call_reason(tool_call: ToolCall) -> str:
    """화면에 출력할, 에이전트가 적은 이유. 이유를 적지 않는 도구이면 인자를 그대로 출력한다."""
    reason = tool_call.arguments.get("reason", tool_call.arguments)
    return " ".join(str(reason).split())[:MAX_PRINTED_REASON_LENGTH]


def get_first_line(text: str) -> str:
    return text.splitlines()[0]
