"""이 PC에서 실행하는 공개 언어 모델에게 메시지를 보내고 답을 받는다(Ollama의 /api/chat).

모델도 기록도 이 PC 밖으로 나가지 않는다. 모델의 답은 세 가지 가운데 하나다: 글, 도구를 호출해 달라는 요청,
JSON 스키마에 맞춘 JSON(구조화된 출력).
메시지에 이미지를 함께 넣어서 보낼 수도 있다(make_image_message).
"""

import base64
import json
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

LOCAL_SERVER_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = "qwen3.5:9b"
REPLY_TIMEOUT_S = 1200
# 한 회차의 대화가 모두 들어가는 길이(토큰 수). 회차가 바뀌면 대화를 새로 시작한다.
CONTEXT_LENGTH_TOKENS = 24_576
# 생각이 끝나지 않는 것을 막는다. 이만큼 쓰고도 답이 없으면, 생각하지 말고 답하라고 다시 요청한다.
MAX_REPLY_TOKENS = 6000
TEMPERATURE = 0.7
# JSON 스키마에 맞춰 답하게 할 때는 온도를 낮춰서, 같은 이미지에는 되도록 같은 답을 하게 한다.
STRUCTURED_REPLY_TEMPERATURE = 0.1
TRUNCATED_REPLY_REASON = "length"

Message = dict[str, object]


class ModelRequestError(Exception):
    """모델의 서버에 연결하지 못했거나, 받은 것이 답의 형식이 아니다."""


@dataclass(frozen=True)
class ToolCall:
    """모델이 호출한 도구 하나."""

    name: str
    arguments: dict[str, object]


@dataclass(frozen=True)
class ModelReply:
    """모델의 답. thinking은 답하기 전에 모델이 적은 생각이고, 다음 요청에는 보내지 않는다."""

    text: str
    thinking: str
    tool_calls: list[ToolCall]
    duration_s: float
    token_count: int

    def to_message(self) -> Message:
        """다음 요청에서 이전 대화로 보내는 형식."""
        message: Message = {"role": "assistant", "content": self.text}
        if self.tool_calls:
            message["tool_calls"] = [
                {"function": {"name": tool_call.name, "arguments": tool_call.arguments}}
                for tool_call in self.tool_calls
            ]
        return message


class LanguageModel(Protocol):
    """메시지를 받아 답하는 것. 테스트에서는 미리 적어 둔 답을 차례로 돌려주는 것으로 바꾼다."""

    def generate_reply(self, messages: Sequence[Message], tools: Sequence[Message]) -> ModelReply: ...


def make_image_message(text: str, png_bytes: bytes) -> Message:
    return {"role": "user", "content": text, "images": [base64.b64encode(png_bytes).decode("ascii")]}


def make_tool_result_message(name: str, text: str) -> Message:
    return {"role": "tool", "tool_name": name, "content": text}


def parse_arguments(value: object) -> dict[str, object]:
    """인자는 보통 dict로 오지만, JSON 문자열로 보내는 모델도 있다."""
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, dict):
        raise ValueError(f"인자가 이름과 값의 쌍이 아닙니다: {value!r}")
    return value


def get_text(message: dict[str, object], name: str) -> str:
    """값이 없거나 null이면 빈 문자열."""
    value = message.get(name)
    if value is None:
        return ""
    return str(value)


def parse_tool_calls(message: dict[str, object]) -> list[ToolCall]:
    raw_tool_calls = message.get("tool_calls")
    if raw_tool_calls is None:
        return []
    tool_calls = []
    for raw_tool_call in raw_tool_calls:
        function = raw_tool_call["function"]
        tool_calls.append(ToolCall(str(function["name"]), parse_arguments(function.get("arguments", {}))))
    return tool_calls


class LocalLanguageModel:
    """Ollama 서버에 요청을 보낸다."""

    def __init__(self, name: str = DEFAULT_MODEL, server_url: str = LOCAL_SERVER_URL, seed: int = 1) -> None:
        self.name = name
        self.server_url = server_url
        self.seed = seed
        self.request_count = 0

    def generate_reply(self, messages: Sequence[Message], tools: Sequence[Message]) -> ModelReply:
        response_body, duration_s = self.send_request(messages, tools, uses_thinking=True)
        was_truncated = response_body.get("done_reason") == TRUNCATED_REPLY_REASON
        if was_truncated and not response_body["message"].get("tool_calls"):
            response_body, retry_duration_s = self.send_request(messages, tools, uses_thinking=False)
            duration_s += retry_duration_s
        message = response_body["message"]
        try:
            tool_calls = parse_tool_calls(message)
        except (KeyError, TypeError, ValueError) as error:
            raise ModelRequestError(f"모델이 도구를 호출한 형식이 잘못됐습니다: {error}") from error
        return ModelReply(
            text=get_text(message, "content"),
            thinking=get_text(message, "thinking"),
            tool_calls=tool_calls,
            duration_s=round(duration_s, 1),
            token_count=int(response_body.get("eval_count", 0)),
        )

    def generate_structured_reply(
        self, messages: Sequence[Message], schema: Message
    ) -> tuple[dict[str, object], float]:
        """JSON 스키마에 맞춘 답(구조화된 출력)과 걸린 시간을 돌려준다.

        이 요청에서는 답하기 전의 생각 단계를 쓰지 않는다.
        """
        response_body, duration_s = self.send_request(messages, (), uses_thinking=False, schema=schema)
        text = get_text(response_body["message"], "content")
        try:
            parsed_reply = json.loads(text)
        except json.JSONDecodeError as error:
            raise ModelRequestError(f"모델의 답이 JSON 스키마에 맞지 않습니다: {text[:200]}") from error
        if not isinstance(parsed_reply, dict):
            raise ModelRequestError(f"모델의 답이 JSON 스키마에 맞지 않습니다: {text[:200]}")
        return parsed_reply, duration_s

    def send_request(
        self,
        messages: Sequence[Message],
        tools: Sequence[Message],
        *,
        uses_thinking: bool,
        schema: Message | None = None,
    ) -> tuple[dict[str, object], float]:
        """요청을 한 번 보낸다. 요청마다 난수의 시드를 바꿔서, 같은 답을 반복하지 않게 한다."""
        self.request_count += 1
        request_body: dict[str, object] = {
            "model": self.name,
            "messages": list(messages),
            "tools": list(tools),
            "stream": False,
            "think": uses_thinking,
            "options": {
                "num_ctx": CONTEXT_LENGTH_TOKENS,
                "num_predict": MAX_REPLY_TOKENS,
                "temperature": TEMPERATURE,
                "seed": self.seed * 1000 + self.request_count,
            },
        }
        if schema is not None:
            request_body["format"] = schema
            request_body["options"]["temperature"] = STRUCTURED_REPLY_TEMPERATURE
        request = urllib.request.Request(
            f"{self.server_url}/api/chat",
            data=json.dumps(request_body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        start_time_s = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=REPLY_TIMEOUT_S) as response:
                response_body = json.loads(response.read())
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
            raise ModelRequestError(f"모델의 서버({self.server_url})에서 답을 받지 못했습니다: {error}") from error
        if not isinstance(response_body.get("message"), dict):
            raise ModelRequestError(f"모델의 답에 글이 없습니다: {str(response_body)[:200]}")
        return response_body, time.monotonic() - start_time_s
