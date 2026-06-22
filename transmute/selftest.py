"""Offline self-test. No API key, no network. Exercises a round-trip."""
from __future__ import annotations

from .core import to_anthropic, to_openai


def _check(cond: bool, label: str) -> None:
    status = "ok  " if cond else "FAIL"
    print("  [%s] %s" % (status, label))
    if not cond:
        raise AssertionError(label)


def run_selftest() -> int:
    print("transmute selftest")

    openai_req = {
        "model": "gpt-x",
        "max_tokens": 256,
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Look up the weather.",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ],
        "messages": [
            {"role": "system", "content": "You are concise."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Weather in Paris?"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,QUJD"},
                    },
                ],
            },
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city": "Paris"}',
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "18C and sunny"},
            {"role": "assistant", "content": "It's 18C and sunny in Paris."},
        ],
    }

    # --- OpenAI -> Anthropic ------------------------------------------------ #
    a = to_anthropic(openai_req)
    _check(a.get("system") == "You are concise.", "system prompt extracted")
    _check("system" not in {m["role"] for m in a["messages"]}, "no system role in messages")
    _check(a["max_tokens"] == 256, "max_tokens carried over")

    first = a["messages"][0]
    _check(first["role"] == "user", "first message is user")
    _check(first["content"][0] == {"type": "text", "text": "Weather in Paris?"}, "user text block")
    img = first["content"][1]
    _check(
        img["type"] == "image" and img["source"]["type"] == "base64",
        "data URI -> base64 image block",
    )
    _check(img["source"]["media_type"] == "image/png", "image media_type parsed")

    assistant = a["messages"][1]
    tu = assistant["content"][0]
    _check(tu["type"] == "tool_use" and tu["name"] == "get_weather", "tool_use block")
    _check(tu["input"] == {"city": "Paris"}, "tool arguments parsed to dict")

    # tool result must land in a user turn as tool_result, merged with nothing
    tr_turn = a["messages"][2]
    _check(tr_turn["role"] == "user", "tool_result in a user turn")
    _check(tr_turn["content"][0]["type"] == "tool_result", "tool_result block")
    _check(tr_turn["content"][0]["tool_use_id"] == "call_1", "tool_result id matches call")

    _check(a["tools"][0]["name"] == "get_weather", "tool def converted")
    _check("input_schema" in a["tools"][0], "tool uses input_schema")

    # --- Anthropic -> OpenAI (round trip) ----------------------------------- #
    back = to_openai(a)
    roles = [m["role"] for m in back["messages"]]
    _check(roles[0] == "system", "round-trip restores system message")
    _check("tool" in roles, "round-trip restores tool message")

    call_msg = next(m for m in back["messages"] if m.get("tool_calls"))
    fn = call_msg["tool_calls"][0]["function"]
    _check(fn["name"] == "get_weather", "round-trip tool name")
    _check('"city"' in fn["arguments"], "round-trip arguments serialised to JSON string")

    tool_msg = next(m for m in back["messages"] if m["role"] == "tool")
    _check(tool_msg["content"] == "18C and sunny", "round-trip tool result text")
    _check(tool_msg["tool_call_id"] == "call_1", "round-trip tool_call_id")

    img_msg = next(
        m for m in back["messages"]
        if m["role"] == "user" and isinstance(m["content"], list)
    )
    img_part = next(p for p in img_msg["content"] if p["type"] == "image_url")
    _check(
        img_part["image_url"]["url"].startswith("data:image/png;base64,"),
        "round-trip rebuilds data URI",
    )

    _check(back["tools"][0]["type"] == "function", "round-trip tool def shape")

    print("\nAll checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_selftest())
