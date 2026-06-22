# transmute

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.8+](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/)
[![Dependencies: 0](https://img.shields.io/badge/dependencies-0-brightgreen.svg)](pyproject.toml)
[![Offline](https://img.shields.io/badge/network-not%20required-success.svg)](#)

**Convert chat payloads between OpenAI Chat Completions and Anthropic Messages — offline, losslessly, with zero dependencies.**

Porting an agent from one provider to the other means rewriting the awkward
parts: the system prompt moves to a top-level field, `tool_calls` become
`tool_use` blocks, `role: "tool"` messages become `tool_result` blocks inside a
**user** turn, images change shape, and tool definitions use a different schema.
Get one of these wrong and you get a 400 at runtime. `transmute` does the whole
structural translation in one call — no SDK, no network, no model ids needed.

## What it handles

| Concern | OpenAI | Anthropic |
| --- | --- | --- |
| System prompt | `{"role": "system"}` message | top-level `system` string |
| Assistant tool call | `tool_calls[].function.arguments` (JSON **string**) | `tool_use` block, `input` (**dict**) |
| Tool result | `{"role": "tool", "tool_call_id"}` | `tool_result` block in a **user** turn |
| Images | `image_url` (`data:` URI or URL) | `image` block (`base64` / `url` source) |
| Tool defs | `{type, function:{parameters}}` | `{name, input_schema}` |
| Sampling | `max_tokens`, `temperature`, `stop` | `max_tokens`, `temperature`, `stop_sequences` |

Consecutive same-role messages are merged so the Anthropic output always
satisfies its strict user/assistant alternation rule.

## Install

```bash
pip install transmute-chat
# or, from source:
git clone https://github.com/oavlloh-wq/transmute && cd transmute && pip install -e .
```

## Demo

```console
$ python -m transmute.cli selftest
transmute selftest
  [ok  ] system prompt extracted
  [ok  ] data URI -> base64 image block
  [ok  ] tool arguments parsed to dict
  [ok  ] tool_result in a user turn
  [ok  ] round-trip arguments serialised to JSON string
  ...
All checks passed.
```

```console
$ echo '{"messages":[
    {"role":"system","content":"You are concise."},
    {"role":"user","content":"Weather in Paris?"}]}' \
  | transmute convert --to anthropic -
{
  "messages": [
    { "role": "user", "content": [ { "type": "text", "text": "Weather in Paris?" } ] }
  ],
  "system": "You are concise."
}
```

## Library usage

```python
from transmute import to_anthropic, to_openai

openai_request = {
    "model": "gpt-x",
    "max_tokens": 256,
    "messages": [
        {"role": "system", "content": "You are concise."},
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_1", "type": "function",
             "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}},
        ]},
        {"role": "tool", "tool_call_id": "call_1", "content": "18C and sunny"},
    ],
}

anthropic_request = to_anthropic(openai_request)
# {'messages': [...], 'system': 'You are concise.', 'max_tokens': 256}

# ... and back the other way
openai_again = to_openai(anthropic_request)
```

Convert tool definitions on their own:

```python
from transmute import tools_to_anthropic, tools_to_openai
```

## CLI

```
transmute convert --to {anthropic,openai} [FILE]   # FILE defaults to stdin (-)
transmute selftest                                 # offline, no key/network
```

## Notes & scope

- Conversion is **structural**, not semantic — it does not call any model or
  count tokens. It maps the request envelope so the other provider accepts it.
- Tool-call `arguments` round-trip through `json.loads` / `json.dumps`; malformed
  argument strings are preserved under `__raw_arguments__` rather than dropped.
- Unknown roles raise `ConversionError` instead of silently corrupting output.

## License

MIT
