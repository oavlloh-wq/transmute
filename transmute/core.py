"""Convert chat payloads between OpenAI Chat Completions and Anthropic Messages.

Pure, offline, zero-dependency structural conversion. No network, no model ids
required. Handles system prompts, multi-part content, images, tool definitions,
assistant tool calls, and tool results.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

__all__ = [
    "to_anthropic",
    "to_openai",
    "tools_to_anthropic",
    "tools_to_openai",
    "ConversionError",
]


class ConversionError(ValueError):
    """Raised when an input payload is too malformed to convert."""


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _as_text(content: Any) -> str:
    """Flatten OpenAI-style content (str or list of parts) to plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                out.append(part.get("text", ""))
            elif isinstance(part, str):
                out.append(part)
        return "".join(out)
    return str(content)


def _split_data_uri(uri: str) -> Optional[Tuple[str, str]]:
    """('image/png', '<base64>') for a data: URI, else None."""
    if not uri.startswith("data:"):
        return None
    try:
        header, data = uri[5:].split(",", 1)
    except ValueError:
        return None
    media_type = header.split(";", 1)[0] or "application/octet-stream"
    return media_type, data


def _openai_image_to_block(image_url: Any) -> Dict[str, Any]:
    url = image_url.get("url", "") if isinstance(image_url, dict) else str(image_url)
    parsed = _split_data_uri(url)
    if parsed:
        media_type, data = parsed
        return {
            "type": "image",
            "source": {"type": "base64", "media_type": media_type, "data": data},
        }
    return {"type": "image", "source": {"type": "url", "url": url}}


def _anthropic_image_to_part(source: Dict[str, Any]) -> Dict[str, Any]:
    if source.get("type") == "base64":
        uri = "data:%s;base64,%s" % (
            source.get("media_type", "application/octet-stream"),
            source.get("data", ""),
        )
        return {"type": "image_url", "image_url": {"url": uri}}
    return {"type": "image_url", "image_url": {"url": source.get("url", "")}}


def _merge_same_role(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Merge consecutive same-role messages (Anthropic requires alternation)."""
    merged: List[Dict[str, Any]] = []
    for msg in messages:
        if merged and merged[-1]["role"] == msg["role"]:
            merged[-1]["content"].extend(msg["content"])
        else:
            merged.append({"role": msg["role"], "content": list(msg["content"])})
    return merged


# --------------------------------------------------------------------------- #
# tools
# --------------------------------------------------------------------------- #
def tools_to_anthropic(tools: Optional[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """OpenAI ``[{type:function, function:{...}}]`` -> Anthropic tool list."""
    out: List[Dict[str, Any]] = []
    for tool in tools or []:
        fn = tool.get("function", tool) if isinstance(tool, dict) else {}
        out.append(
            {
                "name": fn.get("name", ""),
                "description": fn.get("description", ""),
                "input_schema": fn.get("parameters", {"type": "object", "properties": {}}),
            }
        )
    return out


def tools_to_openai(tools: Optional[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """Anthropic ``[{name, input_schema, ...}]`` -> OpenAI tool list."""
    out: List[Dict[str, Any]] = []
    for tool in tools or []:
        out.append(
            {
                "type": "function",
                "function": {
                    "name": tool.get("name", ""),
                    "description": tool.get("description", ""),
                    "parameters": tool.get(
                        "input_schema", {"type": "object", "properties": {}}
                    ),
                },
            }
        )
    return out


# --------------------------------------------------------------------------- #
# OpenAI -> Anthropic
# --------------------------------------------------------------------------- #
def to_anthropic(request: Dict[str, Any]) -> Dict[str, Any]:
    """Convert an OpenAI Chat Completions request to an Anthropic request."""
    if not isinstance(request, dict):
        raise ConversionError("request must be a dict")
    messages = request.get("messages")
    if not isinstance(messages, list):
        raise ConversionError("request['messages'] must be a list")

    system_parts: List[str] = []
    converted: List[Dict[str, Any]] = []

    for msg in messages:
        if not isinstance(msg, dict):
            raise ConversionError("each message must be a dict")
        role = msg.get("role")

        if role == "system" or role == "developer":
            system_parts.append(_as_text(msg.get("content")))

        elif role == "user":
            blocks: List[Dict[str, Any]] = []
            content = msg.get("content")
            if isinstance(content, list):
                for part in content:
                    if not isinstance(part, dict):
                        blocks.append({"type": "text", "text": str(part)})
                    elif part.get("type") == "text":
                        blocks.append({"type": "text", "text": part.get("text", "")})
                    elif part.get("type") == "image_url":
                        blocks.append(_openai_image_to_block(part.get("image_url")))
            else:
                blocks.append({"type": "text", "text": _as_text(content)})
            converted.append({"role": "user", "content": blocks})

        elif role == "assistant":
            blocks = []
            text = _as_text(msg.get("content"))
            if text:
                blocks.append({"type": "text", "text": text})
            for call in msg.get("tool_calls") or []:
                fn = call.get("function", {})
                raw_args = fn.get("arguments", "{}")
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                except (ValueError, TypeError):
                    args = {"__raw_arguments__": raw_args}
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": call.get("id", ""),
                        "name": fn.get("name", ""),
                        "input": args if isinstance(args, dict) else {"value": args},
                    }
                )
            if not blocks:
                blocks.append({"type": "text", "text": ""})
            converted.append({"role": "assistant", "content": blocks})

        elif role == "tool":
            converted.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": msg.get("tool_call_id", ""),
                            "content": _as_text(msg.get("content")),
                        }
                    ],
                }
            )
        else:
            raise ConversionError("unknown message role: %r" % (role,))

    result: Dict[str, Any] = {"messages": _merge_same_role(converted)}
    if system_parts:
        result["system"] = "\n\n".join(p for p in system_parts if p)
    if request.get("tools"):
        result["tools"] = tools_to_anthropic(request["tools"])
    for key in ("model", "max_tokens", "temperature", "top_p", "stop"):
        if key in request:
            target = "stop_sequences" if key == "stop" else key
            result[target] = request[key]
    return result


# --------------------------------------------------------------------------- #
# Anthropic -> OpenAI
# --------------------------------------------------------------------------- #
def _anthropic_system_to_text(system: Any) -> str:
    if isinstance(system, str):
        return system
    if isinstance(system, list):
        return "\n\n".join(
            b.get("text", "") for b in system if isinstance(b, dict)
        )
    return ""


def to_openai(request: Dict[str, Any]) -> Dict[str, Any]:
    """Convert an Anthropic Messages request to an OpenAI Chat request."""
    if not isinstance(request, dict):
        raise ConversionError("request must be a dict")
    messages = request.get("messages")
    if not isinstance(messages, list):
        raise ConversionError("request['messages'] must be a list")

    out_messages: List[Dict[str, Any]] = []

    system_text = _anthropic_system_to_text(request.get("system"))
    if system_text:
        out_messages.append({"role": "system", "content": system_text})

    for msg in messages:
        if not isinstance(msg, dict):
            raise ConversionError("each message must be a dict")
        role = msg.get("role")
        content = msg.get("content")

        # Anthropic allows a bare string content.
        if isinstance(content, str):
            out_messages.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            raise ConversionError("message content must be str or list")

        if role == "user":
            parts: List[Dict[str, Any]] = []
            for block in content:
                btype = block.get("type")
                if btype == "text":
                    parts.append({"type": "text", "text": block.get("text", "")})
                elif btype == "image":
                    parts.append(_anthropic_image_to_part(block.get("source", {})))
                elif btype == "tool_result":
                    # tool_result becomes its own OpenAI `tool` message.
                    out_messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": block.get("tool_use_id", ""),
                            "content": _tool_result_text(block.get("content")),
                        }
                    )
            if parts:
                if len(parts) == 1 and parts[0]["type"] == "text":
                    out_messages.append({"role": "user", "content": parts[0]["text"]})
                else:
                    out_messages.append({"role": "user", "content": parts})

        elif role == "assistant":
            text_chunks: List[str] = []
            tool_calls: List[Dict[str, Any]] = []
            for block in content:
                btype = block.get("type")
                if btype == "text":
                    text_chunks.append(block.get("text", ""))
                elif btype == "tool_use":
                    tool_calls.append(
                        {
                            "id": block.get("id", ""),
                            "type": "function",
                            "function": {
                                "name": block.get("name", ""),
                                "arguments": json.dumps(
                                    block.get("input", {}), ensure_ascii=False
                                ),
                            },
                        }
                    )
            out_msg: Dict[str, Any] = {"role": "assistant"}
            text = "".join(text_chunks)
            out_msg["content"] = text if text else None
            if tool_calls:
                out_msg["tool_calls"] = tool_calls
            out_messages.append(out_msg)
        else:
            raise ConversionError("unknown message role: %r" % (role,))

    result: Dict[str, Any] = {"messages": out_messages}
    if request.get("tools"):
        result["tools"] = tools_to_openai(request["tools"])
    for key in ("model", "max_tokens", "temperature", "top_p"):
        if key in request:
            result[key] = request[key]
    if "stop_sequences" in request:
        result["stop"] = request["stop_sequences"]
    return result


def _tool_result_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                out.append(part.get("text", ""))
            elif isinstance(part, str):
                out.append(part)
        return "".join(out)
    if content is None:
        return ""
    return json.dumps(content, ensure_ascii=False)
