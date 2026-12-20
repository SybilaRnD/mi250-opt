#!/usr/bin/env python3
"""Live verification of DeepSeek-V4.1 tool calling + reasoning parsing over HTTP."""
import json
import os
import time
import urllib.request

BASE = os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:8000").rstrip("/")


def post_json(path: str, payload: dict, headers: dict | None = None) -> dict:
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(), headers=hdrs)
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode("utf-8"))


def test_openai_tool_call_and_roundtrip():
    print("=== [1] OpenAI /v1/chat/completions non-streaming tool call + roundtrip ===", flush=True)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather for a given city.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string", "description": "City name"},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    },
                    "required": ["city"],
                },
            },
        }
    ]
    messages = [{"role": "user", "content": "What is the current weather in Tokyo in celsius? Use the tool."}]
    t0 = time.perf_counter()
    res = post_json("/v1/chat/completions", {
        "model": "dsv41",
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
        "temperature": 0.0,
        "max_tokens": 512,
    })
    dt = (time.perf_counter() - t0) * 1e3
    ch = res["choices"][0]
    msg = ch["message"]
    tc = msg.get("tool_calls") or []
    rc = msg.get("reasoning") or msg.get("reasoning_content")
    print(f"  time={dt:.0f}ms finish_reason={ch.get('finish_reason')} reasoning_len={len(rc or '')} content={msg.get('content')!r}")
    print(f"  tool_calls={tc}")
    assert tc, f"Expected tool_calls, got {msg}"
    assert tc[0]["function"]["name"] == "get_weather"
    args = json.loads(tc[0]["function"]["arguments"])
    assert "tokyo" in args.get("city", "").lower(), f"Bad args: {args}"

    # Multi-turn tool result round-trip
    messages.append(msg)
    messages.append({
        "role": "tool",
        "tool_call_id": tc[0]["id"],
        "name": "get_weather",
        "content": json.dumps({"city": "Tokyo", "temp_c": 19, "condition": "clear sky"}),
    })
    res2 = post_json("/v1/chat/completions", {
        "model": "dsv41",
        "messages": messages,
        "tools": tools,
        "temperature": 0.0,
        "max_tokens": 256,
    })
    msg2 = res2["choices"][0]["message"]
    print(f"  roundtrip answer={msg2.get('content')!r}")
    assert "19" in (msg2.get("content") or ""), f"Expected 19 in final answer: {msg2}"
    print("  [1] PASS!", flush=True)


def test_openai_streaming_tool_call():
    print("\n=== [2] OpenAI /v1/chat/completions STREAMING tool call ===", flush=True)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "calc_sum",
                "description": "Add two integers.",
                "parameters": {
                    "type": "object",
                    "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                    "required": ["a", "b"],
                },
            },
        }
    ]
    req = urllib.request.Request(
        BASE + "/v1/chat/completions",
        data=json.dumps({
            "model": "dsv41",
            "messages": [{"role": "user", "content": "Call calc_sum with a=1337 and b=42."}],
            "tools": tools,
            "tool_choice": "auto",
            "temperature": 0.0,
            "max_tokens": 512,
            "stream": True,
        }).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    fn_name = ""
    fn_args = ""
    reason_chunks = 0
    finish_reason = None
    with urllib.request.urlopen(req, timeout=120) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            ch = (obj.get("choices") or [{}])[0]
            if ch.get("finish_reason"):
                finish_reason = ch["finish_reason"]
            delta = ch.get("delta") or {}
            if delta.get("reasoning") or delta.get("reasoning_content"):
                reason_chunks += 1
            for tc in delta.get("tool_calls") or []:
                fn = tc.get("function") or {}
                if fn.get("name"):
                    fn_name += fn["name"]
                if fn.get("arguments"):
                    fn_args += fn["arguments"]
    dt = (time.perf_counter() - t0) * 1e3
    print(f"  time={dt:.0f}ms finish_reason={finish_reason} reason_chunks={reason_chunks} fn={fn_name} args={fn_args}")
    assert fn_name == "calc_sum", f"Wrong fn: {fn_name}"
    parsed = json.loads(fn_args)
    assert parsed.get("a") == 1337 and parsed.get("b") == 42, f"Wrong args: {parsed}"
    print("  [2] PASS!", flush=True)


def test_anthropic_tool_call():
    print("\n=== [3] Anthropic /v1/messages tool_use + thinking ===", flush=True)
    res = post_json(
        "/v1/messages",
        {
            "model": "dsv41",
            "max_tokens": 512,
            "temperature": 0.0,
            "tools": [
                {
                    "name": "read_file",
                    "description": "Read a file from disk.",
                    "input_schema": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                    },
                }
            ],
            "messages": [{"role": "user", "content": "Read /etc/hostname using read_file."}],
        },
        headers={"anthropic-version": "2023-06-01", "x-api-key": "local"},
    )
    print(f"  stop_reason={res.get('stop_reason')} blocks={[b.get('type') for b in res.get('content', [])]}")
    tool_blocks = [b for b in res.get("content", []) if b.get("type") == "tool_use"]
    print(f"  tool_use={tool_blocks}")
    assert res.get("stop_reason") == "tool_use", f"Expected tool_use stop_reason: {res}"
    assert tool_blocks and tool_blocks[0]["name"] == "read_file"
    assert tool_blocks[0]["input"].get("path") == "/etc/hostname"
    print("  [3] PASS!", flush=True)


if __name__ == "__main__":
    test_openai_tool_call_and_roundtrip()
    test_openai_streaming_tool_call()
    test_anthropic_tool_call()
    print("\nALL TOOL-CALL + REASONING PARSER TESTS PASSED!", flush=True)
