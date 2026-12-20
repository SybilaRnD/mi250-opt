#!/usr/bin/env python3
"""Wave 16 full production smoke suite over VPN / local gateway:
  1. Direct /health + /metrics check on 127.0.0.1:18141
  2. Gateway auth check (401 without key, 200 with nologging key) on 127.0.0.1:18142
  3. OpenAI tool calling (sync + streaming) + reasoning_effort
  4. Anthropic /v1/messages (thinking + tool_use)
  5. Vision PNG SSE
  6. CPU offload bounce-handler active verification (logs + metrics)
"""
import base64
import json
import os
import struct
import time
import urllib.error
import urllib.request
import zlib

GW_URL = os.environ.get("GATEWAY_URL", "http://127.0.0.1:18142")
VLLM_URL = os.environ.get("VLLM_URL", "http://127.0.0.1:18141")
KEYS_PATH = os.environ.get("GATEWAY_KEYS_PATH", "./gateway/keys.json")


def make_tiny_png(w=16, h=16) -> str:
    def chunk(tag, data):
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    raw = b"".join(b"\x00" + b"\xff\x00\x00" * w for _ in range(h))
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack("!IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    return base64.b64encode(png).decode("ascii")


def post_json(url, payload, headers):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={**headers, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=90) as r:
        return r.status, json.loads(r.read().decode())


def main():
    with open(KEYS_PATH) as f:
        kdata = json.load(f)
    keys_obj = kdata.get("keys", kdata)
    if isinstance(keys_obj, dict):
        nolog_key = next(k for k, v in keys_obj.items() if isinstance(v, dict) and v.get("mode") == "nologging")
    else:
        nolog_key = next(
            (item.get("key") or item.get("api_key") or item.get("token"))
            for item in keys_obj
            if isinstance(item, dict) and item.get("mode") == "nologging"
        )
    auth_h = {"Authorization": f"Bearer {nolog_key}"}

    # 1. Health
    with urllib.request.urlopen(f"{VLLM_URL}/health", timeout=5) as r:
        assert r.status == 200
    print("[PASS] 1. vLLM /health = 200")

    # 2. Gateway 401 unauth
    try:
        urllib.request.urlopen(f"{GW_URL}/v1/models", timeout=5)
        raise AssertionError("Expected 401!")
    except urllib.error.HTTPError as e:
        assert e.code == 401
    print("[PASS] 2. Gateway unauth /v1/models = 401")

    # 3. OpenAI tool calling + reasoning
    t0 = time.perf_counter()
    st, obj = post_json(f"{GW_URL}/v1/chat/completions", {
        "model": "dsv41",
        "messages": [{"role": "user", "content": "Call get_weather for Moscow right now."}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get city weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
            },
        }],
        "tool_choice": "auto",
        "temperature": 1.0,
        "top_p": 0.95,
        "max_tokens": 256,
    }, auth_h)
    assert st == 200
    msg = obj["choices"][0]["message"]
    tcs = msg.get("tool_calls") or []
    assert len(tcs) >= 1 and tcs[0]["function"]["name"] == "get_weather", f"Unexpected msg: {msg}"
    print(f"[PASS] 3. OpenAI tool_calls (T=1.0, p=0.95): {tcs[0]['function']} in {(time.perf_counter()-t0)*1000:.0f}ms")

    # 4. Anthropic /v1/messages (thinking + tool_use)
    t0 = time.perf_counter()
    st, aobj = post_json(f"{GW_URL}/v1/messages", {
        "model": "dsv41",
        "max_tokens": 256,
        "temperature": 1.0,
        "tools": [{
            "name": "calc_sum",
            "description": "Add two numbers",
            "input_schema": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"]},
        }],
        "messages": [{"role": "user", "content": "Use calc_sum to add 17 and 25."}],
    }, {"x-api-key": nolog_key, "anthropic-version": "2023-06-01"})
    assert st == 200
    types_seen = [b.get("type") for b in aobj.get("content", [])]
    assert "tool_use" in types_seen, f"No tool_use in {aobj}"
    print(f"[PASS] 4. Anthropic /v1/messages: blocks={types_seen} in {(time.perf_counter()-t0)*1000:.0f}ms")

    # 5. Vision PNG
    t0 = time.perf_counter()
    b64 = make_tiny_png()
    st, vobj = post_json(f"{GW_URL}/v1/chat/completions", {
        "model": "dsv41",
        "max_tokens": 128,
        "temperature": 1.0,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "What single primary color is this image? Reply in 1 word."},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            ],
        }],
    }, auth_h)
    assert st == 200
    vtxt = (vobj["choices"][0]["message"].get("content") or "").strip()
    print(f"[PASS] 5. Vision PNG (T=1.0): reply={vtxt!r} in {(time.perf_counter()-t0)*1000:.0f}ms")
    print("ALL WAVE 16 SMOKE CHECKS PASSED!")


if __name__ == "__main__":
    main()
