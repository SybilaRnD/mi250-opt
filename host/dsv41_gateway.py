#!/usr/bin/env python3
"""DSV4.1 API Key Auth + Async Trace-Logging Gateway (logging / nologging).

Architecture:
    Client (VPN) -> nginx :80 -> dsv41-gateway (127.0.0.1:18142) -> vLLM (127.0.0.1:18141)

Features:
- API key authentication via `Authorization: Bearer <key>` or `x-api-key: <key>`.
- Hot-reloads keys.json automatically when file mtime changes (zero downtime).
- Per-key mode:
    * "logging": zero-delay streaming passthrough; asynchronously writes full
      request + reconstructed response (reasoning/thinking, content, tool_calls,
      finish_reason, usage, timings) to daily JSONL files for DSpark draft training.
      Large base64 images are deduplicated into blobs/<sha256>.b64.
    * "nologging": strict zero-retention passthrough (neither request body nor
      response body is buffered, stored, or logged anywhere).
- Supports OpenAI (/v1/chat/completions, /v1/completions, /v1/responses, /v1/models)
  and Anthropic (/v1/messages) in both streaming (SSE) and non-streaming modes.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import hashlib
import hmac
import json
import logging
import os
import signal
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import aiohttp
from aiohttp import web

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("dsv41-gateway")

UPSTREAM_URL = os.environ.get("GATEWAY_UPSTREAM", "http://127.0.0.1:18141").rstrip("/")
LISTEN_HOST = os.environ.get("GATEWAY_HOST", "127.0.0.1")
LISTEN_PORT = int(os.environ.get("GATEWAY_PORT", "18142"))
KEYS_FILE = Path(os.environ.get("GATEWAY_KEYS_FILE", "/config/keys.json"))
LOG_DIR = Path(os.environ.get("GATEWAY_LOG_DIR", "/logs"))
MAX_BODY_BYTES = int(os.environ.get("GATEWAY_MAX_BODY_MB", "256")) * 1024 * 1024
UPSTREAM_TIMEOUT_S = int(os.environ.get("GATEWAY_TIMEOUT_S", "1800"))
BLOB_MIN_LEN = 4096

# Endpoints whose request/response payload is recorded in "logging" mode.
LOGGED_PATHS = {
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/messages",
    "/v1/responses",
}

HOP_BY_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
}


@dataclass(frozen=True)
class KeyEntry:
    key: str
    name: str
    mode: str  # "logging" | "nologging"
    enabled: bool = True


class KeyStore:
    """Hot-reloading API key store backed by a JSON file."""

    def __init__(self, path: Path):
        self.path = path
        self._mtime_ns: int = -1
        self._last_check: float = 0.0
        self._entries: list[KeyEntry] = []
        self.reload(force=True)

    def reload(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and (now - self._last_check) < 1.0:
            return
        self._last_check = now
        try:
            st = self.path.stat()
        except FileNotFoundError:
            if self._entries:
                log.warning("Keys file %s disappeared; rejecting all keys", self.path)
            self._entries = []
            self._mtime_ns = -1
            return
        if not force and st.st_mtime_ns == self._mtime_ns:
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            parsed: list[KeyEntry] = []
            for item in raw.get("keys", []):
                k = str(item.get("key", ""))
                name = str(item.get("name", "unnamed"))
                mode = str(item.get("mode", "nologging")).lower()
                enabled = bool(item.get("enabled", True))
                if not k or mode not in ("logging", "nologging"):
                    log.warning("Skipping invalid key entry name=%s mode=%s", name, mode)
                    continue
                parsed.append(KeyEntry(key=k, name=name, mode=mode, enabled=enabled))
            self._entries = parsed
            self._mtime_ns = st.st_mtime_ns
            n_log = sum(1 for e in parsed if e.enabled and e.mode == "logging")
            n_nolog = sum(1 for e in parsed if e.enabled and e.mode == "nologging")
            log.info(
                "Loaded %d API keys from %s (enabled: logging=%d, nologging=%d)",
                len(parsed),
                self.path,
                n_log,
                n_nolog,
            )
        except Exception as exc:
            log.error("Failed to reload keys file %s (keeping previous): %s", self.path, exc)

    def authenticate(self, token: str | None) -> KeyEntry | None:
        self.reload()
        if not token:
            return None
        matched: KeyEntry | None = None
        for entry in self._entries:
            if hmac.compare_digest(token, entry.key):
                matched = entry
        if matched is not None and matched.enabled:
            return matched
        return None


def extract_api_key(request: web.Request) -> str | None:
    auth = request.headers.get("Authorization")
    if auth:
        parts = auth.strip().split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            return parts[1].strip()
        return auth.strip()
    x_api = request.headers.get("x-api-key")
    if x_api:
        return x_api.strip()
    return None


def auth_error_response(path: str, message: str) -> web.Response:
    if path.startswith("/v1/messages"):
        payload = {
            "type": "error",
            "error": {
                "type": "authentication_error",
                "message": message,
            },
        }
    else:
        payload = {
            "error": {
                "message": message,
                "type": "authentication_error",
                "code": "invalid_api_key",
            }
        }
    return web.json_response(payload, status=401)


def _externalize_blobs(obj: Any, blobs_dir: Path) -> Any:
    """Replace large base64 data blobs with deduplicated SHA-256 blob references."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if (
                k == "url"
                and isinstance(v, str)
                and v.startswith("data:")
                and len(v) > BLOB_MIN_LEN
            ):
                out[k] = _store_blob(v, blobs_dir)
            elif (
                k == "data"
                and obj.get("type") == "base64"
                and isinstance(v, str)
                and len(v) > BLOB_MIN_LEN
            ):
                out[k] = _store_blob(v, blobs_dir)
            else:
                out[k] = _externalize_blobs(v, blobs_dir)
        return out
    if isinstance(obj, list):
        return [_externalize_blobs(x, blobs_dir) for x in obj]
    return obj


def _store_blob(data_str: str, blobs_dir: Path) -> str:
    raw = data_str.encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    blobs_dir.mkdir(parents=True, exist_ok=True)
    blob_path = blobs_dir / f"{digest}.b64"
    if not blob_path.exists():
        tmp_path = blobs_dir / f".{digest}.{os.getpid()}.tmp"
        tmp_path.write_bytes(raw)
        os.replace(tmp_path, blob_path)
    return f"<blob:sha256:{digest}:len={len(raw)}>"


class SSEAccumulator:
    """Reconstructs structured response from OpenAI or Anthropic SSE chunks."""

    def __init__(self, endpoint: str):
        self.endpoint = endpoint
        self._buf = bytearray()
        self.is_anthropic = endpoint.startswith("/v1/messages")
        # OpenAI fields
        self.model: str | None = None
        self.response_id: str | None = None
        self.content_parts: list[str] = []
        self.reasoning_parts: list[str] = []
        self.tool_calls: dict[int, dict[str, Any]] = {}
        self.finish_reason: str | None = None
        self.usage: dict[str, Any] | None = None
        # Anthropic fields
        self.anth_blocks: dict[int, dict[str, Any]] = {}
        self.anth_usage: dict[str, Any] = {}
        self.chunk_count: int = 0

    def feed(self, chunk: bytes) -> None:
        self._buf.extend(chunk)
        while True:
            nl = self._buf.find(b"\n")
            if nl < 0:
                break
            line_bytes = bytes(self._buf[:nl])
            del self._buf[: nl + 1]
            self._handle_line(line_bytes.decode("utf-8", errors="replace").strip())

    def finish(self) -> dict[str, Any]:
        if self._buf:
            self._handle_line(bytes(self._buf).decode("utf-8", errors="replace").strip())
            self._buf.clear()

        if self.is_anthropic:
            blocks = []
            for idx in sorted(self.anth_blocks):
                blk = self.anth_blocks[idx]
                btype = blk.get("type")
                if btype == "thinking":
                    item = {"type": "thinking", "thinking": "".join(blk["parts"])}
                    if blk.get("signature"):
                        item["signature"] = "".join(blk["signature"])
                    blocks.append(item)
                elif btype == "text":
                    blocks.append({"type": "text", "text": "".join(blk["parts"])})
                elif btype == "tool_use":
                    raw_in = "".join(blk["parts"])
                    try:
                        parsed_in = json.loads(raw_in) if raw_in else blk.get("input", {})
                    except Exception:
                        parsed_in = raw_in
                    blocks.append({
                        "type": "tool_use",
                        "id": blk.get("id"),
                        "name": blk.get("name"),
                        "input": parsed_in,
                    })
                else:
                    blocks.append(blk)
            return {
                "id": self.response_id,
                "model": self.model,
                "content_blocks": blocks,
                "stop_reason": self.finish_reason,
                "usage": self.anth_usage or self.usage,
                "sse_chunks": self.chunk_count,
            }

        tool_calls_list = []
        for idx in sorted(self.tool_calls):
            tc = self.tool_calls[idx]
            tool_calls_list.append({
                "id": tc.get("id"),
                "type": tc.get("type", "function"),
                "function": {
                    "name": "".join(tc["name_parts"]),
                    "arguments": "".join(tc["arg_parts"]),
                },
            })
        return {
            "id": self.response_id,
            "model": self.model,
            "reasoning": "".join(self.reasoning_parts) or None,
            "content": "".join(self.content_parts) or None,
            "tool_calls": tool_calls_list or None,
            "finish_reason": self.finish_reason,
            "usage": self.usage,
            "sse_chunks": self.chunk_count,
        }

    def _handle_line(self, line: str) -> None:
        if not line.startswith("data:"):
            return
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            return
        try:
            obj = json.loads(payload)
        except Exception:
            return
        self.chunk_count += 1
        if self.is_anthropic:
            self._handle_anthropic_event(obj)
        else:
            self._handle_openai_event(obj)

    def _handle_openai_event(self, obj: dict[str, Any]) -> None:
        if obj.get("id") and not self.response_id:
            self.response_id = obj["id"]
        if obj.get("model") and not self.model:
            self.model = obj["model"]
        if obj.get("usage"):
            self.usage = obj["usage"]
        choices = obj.get("choices") or []
        if not choices:
            return
        ch = choices[0]
        if ch.get("finish_reason"):
            self.finish_reason = ch["finish_reason"]
        # /v1/completions text streaming
        if isinstance(ch.get("text"), str):
            self.content_parts.append(ch["text"])
            return
        delta = ch.get("delta") or {}
        if isinstance(delta.get("content"), str):
            self.content_parts.append(delta["content"])
        rtxt = delta.get("reasoning")
        if rtxt is None:
            rtxt = delta.get("reasoning_content")
        if isinstance(rtxt, str):
            self.reasoning_parts.append(rtxt)
        for tc in delta.get("tool_calls") or []:
            idx = int(tc.get("index", 0))
            slot = self.tool_calls.setdefault(
                idx, {"id": None, "type": "function", "name_parts": [], "arg_parts": []}
            )
            if tc.get("id"):
                slot["id"] = tc["id"]
            if tc.get("type"):
                slot["type"] = tc["type"]
            fn = tc.get("function") or {}
            if fn.get("name"):
                slot["name_parts"].append(fn["name"])
            if fn.get("arguments"):
                slot["arg_parts"].append(fn["arguments"])

    def _handle_anthropic_event(self, obj: dict[str, Any]) -> None:
        etype = obj.get("type")
        if etype == "message_start":
            msg = obj.get("message") or {}
            self.response_id = msg.get("id") or self.response_id
            self.model = msg.get("model") or self.model
            if msg.get("usage"):
                self.anth_usage.update(msg["usage"])
        elif etype == "content_block_start":
            idx = int(obj.get("index", 0))
            cb = obj.get("content_block") or {}
            btype = cb.get("type")
            entry: dict[str, Any] = {"type": btype, "parts": []}
            if btype == "thinking":
                entry["signature"] = []
                if cb.get("thinking"):
                    entry["parts"].append(cb["thinking"])
            elif btype == "text":
                if cb.get("text"):
                    entry["parts"].append(cb["text"])
            elif btype == "tool_use":
                entry["id"] = cb.get("id")
                entry["name"] = cb.get("name")
                entry["input"] = cb.get("input")
            self.anth_blocks[idx] = entry
        elif etype == "content_block_delta":
            idx = int(obj.get("index", 0))
            delta = obj.get("delta") or {}
            dtype = delta.get("type")
            entry = self.anth_blocks.setdefault(idx, {"type": "unknown", "parts": []})
            if dtype == "text_delta" and delta.get("text"):
                entry["parts"].append(delta["text"])
            elif dtype == "thinking_delta" and delta.get("thinking"):
                entry["parts"].append(delta["thinking"])
            elif dtype == "signature_delta" and delta.get("signature"):
                entry.setdefault("signature", []).append(delta["signature"])
            elif dtype == "input_json_delta" and delta.get("partial_json"):
                entry["parts"].append(delta["partial_json"])
        elif etype == "message_delta":
            delta = obj.get("delta") or {}
            if delta.get("stop_reason"):
                self.finish_reason = delta["stop_reason"]
            if obj.get("usage"):
                self.anth_usage.update(obj["usage"])


class TraceWriter:
    """Background async JSONL writer with daily file rotation."""

    def __init__(self, log_dir: Path):
        self.log_dir = log_dir
        self.blobs_dir = log_dir / "blobs"
        self.queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue(maxsize=512)
        self.written_count: int = 0
        self.dropped_count: int = 0
        self._task: asyncio.Task[None] | None = None

    def start(self) -> None:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        if self._task is not None:
            await self.queue.put(None)
            await self._task

    def enqueue(self, record: dict[str, Any]) -> None:
        try:
            self.queue.put_nowait(record)
        except asyncio.QueueFull:
            self.dropped_count += 1
            log.warning("Trace writer queue full; dropped trace (total=%d)", self.dropped_count)

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            item = await self.queue.get()
            if item is None:
                break
            try:
                await loop.run_in_executor(None, self._write_sync, item)
                self.written_count += 1
            except Exception as exc:
                log.error("Trace write failed: %s", exc)
            finally:
                self.queue.task_done()

    def _write_sync(self, record: dict[str, Any]) -> None:
        if "request" in record:
            record["request"] = _externalize_blobs(record["request"], self.blobs_dir)
        day = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
        path = self.log_dir / f"traces_{day}.jsonl"
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
        with open(path, "a", encoding="utf-8") as f:
            f.write(line)
            f.flush()


class GatewayApp:
    def __init__(self):
        self.keystore = KeyStore(KEYS_FILE)
        self.writer = TraceWriter(LOG_DIR)
        self.session: aiohttp.ClientSession | None = None
        self.stats = {
            "requests_logging": 0,
            "requests_nologging": 0,
            "requests_unauthorized": 0,
            "started_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        }

    async def on_startup(self, app: web.Application) -> None:
        connector = aiohttp.TCPConnector(limit=128, keepalive_timeout=60)
        timeout = aiohttp.ClientTimeout(
            total=None,
            connect=30,
            sock_connect=30,
            sock_read=UPSTREAM_TIMEOUT_S,
        )
        self.session = aiohttp.ClientSession(
            connector=connector,
            timeout=timeout,
            auto_decompress=False,
        )
        self.writer.start()
        log.info(
            "dsv41-gateway listening on %s:%d -> %s (logs=%s, keys=%s)",
            LISTEN_HOST,
            LISTEN_PORT,
            UPSTREAM_URL,
            LOG_DIR,
            KEYS_FILE,
        )

    async def on_cleanup(self, app: web.Application) -> None:
        await self.writer.stop()
        if self.session is not None:
            await self.session.close()

    async def handle_stats(self, request: web.Request) -> web.Response:
        return web.json_response({
            **self.stats,
            "traces_written": self.writer.written_count,
            "traces_dropped": self.writer.dropped_count,
            "writer_queue_size": self.writer.queue.qsize(),
        })

    async def handle_proxy(self, request: web.Request) -> web.StreamResponse:
        path = request.path
        if path == "/health" or path == "/version":
            return await self._passthrough_nolog(request, key_entry=None)

        token = extract_api_key(request)
        key_entry = self.keystore.authenticate(token)
        if key_entry is None:
            self.stats["requests_unauthorized"] += 1
            return auth_error_response(path, "Invalid or missing API key.")

        if key_entry.mode == "nologging":
            self.stats["requests_nologging"] += 1
            return await self._passthrough_nolog(request, key_entry=key_entry)

        self.stats["requests_logging"] += 1
        if request.method == "POST" and path in LOGGED_PATHS:
            return await self._proxy_with_logging(request, key_entry=key_entry)
        return await self._passthrough_nolog(request, key_entry=key_entry)

    def _forward_headers(self, request: web.Request) -> dict[str, str]:
        out: dict[str, str] = {}
        for k, v in request.headers.items():
            kl = k.lower()
            if kl in HOP_BY_HOP_HEADERS or kl in ("authorization", "x-api-key"):
                continue
            out[k] = v
        return out

    async def _passthrough_nolog(
        self, request: web.Request, key_entry: KeyEntry | None
    ) -> web.StreamResponse:
        """Strict zero-retention passthrough: never stores request/response payload."""
        assert self.session is not None
        t0 = time.perf_counter()
        target_url = UPSTREAM_URL + request.rel_url.path_qs
        fwd_headers = self._forward_headers(request)
        if "Content-Length" in request.headers:
            fwd_headers["Content-Length"] = request.headers["Content-Length"]

        async def _req_body_iter():
            async for chunk in request.content.iter_any():
                yield chunk

        data = _req_body_iter() if request.can_read_body else None
        async with self.session.request(
            request.method,
            target_url,
            headers=fwd_headers,
            data=data,
            allow_redirects=False,
        ) as up:
            resp = web.StreamResponse(status=up.status, reason=up.reason)
            for k, v in up.headers.items():
                if k.lower() not in HOP_BY_HOP_HEADERS:
                    resp.headers[k] = v
            if "Content-Length" in up.headers and "Transfer-Encoding" not in up.headers:
                resp.headers["Content-Length"] = up.headers["Content-Length"]
            await resp.prepare(request)
            try:
                async for chunk in up.content.iter_any():
                    await resp.write(chunk)
            except (ConnectionResetError, asyncio.CancelledError):
                pass
            await resp.write_eof()
            if key_entry is not None:
                e2e_ms = (time.perf_counter() - t0) * 1e3
                log.info(
                    "[%s] key=%s %s %s status=%d e2e=%.0fms",
                    key_entry.mode,
                    key_entry.name,
                    request.method,
                    request.path,
                    up.status,
                    e2e_ms,
                )
            return resp

    async def _proxy_with_logging(
        self, request: web.Request, key_entry: KeyEntry
    ) -> web.StreamResponse:
        """Zero-delay streaming proxy that records complete trace to JSONL asynchronously."""
        assert self.session is not None
        req_id = uuid.uuid4().hex
        t0 = time.perf_counter()
        ts_wall = time.time()
        iso_wall = dt.datetime.fromtimestamp(ts_wall, tz=dt.timezone.utc).isoformat()

        raw_body = await request.read()
        try:
            req_json = json.loads(raw_body.decode("utf-8"))
        except Exception:
            req_json = {"_raw_len": len(raw_body), "_parse_error": True}

        is_stream_req = bool(isinstance(req_json, dict) and req_json.get("stream"))
        target_url = UPSTREAM_URL + request.rel_url.path_qs
        fwd_headers = self._forward_headers(request)
        fwd_headers["Content-Length"] = str(len(raw_body))

        ttft_ms: float | None = None
        client_aborted = False
        up_status = 502

        async with self.session.request(
            request.method,
            target_url,
            headers=fwd_headers,
            data=raw_body,
            allow_redirects=False,
        ) as up:
            up_status = up.status
            ct = up.headers.get("Content-Type", "")
            is_sse = "text/event-stream" in ct.lower()

            resp = web.StreamResponse(status=up.status, reason=up.reason)
            for k, v in up.headers.items():
                if k.lower() not in HOP_BY_HOP_HEADERS:
                    resp.headers[k] = v
            if not is_sse and "Content-Length" in up.headers:
                resp.headers["Content-Length"] = up.headers["Content-Length"]
            await resp.prepare(request)

            if is_sse:
                acc = SSEAccumulator(request.path)
                try:
                    async for chunk in up.content.iter_any():
                        if ttft_ms is None and chunk:
                            ttft_ms = (time.perf_counter() - t0) * 1e3
                        await resp.write(chunk)
                        acc.feed(chunk)
                except (ConnectionResetError, asyncio.CancelledError):
                    client_aborted = True
                parsed_resp = acc.finish()
            else:
                resp_buf = bytearray()
                try:
                    async for chunk in up.content.iter_any():
                        if ttft_ms is None and chunk:
                            ttft_ms = (time.perf_counter() - t0) * 1e3
                        await resp.write(chunk)
                        resp_buf.extend(chunk)
                except (ConnectionResetError, asyncio.CancelledError):
                    client_aborted = True
                try:
                    parsed_resp = json.loads(resp_buf.decode("utf-8"))
                except Exception:
                    parsed_resp = {"_raw_len": len(resp_buf)}

            if not client_aborted:
                await resp.write_eof()

            e2e_ms = (time.perf_counter() - t0) * 1e3
            trace = {
                "ts": round(ts_wall, 3),
                "iso": iso_wall,
                "req_id": req_id,
                "key_name": key_entry.name,
                "endpoint": request.path,
                "stream": is_stream_req or is_sse,
                "status": up_status,
                "aborted": client_aborted,
                "ttft_ms": round(ttft_ms, 2) if ttft_ms is not None else None,
                "e2e_ms": round(e2e_ms, 2),
                "request": req_json,
                "response": parsed_resp,
            }
            self.writer.enqueue(trace)
            log.info(
                "[logging] key=%s %s %s stream=%s status=%d ttft=%.0fms e2e=%.0fms aborted=%s",
                key_entry.name,
                request.method,
                request.path,
                is_stream_req or is_sse,
                up_status,
                ttft_ms or 0.0,
                e2e_ms,
                client_aborted,
            )
            return resp


def create_app() -> web.Application:
    gw = GatewayApp()
    app = web.Application(client_max_size=MAX_BODY_BYTES)
    app.on_startup.append(gw.on_startup)
    app.on_cleanup.append(gw.on_cleanup)
    app.router.add_get("/gateway/stats", gw.handle_stats)
    app.router.add_route("*", "/{tail:.*}", gw.handle_proxy)
    return app


def main() -> None:
    web.run_app(
        create_app(),
        host=LISTEN_HOST,
        port=LISTEN_PORT,
        access_log=None,
        shutdown_timeout=10.0,
    )


if __name__ == "__main__":
    main()
