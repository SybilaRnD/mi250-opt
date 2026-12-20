#!/usr/bin/env python3
"""True 0%-cache-hit Fresh Vision TTFT + Multi-Image DP8 Speed + OCR Verification (Wave 14 VL)."""
import base64
import io
import json
import random
import sys
import time
import urllib.request
from PIL import Image, ImageDraw, ImageFont


def make_salted_image(w: int, h: int, title: str, code: str, salt: int) -> str:
    rng = random.Random(salt)
    bg = (rng.randint(10, 45), rng.randint(10, 45), rng.randint(25, 65))
    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, w - 20, h - 20], outline=(255, 255, 255), width=8)
    draw.rectangle([40, 40, 240, 200], fill=(230, 30, 30))
    draw.ellipse([w - 240, 40, w - 40, 240], fill=(30, 210, 70))
    draw.polygon([(w // 2, h - 220), (w // 2 - 120, h - 40), (w // 2 + 120, h - 40)], fill=(50, 130, 255))
    # Unique bottom corner marker so image hash & prefix cache are 100% fresh!
    draw.rectangle([w - 90, h - 90, w - 30, h - 30], fill=(rng.randint(50, 255), rng.randint(50, 255), rng.randint(50, 255)))
    try:
        font_lg = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 64)
        font_md = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 54)
    except Exception:
        font_lg = ImageFont.load_default()
        font_md = ImageFont.load_default()
    draw.text((60, h // 2 - 80), title, fill=(255, 255, 0), font=font_lg)
    draw.text((60, h // 2 + 15), f"CODE: {code}", fill=(255, 255, 255), font=font_md)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def call_stream(port: int, content: list[dict], max_tokens: int = 128) -> dict:
    payload = {
        "model": "dsv41",
        "messages": [{"role": "user", "content": content}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"thinking": False},
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft = None
    chunks = []
    usage = {}
    with urllib.request.urlopen(req, timeout=180) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data: "):
                continue
            d = line[6:]
            if d == "[DONE]":
                break
            obj = json.loads(d)
            if obj.get("usage"):
                usage = obj["usage"]
            ch = obj.get("choices") or []
            if ch:
                delta = ch[0].get("delta") or {}
                tok = delta.get("content") or ""
                if tok:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    chunks.append(tok)
    e2e = time.perf_counter() - t0
    return {
        "text": "".join(chunks),
        "ttft_ms": round((ttft or e2e) * 1000, 1),
        "e2e_ms": round(e2e * 1000, 1),
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
    }


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 18141
    base_salt = int(time.time()) % 100000

    print("=== FRESH (0% CACHE) VISION TTFT & DP8 SCALING ===", flush=True)
    for label, w, h, n_img in [
        ("1x 448x448",   448,  448, 1),
        ("1x 896x896",   896,  896, 1),
        ("1x 1260x1260", 1260, 1260, 1),
        ("4x 896x896",   896,  896, 4),
        ("8x 896x896",   896,  896, 8),
    ]:
        # Run 2 fresh salted trials per shape (trial 1 warms JIT if any, trial 2 = steady-state fresh!)
        for trial in (1, 2):
            codes = [f"V{n_img}T{trial}-{1000 + i * 137 + trial}" for i in range(n_img)]
            parts = [
                {"type": "image_url", "image_url": {"url": make_salted_image(w, h, f"FRAME {i+1}", c, base_salt + trial * 100 + i + w)}}
                for i, c in enumerate(codes)
            ]
            if n_img == 1:
                parts.append({"type": "text", "text": f"[run={base_salt+trial}] Reply with the exact CODE only."})
            else:
                parts.append({"type": "text", "text": f"[run={base_salt+trial}] List the exact CODE from each of the {n_img} images in order, comma-separated."})
            r = call_stream(port, parts, max_tokens=24 if n_img == 1 else 160)
            hits = sum(1 for c in codes if c in r["text"])
            print(
                f"  {label:13s} (fresh #{trial}): hits={hits}/{n_img} | TTFT={r['ttft_ms']:7.1f} ms ({r['ttft_ms']/n_img:6.1f} ms/img) "
                f"| e2e={r['e2e_ms']:7.1f} ms | prompt={r['prompt_tokens']:4d} comp={r['completion_tokens']:3d} | {r['text'].strip()[:80]!r}",
                flush=True,
            )


if __name__ == "__main__":
    main()
