"""C1 coding, prose (EN/RU), long-context retrieval, and fresh-prefill parity for DeepSeek V4.1."""

import json
import os
import re
import runpy
from time import perf_counter
from urllib.request import Request, urlopen


BASE = f"http://127.0.0.1:{os.environ.get('DSV41_PORT', '8000')}"
MODEL = "dsv41"


def request(path, body):
    return urlopen(Request(BASE + path, data=json.dumps({"model": MODEL, **body}).encode(),
                           headers={"Content-Type": "application/json"}), timeout=300)


def tokenize(text):
    with request("/tokenize", {"prompt": text, "add_special_tokens": False}) as response:
        return json.load(response)["tokens"]


def complete(prompt, count, *, fixed_length=False, logprobs=None, cache_salt=None):
    started = perf_counter()
    first = finished = None
    pieces = []
    ids = []
    scores = []
    usage = None
    body = {"prompt": prompt, "max_tokens": count, "temperature": 0,
            "ignore_eos": fixed_length, "return_token_ids": True,
            "stream": True, "stream_options": {"include_usage": True}}
    if logprobs is not None:
        body["logprobs"] = logprobs
    if cache_salt is not None:
        body["cache_salt"] = cache_salt
    with request("/v1/completions", body) as response:
        for line in response:
            if not line.startswith(b"data: {"):
                continue
            event = json.loads(line[6:])
            if event.get("usage"):
                usage = event["usage"]
                finished = perf_counter()
            for choice in event.get("choices", ()):
                choice_ids = choice.get("token_ids") or []
                if (choice_ids or choice.get("text")) and first is None:
                    first = perf_counter()
                ids.extend(choice_ids)
                pieces.append(choice.get("text", ""))
                if choice.get("logprobs"):
                    scores.extend(choice["logprobs"]["top_logprobs"])
    if usage is None or first is None or finished is None:
        raise RuntimeError(f"No usable completion for {prompt[:48]}: {usage}")
    count = usage["completion_tokens"]
    return {"text": "".join(pieces), "token_ids": ids, "usage": usage, "logprobs": scores,
            "ttft_ms": round((first - started) * 1000, 3),
            "decode_tps": round((count - 1) / (finished - first), 3) if count > 1 else None,
            "e2e_tps": round(count / (finished - started), 3)}


def parity():
    prefix = tokenize("The first ten prime numbers are")
    decode = complete(prefix, 12, fixed_length=True, logprobs=5)
    if len(decode["token_ids"]) != 12:
        return {"case": "fresh_prefill", **decode}
    prefill = [complete(prefix + decode["token_ids"][:i], 1, logprobs=5) for i in range(8)]
    prefill_ids = [result["token_ids"][0] for result in prefill]
    return {"case": "fresh_prefill", "prefill_ids": prefill_ids,
            "matched": sum(a == b for a, b in zip(prefill_ids, decode["token_ids"])),
            "prefill_logprobs": [result["logprobs"][0] for result in prefill], **decode}


def spec_totals():
    with urlopen(BASE + "/metrics", timeout=15) as response:
        rows = (line.rsplit(None, 1) for line in response.read().decode().splitlines()
                if line.startswith("vllm:spec_decode_") and "_total{" in line)
        return {key: float(value) for key, value in rows}


def main():
    encode = runpy.run_path("/model/encoding/encoding.py")["encode_messages"]

    def chat(content):
        return tokenize(encode([{"role": "user", "content": content}], thinking_mode="chat"))

    probes = (
        ("closure", "What does this Python print? Reply with the list only.\n"
         "fs = [lambda i=i: i*i for i in range(4)]\nprint([f() for f in fs])", r"\[\s*0\s*,\s*1\s*,\s*4\s*,\s*9\s*\]"),
        ("alias", "What does Python print? Reply with the list only.\n"
         "a = [[0]] * 3\na[0].append(7)\nprint(a[2])", r"\[\s*0\s*,\s*7\s*\]"),
        ("sorting", "What does Python print? Reply with the list only.\n"
         "xs = ['bbb', 'a', 'cc', 'd']\nprint(sorted(xs, key=len))", r"\[\s*['\"]a['\"],\s*['\"]d['\"],\s*['\"]cc['\"],\s*['\"]bbb['\"]\s*\]"),
    )

    for label, question, expected in probes:
        result = complete(chat(question), 64)
        print(json.dumps({"case": label, "passed": bool(re.search(expected, result["text"])), **result}), flush=True)

    print(json.dumps(parity()), flush=True)

    filler = "The project keeps routine notes on pump inspection, calibration logs and valve schedules. Engineers record the date, pressure and temperature in each entry. "
    filler_tokens = len(tokenize(filler))
    for target in (768, 2048, 6144):
        count = max(1, (target - 100) // filler_tokens // 2)
        code = f"OTTER-{target}-CLOUD"
        prompt = chat(filler * count + f"\nThe build archive identifier is {code}.\n" + filler * count
                      + "\nCopy the build archive identifier exactly. Reply with the identifier only.")
        result = complete(prompt, 48)
        print(json.dumps({"case": f"retrieval_{target}", "expected": code,
                          "passed": code in result["text"], **result}), flush=True)

    question = ("Write practical Python code for an incremental CSV reader and aggregator. "
                "Include type hints, malformed row handling, and a short demonstration with at least ten rows. "
                "Return the source code only.")
    counters = spec_totals()
    result = complete(chat(question), 192, fixed_length=True)
    delta = {key: value - counters.get(key, 0.0) for key, value in spec_totals().items()}
    print(json.dumps({"case": "coding_decode", "speculative_counters": delta, **result}), flush=True)
    examples = "".join(f"{i},sensor_{i % 17},{273 + i / 20:.2f},2026-11-24\n" for i in range(360))
    result = complete(chat("Here is sample CSV with headers `id,device,temp,date`.\n" + examples + "\n" + question),
                      96, fixed_length=True)
    print(json.dumps({"case": "long_coding_decode", **result}), flush=True)

    prose_prompts = (
        ("prose_en_decode",
         "Write a vivid, atmospheric literary short story of about 1000 words set in "
         "an old northern coastal observatory during a winter storm, rich in sensory "
         "detail, natural dialogue, and internal reflection. Return the prose story only, "
         "without headings or commentary."),
        ("prose_ru_decode",
         "Напиши развёрнутый атмосферный художественный рассказ примерно на 1000 слов "
         "о смотрителях старого северного маяка во время зимнего шторма, с богатыми "
         "описаниями природы, живыми диалогами и внутренними переживаниями героев. "
         "Верни только сам текст рассказа без заголовков и пояснений."),
    )
    for label, prompt_text in prose_prompts:
        counters = spec_totals()
        result = complete(chat(prompt_text), 192, fixed_length=True)
        delta = {key: value - counters.get(key, 0.0) for key, value in spec_totals().items()}
        print(json.dumps({"case": label, "speculative_counters": delta, **result}, ensure_ascii=False), flush=True)

    with request("/v1/chat/completions", {"messages": [{"role": "user", "content": probes[0][1]}],
                                         "max_tokens": 64, "temperature": 0,
                                         "chat_template_kwargs": {"thinking": False}}) as response:
        result = json.load(response)
    answer = result["choices"][0]["message"]["content"]
    print(json.dumps({"case": "chat_api", "text": answer, "usage": result["usage"],
                      "passed": bool(re.search(probes[0][2], answer or ""))}), flush=True)

    metrics = spec_totals()
    if metrics:
        print(json.dumps({"case": "spec_metrics", "metrics": metrics}), flush=True)


if __name__ == "__main__":
    main()
