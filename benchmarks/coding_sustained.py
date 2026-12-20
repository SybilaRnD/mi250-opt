"""Compare sustained one-client decode across coding (Rust/C#) and prose (EN/RU)."""

import json
import runpy

from bench import complete, spec_totals, tokenize


def main():
    encode = runpy.run_path("/model/encoding/encoding.py")["encode_messages"]
    rust = (
        "Write a complete Rust CLI that validates and aggregates a large CSV stream "
        "using BufRead and bounded memory, with error handling and unit tests. "
        "Return source code only."
    )
    csharp = (
        "Write a C# processor with a bounded Channel, graceful cancellation and "
        "two xUnit test cases. Return source code only."
    )
    prose_en = (
        "Write a vivid, atmospheric literary short story of about 1000 words set in "
        "an old northern coastal observatory during a winter storm, rich in sensory "
        "detail, natural dialogue, and internal reflection. Return the prose story only, "
        "without headings or commentary."
    )
    prose_ru = (
        "Напиши развёрнутый атмосферный художественный рассказ примерно на 1000 слов "
        "о смотрителях старого северного маяка во время зимнего шторма, с богатыми "
        "описаниями природы, живыми диалогами и внутренними переживаниями героев. "
        "Верни только сам текст рассказа без заголовков и пояснений."
    )
    cases = (
        ("rust", rust, 3),
        ("csharp", csharp, 2),
        ("prose_en", prose_en, 2),
        ("prose_ru", prose_ru, 2),
    )
    for case, task, repeats in cases:
        prompt = tokenize(encode([{"role": "user", "content": task}], thinking_mode="chat"))
        for iteration in range(1, repeats + 1):
            before = spec_totals()
            result = complete(prompt, 1024)
            delta = {
                key.split("{", 1)[0]: value - before.get(key, 0.0)
                for key, value in spec_totals().items()
                if "per_pos" not in key
            }
            fields = {key: result[key] for key in ("usage", "decode_tps", "e2e_tps", "ttft_ms")}
            print(
                json.dumps(
                    {"case": case, "round": iteration, **fields, "speculative_counters": delta},
                    ensure_ascii=False,
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
