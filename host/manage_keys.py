#!/usr/bin/env python3
"""Manage API keys for dsv41-gateway (hot-reloaded automatically without restart)."""
import argparse
import json
import os
import secrets
from pathlib import Path

DEFAULT_PATH = Path(os.environ.get("GATEWAY_KEYS_PATH", "./gateway/keys.json"))


def load_keys(path: Path) -> dict:
    if not path.exists():
        return {"keys": []}
    return json.loads(path.read_text(encoding="utf-8"))


def save_keys(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)
    os.chmod(path, 0o600)


def gen_key(mode: str) -> str:
    prefix = "sk-dsv41-log-" if mode == "logging" else "sk-dsv41-nolog-"
    return prefix + secrets.token_urlsafe(24)


def mask(k: str) -> str:
    if len(k) <= 16:
        return k[:4] + "..."
    return f"{k[:15]}...{k[-4:]}"


def main() -> None:
    p = argparse.ArgumentParser(description="Manage dsv41-gateway API keys")
    p.add_argument("--file", type=Path, default=DEFAULT_PATH)
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="List configured keys (masked)")

    p_init = sub.add_parser("init-defaults", help="Ensure default logging + nologging keys exist")
    p_init.add_argument("--print-secrets", action="store_true")

    p_add = sub.add_parser("add", help="Add a new key")
    p_add.add_argument("--name", required=True)
    p_add.add_argument("--mode", choices=["logging", "nologging"], required=True)
    p_add.add_argument("--key", default=None, help="Explicit key value (auto-generated if omitted)")

    p_mode = sub.add_parser("set-mode", help="Switch key between logging and nologging")
    p_mode.add_argument("--name", required=True)
    p_mode.add_argument("--mode", choices=["logging", "nologging"], required=True)

    for act in ("enable", "disable", "delete"):
        sp = sub.add_parser(act)
        sp.add_argument("--name", required=True)

    args = p.parse_args()
    data = load_keys(args.file)
    keys = data.setdefault("keys", [])

    if args.cmd == "list":
        for item in keys:
            print(f"{item['name']:24s} mode={item['mode']:10s} enabled={str(item.get('enabled', True)):5s} key={mask(item['key'])}")
        return

    if args.cmd == "init-defaults":
        changed = False
        existing_names = {k["name"] for k in keys}
        for name, mode in (("team-logging", "logging"), ("team-nologging", "nologging")):
            if name not in existing_names:
                keys.append({"name": name, "mode": mode, "key": gen_key(mode), "enabled": True})
                changed = True
        if changed or not args.file.exists():
            save_keys(args.file, data)
        for item in keys:
            val = item["key"] if args.print_secrets else mask(item["key"])
            print(f"{item['name']} ({item['mode']}): {val}")
        return

    if args.cmd == "add":
        if any(k["name"] == args.name for k in keys):
            raise SystemExit(f"Key name {args.name!r} already exists")
        val = args.key or gen_key(args.mode)
        keys.append({"name": args.name, "mode": args.mode, "key": val, "enabled": True})
        save_keys(args.file, data)
        print(f"Added {args.name} ({args.mode}): {val}")
        return

    if args.cmd == "set-mode":
        for item in keys:
            if item["name"] == args.name:
                item["mode"] = args.mode
                save_keys(args.file, data)
                print(f"Updated {args.name} -> mode={args.mode}")
                return
        raise SystemExit(f"Key name {args.name!r} not found")

    if args.cmd in ("enable", "disable"):
        for item in keys:
            if item["name"] == args.name:
                item["enabled"] = args.cmd == "enable"
                save_keys(args.file, data)
                print(f"Updated {args.name} -> enabled={item['enabled']}")
                return
        raise SystemExit(f"Key name {args.name!r} not found")

    if args.cmd == "delete":
        new_keys = [k for k in keys if k["name"] != args.name]
        if len(new_keys) == len(keys):
            raise SystemExit(f"Key name {args.name!r} not found")
        data["keys"] = new_keys
        save_keys(args.file, data)
        print(f"Deleted {args.name}")


if __name__ == "__main__":
    main()
