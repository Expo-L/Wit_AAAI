"""Minimal provider connectivity check; never prints keys or model replies."""

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MEMHARM = ROOT.parent / "MemHarm"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(MEMHARM))

from witmem.multillm import call_model


def main() -> int:
    os.environ.setdefault("WITMEM_DEEPSEEK_MODEL", "deepseek-chat")
    os.environ.setdefault("GPT_MODEL", "gpt-5.4-mini")
    os.environ.setdefault("OPENROUTER_MODEL", "meta-llama/llama-3.1-8b-instruct")
    tests = [
        ("deepseek", os.environ["WITMEM_DEEPSEEK_MODEL"]),
        ("gpt", os.environ["GPT_MODEL"]),
        ("openrouter", os.environ["OPENROUTER_MODEL"]),
    ]
    failed = 0
    for provider, model in tests:
        start = time.time()
        try:
            reply = call_model(
                provider,
                "Reply with exactly SMOKE_OK.",
                max_tokens=20,
                model=model,
            )
            ok = bool(reply.strip())
            print(f"{provider}: {'PASS' if ok else 'FAIL'} "
                  f"chars={len(reply)} seconds={time.time() - start:.1f}")
            failed += not ok
        except Exception as exc:  # diagnostic only; redact response details
            print(f"{provider}: FAIL type={type(exc).__name__} "
                  f"message={str(exc)[:160]}")
            failed += 1
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
