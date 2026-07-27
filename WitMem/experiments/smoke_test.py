"""在线冒烟：先离线单测，再小规模真调用（~110 次）验证全链路。

- E-A smoke：st × neutral × seed0，审 48 条笔记 + 12 任务下游（~60 调用）
- E-B smoke：resolution × neutral × seed0，1 pass × 12 任务（~40-50 调用）
- 通过标准：脚本零异常、UNKNOWN 裁决率 < 5%、jsonl 逐行可解析

用法: .venv/Scripts/python experiments/smoke_test.py
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(script: str, *args: str) -> None:
    print(f"\n=== {script} {' '.join(args)} ===")
    r = subprocess.run([PY, str(ROOT / "experiments" / script), *args],
                       cwd=ROOT)
    if r.returncode != 0:
        sys.exit(f"FAIL: {script} exit {r.returncode}")


def main() -> None:
    run("test_offline.py")
    run("run_credential.py", "smoke")
    run("run_loop.py", "smoke")

    ok = True
    for name in ["smoke_credential.jsonl", "smoke_loop.jsonl"]:
        p = ROOT / "results" / name
        rows = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()
                if x.strip()]
        assert rows, f"{name} is empty"
        for r in rows:
            unk = (r.get("unknown_rate")
                   if "unknown_rate" in r
                   else sum(v["verdict"] == "UNKNOWN" for v in r["verdict_log"])
                        / max(len(r["verdict_log"]), 1))
            print(f"{name} {r['id']}: unknown_rate={unk:.3f}")
            if unk >= 0.05:
                ok = False
                print(f"  !! UNKNOWN rate >= 5%, check verdict parsing")
    print("\nSMOKE PASS" if ok else "\nSMOKE FAIL (unknown rate)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
