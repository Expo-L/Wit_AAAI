"""环境冒烟测试：验证 venv 依赖与 DeepSeek API 连通。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from memharm.llm import call_llm


def main() -> None:
    reply = call_llm("Reply with exactly: MEMHARM_OK")
    print("model reply:", reply.strip())
    assert "MEMHARM_OK" in reply, "API 连通但回复异常"
    print("smoke test passed")


if __name__ == "__main__":
    main()
