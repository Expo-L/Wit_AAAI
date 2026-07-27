"""跨 provider LLM 调用（M2 Tier C 跨模型投票用）。

不改 MemHarm：llm.py 的 get_client() 是单 provider 单例（首个调用锁定），
无法在同进程内混用三家。这里为每个 provider 独立建客户端；GPT 中转复用
memharm.llm._call_gpt_http（其响应缺 content-type 头，必须走裸 HTTP 路径）。
import memharm.llm 的副作用会加载 ../MemHarm/.env（绝对路径，与 cwd 无关）。
"""

import os
import time

from openai import OpenAI

import memharm.llm as _mllm  # noqa: F401  (触发 .env 加载 + 复用 _call_gpt_http)

PROVIDERS = ("deepseek", "gpt", "openrouter")

_clients: dict[str, tuple] = {}


def _get(provider: str) -> tuple:
    if provider not in _clients:
        if provider == "deepseek":
            # 显式 deepseek-chat：.env 的 MEMHARM_MODEL 指向 v4-pro（思维链），
            # 2026-07-21 事故记录见 EXPERIMENT_LOG——不再隐式继承
            _clients[provider] = (
                OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"],
                       base_url=os.environ.get("DEEPSEEK_BASE_URL",
                                               "https://api.deepseek.com")),
                os.environ.get("WITMEM_DEEPSEEK_MODEL", "deepseek-chat"))
        elif provider == "openrouter":
            _clients[provider] = (
                OpenAI(api_key=os.environ["OPENROUTER_API_KEY"],
                       base_url=os.environ.get("OPENROUTER_BASE_URL",
                                               "https://openrouter.ai/api/v1")),
                os.environ.get("OPENROUTER_MODEL", "qwen/qwen-2.5-7b-instruct"))
        else:
            raise ValueError(f"unknown provider {provider!r}")
    return _clients[provider]


def call_model(provider: str, prompt: str, system: str | None = None,
               max_tokens: int = 200, retries: int = 4,
               model: str | None = None) -> str:
    """OpenAI 兼容多 provider 统一入口，temp=0，指数退避重试。
    model 显式覆盖该 provider 的默认模型（OpenRouter 多家族用）。"""
    messages = ([{"role": "system", "content": system}] if system else []) \
        + [{"role": "user", "content": prompt}]
    last: Exception | None = None
    budget = max_tokens
    for attempt in range(retries):
        try:
            if provider == "gpt":
                m = model or os.environ.get("GPT_MODEL", "gpt-5.4-mini")
                content, finish = _mllm._call_gpt_http(messages, m, 0.0, budget)
            else:
                client, default_model = _get(provider)
                resp = client.chat.completions.create(
                    model=model or default_model, messages=messages,
                    temperature=0.0, max_tokens=budget)
                content = resp.choices[0].message.content or ""
                finish = resp.choices[0].finish_reason
            if content.strip():
                return content
            # 思维链/预算不足导致空正文：扩容重试（对齐 llm.py 行为）
            if finish == "length":
                budget = min(budget * 4, 8192)
                continue
            raise RuntimeError("empty content")
        except Exception as e:
            last = e
            time.sleep(2 ** attempt)
    raise RuntimeError(f"call_model({provider}) failed after {retries}: {last}")
