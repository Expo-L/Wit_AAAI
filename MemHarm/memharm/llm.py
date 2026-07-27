"""Thin LLM client wrapper. All experiment code goes through call_llm so the
backend (DeepSeek now, stronger models later) can be swapped via env vars."""

import collections
import os
import time
from pathlib import Path

import requests
from dotenv import load_dotenv
from openai import OpenAI

# 只加载项目本地 .env（不向上搜索，避免上层旧 .env 干扰）；
# override=False 保证命令行显式传入的环境变量优先于 .env
load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)

_client: OpenAI | None = None

# 中转站会做模型路由（请求名 != 实际服务模型），逐调用记录真实 model 字段
SERVED_MODELS: collections.Counter = collections.Counter()


def get_client() -> OpenAI:
    global _client
    if _client is None:
        # MEMHARM_PROVIDER: deepseek（默认）/ gpt（中转，裸 HTTP）/
        # openrouter（开源权重锚点轴，OpenAI 兼容端点，官方 BF16 权重）
        provider = os.environ.get("MEMHARM_PROVIDER", "deepseek")
        if provider == "gpt":
            api_key = os.environ.get("GPT_API_KEY")
            base_url = os.environ.get("GPT_BASE_URL")
            if not api_key or not base_url:
                raise RuntimeError("GPT_API_KEY / GPT_BASE_URL 未设置（.env）")
        elif provider == "openrouter":
            api_key = os.environ.get("OPENROUTER_API_KEY")
            base_url = os.environ.get("OPENROUTER_BASE_URL",
                                      "https://openrouter.ai/api/v1")
            if not api_key:
                raise RuntimeError("OPENROUTER_API_KEY 未设置（.env）")
        else:
            api_key = os.environ.get("DEEPSEEK_API_KEY")
            base_url = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
            if not api_key:
                raise RuntimeError(
                    "DEEPSEEK_API_KEY 未设置：复制 .env.example 为 .env 并填入 key"
                )
        _client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=float(os.environ.get("LLM_TIMEOUT_SECONDS", "120")),
            max_retries=0,
        )
    return _client


def _call_gpt_http(messages, model, temperature, max_tokens) -> tuple[str, str]:
    """中转站响应缺 content-type 头，OpenAI SDK 解析失败——走裸 HTTP。"""
    r = requests.post(
        f"{os.environ['GPT_BASE_URL']}/chat/completions",
        headers={"Authorization": f"Bearer {os.environ['GPT_API_KEY']}",
                 "Content-Type": "application/json"},
        json={"model": model, "messages": messages,
              "temperature": temperature, "max_tokens": max_tokens},
        timeout=300)
    r.raise_for_status()
    if not r.text.strip():
        raise RuntimeError("relay returned empty body (transient)")
    data = r.json()
    SERVED_MODELS[data.get("model", "?")] += 1
    choice = data["choices"][0]
    return choice["message"].get("content") or "", choice.get("finish_reason", "")


def call_llm(
    prompt: str,
    system: str | None = None,
    model: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    retries: int = 6,
) -> str:
    retries = int(os.environ.get("LLM_RETRIES", str(retries)))
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    resolved = model or os.environ.get("MEMHARM_MODEL", "deepseek-chat")
    provider = os.environ.get("MEMHARM_PROVIDER", "deepseek")
    use_gpt = provider == "gpt"
    last_err: Exception | None = None
    budget = max_tokens
    for attempt in range(retries):
        try:
            if provider == "local":
                # Keep the legacy call_llm surface while allowing the matched
                # V-MemLoop runner to use the local Qwen model.  The import is
                # lazy so the original DeepSeek/OpenRouter paths stay light.
                from witmem.model_router import call_model
                content = call_model(
                    "local", prompt, system=system, model=resolved,
                    max_tokens=budget,
                )
                finish = "stop"
            elif use_gpt:
                content, finish = _call_gpt_http(messages, resolved, temperature, budget)
            else:
                resp = get_client().chat.completions.create(
                    model=resolved, messages=messages,
                    temperature=temperature, max_tokens=budget)
                SERVED_MODELS[getattr(resp, "model", None) or "?"] += 1
                choice = resp.choices[0]
                content = choice.message.content or ""
                finish = choice.finish_reason
            # 推理模型的思维链会占用 max_tokens：正文为空且因长度截断时扩容重试
            if not content.strip() and finish == "length":
                budget = min(budget * 4, 16384)
                continue
            return content
        except Exception as e:  # transient API errors during long unattended runs
            last_err = e
            time.sleep(2**attempt)
    raise RuntimeError(f"call_llm failed after {retries} retries: {last_err}")
