"""Unified model router for the expanded main-table model axis.

Providers:
  deepseek  -> official DeepSeek endpoint
  gpt       -> configured relay (the relay itself may reject requests)
  openrouter -> OpenRouter hosted open-weight model
  local     -> local Qwen2.5-7B-Instruct, loaded lazily in 4-bit when CUDA is available

The router keeps provider/model identity explicit in every caller. It never prints
credentials and does not silently inherit MEMHARM_MODEL for the main table.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from openai import OpenAI

_ROOT = Path(__file__).resolve().parents[1]
_MEMHARM = _ROOT.parent / "MemHarm"
if str(_MEMHARM) not in sys.path:
    sys.path.insert(0, str(_MEMHARM))

from . import multillm


class LocalQwenUnavailable(RuntimeError):
    """Raised when the local model cannot be loaded safely."""


_LOCAL_TOKENIZER: Any | None = None
_LOCAL_MODEL: Any | None = None
_LOCAL_GGUF: Any | None = None


def _local_model_path() -> str:
    configured = os.environ.get("LOCAL_QWEN_MODEL_PATH")
    if configured:
        return configured
    root = Path(__file__).resolve().parents[1] / "models"
    candidates = [
        root / "Qwen2.5-7B-Instruct-GGUF" / "qwen2.5-7b-instruct-q4_k_m.gguf",
        root / "Qwen2.5-7B-Instruct-modelscope",
        root / "Qwen2.5-7B-Instruct",
    ]
    for candidate in candidates:
        if candidate.is_file() or (candidate / "config.json").exists():
            return str(candidate)
    return str(candidates[0])


def _load_local_qwen() -> tuple[Any, Any]:
    global _LOCAL_MODEL, _LOCAL_TOKENIZER
    if _LOCAL_MODEL is not None and _LOCAL_TOKENIZER is not None:
        return _LOCAL_TOKENIZER, _LOCAL_MODEL

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    except Exception as exc:  # pragma: no cover - environment-dependent
        raise LocalQwenUnavailable(f"local Qwen dependencies unavailable: {exc}") from exc

    if not torch.cuda.is_available():
        raise LocalQwenUnavailable(
            "local Qwen requires CUDA for the planned 4-bit load; "
            "install a CUDA PyTorch wheel or set up a separate GGUF runtime"
        )

    model_path = _local_model_path()
    if not Path(model_path).exists():
        raise LocalQwenUnavailable(f"local Qwen weights not found: {model_path}")

    try:
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        _LOCAL_TOKENIZER = AutoTokenizer.from_pretrained(model_path, use_fast=True)
        _LOCAL_MODEL = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map="auto",
            quantization_config=quant,
            torch_dtype=torch.float16,
        )
    except Exception as exc:  # pragma: no cover - environment-dependent
        raise LocalQwenUnavailable(f"local Qwen load failed: {exc}") from exc
    return _LOCAL_TOKENIZER, _LOCAL_MODEL


def _call_local(prompt: str, system: str | None, max_tokens: int) -> str:
    model_path = Path(_local_model_path())
    if model_path.suffix.lower() == ".gguf":
        return _call_local_gguf(prompt, system, max_tokens, str(model_path))
    tokenizer, model = _load_local_qwen()
    messages = ([{"role": "system", "content": system}] if system else [])
    messages.append({"role": "user", "content": prompt})
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    output = model.generate(
        **inputs,
        max_new_tokens=max_tokens,
        do_sample=False,
        temperature=None,
        top_p=None,
    )
    generated = output[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def _call_local_gguf(prompt: str, system: str | None, max_tokens: int, model_path: str) -> str:
    global _LOCAL_GGUF
    if _LOCAL_GGUF is None:
        try:
            cuda_path = os.environ.get("CUDA_PATH", "")
            if not Path(cuda_path).joinpath("bin").exists():
                bundled = Path(__file__).resolve().parents[1] / ".cuda_runtime"
                if bundled.joinpath("bin").exists() and bundled.joinpath("lib").exists():
                    os.environ["CUDA_PATH"] = str(bundled)
            torch_lib = Path(__file__).resolve().parents[1] / ".venv_runtime" / "Lib" / "site-packages" / "torch" / "lib"
            if torch_lib.exists():
                os.environ["PATH"] = str(torch_lib) + os.pathsep + os.environ.get("PATH", "")
            from llama_cpp import Llama
            _LOCAL_GGUF = Llama(
                model_path=model_path,
                n_ctx=4096,
                n_gpu_layers=-1,
                verbose=False,
            )
        except Exception as exc:  # pragma: no cover - environment-dependent
            raise LocalQwenUnavailable(f"local Qwen GGUF load failed: {exc}") from exc
    messages = ([{"role": "system", "content": system}] if system else [])
    messages.append({"role": "user", "content": prompt})
    response = _LOCAL_GGUF.create_chat_completion(
        messages=messages, temperature=0.0, max_tokens=max_tokens
    )
    return (response.get("choices", [{}])[0].get("message", {}).get("content") or "").strip()


def call_model(
    provider: str,
    prompt: str,
    system: str | None = None,
    model: str | None = None,
    max_tokens: int = 512,
) -> str:
    """Call one explicit model axis with no implicit provider switching."""
    if provider == "local":
        return _call_local(prompt, system, max_tokens)
    if provider not in {"deepseek", "gpt", "openrouter"}:
        raise ValueError(f"unknown provider: {provider}")
    return multillm.call_model(
        provider,
        prompt,
        system=system,
        model=model,
        max_tokens=max_tokens,
    )


def provider_status() -> dict[str, Any]:
    """Return non-secret readiness information for diagnostics."""
    return {
        "deepseek_key_present": bool(os.environ.get("DEEPSEEK_API_KEY")),
        "gpt_key_present": bool(os.environ.get("GPT_API_KEY")),
        "openrouter_key_present": bool(os.environ.get("OPENROUTER_API_KEY")),
        "local_qwen_path": _local_model_path(),
    }
