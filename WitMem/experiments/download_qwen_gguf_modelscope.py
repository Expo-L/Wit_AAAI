from pathlib import Path

from modelscope import snapshot_download


ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "models" / "Qwen2.5-7B-Instruct-GGUF"
TARGET.mkdir(parents=True, exist_ok=True)
print(f"downloading to {TARGET}", flush=True)
snapshot_download(
    "Qwen/Qwen2.5-7B-Instruct-GGUF",
    local_dir=str(TARGET),
    allow_patterns=["*q4_k_m.gguf", "configuration.json", "README.md", "LICENSE"],
    max_workers=1,
)
print("download complete", flush=True)
