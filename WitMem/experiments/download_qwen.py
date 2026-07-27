import os
from pathlib import Path

from huggingface_hub import snapshot_download


os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")


ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "models" / "Qwen2.5-7B-Instruct"
TARGET.mkdir(parents=True, exist_ok=True)
print(f"downloading to {TARGET}", flush=True)
snapshot_download(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    local_dir=str(TARGET),
    local_dir_use_symlinks=False,
    max_workers=1,
)
print("download complete", flush=True)
