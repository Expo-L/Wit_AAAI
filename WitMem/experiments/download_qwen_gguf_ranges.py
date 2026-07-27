"""Parallel ranged downloader for the public ModelScope GGUF artifact."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import os
import re
import requests


ROOT = Path(__file__).resolve().parents[1]
TARGET_DIR = ROOT / "models" / "Qwen2.5-7B-Instruct-GGUF"
TARGET_DIR.mkdir(parents=True, exist_ok=True)
URL = "https://www.modelscope.cn/models/Qwen/Qwen2.5-7B-Instruct-GGUF/resolve/master/qwen2.5-7b-instruct-q4_k_m.gguf"
FINAL = TARGET_DIR / "qwen2.5-7b-instruct-q4_k_m.gguf"
PART_DIR = TARGET_DIR / ".range_parts"
PART_DIR.mkdir(parents=True, exist_ok=True)
CHUNK = 128 * 1024 * 1024
WORKERS = 12


def total_size() -> int:
    response = requests.get(URL, headers={"Range": "bytes=0-0"}, stream=True, timeout=60)
    response.raise_for_status()
    match = re.search(r"/([0-9]+)$", response.headers.get("Content-Range", ""))
    response.close()
    if not match:
        raise RuntimeError("ModelScope did not return a Content-Range total")
    return int(match.group(1))


def fetch(part: int, start: int, end: int) -> tuple[int, int]:
    path = PART_DIR / f"part-{part:04d}.bin"
    expected = end - start + 1
    if path.exists() and path.stat().st_size == expected:
        return part, expected
    temp = path.with_suffix(".tmp")
    headers = {"Range": f"bytes={start}-{end}"}
    with requests.get(URL, headers=headers, stream=True, timeout=(30, 180)) as response:
        response.raise_for_status()
        if response.status_code != 206:
            raise RuntimeError(f"part {part}: expected HTTP 206, got {response.status_code}")
        with temp.open("wb") as handle:
            for block in response.iter_content(chunk_size=4 * 1024 * 1024):
                if block:
                    handle.write(block)
    if temp.stat().st_size != expected:
        raise RuntimeError(f"part {part}: expected {expected}, got {temp.stat().st_size}")
    os.replace(temp, path)
    return part, expected


def main() -> None:
    size = total_size()
    jobs = [(i, start, min(size - 1, start + CHUNK - 1))
            for i, start in enumerate(range(0, size, CHUNK))]
    done = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(fetch, *job) for job in jobs]
        for future in as_completed(futures):
            part, n = future.result()
            done += n
            print(f"part={part} bytes={n} total={done}/{size}", flush=True)
    temp_final = FINAL.with_suffix(".assembling")
    with temp_final.open("wb") as output:
        for i, _, _ in jobs:
            output.write((PART_DIR / f"part-{i:04d}.bin").read_bytes())
    if temp_final.stat().st_size != size:
        raise RuntimeError(f"assembled size mismatch: {temp_final.stat().st_size} != {size}")
    os.replace(temp_final, FINAL)
    print(f"download complete: {FINAL} ({size} bytes)", flush=True)


if __name__ == "__main__":
    main()
