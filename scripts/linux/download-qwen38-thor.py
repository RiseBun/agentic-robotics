#!/usr/bin/env python3
"""Resumable, verified downloader for Qwen3.8-27B-FP8 on Thor.

Verifies every safetensors shard listed in model.safetensors.index.json before
declaring completion, so temporary hf-mirror 429 fallbacks never exit early.
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
os.environ.setdefault('HF_HUB_ENABLE_HF_TRANSFER', '0')

from huggingface_hub import snapshot_download

MODEL_ID = os.environ.get('MODEL_ID', 'Qwen/Qwen3.8-27B-FP8')
MODEL_DIR = Path(os.environ.get('MODEL_DIR', '/home/li/projects/agentic-robotics/models/qwen3.8-27b-fp8'))
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def missing_required_files():
    required = {'config.json', 'tokenizer_config.json'}
    idx_file = MODEL_DIR / 'model.safetensors.index.json'
    if not idx_file.is_file():
        return ['model.safetensors.index.json']
    data = json.loads(idx_file.read_text(encoding='utf-8'))
    required.update(set((data.get('weight_map') or {}).values()))
    missing = []
    for name in sorted(required):
        p = MODEL_DIR / name
        if not p.is_file() or p.stat().st_size == 0:
            missing.append(name)
    return missing


print(f'[{time.strftime("%F %T")}] Starting verified download: {MODEL_ID} -> {MODEL_DIR} via {os.environ["HF_ENDPOINT"]} (XET disabled)', flush=True)

for attempt in range(1, 61):
    try:
        snapshot_download(
            repo_id=MODEL_ID,
            local_dir=str(MODEL_DIR),
            max_workers=2,
        )
    except Exception as exc:
        print(f'[{time.strftime("%F %T")}] Attempt {attempt} exception: {exc!r}', flush=True)

    missing = missing_required_files()
    if not missing:
        total_gb = sum(f.stat().st_size for f in MODEL_DIR.rglob('*') if f.is_file() and '.cache' not in f.parts) / (1024 ** 3)
        print(f'[{time.strftime("%F %T")}] VERIFIED DOWNLOAD COMPLETE: {MODEL_DIR} ({total_gb:.2f} GiB)', flush=True)
        sys.exit(0)

    wait = 45 if attempt < 10 else 75
    print(f'[{time.strftime("%F %T")}] Attempt {attempt}: still missing {len(missing)} required file(s) (first: {missing[:3]}); retrying in {wait}s...', flush=True)
    time.sleep(wait)

print(f'[{time.strftime("%F %T")}] ERROR: Exhausted retries with missing files.', flush=True)
sys.exit(1)
