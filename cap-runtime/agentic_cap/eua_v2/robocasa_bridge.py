"""Subprocess bridge exposing isolated RoboCasa 1.0.1 full kitchens to EUA 3.0."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional

DEFAULT_ROBOCASA_PYTHON = os.environ.get(
    "ROBOCASA_PYTHON", "/home/li/projects/robocasa-ws/.venv/bin/python"
)
WORKER_PATH = Path(__file__).resolve().parent / "robocasa_worker.py"


def _run_worker(args: list[str], timeout: int = 180) -> Dict[str, Any]:
    py = DEFAULT_ROBOCASA_PYTHON
    if not Path(py).exists():
        return {"ok": False, "error": f"RoboCasa python not found: {py}"}
    cmd = [py, str(WORKER_PATH), *args]
    env = os.environ.copy()
    env.setdefault("MUJOCO_GL", "egl")
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
    )
    out = proc.stdout or ""
    s_tok = "__ROBOCASA_JSON_START__"
    e_tok = "__ROBOCASA_JSON_END__"
    if s_tok in out and e_tok in out:
        payload = out.split(s_tok, 1)[1].split(e_tok, 1)[0].strip()
        try:
            return json.loads(payload)
        except Exception as exc:
            return {"ok": False, "error": f"JSON parse failed: {exc}", "stdout": out[-1000:], "stderr": proc.stderr[-1000:]}
    return {
        "ok": False,
        "error": f"Worker exited with code {proc.returncode}",
        "stdout": out[-1000:],
        "stderr": (proc.stderr or "")[-1000:],
    }


def query_robocasa_catalog(query: str = "", limit: int = 40) -> Dict[str, Any]:
    return _run_worker(["catalog", "--query", query, "--limit", str(limit)], timeout=60)


def build_robocasa_kitchen(
    out_dir: str,
    task: str = "PnPCounterToCab",
    robot: str = "PandaOmron",
    layout_id: int = 0,
    style_id: int = 0,
    seed: int = 42,
    obj_registries: str = "lightwheel",
    width: int = 512,
    height: int = 384,
    settle_steps: int = 5,
) -> Dict[str, Any]:
    return _run_worker(
        [
            "build",
            "--task", task,
            "--robot", robot,
            "--layout-id", str(layout_id),
            "--style-id", str(style_id),
            "--seed", str(seed),
            "--obj-registries", obj_registries,
            "--width", str(width),
            "--height", str(height),
            "--settle-steps", str(settle_steps),
            "--out-dir", out_dir,
        ],
        timeout=180,
    )
