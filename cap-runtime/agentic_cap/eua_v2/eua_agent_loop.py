"""EUA 2.0 S2/S1 Closed-Loop Multimodal ReAct Agent (Agent-Tool-Feedback Architecture).

Migrates RUA's proven iterative Observe -> Reason -> Tool -> Verify -> Repair/Rollback loop
to environment construction using Thor's local Qwen/Qwen3.8-27B-FP8 VLM (native tool calling
+ multimodal multi-view MuJoCo renders from `observe_world()`).
"""
from __future__ import annotations

import json
import os
import time
import urllib.request
from pathlib import Path
from typing import Any

from .world_tools import EUA_TOOL_SCHEMAS, EUAWorldToolbox

SYSTEM_PROMPT = """You are EUA 2.0 (Environment-Use Agent), an autonomous 3D physical environment architect for robot manipulation in MuJoCo.

You operate in an iterative Observe -> Reason -> Edit -> Verify -> Repair loop (just like a human engineer using Blender + MuJoCo), NOT one-shot generation.

Use place_relative for precise spatial edits (world XY). An unsettled preview is diagnostic only.
Edits invalidate physics and IK. Explicitly define the task before validating. Verify both endpoints after the final edit.
Mandatory Workflow:
1. First call `search_skill_memory` to recall verified workspace envelopes and past layouts, and `list_available_assets` if needed.
2. Build the 3D environment incrementally using `add_fixture` (shelves, drawer cabinets, partitions) and `add_asset` (catalog or procedural objects placed on table_top, level_1, level_2, drawer_interior, cabinet_top), and call `define_task`.
3. Use `checkpoint` before risky edits.
4. Actively inspect your world:
   - Call `measure_distance` between nearby objects/fixtures to check horizontal clearance (>= 30mm).
   - For full multi-zone kitchen room environments (stove, sink, microwave, fridge, cabinets, mobile PandaOmron), call `search_robocasa_kitchens` then `build_robocasa_kitchen_env` (with layout_id=-1, style_id=-1 to auto-select compatible kitchens) and visually inspect the returned multi-view kitchen render.
   - Call `observe_world` to visually inspect the rendered multi-view MuJoCo images (front-iso + wrist overhead).
   - Call `verify_physics` to run full MuJoCo settling + 6-pillar functional asset probes.
   - Call `check_reachability` on the task target and destination objects (must have IK error < 12mm).
5. If ANY visual issue, overlap, physics failure, or unreachability occurs, DO NOT give up: use `move_object`, `remove_object`, or `rollback` to repair it locally, then re-verify!
6. Once `verify_physics` is ok=True AND `check_reachability` passes for the task target/destination, call `save_skill_memory` to persist what you learned, then output a concise final summary.
"""


def _call_vllm(
    messages: list[dict[str, Any]],
    *,
    vllm_url: str = "http://127.0.0.1:8000/v1/chat/completions",
    model: str = "Qwen/Qwen3.8-27B-FP8",
    api_key: str | None = None,
    temperature: float = 0.2,
    max_tokens: int = 2048,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "tools": EUA_TOOL_SCHEMAS,
        "tool_choice": "auto",
    }
    if model.startswith("gpt-"):
        payload["max_completion_tokens"] = max_tokens
    else:
        payload["temperature"] = temperature
        payload["max_tokens"] = max_tokens
    headers = {"Content-Type": "application/json"}
    token = api_key or (os.environ.get("EUA_API_KEY") if "127.0.0.1" not in vllm_url else None)
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(
        vllm_url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    last_err = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            last_err = exc
            if attempt < 3:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise last_err


def run_eua_v2_loop(
    user_goal: str,
    work_dir: str | Path,
    *,
    world_id: str = "eua_v2_world",
    seed: int = 1,
    max_turns: int = 18,
    vllm_url: str = "http://127.0.0.1:8000/v1/chat/completions",
    model: str = "Qwen/Qwen3.8-27B-FP8",
    api_key: str | None = None,
    live_viser_sync_url: str | None = "http://127.0.0.1:8090/api/sync_spec",
    log_callback=None,
) -> dict[str, Any]:
    """Run the full closed-loop EUA 2.0 multi-turn Agent-Tool-Feedback session."""
    t0 = time.time()
    tb = EUAWorldToolbox(
        work_dir,
        world_id=world_id,
        seed=seed,
        live_viser_sync_url=live_viser_sync_url,
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_goal},
    ]
    trace: list[dict[str, Any]] = []
    final_text = ""

    def _emit(msg: str):
        if log_callback is not None:
            log_callback(msg)
        else:
            print(msg, flush=True)

    for turn in range(1, max_turns + 1):
        resp = _call_vllm(messages, vllm_url=vllm_url, model=model, api_key=api_key)
        choice = resp["choices"][0]["message"]
        content = choice.get("content") or ""
        tool_calls = choice.get("tool_calls") or []
        messages.append(choice)

        if content.strip():
            _emit(f"[EUA2 T{turn:02d} THOUGHT] {content.strip()[:220]}")

        if not tool_calls:
            final_text = content.strip()
            # Gate: if EUA tries to stop before passing verify_physics, nudge it to verify!
            if not tb.acceptance()["ok"] and turn < max_turns:
                _emit(f"[EUA2 T{turn:02d} GATE] Not yet physically verified — nudging EUA to verify_physics & check_reachability.")
                messages.append({
                    "role": "user",
                    "content": "Current outstanding requirements: " + str(tb.acceptance()["missing"]) + ". Please call verify_physics(), check_reachability() on the task objects, observe_world(), repair any issues, and save_skill_memory() before concluding.",
                })
                continue
            break

        pending_images: list[tuple[str, str]] = []
        for tc in tool_calls:
            fn_name = tc["function"]["name"]
            raw_args = tc["function"].get("arguments") or "{}"
            try:
                fn_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except Exception:
                fn_args = {}
            res = tb.execute_tool(fn_name, fn_args)
            img_b64 = res.pop("_image_b64", None)
            if img_b64:
                pending_images.append((fn_name, img_b64))
            trace.append({
                "turn": turn,
                "tool": fn_name,
                "args": fn_args,
                "ok": res.get("ok"),
                "result": res,
            })
            _emit(f"[EUA2 T{turn:02d} TOOL] {fn_name}({json.dumps(fn_args, ensure_ascii=False)[:120]}) -> ok={res.get('ok')}")
            messages.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": json.dumps(res, ensure_ascii=False),
            })

        # Inject rendered multi-view MuJoCo images as a multimodal user observation for Qwen 27B VLM!
        for src_tool, b64 in pending_images:
            messages.append({
                "role": "user",
                "content": [
                    {"type": "text", "text": f"Visual observation returned by `{src_tool}` (Left: front-iso agentview, Right: overhead/wrist view). Inspect alignment, collisions, and clearance carefully."},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            })

    final_spec_path = tb._compile_spec_file("final")
    tb._push_live_viser()
    summary = {
        "ok": tb.acceptance()["ok"],
        "acceptance": tb.acceptance(),
        "world_id": world_id,
        "turns": len({t["turn"] for t in trace}),
        "tool_calls": len(trace),
        "wall_sec": round(time.time() - t0, 2),
        "physics_ok": tb.last_physics_ok,
        "reachability": tb.last_reachability,
        "rendered_images": tb.rendered_images,
        "final_spec_path": str(final_spec_path),
        "scene_graph": tb.tool_inspect_scene_graph(),
        "final_text": final_text,
        "trace": trace,
    }
    (tb.work_dir / f"{world_id}_eua2_trace.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary

