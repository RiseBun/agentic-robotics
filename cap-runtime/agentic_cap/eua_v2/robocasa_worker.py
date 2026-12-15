#!/usr/bin/env python3
"""Isolated RoboCasa 1.0.1 worker (runs inside /home/li/projects/robocasa-ws/.venv)."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ.setdefault("MUJOCO_GL", "egl")


def _asset_status() -> Dict[str, Any]:
    import robocasa
    root = Path(robocasa.__path__[0]) / "models" / "assets"
    checks = {
        "textures": root / "textures",
        "fixtures": root / "fixtures",
        "objects_lightwheel": root / "objects" / "lightwheel",
        "objects_objaverse": root / "objects" / "objaverse",
        "objects_aigen": root / "objects" / "aigen_objs",
        "generative_textures": root / "generative_textures",
    }
    out = {}
    for k, p in checks.items():
        if p.exists():
            # count files shallowly/recursively up to cap for speed
            cnt = 0
            for _ in p.rglob("*"):
                cnt += 1
                if cnt >= 5000:
                    break
            out[k] = {"exists": True, "entries_capped_5000": cnt}
        else:
            out[k] = {"exists": False, "entries_capped_5000": 0}
    return out


def cmd_catalog(args: argparse.Namespace) -> Dict[str, Any]:
    import robocasa
    from robocasa.environments.kitchen.kitchen import REGISTERED_KITCHEN_ENVS
    from robocasa.models.scenes.scene_registry import LayoutType, StyleType
    from robocasa.models.fixtures.fixture import FixtureType
    from robocasa.models.objects.kitchen_objects import OBJ_CATEGORIES

    import re
    q = (args.query or "").strip().lower()
    toks = [tok for tok in re.findall(r"[a-z0-9_]+", q) if len(tok) >= 2]
    tasks = sorted(REGISTERED_KITCHEN_ENVS.keys())
    if toks:
        scored = [(sum(1 for tok in toks if tok in t.lower()), t) for t in tasks]
        tasks = [t for sc, t in sorted(scored, key=lambda x: (-x[0], x[1])) if sc > 0]
    cats = sorted(OBJ_CATEGORIES.keys())
    if toks:
        scored_c = [(sum(1 for tok in toks if tok in c.lower()), c) for c in cats]
        cats = [c for sc, c in sorted(scored_c, key=lambda x: (-x[0], x[1])) if sc > 0]
    return {
        "ok": True,
        "robocasa_version": getattr(robocasa, "__version__", "unknown"),
        "total_tasks": len(REGISTERED_KITCHEN_ENVS),
        "total_layouts": len(list(LayoutType)),
        "total_styles": len(list(StyleType)),
        "total_fixture_types": len(list(FixtureType)),
        "total_object_categories": len(OBJ_CATEGORIES),
        "matched_tasks": tasks[: args.limit],
        "matched_object_categories": cats[: args.limit],
        "fixture_types": [x.name for x in list(FixtureType)],
        "assets": _asset_status(),
    }


def _extract_scene_summary(env: Any) -> Dict[str, Any]:
    ep_meta = env.get_ep_meta() if hasattr(env, "get_ep_meta") else {}
    fixtures_out: List[Dict[str, Any]] = []
    for name, fx in getattr(env, "fixtures", {}).items():
        pos = getattr(fx, "pos", None)
        fixtures_out.append({
            "name": str(name),
            "type": fx.__class__.__name__,
            "pos": [round(float(v), 4) for v in pos] if pos is not None else None,
        })
    objects_out: List[Dict[str, Any]] = []
    for name, obj in getattr(env, "objects", {}).items():
        pos = None
        try:
            bid = env.sim.model.body_name2id(obj.root_body)
            pos = [round(float(v), 4) for v in env.sim.data.body_xpos[bid]]
        except Exception:
            pass
        objects_out.append({
            "name": str(name),
            "class": obj.__class__.__name__,
            "pos": pos,
        })
    return {
        "lang": ep_meta.get("lang", ""),
        "layout_id": int(getattr(env, "layout_id", -1)),
        "style_id": int(getattr(env, "style_id", -1)),
        "num_fixtures": len(fixtures_out),
        "num_objects": len(objects_out),
        "fixtures": fixtures_out,
        "objects": objects_out,
    }


def cmd_build(args: argparse.Namespace) -> Dict[str, Any]:
    import numpy as np
    from PIL import Image
    import robosuite
    import robocasa  # noqa: F401
    from robosuite.controllers import load_composite_controller_config

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    registries = tuple(r.strip() for r in args.obj_registries.split(",") if r.strip())
    cams = [c.strip() for c in args.cameras.split(",") if c.strip()]

    kwargs: Dict[str, Any] = dict(
        env_name=args.task,
        robots=args.robot,
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names=cams,
        camera_widths=args.width,
        camera_heights=args.height,
        obj_registries=registries,
        seed=args.seed,
        ignore_done=True,
        translucent_robot=False,
    )
    if args.layout_id >= 0:
        kwargs["layout_ids"] = args.layout_id
    if args.style_id >= 0:
        kwargs["style_ids"] = args.style_id
    else:
        # If generative_textures not yet extracted, restrict random styles to standard styles 1..12
        import robocasa as _rc
        gt_dir = Path(_rc.__path__[0]) / "models" / "assets" / "generative_textures"
        if not gt_dir.exists():
            kwargs["style_ids"] = list(range(1, 13))
    try:
        ctrl = load_composite_controller_config(robot=args.robot)
        if ctrl is not None:
            kwargs["controller_configs"] = ctrl
    except Exception:
        pass

    env = robosuite.make(**kwargs)
    try:
        obs = env.reset()
        zero_action = np.zeros(env.action_dim, dtype=np.float64)
        for _ in range(max(1, args.settle_steps)):
            obs, _, _, _ = env.step(zero_action)

        saved_images: Dict[str, str] = {}
        pil_imgs = []
        for cam in cams:
            key = f"{cam}_image"
            if key in obs:
                img = obs[key]
                # MuJoCo/robosuite images are flipped vertically
                img = np.flipud(img)
                p = out_dir / f"{cam}.png"
                im = Image.fromarray(img)
                im.save(p)
                saved_images[cam] = str(p)
                pil_imgs.append(im)

        panel_path = ""
        if pil_imgs:
            w = sum(im.width for im in pil_imgs)
            h = max(im.height for im in pil_imgs)
            panel = Image.new("RGB", (w, h))
            x = 0
            for im in pil_imgs:
                panel.paste(im, (x, 0))
                x += im.width
            panel_file = out_dir / "robocasa_multiview_panel.png"
            panel.save(panel_file)
            panel_path = str(panel_file)

        summary = _extract_scene_summary(env)
        summary_file = out_dir / "robocasa_scene_summary.json"
        result = {
            "ok": True,
            "task": args.task,
            "robot": args.robot,
            "seed": args.seed,
            "obj_registries": list(registries),
            "scene": summary,
            "images": saved_images,
            "panel_path": panel_path,
            "summary_path": str(summary_file),
        }
        summary_file.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        return result
    finally:
        env.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_cat = sub.add_parser("catalog")
    p_cat.add_argument("--query", default="")
    p_cat.add_argument("--limit", type=int, default=40)

    p_b = sub.add_parser("build")
    p_b.add_argument("--task", default="PnPCounterToCab")
    p_b.add_argument("--robot", default="PandaOmron")
    p_b.add_argument("--layout-id", type=int, default=0)
    p_b.add_argument("--style-id", type=int, default=0)
    p_b.add_argument("--seed", type=int, default=42)
    p_b.add_argument("--obj-registries", default="lightwheel")
    p_b.add_argument("--cameras", default="robot0_agentview_left,robot0_agentview_right,robot0_eye_in_hand")
    p_b.add_argument("--width", type=int, default=512)
    p_b.add_argument("--height", type=int, default=384)
    p_b.add_argument("--settle-steps", type=int, default=5)
    p_b.add_argument("--out-dir", required=True)

    args = ap.parse_args()
    try:
        if args.cmd == "catalog":
            res = cmd_catalog(args)
        else:
            res = cmd_build(args)
        print("__ROBOCASA_JSON_START__")
        print(json.dumps(res, ensure_ascii=False))
        print("__ROBOCASA_JSON_END__")
        return 0
    except Exception as exc:
        import traceback
        err = {"ok": False, "error": str(exc), "traceback": traceback.format_exc()}
        print("__ROBOCASA_JSON_START__")
        print(json.dumps(err, ensure_ascii=False))
        print("__ROBOCASA_JSON_END__")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
