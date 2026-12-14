#!/usr/bin/env python3
"""Paper Experiment 2: 7-Category Manipulation Diversity Verification & LeRobot v2.1 Export.

Verifies closed-loop trajectory generation + strict 10-tick physical verification across ALL 7
manipulation categories:
  1. pick_place                 : Pick & place on plate
  2. stacking                   : Object-on-object vertical stacking
  3. container_inside           : Place inside hollow basket
  4. articulated_drawer_open    : Pull sliding MuJoCo drawer open (>=5cm) + place object inside
  5. shelf_level2_pick          : Pick custom procedural mug from 2-tier shelf Level 2 -> plate
  6. multistage_shelf_to_drawer : Stage 1 pull drawer open -> Stage 2 pick from shelf Level 2 -> place in drawer
  7. recovery_unseen_asset      : Perturbation-recovery trajectory on unseen custom procedural mug
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "cap-runtime"))

from agentic_cap.eua_v2.world_tools import EUAWorldToolbox
from agentic_cap.scene_factory.mimic_generator import generate_episode, save_episodes_to_curated_h5


def _build_cat1_pick_place(out: Path) -> Path:
    tb = EUAWorldToolbox(out / "cat1_pick_place", world_id="cat1_pick_place", seed=101, live_viser_sync_url=None)
    tb.tool_add_asset("alphabet_soup", "soup_can", "table", "table_top", -0.08, -0.10)
    tb.tool_add_asset("plate", "dest_plate", "table", "table_top", 0.08, 0.10)
    tb.tool_define_task("soup_can", "on", "dest_plate", "Pick the alphabet soup can and place it on the plate.")
    return tb._compile_spec_file("final")


def _build_cat2_stacking(out: Path) -> Path:
    tb = EUAWorldToolbox(out / "cat2_stacking", world_id="cat2_stacking", seed=102, live_viser_sync_url=None)
    tb.tool_add_asset("procedural_box", "bottom_block", "table", "table_top", 0.06, 0.10, diameter_mm=78, height_mm=45, color_rgb=[0.78, 0.56, 0.28], material="wood")
    tb.tool_add_asset("procedural_box", "top_block", "table", "table_top", -0.08, -0.10, diameter_mm=56, height_mm=42, color_rgb=[0.22, 0.52, 0.85], material="wood")
    tb.tool_define_task("top_block", "on", "bottom_block", "Pick the blue wooden block and stack it on top of the brown block.")
    return tb._compile_spec_file("final")


def _build_cat3_container_inside(out: Path) -> Path:
    tb = EUAWorldToolbox(out / "cat3_container_inside", world_id="cat3_container_inside", seed=103, live_viser_sync_url=None)
    tb.tool_add_asset("tomato_sauce", "sauce_can", "table", "table_top", -0.09, -0.10)
    tb.tool_add_asset("basket", "dest_basket", "table", "table_top", 0.05, 0.13)
    tb.tool_define_task("sauce_can", "inside", "dest_basket", "Pick the tomato sauce can and place it inside the basket.")
    return tb._compile_spec_file("final")


def _build_cat4_drawer_open_place(out: Path) -> Path:
    tb = EUAWorldToolbox(out / "cat4_drawer_open_place", world_id="cat4_drawer_open_place", seed=104, live_viser_sync_url=None)
    # Drawer slides out along -Y toward the robot! Place cabinet at y=+0.18 so drawer pulls toward y=+0.07
    tb.tool_add_fixture("drawer_cabinet", "drawer_cab", x=0.06, y=0.18, yaw_deg=0.0, width=0.22, depth=0.18, height=0.14)
    tb.tool_add_asset("alphabet_soup", "soup_can", "table", "table_top", -0.10, -0.09)
    tb.tool_define_task("soup_can", "inside_drawer", "drawer_cab", "Pull open the wooden drawer and place the soup can inside it.")
    return tb._compile_spec_file("final")


def _build_cat5_shelf_level2_pick(out: Path) -> Path:
    tb = EUAWorldToolbox(out / "cat5_shelf_level2_pick", world_id="cat5_shelf_level2_pick", seed=105, live_viser_sync_url=None)
    tb.tool_add_fixture("shelf", "kitchen_shelf", x=-0.10, y=0.15, yaw_deg=0.0, width=0.24, depth=0.14, height=0.105)
    tb.tool_add_asset("procedural_can", "shelf_can", "kitchen_shelf", "level_2", 0.0, 0.0, diameter_mm=58, height_mm=78, color_rgb=[0.85, 0.22, 0.20])
    tb.tool_add_asset("plate", "dest_plate", "table", "table_top", 0.10, -0.08)
    tb.tool_define_task("shelf_can", "on", "dest_plate", "Pick the red tin can from the second level of the shelf and place it on the plate.")
    return tb._compile_spec_file("final")


def _build_cat6_multistage_shelf_to_drawer(out: Path) -> Path:
    tb = EUAWorldToolbox(out / "cat6_multistage_shelf_to_drawer", world_id="cat6_multistage_shelf_to_drawer", seed=106, live_viser_sync_url=None)
    tb.tool_add_fixture("shelf", "kitchen_shelf", x=-0.06, y=-0.18, yaw_deg=0.0, width=0.22, depth=0.13, height=0.100)
    tb.tool_add_fixture("drawer_cabinet", "drawer_cab", x=0.06, y=0.18, yaw_deg=0.0, width=0.22, depth=0.18, height=0.140)
    tb.tool_add_asset("procedural_can", "shelf_can", "kitchen_shelf", "level_2", 0.0, 0.0, diameter_mm=56, height_mm=76, color_rgb=[0.18, 0.50, 0.88])
    tb.tool_define_task("shelf_can", "inside_drawer", "drawer_cab", "Open the sliding drawer, pick the blue can from shelf level 2, and place it inside the drawer.")
    return tb._compile_spec_file("final")


def _build_cat7_recovery_unseen_asset(out: Path) -> Path:
    tb = EUAWorldToolbox(out / "cat7_recovery_unseen_asset", world_id="cat7_recovery_unseen_asset", seed=107, live_viser_sync_url=None)
    tb.tool_add_asset("procedural_mug", "custom_green_mug", "table", "table_top", -0.08, -0.10, diameter_mm=74, height_mm=88, color_rgb=[0.18, 0.68, 0.36], material="ceramic")
    tb.tool_add_asset("yellow_plate", "dest_plate", "table", "table_top", 0.09, 0.10)
    tb.tool_define_task("custom_green_mug", "on", "dest_plate", "Pick the custom green ceramic mug with recovery re-alignment and place it on the yellow plate.")
    return tb._compile_spec_file("final")


def _make_7cat_gallery(records: list[dict[str, Any]], out_png: Path) -> None:
    """Create a 7-row x 3-col (Start / Mid-Action / Final Verified) showcase gallery."""
    cw, ch = 224, 224
    hdr_h = 26
    rows = len(records)
    canvas = Image.new("RGB", (3 * cw, rows * (ch + hdr_h)), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)
    for r, rec in enumerate(records):
        y0 = r * (ch + hdr_h)
        frames = rec["frames"]
        n = len(frames)
        idxs = [0, n // 2, n - 1]
        status = "PASS" if rec["success"] else "FAIL"
        color = (110, 240, 140) if rec["success"] else (255, 110, 110)
        draw.rectangle([0, y0, 3 * cw, y0 + hdr_h], fill=(28, 32, 42))
        draw.text((8, y0 + 6), f"[{status}] {rec['category']} | steps={rec['steps']} | {rec['summary']}", fill=color)
        for c, fi in enumerate(idxs):
            im = Image.fromarray(frames[fi]).resize((cw, ch), Image.Resampling.BILINEAR)
            canvas.paste(im, (c * cw, y0 + hdr_h))
    canvas.save(out_png)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    builders = [
        ("1. Pick & Place", _build_cat1_pick_place, 0.0),
        ("2. Vertical Stacking", _build_cat2_stacking, 0.0),
        ("3. Container Inside", _build_cat3_container_inside, 0.0),
        ("4. Articulated Drawer Open + Place", _build_cat4_drawer_open_place, 0.0),
        ("5. Shelf Level-2 3D Pick -> Plate", _build_cat5_shelf_level2_pick, 0.0),
        ("6. Multi-Stage: Open Drawer + Shelf L2 -> Drawer", _build_cat6_multistage_shelf_to_drawer, 0.0),
        ("7. Recovery Re-Align + Unseen Custom Mug", _build_cat7_recovery_unseen_asset, 1.0),
    ]

    results = []
    accepted_eps = []
    gallery_recs = []

    for idx, (label, bfn, rec_p) in enumerate(builders, start=1):
        t0 = time.time()
        sp = bfn(out)
        ep = generate_episode(sp, seed=100 + idx, recovery_prob=rec_p, img_size=128, camera_render_size=256)
        ok = bool(ep["success"])
        if ok:
            accepted_eps.append(ep)
        diag = ep.get("diagnostics") or {}
        extra = f"drawer_open={diag['drawer_open_m']*1000:.0f}mm" if "drawer_open_m" in diag else (f"rec={ep['has_recovery']}" if rec_p > 0 else f"upright={diag.get('upright', 0):.3f}")
        print(f"  [{idx}/7] {'PASS' if ok else 'FAIL'} | {label:48s} | steps={ep['steps']:4d} | wall={time.time()-t0:5.2f}s | {extra} | diag={diag}", flush=True)
        results.append({
            "category": label,
            "success": ok,
            "steps": ep["steps"],
            "wall_sec": round(time.time() - t0, 2),
            "has_recovery": ep["has_recovery"],
            "diagnostics": diag,
            "spec_path": str(sp),
        })
        gallery_recs.append({
            "category": label,
            "success": ok,
            "steps": ep["steps"],
            "summary": extra,
            "frames": ep["arrays"]["obs/agentview_rgb"],
        })

    gallery_png = out / "exp2_7category_diversity_gallery.png"
    _make_7cat_gallery(gallery_recs, gallery_png)

    lerobot_valid = False
    if accepted_eps:
        h5_p = out / "exp2_diversity_curated.h5"
        save_episodes_to_curated_h5(accepted_eps, h5_p)
        lr_dir = out / "lerobot_v2"
        res_lr = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts/linux/export-lerobot-v2.py"), "--h5", str(h5_p), "--out", str(lr_dir), "--repo-id", "local/eua2_exp2_7cat_diversity"],
            capture_output=True, text=True, check=True,
        )
        lerobot_valid = '"valid": true' in res_lr.stdout.lower() or (lr_dir / "meta/info.json").exists()

    passed = sum(1 for r in results if r["success"])
    report = {
        "passed": passed,
        "total": len(results),
        "pass_rate": round(passed / len(results), 4),
        "lerobot_v2_valid": lerobot_valid,
        "gallery_png": str(gallery_png),
        "categories": results,
    }
    (out / "exp2_diversity_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=lambda o: bool(o) if hasattr(o, 'item') else str(o)), encoding="utf-8")
    print(f"\nEXP2_SUMMARY: {passed}/{len(results)} categories PASSED | lerobot_v2_valid={lerobot_valid} | gallery={gallery_png}", flush=True)


if __name__ == "__main__":
    main()

