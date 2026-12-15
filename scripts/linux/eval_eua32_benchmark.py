#!/usr/bin/env python3
"""EUA 3.2 Standardized Quantitative Benchmark (16 cases across 4 categories).

Measures:
  - Cat 1 (4 cases): From-Scratch Compositional Room Compilation (Single-Wall, L-Shaped, Island, U-Shaped)
  - Cat 2 (4 cases): Dynamic Structural Editing + Tier-1 Style-Swap Auto-Repair + Blender 5.0 Custom MJCF Injection
  - Cat 3 (4 cases): Neuro-Symbolic RuleSpec Solving (Architecture + Spatial + 3D Occlusion + Reachability)
  - Cat 4 (4 cases): Controllable Single-Factor Counterfactual Variants (V1..V4) + Exact MuJoCo Rollback
"""
from __future__ import annotations

import glob
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "cap-runtime"))

from agentic_cap.eua_v2.robocasa_bridge import (
    rc_apply_rules,
    rc_change_style,
    rc_close_world,
    rc_create_world,
    rc_design_room_from_scratch,
    rc_diff_world,
    rc_generate_variants,
    rc_insert_custom_mjcf,
    rc_insert_object,
    rc_observe,
    rc_replace_object,
    rc_restore,
    rc_snapshot,
    rc_verify_6layer,
)


def _stitch_rows(items: List[tuple[str, str]], out_path: Path) -> None:
    rows = []
    for title, ip in items:
        if not ip or not Path(ip).exists():
            continue
        im = Image.open(ip)
        b = Image.new("RGB", (im.width, 28), (22, 26, 34))
        ImageDraw.Draw(b).text((10, 6), title, fill=(240, 245, 252))
        row = Image.new("RGB", (im.width, im.height + 28))
        row.paste(b, (0, 0))
        row.paste(im, (0, 28))
        rows.append(row)
    if rows:
        gal = Image.new("RGB", (max(r.width for r in rows), sum(r.height for r in rows)))
        y = 0
        for r in rows:
            gal.paste(r, (0, y))
            y += r.height
        gal.save(out_path)


def main() -> int:
    t0 = time.time()
    out_dir = REPO_ROOT / "research" / "eua32_benchmark_16case_20261215"
    out_dir.mkdir(parents=True, exist_ok=True)
    report: Dict[str, Any] = {"categories": {}, "cases": []}

    # =========================================================================
    # CAT 1: From-Scratch Compositional Room Compilation (4 topologies)
    # =========================================================================
    cat1_configs = [
        ("c1_single_wall", 3.8, 3.2, 1, {
            "north": {
                "bottom_items": [{"type": "counter", "width": 0.95}, {"type": "sink", "width": 0.95}, {"type": "stove", "width": 0.76}, {"type": "counter", "width": 0.95}],
                "top_items": [{"type": "hinge_cabinet", "width": 0.95}, {"type": "hinge_cabinet", "width": 0.95}, {"type": "microwave", "width": 0.76}, {"type": "hinge_cabinet", "width": 0.95}],
            }
        }),
        ("c1_l_shaped", 4.2, 3.6, 3, {
            "north": {
                "bottom_items": [{"type": "counter", "width": 1.0}, {"type": "sink", "width": 0.95}, {"type": "stove", "width": 0.76}, {"type": "counter", "width": 1.0}],
                "top_items": [{"type": "hinge_cabinet", "width": 1.0}, {"type": "hinge_cabinet", "width": 0.95}, {"type": "microwave", "width": 0.76}, {"type": "hinge_cabinet", "width": 1.0}],
            },
            "west": {"start_offset_m": 0.8, "bottom_items": [{"type": "fridge", "width": 0.9}, {"type": "counter", "width": 1.0}]},
        }),
        ("c1_island_modern", 4.5, 3.8, 6, {
            "north": {
                "bottom_items": [{"type": "counter", "width": 1.1}, {"type": "sink", "width": 0.95}, {"type": "stove", "width": 0.76}, {"type": "counter", "width": 1.1}],
                "top_items": [{"type": "hinge_cabinet", "width": 1.1}, {"type": "hinge_cabinet", "width": 0.95}, {"type": "microwave", "width": 0.76}, {"type": "hinge_cabinet", "width": 1.1}],
            },
            "island": {"bottom_items": [{"type": "counter", "width": 1.6}]},
        }),
        ("c1_u_shaped", 4.6, 3.8, 11, {
            "north": {
                "bottom_items": [{"type": "counter", "width": 1.0}, {"type": "sink", "width": 0.95}, {"type": "stove", "width": 0.76}, {"type": "counter", "width": 1.0}],
                "top_items": [{"type": "hinge_cabinet", "width": 1.0}, {"type": "hinge_cabinet", "width": 0.95}, {"type": "microwave", "width": 0.76}, {"type": "hinge_cabinet", "width": 1.0}],
            },
            "west": {"start_offset_m": 0.8, "bottom_items": [{"type": "fridge", "width": 0.9}, {"type": "counter", "width": 0.9}]},
            "east": {"start_offset_m": 0.8, "bottom_items": [{"type": "counter", "width": 1.2}]},
        }),
    ]
    c1_pass = 0
    for wid, wm, dm, sid, zones in cat1_configs:
        ts = time.time()
        r = rc_design_room_from_scratch(wid, str(out_dir / wid), width_m=wm, depth_m=dm, style_id=sid, zones=zones, objects=["apple", "mug"], width=384, height=288)
        v = rc_verify_6layer(wid, required_objects=["apple", "mug"], required_fixtures=["sink", "stove", "microwave"]) if r.get("ok") else {"ok": False}
        ok = bool(r.get("ok") and v.get("ok"))
        c1_pass += int(ok)
        report["cases"].append({"cat": "cat1_from_scratch", "id": wid, "ok": ok, "fixtures": r.get("world_graph", {}).get("num_fixtures", 0), "sec": round(time.time() - ts, 2)})
        print(f"[CAT1] {wid}: ok={ok} fixtures={r.get('world_graph', {}).get('num_fixtures', 0)} ({time.time()-ts:.1f}s)", flush=True)
        rc_close_world(wid)
    report["categories"]["cat1_from_scratch"] = {"passed": c1_pass, "total": 4, "rate": round(c1_pass / 4.0, 4)}

    # =========================================================================
    # CAT 2: Dynamic Structural Editing + Style Auto-Repair + Blender 5.0 MJCF Injection
    # =========================================================================
    c2_pass = 0
    wid2 = "c2_structural_live"
    rc_create_world(wid2, str(out_dir / wid2), task="PickPlaceCounterToSink", layout_id=1, style_id=1, seed=42, width=384, height=288)

    # 2.1 Insert Objaverse/Lightwheel mug
    r21 = rc_insert_object(wid2, category="mug", object_id="added_mug_01", relation="left_of", anchor_id="obj", distance_m=0.14)
    v21 = rc_verify_6layer(wid2, required_objects=["obj", "added_mug_01"])
    ok21 = bool(r21.get("ok") and v21.get("ok"))
    c2_pass += int(ok21)
    report["cases"].append({"cat": "cat2_structural", "id": "c2_insert_mug", "ok": ok21})

    # 2.2 Replace obj -> apple
    r22 = rc_replace_object(wid2, object_id="obj", new_category="apple")
    v22 = rc_verify_6layer(wid2, required_objects=["obj", "added_mug_01"])
    ok22 = bool(r22.get("ok") and v22.get("ok"))
    c2_pass += int(ok22)
    report["cases"].append({"cat": "cat2_structural", "id": "c2_replace_apple", "ok": ok22})

    # 2.3 Style swap S1 -> S8 with Tier-1 surface auto-repair
    r23 = rc_change_style(wid2, style_id=8)
    v23 = rc_verify_6layer(wid2, required_objects=["obj", "added_mug_01"], required_fixtures=["sink"])
    ok23 = bool(r23.get("ok") and v23.get("ok"))
    c2_pass += int(ok23)
    report["cases"].append({"cat": "cat2_structural", "id": "c2_style_swap_autorepair", "ok": ok23})

    # 2.4 Inject real Matpool RTX 3090 Blender 5.0.1 MJCF directly into live RoboCasa kitchen!
    blender_xmls = sorted(glob.glob(str(REPO_ROOT / "research" / "blender_*" / "**" / "*.xml"), recursive=True))
    blender_xmls = [x for x in blender_xmls if "lid" not in Path(x).name.lower()]
    ok24 = False
    blender_panel = ""
    if blender_xmls:
        r24 = rc_insert_custom_mjcf(wid2, mjcf_path=blender_xmls[0], object_id="blender_pot_01", relation="right_of", anchor_id="obj", distance_m=0.18)
        v24 = rc_verify_6layer(wid2, required_objects=["obj", "blender_pot_01"]) if r24.get("ok") else {"ok": False}
        ok24 = bool(r24.get("ok") and v24.get("ok"))
        blender_panel = rc_observe(wid2, tag="blender_injected").get("panel_path", "")
        print(f"[CAT2] Blender MJCF inject ({Path(blender_xmls[0]).name}): ok={ok24} err={r24.get('error', '')}", flush=True)
    else:
        print("[CAT2] No Blender XML found on Thor", flush=True)
    c2_pass += int(ok24)
    report["cases"].append({"cat": "cat2_structural", "id": "c2_blender_mjcf_inject", "ok": ok24, "panel": blender_panel})
    report["categories"]["cat2_structural"] = {"passed": c2_pass, "total": 4, "rate": round(c2_pass / 4.0, 4)}
    rc_close_world(wid2)

    # =========================================================================
    # CAT 3: Multi-Rule Neuro-Symbolic Solving (4 distinct RuleSpecs)
    # =========================================================================
    wid3 = "c3_rule_solver_room"
    r30 = rc_design_room_from_scratch(
        wid3, str(out_dir / wid3), width_m=4.2, depth_m=3.6, style_id=3,
        zones={
            "north": {
                "bottom_items": [{"type": "counter", "width": 1.15}, {"type": "sink", "width": 0.95}, {"type": "stove", "width": 0.76}, {"type": "counter", "width": 1.15}],
                "top_items": [{"type": "hinge_cabinet", "width": 1.15}, {"type": "hinge_cabinet", "width": 0.95}, {"type": "microwave", "width": 0.76}, {"type": "hinge_cabinet", "width": 1.15}],
            },
            "island": {"bottom_items": [{"type": "counter", "width": 1.50}]},
        },
        objects=["apple", "mug", "bottled_water"],
        width=384, height=288,
    )
    oids = [o["id"] for o in r30["world_graph"]["objects"]]
    rule_cases = [
        ("c3_arch_aisle_pair", {
            "architecture_rules": [
                {"type": "min_aisle_width", "between": ["main_group", "island_group"], "min_m": 1.00},
                {"type": "vertical_pair", "lower": "stove", "upper": "microwave", "max_xy_err_m": 0.25},
            ],
        }),
        ("c3_spatial_left_of", {
            "spatial_rules": [
                {"type": "on_surface", "object": oids[0], "surface": "counter", "edge_margin_m": 0.05},
                {"type": "relative", "object": oids[1], "relation": "left_of", "anchor": oids[0], "distance_m": 0.14},
                {"type": "min_clearance", "objects": "all", "min_m": 0.045},
            ],
        }),
        ("c3_spatial_right_of", {
            "spatial_rules": [
                {"type": "relative", "object": oids[1], "relation": "right_of", "anchor": oids[0], "distance_m": 0.15},
                {"type": "min_clearance", "objects": "all", "min_m": 0.045},
            ],
        }),
        ("c3_occlusion_reachable", {
            "perception_task_rules": [
                {"type": "occlusion", "target": oids[0], "occluder": oids[2], "ratio_range": [0.25, 0.85]},
                {"type": "reachable", "object": oids[0], "max_xy_m": 2.8},
            ],
        }),
    ]
    c3_pass = 0
    for cid, rspec in rule_cases:
        res_r = rc_apply_rules(wid3, rspec, auto_solve=True)
        ev = res_r.get("evaluation", {})
        ok = bool(ev.get("ok"))
        c3_pass += int(ok)
        report["cases"].append({"cat": "cat3_rule_solver", "id": cid, "ok": ok, "passed_rules": ev.get("passed_rules"), "total_rules": ev.get("total_rules")})
        print(f"[CAT3] {cid}: ok={ok} ({ev.get('passed_rules')}/{ev.get('total_rules')})", flush=True)
    report["categories"]["cat3_rule_solver"] = {"passed": c3_pass, "total": 4, "rate": round(c3_pass / 4.0, 4)}

    # =========================================================================
    # CAT 4: Controllable Single-Factor Counterfactual Variants (V1..V4) + Rollback
    # =========================================================================
    rc_snapshot(wid3, "pre_variants")
    gv = rc_generate_variants(wid3, out_dir=str(out_dir / "variants"), axes=["position_shift", "door_angle", "style_swap", "occlusion"], target_object=oids[0])
    diff_rb = rc_diff_world(wid3, "pre_variants")
    zero_drift = (len(diff_rb.get("moved_objects", [])) == 0 and len(diff_rb.get("changed_fixtures", [])) == 0)
    c4_pass = int(gv.get("verified_variants", 0))
    for vr in gv.get("variants", []):
        report["cases"].append({"cat": "cat4_variants", "id": vr["variant_id"], "ok": vr["verified"], "axis": vr["axis"]})
    report["categories"]["cat4_variants"] = {
        "passed": c4_pass,
        "total": gv.get("total_variants", 4),
        "rate": round(c4_pass / max(1, gv.get("total_variants", 4)), 4),
        "exact_rollback_zero_drift": zero_drift,
    }
    print(f"[CAT4] Variants verified: {c4_pass}/{gv.get('total_variants', 4)} | exact_rollback_zero_drift={zero_drift}", flush=True)

    # Stitch 4-row counterfactual variants gallery!
    _stitch_rows(
        [(f"{v['variant_id']} | verified={v['verified']} | moved={len(v['diff']['moved_objects'])} fx_chg={len(v['diff']['changed_fixtures'])}", v["panel_path"]) for v in gv.get("variants", [])],
        out_dir / "eua32_variants_gallery.png",
    )
    rc_close_world(wid3)

    total_p = sum(c["passed"] for c in report["categories"].values())
    total_n = sum(c["total"] for c in report["categories"].values())
    report["summary"] = {
        "total_passed": total_p,
        "total_cases": total_n,
        "overall_pass_rate": round(total_p / max(1, total_n), 4),
        "wall_sec": round(time.time() - t0, 2),
        "variants_gallery": str(out_dir / "eua32_variants_gallery.png"),
        "blender_panel": blender_panel,
    }
    (out_dir / "benchmark_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("EUA32_BENCHMARK_SUMMARY:", json.dumps(report["summary"], ensure_ascii=False))
    print("EUA32_BENCHMARK_CATEGORIES:", json.dumps(report["categories"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
