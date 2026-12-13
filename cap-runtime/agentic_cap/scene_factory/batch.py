"""Batch diverse scene generation, RUA v3 data collection, gallery rendering, and HDF5 merging."""
import argparse
import json
from pathlib import Path
import random
from types import SimpleNamespace

import h5py
from PIL import Image, ImageDraw

from .pipeline import OPTIONS, run, validate, write


DEFAULT_RECIPES = [
    ("akita_black_bowl", "on", "plate"),
    ("alphabet_soup", "inside", "basket"),
    ("porcelain_mug", "on", "yellow_plate"),
    ("cream_cheese", "inside", "basket"),
    ("white_yellow_mug", "on", "plate"),
    ("tomato_sauce", "inside", "basket"),
    ("red_bowl", "on", "yellow_plate"),
    ("butter", "inside", "basket"),
    ("white_bowl", "on", "plate"),
    ("ketchup", "inside", "basket"),
    ("red_coffee_mug", "on", "yellow_plate"),
    ("moka_pot", "on", "plate"),
]


def make_batch_graphs(num_scenes, seed_start=1, split="train"):
    rng = random.Random(1000 + seed_start + (500 if split == "test" else 0))
    specs = []
    for i in range(num_scenes):
        target, relation, destination = DEFAULT_RECIPES[i % len(DEFAULT_RECIPES)]
        graph = validate({
            "target": target,
            "relation": relation,
            "destination": destination,
            "cup": OPTIONS["cup"][i % len(OPTIONS["cup"])],
            "honey": OPTIONS["honey"][(i // 2) % len(OPTIONS["honey"])],
            "extra": OPTIONS["extra"][i % len(OPTIONS["extra"])],
            "table": OPTIONS["table"][i % len(OPTIONS["table"])],
            "wall": OPTIONS["wall"][(i + (1 if split == "test" else 0)) % len(OPTIONS["wall"])],
        })
        specs.append((seed_start + i, graph))
    return specs


def merge_curated_h5(scene_dirs, out_path):
    merged_demos = []
    with h5py.File(out_path, "w") as out_f:
        data_g = out_f.create_group("data")
        demo_idx = 0
        total_steps = 0
        for sdir in scene_dirs:
            cur = sdir / "curated.h5"
            rep = sdir / "report.json"
            if not cur.exists() or not rep.exists():
                continue
            r = json.loads(rep.read_text())
            if not (r.get("public") and r.get("offline") and r.get("status") == "completed_verified"):
                continue
            spec = json.loads((sdir / "scene_spec.json").read_text())
            with h5py.File(cur, "r") as src_f:
                for k in sorted(src_f["data"].keys()):
                    dst_name = f"demo_{demo_idx}"
                    src_f.copy(f"data/{k}", data_g, name=dst_name)
                    g = data_g[dst_name]
                    g.attrs["scene_name"] = spec.get("scene_name", sdir.name)
                    g.attrs["task_language"] = spec.get("task_language", "")
                    g.attrs["target_id"] = spec["goal"]["target_id"]
                    g.attrs["destination_id"] = spec["goal"]["destination_id"]
                    g.attrs["relation"] = spec["goal"]["relation"]
                    n_steps = int(len(g["actions"]))
                    total_steps += n_steps
                    merged_demos.append({
                        "demo": dst_name,
                        "scene": sdir.name,
                        "task_language": spec.get("task_language", ""),
                        "steps": n_steps,
                    })
                    demo_idx += 1
        out_f.attrs["num_demos"] = demo_idx
        out_f.attrs["total_steps"] = total_steps
    return merged_demos


def render_gallery(scene_dirs, out_png, cols=4, tile_w=360, tile_h=270):
    tiles = []
    for sdir in scene_dirs:
        p = sdir / "preview.png"
        if not p.exists():
            continue
        spec = json.loads((sdir / "scene_spec.json").read_text())
        rep = json.loads((sdir / "report.json").read_text()) if (sdir / "report.json").exists() else {}
        im = Image.open(p).convert("RGB").resize((tile_w, tile_h))
        dr = ImageDraw.Draw(im)
        passed = rep.get("offline") is True and rep.get("public") is True
        hdr_bg = (16, 48, 24) if passed else (24, 28, 38)
        fg = (130, 255, 150) if passed else (245, 220, 120)
        tag = "PASS" if passed else ("PREVIEW" if "offline" not in rep else "REJECT")
        title = f"[{tag}] {spec['goal']['target_id']} {spec['goal']['relation']} {spec['goal']['destination_id']}"
        dr.rectangle([0, 0, tile_w, 22], fill=hdr_bg)
        dr.text((6, 5), title[:48], fill=fg)
        tiles.append(im)
    if not tiles:
        return None
    cols = min(cols, len(tiles))
    rows = (len(tiles) + cols - 1) // cols
    grid = Image.new("RGB", (cols * tile_w, rows * tile_h), (18, 20, 24))
    for i, im in enumerate(tiles):
        grid.paste(im, ((i % cols) * tile_w, (i // cols) * tile_h))
    grid.save(out_png)
    return out_png


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--num-scenes", type=int, default=8)
    ap.add_argument("--seed-start", type=int, default=1)
    ap.add_argument("--split", choices=["train", "test"], default="train")
    ap.add_argument("--preview-only", action="store_true")
    args = ap.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    specs = make_batch_graphs(args.num_scenes, seed_start=args.seed_start, split=args.split)

    scene_dirs = []
    reports = []
    for idx, (seed, graph) in enumerate(specs):
        sdir = out / f"scene_{idx:02d}_{graph['target']}_{graph['relation']}_{graph['destination']}"
        sdir.mkdir(parents=True, exist_ok=True)
        gpath = sdir / "input_graph.json"
        write(gpath, graph)
        report = dict(
            scene_dir=sdir.name,
            graph_source=str(gpath),
            seed=seed,
            prompt=None,
            split=args.split,
            model=None,
            target=graph["target"],
            relation=graph["relation"],
            destination=graph["destination"],
        )
        run_args = SimpleNamespace(prompt=None, graph=gpath, seed=seed, split=args.split, preview=args.preview_only)
        try:
            run(run_args, sdir, report)
        except Exception as exc:
            report["error"] = str(exc)[:400]
        finally:
            write(sdir / "report.json", report)
        scene_dirs.append(sdir)
        reports.append(report)
        print(f"[Batch {idx + 1}/{len(specs)}] {sdir.name}: settled={report.get('settled')} public={report.get('public')} offline={report.get('offline')} err={report.get('error')}")

    merged = []
    if not args.preview_only and args.split == "train":
        merged = merge_curated_h5(scene_dirs, out / "merged_curated.h5")
    gallery = render_gallery(scene_dirs, out / "scene_gallery.png")

    settled_n = sum(1 for r in reports if r.get("settled"))
    preflight_n = sum(1 for r in reports if r.get("preflight"))
    public_n = sum(1 for r in reports if r.get("public"))
    offline_n = sum(1 for r in reports if r.get("offline"))
    fcr_n = sum(1 for r in reports if r.get("public") and not r.get("offline"))
    summary = {
        "split": args.split,
        "preview_only": args.preview_only,
        "num_scenes": len(reports),
        "settled_count": settled_n,
        "preflight_pass_count": preflight_n,
        "public_success_count": public_n,
        "offline_success_count": offline_n,
        "offline_success_rate": round(offline_n / max(1, len(reports)), 4) if not args.preview_only else None,
        "false_completion_count": fcr_n,
        "merged_curated_demos": len(merged),
        "merged_curated_path": str(out / "merged_curated.h5") if merged else None,
        "gallery_path": str(gallery) if gallery else None,
        "scenes": reports,
    }
    write(out / "batch_summary.json", summary)
    print("\n=== BATCH SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "scenes"}, indent=2))


if __name__ == "__main__":
    main()
