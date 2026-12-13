import argparse
import json
from pathlib import Path

from .asset_catalog import load_catalog
from .layout_solver import compile_scene


def main():
    parser = argparse.ArgumentParser(description="Compile a seeded LIBERO tabletop task.")
    parser.add_argument("--assets", type=Path, default=Path("third_party/libero-pro/libero/libero/assets"))
    parser.add_argument("--relation", choices=("on", "inside"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--distractor", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    catalog = load_catalog(args.assets)
    scene = compile_scene(catalog, args.relation, args.seed, distractor=args.distractor)
    args.out.mkdir(parents=True, exist_ok=False)
    for name, value in (("asset_catalog.json", catalog), ("scene_spec.json", scene)):
        (args.out / name).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
