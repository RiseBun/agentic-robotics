"""Run RUA on frozen specs. Never read a baseline episode or labels here."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess

DEFAULT_ROOT = Path("research/rua_r0_r3")
DEFAULT_SOURCE = Path("research/rua24_dec13/final")


def run(item):
    trial, name, path, root, digest = item
    out = root / trial / name
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Scene changed: {path}")
    seed = json.loads(data)["seed"]
    out.mkdir(parents=True, exist_ok=False)
    (out / "source.json").write_text(json.dumps(dict(
        path=str(path), seed=seed, sha256=digest, trial=trial)))
    cmd = ["node", "scripts/linux/run-libero-pilot.mjs", "--mode", "verified_v3",
           "--factory-scene", str(path), "--seeds", str(seed), "--max-decisions", "9",
           "--record-dataset", "--out", str(out)]
    with (out / "log.txt").open("w") as stream:
        rc = subprocess.run(cmd, env=dict(os.environ, RUA_TRIAL=trial),
                            stdout=stream, stderr=subprocess.STDOUT).returncode
    ok = rc == 0 and (out / "arm_verified_v3" / f"ep_t0_s{seed}.json").is_file()
    print(trial, name, "ok" if ok else f"missing episode or exit {rc}", flush=True)
    return ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("levels", nargs="+", choices=["r1", "r2", "r3", "base", "r3_sync"])
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--indices", type=int, nargs="+")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    plan = json.loads((args.source / "plan.json").read_text())
    manifest_file = args.source / "manifest.json"
    manifest = json.loads(manifest_file.read_text()) if manifest_file.exists() else None
    cases = []
    for j, i in enumerate(args.indices if args.indices is not None else [row["index"] for row in plan]):
        name = f"s{i:02d}"
        path = args.source / name / "scene_spec.json"
        digest = manifest[name] if manifest is not None else hashlib.sha256(path.read_bytes()).hexdigest()
        for level in (args.levels if j % 2 == 0 else args.levels[::-1]):
            if (args.out / level / name).exists():
                parser.error(f"Output exists: {args.out / level / name}")
            cases.append((level, name, path, args.out, digest))
    if not cases or len({(c[0], c[1]) for c in cases}) != len(cases):
        parser.error("Expected unique, non-empty (level, scene) pairs")
    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(run, cases))
    if not all(results):
        raise SystemExit("Missing trial outputs. Check per-scene logs.")


if __name__ == "__main__":
    main()
