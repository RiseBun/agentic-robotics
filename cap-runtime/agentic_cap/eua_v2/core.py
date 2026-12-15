"""Matpool EUA command line. Inputs are UTF-8 goals on stdin."""
import json
from pathlib import Path
import sys
from tempfile import mkdtemp

from .world_tools import EUAWorldToolbox
from .eua_agent_loop import run_eua_v2_loop


def replay(folder):
    tb = EUAWorldToolbox(folder, live_viser_sync_url=None)
    trace = json.loads(Path("research/eua2_l3_kitchen_eua2_trace.json").read_text())["trace"]
    history = []

    def call(name, **args):
        result = tb.execute_tool(name, args)
        result.pop("_image_b64", None)
        history.append({"tool": name, "args": args, "result": result})
        if not result["ok"]:
            raise RuntimeError(result)
        return result

    for row in trace:
        if row["tool"] in {"add_asset", "add_fixture", "define_task"}:
            call(row["tool"], **row["args"])
    call("observe_world")
    call("repair_placement", object_id="dest_plate")
    call("verify_physics")
    for name in ("blue_mug", "dest_plate"):
        call("check_reachability", object_id=name)
    call("observe_world")
    tb._compile_spec_file("final")
    report = {"acceptance": tb.acceptance(), "trace": history}
    (folder / "report.json").write_text(json.dumps(report, indent=2))
    return report


def trial(folder, spec):
    """Attempt one independent scripted demonstration. Never export failed episodes."""
    from ..scene_factory.mimic_generator import generate_episode, save_episodes_to_curated_h5
    result = {"source": "scripted_ik", "demo_saved": False}
    try:
        seed = json.loads(spec.read_text())["seed"]
        episode = generate_episode(spec, seed=seed, recovery_prob=0)
        result.update({k: v for k, v in episode.items() if k != "arrays"})
        if episode["success"]:
            pending = folder / "pending.h5"
            out = folder / "demonstration.h5"
            try:
                save_episodes_to_curated_h5([episode], pending)
                pending.replace(out)
            finally:
                pending.unlink(missing_ok=True)
            result.update(demo_saved=True, path=str(out))
    except Exception as exc:
        result.update(error=f"{type(exc).__name__}: {exc}")
    (folder / "episode.json").write_text(json.dumps(result, indent=2, default=str))
    return result


def main():
    if sys.argv[1:] == ["--check"]:
        import mujoco
        from OpenGL.GL import glGetString, GL_RENDERER
        from tempfile import TemporaryDirectory
        ctx = mujoco.GLContext(32, 32)
        ctx.make_current()
        print(glGetString(GL_RENDERER).decode())
        ctx.free()
        with TemporaryDirectory() as d:
            tb = EUAWorldToolbox(d, live_viser_sync_url=None)
            print(tb.engine.summary(), tb.catalog_errors)
        return
    root = Path("research/eua_core_runs")
    root.mkdir(parents=True, exist_ok=True)
    folder = Path(mkdtemp(dir=root.resolve(), prefix="scene_"))
    print(folder)
    if sys.argv[1:] == ["--replay"]:
        report = replay(folder)
    else:
        goal = sys.stdin.read().strip()
        if not goal:
            raise SystemExit("Provide a nonempty scene request on stdin")
        (folder / "request.txt").write_text(goal)
        report = run_eua_v2_loop(goal, folder, live_viser_sync_url=None,
                                 vllm_url="http://127.0.0.1:18934/v1/chat/completions")
    print(report["acceptance"])
    if not report["acceptance"]["ok"]:
        raise SystemExit(1)
    result = trial(folder, folder / "eua_v2_world_final_spec.json")
    print("Demonstration:", result)
    if not result["demo_saved"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
