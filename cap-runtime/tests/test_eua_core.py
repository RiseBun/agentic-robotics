import json
import os
from pathlib import Path

import unittest

try:
    import pytest
    from agentic_cap.eua_v2.world_tools import EUAWorldToolbox
except ImportError as _exc:
    raise unittest.SkipTest(f"Optional EUA/pytest dependency not installed in protocol CI: {_exc}")


@pytest.fixture
def tb(tmp_path):
    return EUAWorldToolbox(tmp_path, memory_path=tmp_path / "memory.json", live_viser_sync_url=None)


def build(tb):
    assert tb.tool_add_asset("alphabet_soup", "can")["ok"]
    assert tb.tool_add_asset("plate", "plate")["ok"]
    tb.tool_define_task("can", "on", "plate", "put can on plate")


def test_reject_incomplete_and_stale(tb):
    build(tb)
    tb.last_physics_ok = True
    assert not tb.acceptance()["ok"]
    assert not tb.tool_save_skill_memory("x", "x", [])["ok"]
    tb.last_reachability.update({k: {"reachable": True} for k in ("can", "plate")})
    assert tb.acceptance()["ok"]
    tb.tool_move_object("plate", 0.08, 0)
    assert not tb.last_reachability and not tb.last_physics_ok
    tb.tool_remove_object("can")
    assert tb.world.task is None


def test_files_and_rollback(tb):
    tb.tool_add_asset("procedural_can", "item")
    original = Path(tb.asset_specs["item"].xml_path)
    data = original.read_bytes()
    tb.tool_checkpoint("original")
    tb.tool_add_asset("procedural_box", "item")
    assert original != Path(tb.asset_specs["item"].xml_path)
    tb.tool_add_asset("procedural_mug", "extra")
    tb.tool_rollback("original")
    assert list(tb.asset_specs) == ["item"]
    assert Path(tb.asset_specs["item"].xml_path) == original and original.read_bytes() == data
    assert not tb.acceptance()["ok"]


@pytest.mark.parametrize("direction,xy", [("left_of", [-.18,0]), ("right_of",[.18,0]),
                                           ("behind",[0,.18]), ("front_of",[0,-.18])])
def test_relative(tb, direction, xy):
    build(tb)
    assert tb.tool_place_relative("can", "plate", direction, .18)["resolved_world_surface_xyz"][:2] == xy
    revision = tb.revision
    before = tb.world.to_scene_factory_spec()
    assert not tb.tool_place_relative("can", "plate", direction, .02)["ok"]
    assert not tb.tool_place_relative("can", "plate", direction, .7)["ok"]
    assert not tb.execute_tool("move_object", dict(object_id="can", local_x=0, local_y=0, parent_id="missing"))["ok"]
    assert tb.revision == revision and before == tb.world.to_scene_factory_spec()


def test_shelf(tb):
    tb.tool_add_fixture("shelf","s",0,.1,yaw_deg=90,width=.5,depth=.5)
    for key in ("a","b"):
        tb.tool_add_asset("procedural_can",key,"s","level_1")
    assert tb.tool_place_relative("a","b","right_of",.10)["resolved_world_surface_xyz"][:2] == [.1,.1]
    assert not tb.tool_remove_object("s")["ok"]


@pytest.mark.skipif(not os.environ.get("EUA_L3_TRACE"), reason="requires archived L3 trace")
def test_l3_repair(tb):
    for row in json.loads(Path(os.environ["EUA_L3_TRACE"]).read_text())["trace"]:
        if row["tool"] in ("add_fixture", "add_asset", "define_task"):
            assert tb.execute_tool(row["tool"], row["args"])["ok"]
    before = tb.execute_tool("observe_world", {})
    assert before["preview_only"] and not tb.acceptance()["ok"]
    print("repair", tb.tool_repair_placement("dest_plate"))
    assert tb.tool_verify_physics()["ok"]
    for oid in ("blue_mug", "dest_plate"):
        print(tb.tool_check_reachability(oid))
    assert tb.acceptance()["ok"]
    assert not tb.execute_tool("observe_world", {})["preview_only"]


@pytest.mark.skipif(not os.environ.get("EUA_BLENDER_LOCAL"), reason="requires local Blender worker")
def test_blender_lid(tb):
    r = json.loads(Path("/root/eua-blender/outputs/matpool_ceramic_kettle/recipe.json").read_text())
    r.pop("segments", None)
    r["object_id"] = r.pop("name")
    result = tb.tool_compose_blender_asset(**r)
    print(result)
    assert result["ok"] and len(result["parts"]) == 2
    assert len(tb.asset_specs) == len(tb.world.objects) == 2
    assert tb.tool_verify_physics()["ok"]


@pytest.mark.parametrize("passes", [False, True])
def test_demo_gate(tmp_path, monkeypatch, passes):
    from agentic_cap.eua_v2.core import trial
    from agentic_cap.scene_factory import mimic_generator
    spec = tmp_path / "spec.json"
    spec.write_text('{"seed": 11}')
    monkeypatch.setattr(mimic_generator, "generate_episode",
                        lambda *a, **kw: {"success": passes, "arrays": {"ignore": 1}})
    monkeypatch.setattr(mimic_generator, "save_episodes_to_curated_h5",
                        lambda eps, path: path.write_bytes(b"ok"))
    result = trial(tmp_path, spec)
    assert result["demo_saved"] is passes
    assert (tmp_path / "demonstration.h5").exists() is passes
    assert "arrays" not in json.loads((tmp_path / "episode.json").read_text())
