#!/usr/bin/env python3
"""Agentic Robotics Studio 鈥?Lightweight Viser 3D + FastAPI Web Console for EUA <-> RUA.

Runs on Thor (0.0.0.0):
  - FastAPI Studio UI & REST API: http://<thor-ip>:8090
  - Viser Interactive 3D Viewport: http://<thor-ip>:8091

Capabilities:
  1. Live interactive 3D MuJoCo scene viewer (Panda arm, LIBERO meshes, procedural 3D fixtures/objects)
  2. Real MuJoCo RGB camera viewer (agentview + wrist) alongside Viser 3D
  3. Natural-language EUA scene creation/editing with Physics Critic self-repair loop
  4. One-click live RUA v3 execution (`Qwen 27B + SAM3 + cuRobo`, zero GT) & fast teacher verification
  5. One-click 5-factor Physical Counterfactual Attribution & PAIRED Regret Quadrant display
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import trimesh
import uvicorn
import viser
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from PIL import Image
from pydantic import BaseModel
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "cap-runtime"))

from agentic_cap.eua_engine import design_scene_with_critic_loop
from agentic_cap.eua_rua_coordinator import (
    run_counterfactual_attribution,
    run_mimic_teacher_on_contract,
    run_rua_on_contract,
)
from agentic_cap.eua_rua_protocol import EnvContract, classify_regret_quadrant
from agentic_cap.video2sim_env import make_video2sim_adapter

ASSETS_ROOT = REPO_ROOT / "third_party/libero-pro/libero/libero/assets"
STUDIO_WORK = REPO_ROOT / "research/agentic_studio_sessions"
STUDIO_WORK.mkdir(parents=True, exist_ok=True)


class StudioState:
    def __init__(self, viser_port: int = 8091):
        self.viser_port = viser_port
        self.viser = viser.ViserServer(host="0.0.0.0", port=viser_port)
        self.viser.scene.set_up_direction("+z")
        self.viser.scene.add_grid("/floor_grid", width=3.0, height=3.0, position=(0.0, 0.0, 0.0))
        self.lock = threading.Lock()
        self.busy: bool = False
        self.status_text: str = "IDLE"
        self.scene_counter: int = 0
        self.current_contract: dict[str, Any] | None = None
        self.current_spec: dict[str, Any] | None = None
        self.agentview_png: Path | None = None
        self.wrist_png: Path | None = None
        self.last_rua_outcome: dict[str, Any] | None = None
        self.last_teacher_outcome: dict[str, Any] | None = None
        self.last_counterfactual: dict[str, Any] | None = None
        self.regret_summary: dict[str, Any] | None = None
        self.logs: list[str] = []
        self._geom_handles: list[Any] = []

    def log(self, msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        self.logs.append(line)
        if len(self.logs) > 80:
            self.logs = self.logs[-80:]

    def sync_mujoco_to_viser(self, spec_path: str | Path, seed: int = 1) -> None:
        """Load scene_spec.json in MuJoCo, render real RGB cameras, and push all 3D geoms to Viser."""
        sp = Path(spec_path).resolve()
        spec = json.loads(sp.read_text(encoding="utf-8"))
        adapter = make_video2sim_adapter(sp, camera_width=480, camera_height=360)
        try:
            obs = adapter.reset("scene_factory:0", seed=seed)
            env = adapter._env.env
            sim = env.sim
            model = sim.model._model
            data = sim.data._data

            # Save real MuJoCo RGB observations
            ov_p = STUDIO_WORK / "live_agentview.png"
            wr_p = STUDIO_WORK / "live_wrist.png"
            Image.fromarray(obs.cameras["agentview"].rgb).save(ov_p)
            Image.fromarray(obs.cameras["robot0_eye_in_hand"].rgb).save(wr_p)
            self.agentview_png = ov_p
            self.wrist_png = wr_p
            self.current_spec = spec

            # Clear previous Viser geoms cleanly
            for h in self._geom_handles:
                try:
                    h.remove()
                except Exception:
                    pass
            self._geom_handles.clear()

            # Push every visible MuJoCo geom to Viser 3D scene
            for g in range(model.ngeom):
                gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom_{g}"
                # Skip invisible floor/walls/collision-only proxies when visual group exists
                if model.geom_group[g] == 0 and float(model.geom_rgba[g, 3]) < 0.05:
                    continue
                if "floor" in gname or "wall_" in gname and "proc_" not in gname and "kitchen_" not in gname and "drawer_" not in gname:
                    continue

                gtype = int(model.geom_type[g])
                gsize = model.geom_size[g]
                pos = tuple(float(v) for v in data.geom_xpos[g])
                rmat = data.geom_xmat[g].reshape(3, 3)
                q_xyzw = Rotation.from_matrix(rmat).as_quat()
                wxyz = (float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]))

                # Resolve color from material or geom_rgba
                mat_id = int(model.geom_matid[g])
                rgba = model.mat_rgba[mat_id] if mat_id >= 0 else model.geom_rgba[g]
                if float(rgba[3]) < 0.05:
                    continue
                rgb = tuple(int(np.clip(c * 255.0, 0, 255)) for c in rgba[:3])

                mesh = None
                if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
                    mesh = trimesh.creation.box(extents=(2.0 * gsize[0], 2.0 * gsize[1], 2.0 * gsize[2]))
                elif gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
                    mesh = trimesh.creation.icosphere(subdivisions=2, radius=float(gsize[0]))
                elif gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
                    mesh = trimesh.creation.cylinder(radius=float(gsize[0]), height=2.0 * float(gsize[1]), sections=16)
                elif gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
                    mesh = trimesh.creation.capsule(radius=float(gsize[0]), height=2.0 * float(gsize[1]), count=[8, 8])
                elif gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
                    mid = int(model.geom_dataid[g])
                    if mid >= 0:
                        v_adr = int(model.mesh_vertadr[mid])
                        v_num = int(model.mesh_vertnum[mid])
                        f_adr = int(model.mesh_faceadr[mid])
                        f_num = int(model.mesh_facenum[mid])
                        verts = model.mesh_vert[v_adr : v_adr + v_num].copy()
                        faces = model.mesh_face[f_adr : f_adr + f_num].copy()
                        if len(verts) > 0 and len(faces) > 0:
                            mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)

                if mesh is not None:
                    h = self.viser.scene.add_mesh_simple(
                        f"/mujoco/{g}_{gname}",
                        vertices=np.asarray(mesh.vertices, dtype=np.float32),
                        faces=np.asarray(mesh.faces, dtype=np.uint32),
                        color=rgb,
                        wxyz=wxyz,
                        position=pos,
                    )
                    self._geom_handles.append(h)

            self.log(f"Synced {len(self._geom_handles)} 3D geoms to Viser (:{self.viser_port}) + MuJoCo RGB views.")
        finally:
            adapter.close()


class DesignRequest(BaseModel):
    prompt: str
    dr_level: int = 3
    seed: int = 15


def build_app(state: StudioState) -> FastAPI:
    app = FastAPI(title="Agentic Robotics Studio (EUA <-> RUA)")

    @app.get("/", response_class=HTMLResponse)
    def index():
        return STUDIO_HTML.replace("__VISER_PORT__", str(state.viser_port))

    @app.get("/api/state")
    def get_state():
        return {
            "busy": state.busy,
            "status": state.status_text,
            "viser_port": state.viser_port,
            "geom_count": len(state._geom_handles),
            "contract": state.current_contract,
            "rua_outcome": state.last_rua_outcome,
            "teacher_outcome": state.last_teacher_outcome,
            "counterfactual": state.last_counterfactual,
            "regret": state.regret_summary,
            "logs": state.logs[-40:],
            "has_preview": state.agentview_png is not None and state.agentview_png.exists(),
        }

    @app.get("/api/preview/{cam}")
    def get_preview(cam: str):
        p = state.agentview_png if cam == "agentview" else state.wrist_png
        if not p or not p.exists():
            raise HTTPException(status_code=404, detail="No preview rendered yet")
        return FileResponse(p)

    @app.post("/api/eua/design")
    def api_eua_design(req: DesignRequest):
        if state.busy:
            raise HTTPException(status_code=409, detail=f"Studio busy: {state.status_text}")

        def _worker():
            state.busy = True
            state.status_text = "EUA DESIGNING (Qwen 27B + Physics Critic)"
            try:
                state.scene_counter += 1
                sid = f"studio_scene_{state.scene_counter:03d}"
                work = STUDIO_WORK / sid
                state.log(f"EUA received prompt (L{req.dr_level}, seed={req.seed}): {req.prompt[:90]}...")
                res = design_scene_with_critic_loop(
                    req.prompt,
                    libero_assets_root=ASSETS_ROOT,
                    work_dir=work,
                    scene_id=sid,
                    seed=req.seed,
                    dr_level=req.dr_level,
                    collection_mode="rua_live",
                    max_repairs=2,
                )
                c = res["contract"]
                state.current_contract = c.to_dict()
                state.last_rua_outcome = None
                state.last_teacher_outcome = None
                state.last_counterfactual = None
                state.regret_summary = None
                state.log(f"EUA PASS in {res['attempts']} attempt(s)! fixtures={c.fixtures} proc={c.procedural_assets}")
                state.sync_mujoco_to_viser(c.scene_spec_path, seed=c.seed)
                state.status_text = "IDLE (Scene Ready)"
            except Exception as exc:
                state.log(f"EUA ERROR: {exc}")
                state.status_text = f"ERROR: {str(exc)[:80]}"
            finally:
                state.busy = False

        threading.Thread(target=_worker, daemon=True).start()
        return {"started": True}

    @app.post("/api/run/teacher")
    def api_run_teacher():
        if state.busy:
            raise HTTPException(status_code=409, detail=f"Studio busy: {state.status_text}")
        if not state.current_contract:
            raise HTTPException(status_code=400, detail="No active scene contract")

        def _worker():
            state.busy = True
            state.status_text = "FAST TEACHER EXECUTING (Cartesian IK + Recovery)"
            try:
                c = EnvContract(**state.current_contract)
                state.log(f"Running Fast Teacher on {c.scene_id} (recovery_prob={c.recovery_prob})...")
                out = run_mimic_teacher_on_contract(c)
                state.last_teacher_outcome = out.to_dict()
                q, u = classify_regret_quadrant(1.0 if out.offline_success else 0.0, 0.0)
                state.regret_summary = {"quadrant": q.value, "regret_U": u, "actor": "mimic_teacher"}
                state.log(f"Fast Teacher done: success={out.offline_success} steps={out.steps} wall={out.wall_sec}s quadrant={q.value}")
                state.status_text = "IDLE (Teacher Complete)"
            except Exception as exc:
                state.log(f"Teacher ERROR: {exc}")
                state.status_text = f"ERROR: {str(exc)[:80]}"
            finally:
                state.busy = False

        threading.Thread(target=_worker, daemon=True).start()
        return {"started": True}

    @app.post("/api/run/rua")
    def api_run_rua():
        if state.busy:
            raise HTTPException(status_code=409, detail=f"Studio busy: {state.status_text}")
        if not state.current_contract:
            raise HTTPException(status_code=400, detail="No active scene contract")

        def _worker():
            state.busy = True
            state.status_text = "LIVE RUA v3 EXECUTING (Qwen 27B + SAM3 + cuRobo)"
            try:
                c = EnvContract(**state.current_contract)
                out_dir = STUDIO_WORK / f"{c.scene_id}_rua_{int(time.time())}"
                state.log(f"Launching live RUA v3 (zero GT) on {c.scene_id}...")
                out = run_rua_on_contract(c, repo_root=REPO_ROOT, out_dir=out_dir, max_decisions=12, record_dataset=True)
                state.last_rua_outcome = out.to_dict()
                q, u = classify_regret_quadrant(1.0 if out.offline_success else 0.0, 0.0)
                state.regret_summary = {"quadrant": q.value, "regret_U": u, "actor": "rua_v3"}
                state.log(
                    f"RUA v3 done: offline={out.offline_success} claimed={out.public_claimed_success} "
                    f"FCR={out.false_completion} decisions={out.decisions} wall={out.wall_sec}s"
                )
                state.status_text = "IDLE (RUA Complete)"
            except Exception as exc:
                state.log(f"RUA ERROR: {exc}")
                state.status_text = f"ERROR: {str(exc)[:80]}"
            finally:
                state.busy = False

        threading.Thread(target=_worker, daemon=True).start()
        return {"started": True}

    @app.post("/api/run/counterfactual")
    def api_run_counterfactual():
        if state.busy:
            raise HTTPException(status_code=409, detail=f"Studio busy: {state.status_text}")
        if not state.current_contract:
            raise HTTPException(status_code=400, detail="No active scene contract")

        def _worker():
            state.busy = True
            state.status_text = "RUNNING 5-FACTOR PHYSICAL COUNTERFACTUAL FORKS"
            try:
                c = EnvContract(**state.current_contract)
                cf_dir = STUDIO_WORK / f"{c.scene_id}_cf_{int(time.time())}"
                state.log(f"Forking 5 physical counterfactual worlds from {c.scene_id}...")
                rep = run_counterfactual_attribution(
                    c,
                    eval_fn=lambda fc: 1.0 if run_mimic_teacher_on_contract(fc).offline_success else 0.0,
                    out_dir=cf_dir,
                    baseline_sr=0.0,
                )
                state.last_counterfactual = rep.to_dict()
                state.log(
                    f"Counterfactual attribution complete: dominant={rep.dominant_causal_factor} "
                    f"(delta=+{rep.dominant_causal_delta:.2f})"
                )
                state.status_text = "IDLE (Counterfactual Done)"
            except Exception as exc:
                state.log(f"Counterfactual ERROR: {exc}")
                state.status_text = f"ERROR: {str(exc)[:80]}"
            finally:
                state.busy = False

        threading.Thread(target=_worker, daemon=True).start()
        return {"started": True}

    return app


STUDIO_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>Agentic Robotics Studio 鈥?EUA &lt;-&gt; RUA</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: #0f1117; color: #e6edf3; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; height: 100vh; display: flex; flex-direction: column; overflow: hidden; }
  header { height: 48px; background: #161b22; border-bottom: 1px solid #30363d; display: flex; align-items: center; justify-content: space-between; padding: 0 16px; }
  .brand { font-weight: 700; font-size: 15px; display: flex; align-items: center; gap: 10px; }
  .dot { width: 9px; height: 9px; border-radius: 50%; background: #3fb950; display: inline-block; }
  .badge { font-size: 12px; padding: 3px 10px; border-radius: 12px; background: #21262d; border: 1px solid #30363d; color: #8b949e; }
  .badge.busy { background: #3b2e00; color: #f0c000; border-color: #9e6a03; }
  .main { flex: 1; display: flex; overflow: hidden; }
  .left { flex: 1.65; display: flex; flex-direction: column; border-right: 1px solid #30363d; }
  .tabs { display: flex; background: #161b22; border-bottom: 1px solid #30363d; padding: 0 12px; gap: 6px; }
  .tab { padding: 8px 14px; font-size: 12px; cursor: pointer; color: #8b949e; border-bottom: 2px solid transparent; }
  .tab.active { color: #58a6ff; border-bottom-color: #58a6ff; font-weight: 600; }
  .viewport { flex: 1; position: relative; background: #090c10; }
  iframe { width: 100%; height: 100%; border: none; }
  .cams { display: none; height: 100%; padding: 12px; gap: 12px; grid-template-columns: 1fr 1fr; align-items: center; }
  .cam-card { background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 8px; text-align: center; }
  .cam-card img { width: 100%; border-radius: 4px; margin-top: 6px; }
  .statusbar { height: 34px; background: #161b22; border-top: 1px solid #30363d; display: flex; align-items: center; gap: 18px; padding: 0 14px; font-size: 12px; color: #8b949e; }
  .right { flex: 1; display: flex; flex-direction: column; padding: 14px; gap: 12px; overflow-y: auto; }
  .card { background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 12px; }
  .card h3 { font-size: 13px; color: #58a6ff; margin-bottom: 8px; display: flex; justify-content: space-between; }
  textarea { width: 100%; height: 84px; background: #0d1117; border: 1px solid #30363d; color: #e6edf3; border-radius: 6px; padding: 8px; font-size: 12px; resize: vertical; }
  .row { display: flex; gap: 8px; margin-top: 8px; align-items: center; flex-wrap: wrap; }
  select, input[type=number] { background: #0d1117; border: 1px solid #30363d; color: #e6edf3; border-radius: 6px; padding: 5px 8px; font-size: 12px; }
  button { background: #238636; color: #fff; border: none; border-radius: 6px; padding: 7px 12px; font-size: 12px; font-weight: 600; cursor: pointer; }
  button:hover { background: #2ea043; }
  button.sec { background: #1f6feb; }
  button.sec:hover { background: #388bfd; }
  button.warn { background: #9e6a03; }
  button.chip { background: #21262d; color: #c9d1d9; border: 1px solid #30363d; font-weight: 400; padding: 4px 8px; font-size: 11px; }
  button:disabled { opacity: 0.45; cursor: not-allowed; }
  .logbox { background: #0d1117; border: 1px solid #30363d; border-radius: 6px; padding: 8px; font-family: ui-monospace, monospace; font-size: 11px; height: 155px; overflow-y: auto; white-space: pre-wrap; color: #8b949e; }
  table { width: 100%; border-collapse: collapse; font-size: 11px; margin-top: 6px; }
  th, td { border-bottom: 1px solid #21262d; padding: 5px 6px; text-align: left; }
  th { color: #8b949e; }
  .ok { color: #3fb950; font-weight: 600; }
  .bad { color: #f85149; font-weight: 600; }
</style>
</head>
<body>
<header>
  <div class="brand"><span class="dot"></span> Agentic Robotics Studio <span style="color:#8b949e;font-weight:400;">| EUA 鈫?RUA on Thor</span></div>
  <div style="display:flex;gap:10px;align-items:center;">
    <a id="viserLink" href="#" target="_blank" style="color:#58a6ff;font-size:12px;text-decoration:none;">鈫?鐙珛鍏ㄥ睆鎵撳紑 Viser 3D</a>
    <span id="statusBadge" class="badge">IDLE</span>
  </div>
</header>
<div class="main">
  <div class="left">
    <div class="tabs">
      <div class="tab active" onclick="switchTab('viser', this)">馃寪 瀹炴椂 3D 浜や簰瑙嗙獥 (Viser)</div>
      <div class="tab" onclick="switchTab('cams', this)">馃摲 鐪熷疄 MuJoCo RGB 瑙傛祴 (AgentView + Wrist)</div>
    </div>
    <div class="viewport">
      <iframe id="viserFrame" src=""></iframe>
      <div id="camsPane" class="cams">
        <div class="cam-card"><div style="font-size:12px;color:#8b949e;">agentview (鍏ㄥ眬璁粌瑙嗚)</div><img id="imgOv" src=""/></div>
        <div class="cam-card"><div style="font-size:12px;color:#8b949e;">robot0_eye_in_hand (鑵曢儴瑙嗚)</div><img id="imgWr" src=""/></div>
      </div>
    </div>
    <div class="statusbar">
      <span id="sbScene">Scene: -</span>
      <span id="sbGeoms">3D Geoms: 0</span>
      <span id="sbFix">Fixtures: -</span>
      <span id="sbRegret">PAIRED: -</span>
    </div>
  </div>
  <div class="right">
    <div class="card">
      <h3>1. EUA 鑷劧璇█鍦烘櫙涓庣珛浣撶粨鏋勮璁?(鏈湴 Qwen 27B)</h3>
      <div class="row" style="margin-top:0;margin-bottom:6px;">
        <button class="chip" onclick="setPreset(0)">鍙屽眰鏈ㄦ灦+鎶藉眽鏌?榛戠</button>
        <button class="chip" onclick="setPreset(1)">绾㈤噾灞炵綈+榛勮壊鏈ㄦ墭鐩?/button>
        <button class="chip" onclick="setPreset(2)">闅滅闅旀澘+缁块櫠鐡锋澂</button>
      </div>
      <textarea id="promptInput">Design a non-flat 3D kitchen workspace: add a two-tier wooden shelf (create_shelf, name='kitchen_shelf') at world_xy=[0.24, 0.28], yaw_rad=0.0, and an articulated wooden drawer cabinet (create_drawer_cabinet, name='drawer_cab') at world_xy=[0.24, -0.28], yaw_rad=0.0. Use LIBERO 'akita_black_bowl' as target_id, 'plate' as destination_id with relation='on', plus a green ceramic mug.</textarea>
      <div class="row">
        <label style="font-size:12px;">DR Level:</label>
        <select id="drLevel">
          <option value="0">L0 鍥哄畾鍩哄噯</option>
          <option value="1">L1 绌洪棿甯冨眬</option>
          <option value="2">L2 瑙嗚鏉愯川</option>
          <option value="3">L3 鍑犱綍鍙樺舰</option>
          <option value="4" selected>L4 鐗╃悊+绾犲亸</option>
          <option value="5">L5 缁煎悎OOD</option>
        </select>
        <label style="font-size:12px;">Seed:</label>
        <input id="seedInput" type="number" value="15" min="1" max="999" style="width:64px;"/>
        <button id="btnEua" onclick="runEua()">鉁?EUA 鐢熸垚骞剁墿鐞嗛獙鏀?/button>
      </div>
    </div>

    <div class="card">
      <h3>2. 涓€閿Е鍙?RUA 鎵ц &amp; 鐗╃悊鍙嶄簨瀹炲綊鍥?/h3>
      <div class="row" style="margin-top:0;">
        <button id="btnRua" class="sec" onclick="postAction('/api/run/rua')">鈻?杩愯 RUA v3 (闆剁湡鍊?</button>
        <button id="btnTeacher" onclick="postAction('/api/run/teacher')">鈿?蹇€熸暀甯堟姄鍙?(~10s)</button>
        <button id="btnCf" class="warn" onclick="postAction('/api/run/counterfactual')">馃敩 5缁村弽浜嬪疄褰掑洜</button>
      </div>
      <div id="outcomeBox" style="margin-top:10px;font-size:12px;color:#c9d1d9;">灏氭湭鎵ц</div>
      <div id="cfBox" style="margin-top:8px;"></div>
    </div>

    <div class="card" style="flex:1;display:flex;flex-direction:column;">
      <h3>3. 瀹炴椂绯荤粺鏃ュ織 (EUA Physics Critic / RUA / Verifier)</h3>
      <div id="logBox" class="logbox">杩炴帴 Thor 涓?..</div>
    </div>
  </div>
</div>
<script>
const host = window.location.hostname || '127.0.0.1';
const viserUrl = `http://${host}:__VISER_PORT__`;
document.getElementById('viserFrame').src = viserUrl;
document.getElementById('viserLink').href = viserUrl;

const presets = [
  "Design a non-flat 3D kitchen workspace: add a two-tier wooden shelf (create_shelf, name='kitchen_shelf') at world_xy=[0.24, 0.28], yaw_rad=0.0, and an articulated wooden drawer cabinet (create_drawer_cabinet, name='drawer_cab') at world_xy=[0.24, -0.28], yaw_rad=0.0. Use LIBERO 'akita_black_bowl' as target_id, 'plate' as destination_id with relation='on', plus 'red_ramekin'.",
  "Create a red metal cylinder can (create_cylinder_can, name='red_tin_can', diameter 56mm, height 88mm) as target_id and a yellow wooden serving tray (create_tray, name='wood_tray', width 185mm, depth 155mm, rim_height 22mm) as destination_id with relation='on', plus a two-tier wooden shelf at [0.24, 0.28].",
  "Add a wooden tabletop divider wall (create_partition_wall, name='mid_wall', width 180mm, thickness 18mm, height 85mm) at world_xy=[0.24, 0.0], yaw_rad=0.0. Create a green ceramic mug (create_mug, name='green_mug', diameter 76mm, height 88mm) and use LIBERO 'alphabet_soup' as target_id and 'plate' as destination_id with relation='on'."
];
function setPreset(i){ document.getElementById('promptInput').value = presets[i]; }
function switchTab(t, el){
  document.querySelectorAll('.tab').forEach(x=>x.classList.remove('active'));
  el.classList.add('active');
  document.getElementById('viserFrame').style.display = t==='viser' ? 'block' : 'none';
  document.getElementById('camsPane').style.display = t==='cams' ? 'grid' : 'none';
  if(t==='cams') refreshCams();
}
function refreshCams(){
  const ts = Date.now();
  document.getElementById('imgOv').src = `/api/preview/agentview?t=${ts}`;
  document.getElementById('imgWr').src = `/api/preview/wrist?t=${ts}`;
}
async function runEua(){
  const body = {
    prompt: document.getElementById('promptInput').value,
    dr_level: parseInt(document.getElementById('drLevel').value),
    seed: parseInt(document.getElementById('seedInput').value)
  };
  await fetch('/api/eua/design', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(body)});
  poll();
}
async function postAction(url){
  await fetch(url, {method:'POST'});
  poll();
}
let lastGeom = -1;
async function poll(){
  try {
    const r = await fetch('/api/state');
    const s = await r.json();
    const badge = document.getElementById('statusBadge');
    badge.textContent = s.status;
    badge.className = 'badge' + (s.busy ? ' busy' : '');
    ['btnEua','btnRua','btnTeacher','btnCf'].forEach(id => document.getElementById(id).disabled = s.busy);
    document.getElementById('sbGeoms').textContent = `3D Geoms: ${s.geom_count}`;
    if(s.contract){
      document.getElementById('sbScene').textContent = `Scene: ${s.contract.scene_id} (L${s.contract.curriculum_level})`;
      document.getElementById('sbFix').textContent = `Fixtures: ${(s.contract.fixtures||[]).join(', ') || 'none'}`;
    }
    if(s.regret){
      document.getElementById('sbRegret').textContent = `PAIRED: ${s.regret.quadrant} (U=${s.regret.regret_U})`;
    }
    let outHtml = '';
    if(s.rua_outcome){
      const o = s.rua_outcome;
      outHtml += `<div><b>RUA v3:</b> <span class="${o.offline_success?'ok':'bad'}">${o.offline_success?'PASS':'FAIL'}</span> | claimed=${o.public_claimed_success} | FCR=${o.false_completion} | decisions=${o.decisions} | ${o.wall_sec}s</div>`;
    }
    if(s.teacher_outcome){
      const o = s.teacher_outcome;
      outHtml += `<div><b>Fast Teacher:</b> <span class="${o.offline_success?'ok':'bad'}">${o.offline_success?'PASS':'FAIL'}</span> | steps=${o.steps} | ${o.wall_sec}s</div>`;
    }
    document.getElementById('outcomeBox').innerHTML = outHtml || '<span style="color:#8b949e;">鐐瑰嚮涓婃柟鎸夐挳鍦ㄥ綋鍓?3D 鍦烘櫙涓婃墽琛?RUA 鎴栧弽浜嬪疄褰掑洜</span>';
    if(s.counterfactual){
      const cf = s.counterfactual;
      let rows = (cf.interventions||[]).map(x => `<tr><td>${x.factor}</td><td>${x.intervention}</td><td>${(x.fork_success_rate*100).toFixed(0)}%</td><td class="${x.causal_effect_delta>0?'ok':''}">+${(x.causal_effect_delta*100).toFixed(0)}%</td></tr>`).join('');
      document.getElementById('cfBox').innerHTML = `<div style="font-size:12px;"><b>涓诲鍥犳灉鍥犲瓙:</b> <span class="ok">${cf.dominant_causal_factor}</span></div><table><tr><th>骞查鍥犲瓙</th><th>鐗╃悊骞查</th><th>鍒嗗弶SR</th><th>螖P</th></tr>${rows}</table>`;
    } else {
      document.getElementById('cfBox').innerHTML = '';
    }
    const lb = document.getElementById('logBox');
    lb.textContent = (s.logs||[]).join('\n');
    lb.scrollTop = lb.scrollHeight;
    if(s.has_preview && s.geom_count !== lastGeom){ lastGeom = s.geom_count; refreshCams(); }
  } catch(e){}
}
setInterval(poll, 1800);
poll();
</script>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--viser-port", type=int, default=8091)
    ap.add_argument("--init-spec", type=Path, default=None, help="Optional initial scene_spec.json to load on startup")
    args = ap.parse_args()

    state = StudioState(viser_port=args.viser_port)
    # Auto-load our verified non-flat 3D kitchen scene on startup if present!
    default_spec = args.init_spec or (REPO_ROOT / "research/eua_rua_live_nonflat_20261214/eua/attempt_1/nonflat_kitchen_01_spec.json")
    if default_spec.exists():
        spec = json.loads(default_spec.read_text(encoding="utf-8"))
        state.current_contract = EnvContract(
            scene_id="nonflat_kitchen_01",
            scene_spec_path=str(default_spec.resolve()),
            task_language=spec.get("task_language", ""),
            seed=int(spec.get("seed", 15)),
            curriculum_level=4,
            targeted_hypothesis="Initial non-flat 3D kitchen workspace (2-tier shelf + articulated drawer cabinet)",
            collection_mode="rua_live",
            recovery_prob=0.45,
            physics_validated=True,
            fixtures=[f["id"] for f in spec.get("fixtures", [])],
            procedural_assets=[o["id"] for o in spec.get("objects", []) if o.get("source") == "procedural"],
        ).to_dict()
        state.sync_mujoco_to_viser(default_spec, seed=int(spec.get("seed", 15)))
        state.status_text = "IDLE (Non-Flat 3D Kitchen Loaded)"

    app = build_app(state)
    print(f"[Agentic Studio] Web UI: http://0.0.0.0:{args.port} | Viser 3D: http://0.0.0.0:{args.viser_port}", flush=True)
    uvicorn.run(app, host="0.0.0.0", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
