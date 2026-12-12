#!/usr/bin/env python3
"""Video2Sim Reconstruction Pipeline (P2+): Real Desktop Photo/Video -> Neural 3D + CoACD MuJoCo Scene.

Pipeline (zero privileged simulator info, runs in .venv on Thor):
  1. Keyframe extraction (sharpest frame via Laplacian variance if input is a video)
  2. VLM semantic scene parsing (local Qwen3.8-27B-FP8 on :8000) -> objects, roles, categories, goal
  3. Open-vocabulary instance segmentation (live SAM3 on :8114) -> masks, boxes, RGBA crops, interior RGB
  4. Monocular metric-scale depth & tabletop plane fitting (Depth-Anything-V2-Small on CUDA) -> 3D layout & table texture
  5. Neural Image-to-3D Mesh (StabilityAI TripoSR on CUDA) + Open3D decimation + Official CoACD multi-convex collision
     decomposition (with fast `--mesh-backend parametric` fallback and `--mesh-override` hook)
  6. Export parameterized scene_spec.json (ready for Video2SimTabletopEnv + RUA v3 + Agentic Data Curation)
"""
import argparse
import base64
import io
import json
import math
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

REPO_ROOT = Path(__file__).resolve().parents[2]
TRIPOSR_ROOT = REPO_ROOT / "third_party" / "TripoSR"
if TRIPOSR_ROOT.exists() and str(TRIPOSR_ROOT) not in sys.path:
    sys.path.insert(0, str(TRIPOSR_ROOT))

import cv2
import numpy as np
from PIL import Image, ImageDraw
import trimesh


def _encode_png_b64(img_rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(img_rgb).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_keyframe(input_path: Path, max_width: int = 960) -> tuple[np.ndarray, dict]:
    video_exts = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
    info = {"source": str(input_path), "is_video": False}
    if input_path.suffix.lower() in video_exts:
        info["is_video"] = True
        cap = cv2.VideoCapture(str(input_path))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        sample_ids = np.linspace(0, max(0, total - 1), min(24, max(1, total)), dtype=int).tolist() if total > 0 else list(range(24))
        best_frame, best_score, best_idx = None, -1.0, 0
        for idx in sample_ids:
            if total > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            if sharp > best_score:
                best_score, best_frame, best_idx = sharp, frame, int(idx)
        cap.release()
        if best_frame is None:
            raise RuntimeError(f"Failed to read any frames from video: {input_path}")
        rgb = cv2.cvtColor(best_frame, cv2.COLOR_BGR2RGB)
        info["selected_frame_idx"] = best_idx
        info["sharpness_var"] = round(best_score, 2)
    else:
        rgb = np.asarray(Image.open(input_path).convert("RGB"), dtype=np.uint8)
    h, w = rgb.shape[:2]
    if w > max_width:
        nh = int(round(h * (max_width / float(w))))
        rgb = np.asarray(Image.fromarray(rgb).resize((max_width, nh), Image.Resampling.LANCZOS), dtype=np.uint8)
    info["keyframe_size"] = [int(rgb.shape[1]), int(rgb.shape[0])]
    return rgb, info


def _detect_llm_model(base_url: str, explicit: str | None) -> str:
    if explicit:
        return explicit
    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/models", timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            if data.get("data"):
                return str(data["data"][0]["id"])
    except Exception:
        pass
    return "Qwen/Qwen3.8-27B-FP8"


def _extract_json_block(text: str) -> dict:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.S)
    if m:
        return json.loads(m.group(1))
    s = cleaned.find("{")
    e = cleaned.rfind("}")
    if s != -1 and e > s:
        return json.loads(cleaned[s:e + 1])
    raise ValueError(f"Could not parse JSON from VLM:\n{text[:600]}")


def _parse_scene_with_vlm(rgb: np.ndarray, llm_url: str, llm_model: str | None, user_task: str | None) -> dict:
    model = _detect_llm_model(llm_url, llm_model)
    b64 = _encode_png_b64(rgb)
    task_hint = f"User requested task: {user_task}" if user_task else "Propose one natural tabletop pick-and-place task using a graspable object and a container/plate visible on the table."
    sys_prompt = (
        "You are a Robotic Real-to-Sim Scene Parser. Inspect this tabletop photograph and list every distinct "
        "tabletop object (excluding the table itself and walls).\n"
        "For each object provide:\n"
        "- id: short snake_case identifier (e.g., red_mug, white_plate, blue_can)\n"
        "- sam3_prompt: short 2-3 word visual phrase for open-vocabulary segmentation (e.g., 'red mug', 'white plate', 'blue tin can')\n"
        "- category: one of ['mug', 'cup', 'bowl', 'plate', 'tray', 'can', 'bottle', 'box', 'cube', 'other']\n"
        "- role: one of ['target', 'destination', 'distractor']\n"
        "- hollow: true for mug/cup/bowl/plate/tray, false for solid objects\n"
        "- approx_diameter_m: realistic physical width/diameter in meters (e.g., mug=0.075, can=0.068, plate=0.20, bowl=0.12)\n"
        "- approx_height_m: realistic physical height in meters (e.g., mug=0.09, can=0.09, plate=0.022, bowl=0.06)\n"
        "- dominant_rgb: [r, g, b] in 0..255\n"
        "Also output `task_language` (concise English pick-and-place instruction naming the exact target and destination) "
        "and `goal`: {\"predicate\": \"on\" or \"inside\", \"target_id\": \"...\", \"destination_id\": \"...\"}.\n"
        "Return ONLY valid JSON."
    )
    body = json.dumps({
        "model": model,
        "temperature": 0.1,
        "max_tokens": 1500,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {"role": "system", "content": sys_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": task_hint},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            },
        ],
    }).encode("utf-8")
    req = urllib.request.Request(
        llm_url.rstrip("/") + "/chat/completions",
        data=body,
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    msg = res["choices"][0]["message"]
    content = msg.get("content") or msg.get("reasoning_content") or ""
    parsed = _extract_json_block(content)
    if user_task:
        parsed["task_language"] = user_task
    return parsed


def _decode_sam3_mask(item: dict, h: int, w: int) -> np.ndarray | None:
    if "mask_base64" in item and item["mask_base64"]:
        raw = base64.b64decode(item["mask_base64"])
        shape = item.get("shape")
        if isinstance(shape, (list, tuple)) and len(shape) == 2 and len(raw) == int(shape[0]) * int(shape[1]):
            m = np.frombuffer(raw, dtype=np.uint8).reshape((int(shape[0]), int(shape[1])))
            if m.shape != (h, w):
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
            return m > 0
        try:
            m = np.asarray(Image.open(io.BytesIO(raw)).convert("L"), dtype=np.uint8)
            if m.shape != (h, w):
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
            return m > 127
        except Exception:
            if len(raw) == h * w:
                return np.frombuffer(raw, dtype=np.uint8).reshape((h, w)) > 0
            return None
    if "mask" in item and item["mask"] is not None:
        m = np.asarray(item["mask"], dtype=np.uint8)
        if m.shape != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        return m > 0
    return None


def _segment_sam3(rgb: np.ndarray, prompt: str, sam3_url: str) -> tuple[np.ndarray | None, list[float] | None, float]:
    h, w = rgb.shape[:2]
    b64 = _encode_png_b64(rgb)
    body = json.dumps({"image_base64": b64, "text_prompt": prompt}).encode("utf-8")
    req = urllib.request.Request(
        sam3_url.rstrip("/") + "/segment",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    items = data.get("results") or data.get("segmentations") or data.get("detections") or []
    best_mask, best_box, best_score = None, None, -1.0
    for it in items:
        score = float(it.get("score", it.get("confidence", 0.0)))
        mask = _decode_sam3_mask(it, h, w)
        if mask is None or int(mask.sum()) < 80:
            continue
        if score > best_score:
            ys, xs = np.where(mask)
            box = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
            best_mask, best_box, best_score = mask, box, score
    return best_mask, best_box, best_score


def _estimate_depth_v2(rgb: np.ndarray) -> np.ndarray:
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    model_id = "depth-anything/Depth-Anything-V2-Small-hf"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    proc = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForDepthEstimation.from_pretrained(model_id).to(device).eval()
    pil = Image.fromarray(rgb)
    inp = proc(images=pil, return_tensors="pt").to(device)
    with torch.no_grad():
        pred = model(**inp).predicted_depth
    depth = torch.nn.functional.interpolate(
        pred.unsqueeze(1), size=rgb.shape[:2], mode="bicubic", align_corners=False
    ).squeeze().cpu().numpy().astype(np.float32)
    d_min, d_max = float(np.percentile(depth, 2)), float(np.percentile(depth, 98))
    return np.clip((depth - d_min) / max(1e-5, d_max - d_min), 0.0, 1.0)


def _extract_table_texture(rgb: np.ndarray, union_mask: np.ndarray, out_png: Path) -> list[int]:
    h, w = rgb.shape[:2]
    kernel = np.ones((25, 25), np.uint8)
    dil = cv2.dilate(union_mask.astype(np.uint8), kernel, iterations=1) > 0
    table_mask = np.zeros((h, w), dtype=bool)
    table_mask[int(h * 0.40): int(h * 0.92), int(w * 0.08): int(w * 0.92)] = True
    table_mask &= ~dil

    patch_sz = min(160, h // 4, w // 4)
    best_patch, best_cov = None, -1.0
    for y in range(int(h * 0.42), h - patch_sz - 10, max(16, patch_sz // 2)):
        for x in range(int(w * 0.10), w - patch_sz - 10, max(16, patch_sz // 2)):
            cov = float(table_mask[y: y + patch_sz, x: x + patch_sz].mean())
            if cov > best_cov:
                best_cov = cov
                best_patch = rgb[y: y + patch_sz, x: x + patch_sz]
    if best_patch is not None and best_cov > 0.85:
        tile = np.asarray(Image.fromarray(best_patch).resize((256, 256), Image.Resampling.BILINEAR), dtype=np.uint8)
        dom_rgb = [int(x) for x in np.median(best_patch.reshape(-1, 3), axis=0)]
    else:
        pts = rgb[table_mask] if int(table_mask.sum()) > 100 else rgb[int(h * 0.6):].reshape(-1, 3)
        dom_rgb = [int(x) for x in np.median(pts, axis=0)]
        tile = np.full((256, 256, 3), dom_rgb, dtype=np.uint8)
    Image.fromarray(tile).save(out_png)
    return dom_rgb


def _dominant_rgb(rgb: np.ndarray, mask: np.ndarray) -> list[int]:
    eroded = cv2.erode(mask.astype(np.uint8), np.ones((9, 9), np.uint8), iterations=1) > 0
    pts = rgb[eroded] if int(eroded.sum()) > 50 else rgb[mask]
    dom = np.median(pts, axis=0).astype(np.uint8)
    return [int(dom[0]), int(dom[1]), int(dom[2])]


def _prepare_triposr_input(rgb: np.ndarray, mask: np.ndarray, out_png: Path, fg_ratio: float = 0.85, size: int = 512) -> Image.Image:
    """Composite SAM3-masked real foreground onto 50% neutral grey square canvas (exact TripoSR format)."""
    ys, xs = np.where(mask)
    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    crop_rgb = rgb[y1: y2 + 1, x1: x2 + 1].astype(np.float32) / 255.0
    crop_a = mask[y1: y2 + 1, x1: x2 + 1].astype(np.float32)[..., None]
    # Feather mask edges slightly (1px) for cleaner TripoSR silhouettes
    crop_a = cv2.GaussianBlur(crop_a, (3, 3), 0)[..., None]
    comp = crop_rgb * crop_a + 0.5 * (1.0 - crop_a)
    comp_u8 = np.clip(comp * 255.0, 0, 255).astype(np.uint8)

    ch, cw = comp_u8.shape[:2]
    max_dim = max(ch, cw)
    target_fg = int(round(size * fg_ratio))
    scale = target_fg / float(max_dim)
    nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
    resized = np.asarray(Image.fromarray(comp_u8).resize((nw, nh), Image.Resampling.LANCZOS), dtype=np.uint8)

    canvas = np.full((size, size, 3), 127, dtype=np.uint8)
    ox = (size - nw) // 2
    oy = (size - nh) // 2
    canvas[oy: oy + nh, ox: ox + nw] = resized
    pil = Image.fromarray(canvas)
    pil.save(out_png)
    return pil


def _load_triposr_model():
    import torch
    from tsr.system import TSR

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    model = TSR.from_pretrained("stabilityai/TripoSR", config_name="config.yaml", weight_name="model.ckpt")
    model.renderer.set_chunk_size(8192)
    model.to(device)
    print(f"  TripoSR loaded on {device} in {time.time()-t0:.1f}s", flush=True)
    return model, device


def _bake_vertex_color_uv_obj(mesh: trimesh.Trimesh, obj_path: Path, tex_path: Path, dom_rgb: list[int], tex_size: int = 256):
    """Project TripoSR neural vertex colors into cylindrical UV texture + export UV-mapped .obj for MuJoCo."""
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if mesh.visual is not None and hasattr(mesh.visual, "vertex_colors") and mesh.visual.vertex_colors is not None and len(mesh.visual.vertex_colors) == len(verts):
        vcols = np.asarray(mesh.visual.vertex_colors[:, :3], dtype=np.uint8)
    else:
        vcols = np.tile(np.asarray(dom_rgb, dtype=np.uint8), (len(verts), 1))

    # Cylindrical UV: u = atan2(y, x)/(2pi)+0.5, v = normalized z in [0, 1]
    u = (np.arctan2(verts[:, 1], verts[:, 0]) / (2.0 * math.pi) + 0.5) % 1.0
    z_min, z_max = float(verts[:, 2].min()), float(verts[:, 2].max())
    v = np.clip((verts[:, 2] - z_min) / max(1e-5, z_max - z_min), 0.0, 1.0)

    # Splat vertex colors onto 256x256 texture + fill gaps smoothly
    acc = np.zeros((tex_size, tex_size, 3), dtype=np.float64)
    cnt = np.zeros((tex_size, tex_size), dtype=np.float64)
    px = np.clip((u * (tex_size - 1)).astype(np.int32), 0, tex_size - 1)
    py = np.clip(((1.0 - v) * (tex_size - 1)).astype(np.int32), 0, tex_size - 1)
    np.add.at(acc, (py, px), vcols.astype(np.float64))
    np.add.at(cnt, (py, px), 1.0)

    valid = cnt > 0
    tex = np.zeros((tex_size, tex_size, 3), dtype=np.uint8)
    tex[valid] = np.clip(acc[valid] / cnt[valid, None], 0, 255).astype(np.uint8)
    if not np.all(valid):
        inpaint_mask = (~valid).astype(np.uint8) * 255
        # Initialize empty pixels with median vertex color before inpainting for clean borders
        tex[~valid] = np.asarray(dom_rgb, dtype=np.uint8)
        tex = cv2.inpaint(tex, inpaint_mask, 5, cv2.INPAINT_TELEA)
    tex = cv2.GaussianBlur(tex, (3, 3), 0)
    Image.fromarray(tex).save(tex_path)

    # Write clean OBJ with v, vt, f v/vt
    lines = ["# Video2Sim TripoSR neural 3D mesh (UV-baked)"]
    for x, y, z in verts:
        lines.append(f"v {x:.5f} {y:.5f} {z:.5f}")
    for uu, vv in zip(u, v):
        lines.append(f"vt {uu:.5f} {vv:.5f}")
    for a, b, c in faces:
        lines.append(f"f {a+1}/{a+1} {b+1}/{b+1} {c+1}/{c+1}")
    obj_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _decimate_mesh_open3d(mesh: trimesh.Trimesh, target_faces: int = 5000) -> trimesh.Trimesh:
    import open3d as o3d

    o3m = o3d.geometry.TriangleMesh()
    o3m.vertices = o3d.utility.Vector3dVector(np.asarray(mesh.vertices, dtype=np.float64))
    o3m.triangles = o3d.utility.Vector3iVector(np.asarray(mesh.faces, dtype=np.int32))
    has_vc = mesh.visual is not None and hasattr(mesh.visual, "vertex_colors") and mesh.visual.vertex_colors is not None and len(mesh.visual.vertex_colors) == len(mesh.vertices)
    if has_vc:
        o3m.vertex_colors = o3d.utility.Vector3dVector(np.asarray(mesh.visual.vertex_colors[:, :3], dtype=np.float64) / 255.0)
    if len(mesh.faces) > target_faces:
        o3m = o3m.simplify_quadric_decimation(target_number_of_triangles=int(target_faces))
    verts = np.asarray(o3m.vertices, dtype=np.float64)
    faces = np.asarray(o3m.triangles, dtype=np.int64)
    vcols = None
    if len(o3m.vertex_colors) == len(verts):
        vcols = np.clip(np.asarray(o3m.vertex_colors) * 255.0, 0, 255).astype(np.uint8)
        vcols = np.concatenate([vcols, np.full((len(verts), 1), 255, dtype=np.uint8)], axis=1)
    return trimesh.Trimesh(vertices=verts, faces=faces, vertex_colors=vcols, process=False)


def _rotation_from_vec_to_z(vec: np.ndarray) -> np.ndarray:
    """Rodrigues 3x3 rotation matrix aligning unit vector `vec` to +Z [0, 0, 1]."""
    v = np.asarray(vec, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n < 1e-8:
        return np.eye(3, dtype=np.float64)
    v = v / n
    if v[2] < 0:
        v = -v
    z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    c = float(np.dot(v, z))
    if c > 0.99999:
        return np.eye(3, dtype=np.float64)
    axis = np.cross(v, z)
    s = float(np.linalg.norm(axis))
    if s < 1e-8:
        return np.eye(3, dtype=np.float64)
    axis = axis / s
    K = np.array([
        [0.0, -axis[2], axis[1]],
        [axis[2], 0.0, -axis[0]],
        [-axis[1], axis[0], 0.0],
    ], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + s * K + (1.0 - c) * (K @ K)


def _rectify_triposr_upright(mesh: trimesh.Trimesh, category: str, scene_pitch_rad: float | None = None) -> tuple[trimesh.Trimesh, float | None]:
    """Remove elevated smartphone camera pitch from TripoSR mesh so objects sit dead-flat upright in MuJoCo."""
    verts = np.asarray(mesh.vertices, dtype=np.float64).copy()
    vc = verts - verts.mean(axis=0, keepdims=True)
    _, svals, vt = np.linalg.svd(vc, full_matrices=False)
    # vt rows are principal axes ordered by descending variance (vt[0] longest, vt[2] thinnest)
    cat = category.lower()
    inferred_pitch = scene_pitch_rad

    if cat in ("plate", "tray", "bowl"):
        # Smallest variance eigenvector is the true upright normal of a dish/bowl
        normal = vt[2].copy()
        if normal[2] < 0:
            normal = -normal
        R = _rotation_from_vec_to_z(normal)
        verts = (R @ vc.T).T
        inferred_pitch = float(math.atan2(normal[0], max(1e-4, normal[2])))
    else:
        # For tall objects (mug, can, bottle, box): first undo camera elevation pitch around Y if known,
        # else align the principal axis with largest |Z| alignment (or longest axis for tall cylinders) to +Z.
        if scene_pitch_rad is not None and abs(scene_pitch_rad) > 0.05:
            ca, sa = math.cos(-scene_pitch_rad), math.sin(-scene_pitch_rad)
            Ry = np.array([[ca, 0.0, sa], [0.0, 1.0, 0.0], [-sa, 0.0, ca]], dtype=np.float64)
            verts = (Ry @ vc.T).T
            vc2 = verts - verts.mean(axis=0, keepdims=True)
            _, s2, vt2 = np.linalg.svd(vc2, full_matrices=False)
            # Fine-align near-vertical axis if elongated
            if s2[0] > 1.12 * s2[1] and abs(vt2[0][2]) > 0.65:
                R_fine = _rotation_from_vec_to_z(vt2[0])
                verts = (R_fine @ vc2.T).T
        else:
            # Pick eigenvector most aligned with +Z (preferring longest axis if tall)
            best_axis = vt[0] if (svals[0] > 1.12 * svals[1] and abs(vt[0][2]) > 0.50) else max(vt, key=lambda a: abs(a[2]))
            R = _rotation_from_vec_to_z(best_axis)
            verts = (R @ vc.T).T

    return trimesh.Trimesh(
        vertices=verts,
        faces=np.asarray(mesh.faces, dtype=np.int64),
        vertex_colors=mesh.visual.vertex_colors if hasattr(mesh.visual, "vertex_colors") else None,
        process=False,
    ), inferred_pitch


def _normalize_neural_mesh(mesh: trimesh.Trimesh, diameter_m: float, height_m: float) -> trimesh.Trimesh:
    """Center, scale to physical (diameter_m, height_m), and flatten bottom 5% for rock-solid MuJoCo stability."""
    verts = np.asarray(mesh.vertices, dtype=np.float64).copy()
    x_mid = 0.5 * (verts[:, 0].min() + verts[:, 0].max())
    y_mid = 0.5 * (verts[:, 1].min() + verts[:, 1].max())
    z_min, z_max = float(verts[:, 2].min()), float(verts[:, 2].max())
    verts[:, 0] -= x_mid
    verts[:, 1] -= y_mid
    verts[:, 2] -= 0.5 * (z_min + z_max)

    span_xy = max(1e-4, float(max(verts[:, 0].max() - verts[:, 0].min(), verts[:, 1].max() - verts[:, 1].min())))
    span_z = max(1e-4, float(verts[:, 2].max() - verts[:, 2].min()))
    s_xy = diameter_m / span_xy
    s_z = height_m / span_z
    verts[:, 0] *= s_xy
    verts[:, 1] *= s_xy
    verts[:, 2] *= s_z

    # Flatten bottom 6% onto z = -h/2 so neural mesh stands rock-solid upright without tipping!
    z_lo = float(verts[:, 2].min())
    z_cut = z_lo + 0.06 * height_m
    verts[verts[:, 2] < z_cut, 2] = -0.5 * height_m
    z_shift = -0.5 * height_m - float(verts[:, 2].min())
    verts[:, 2] += z_shift
    return trimesh.Trimesh(
        vertices=verts,
        faces=np.asarray(mesh.faces, dtype=np.int64),
        vertex_colors=mesh.visual.vertex_colors if hasattr(mesh.visual, "vertex_colors") else None,
        process=False,
    )


def _run_coacd_decomposition(mesh: trimesh.Trimesh, obj_dir: Path, obj_id: str, max_hulls: int = 8) -> list[tuple[str, Path]]:
    import coacd

    t0 = time.time()
    cm = coacd.Mesh(np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int32))
    parts = coacd.run_coacd(cm, threshold=0.06, max_convex_hull=max_hulls, preprocess_resolution=40, mcts_iterations=100)
    hull_entries = []
    for idx, (vs, fs) in enumerate(parts):
        if len(vs) < 4 or len(fs) < 4:
            continue
        col_path = obj_dir / f"col_{idx}.obj"
        trimesh.Trimesh(vertices=vs, faces=fs, process=False).export(col_path)
        hull_entries.append((f"{obj_id}_col_{idx}", col_path))
    print(f"    CoACD decomposed {obj_id} -> {len(hull_entries)} convex hulls in {time.time()-t0:.2f}s", flush=True)
    return hull_entries


def _build_triposr_asset(
    triposr_model,
    device: str,
    obj_dir: Path,
    obj_id: str,
    category: str,
    diameter_m: float,
    height_m: float,
    mask: np.ndarray,
    rgb: np.ndarray,
    resolution: int = 160,
    scene_pitch_rad: float | None = None,
) -> tuple[dict, float | None]:
    import torch

    obj_dir.mkdir(parents=True, exist_ok=True)
    dom_rgb = _dominant_rgb(rgb, mask)
    inp_pil = _prepare_triposr_input(rgb, mask, obj_dir / "triposr_input.png")

    t0 = time.time()
    with torch.no_grad():
        scene_codes = triposr_model([inp_pil], device=device)
    raw_mesh = triposr_model.extract_mesh(scene_codes, has_vertex_color=True, resolution=resolution)[0]
    t_gen = time.time() - t0

    dec_mesh = _decimate_mesh_open3d(raw_mesh, target_faces=5000)
    rect_mesh, new_pitch = _rectify_triposr_upright(dec_mesh, category=category, scene_pitch_rad=scene_pitch_rad)
    norm_mesh = _normalize_neural_mesh(rect_mesh, diameter_m=diameter_m, height_m=height_m)

    obj_path = obj_dir / "visual.obj"
    tex_path = obj_dir / "texture.png"
    _bake_vertex_color_uv_obj(norm_mesh, obj_path, tex_path, dom_rgb)
    pitch_deg = round(math.degrees(new_pitch), 1) if new_pitch is not None else None
    print(f"    TripoSR {obj_id}: raw={len(raw_mesh.faces)}f -> dec={len(norm_mesh.faces)}f in {t_gen:.2f}s (pitch={pitch_deg}deg)", flush=True)

    # Run official CoACD convex decomposition for physics collision
    cat = category.lower()
    h_half = height_m * 0.5
    r_out = diameter_m * 0.5
    hull_entries = _run_coacd_decomposition(norm_mesh, obj_dir, obj_id, max_hulls=8)

    mesh_asset_lines = [f'<mesh file="visual.obj" name="{obj_id}_vis" scale="1 1 1" />']
    col_geom_lines = []
    # For shallow plates/trays, CoACD sometimes seals thin rims into a domed hull; add flat stable bottom collider if needed
    if cat in ("plate", "tray"):
        base_h = max(0.004, height_m * 0.35)
        col_geom_lines.append(
            f'<geom type="cylinder" pos="0 0 {-h_half + base_h * 0.5:.5f}" size="{r_out * 0.80:.5f} {base_h * 0.5:.5f}" '
            f'group="0" friction="1.0 0.3 0.1" density="300" rgba="0 0 0 0" />'
        )
        n_seg = 10
        seg_w = (2.0 * math.pi * r_out * 0.90) / n_seg * 0.52
        for k in range(n_seg):
            ang = 2.0 * math.pi * k / n_seg
            px, py = r_out * 0.90 * math.cos(ang), r_out * 0.90 * math.sin(ang)
            qw, qz = math.cos(ang * 0.5), math.sin(ang * 0.5)
            col_geom_lines.append(
                f'<geom type="box" pos="{px:.5f} {py:.5f} 0" quat="{qw:.5f} 0 0 {qz:.5f}" '
                f'size="0.005 {seg_w:.5f} {h_half * 0.85:.5f}" group="0" friction="1.0 0.3 0.1" density="200" rgba="0 0 0 0" />'
            )
    else:
        for mesh_name, col_path in hull_entries:
            mesh_asset_lines.append(f'<mesh file="{col_path.name}" name="{mesh_name}" scale="1 1 1" />')
            col_geom_lines.append(
                f'<geom type="mesh" mesh="{mesh_name}" group="0" friction="1.4 0.3 0.1" density="140" '
                f'solimp="0.998 0.998 0.001" solref="0.002 1" rgba="0 0 0 0" />'
            )

    meshes_xml = "\n    ".join(mesh_asset_lines)
    cols_xml = "\n        ".join(col_geom_lines)
    xml_text = f"""<mujoco model="{obj_id}">
  <asset>
    <texture file="texture.png" name="tex-{obj_id}" type="2d" />
    <material name="mat-{obj_id}" reflectance="0.12" shininess="0.25" texrepeat="1 1" texture="tex-{obj_id}" texuniform="false" rgba="1 1 1 1" />
    {meshes_xml}
  </asset>
  <worldbody>
    <body>
      <body name="object">
        <geom type="mesh" mesh="{obj_id}_vis" conaffinity="0" contype="0" group="1" material="mat-{obj_id}" rgba="1 1 1 1" />
        {cols_xml}
      </body>
      <site rgba="0 0 0 0" size="0.005" pos="0 0 {-h_half:.5f}" name="bottom_site" />
      <site rgba="0 0 0 0" size="0.005" pos="0 0 {h_half:.5f}" name="top_site" />
      <site rgba="0 0 0 0" size="0.005" pos="{r_out:.5f} 0 0" name="horizontal_radius_site" />
    </body>
  </worldbody>
</mujoco>
"""
    xml_path = obj_dir / "model.xml"
    xml_path.write_text(xml_text, encoding="utf-8")
    return {
        "mesh_backend": "triposr+coacd",
        "coacd_convex_hulls": len(hull_entries),
        "visual_faces": int(len(norm_mesh.faces)),
        "xml_path": str(xml_path.resolve()),
        "obj_path": str(obj_path.resolve()),
        "texture_path": str(tex_path.resolve()),
        "dominant_rgb": dom_rgb,
    }, new_pitch


def _make_parametric_texture(rgb: np.ndarray, mask: np.ndarray, out_png: Path) -> list[int]:
    ys, xs = np.where(mask)
    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    eroded = cv2.erode(mask.astype(np.uint8), np.ones((11, 11), np.uint8), iterations=1) > 0
    pts = rgb[eroded] if int(eroded.sum()) > 50 else rgb[mask]
    dom = np.median(pts, axis=0).astype(np.uint8)
    bw = max(4, x2 - x1 + 1)
    cx1 = x1 + int(bw * 0.25)
    cx2 = max(cx1 + 2, x2 - int(bw * 0.25))
    crop = rgb[y1: y2 + 1, cx1: cx2 + 1].copy()
    sub_m = eroded[y1: y2 + 1, cx1: cx2 + 1]
    crop[~sub_m] = dom
    mirrored = np.concatenate([crop, crop[:, ::-1, :]], axis=1)
    tex = np.asarray(Image.fromarray(mirrored).resize((256, 256), Image.Resampling.BILINEAR), dtype=np.uint8)
    tex = cv2.GaussianBlur(tex, (9, 9), 0)
    tex = np.clip(0.55 * tex.astype(np.float32) + 0.45 * dom.astype(np.float32), 0, 255).astype(np.uint8)
    Image.fromarray(tex).save(out_png)
    return [int(dom[0]), int(dom[1]), int(dom[2])]


def _build_parametric_asset(
    obj_dir: Path,
    obj_id: str,
    category: str,
    diameter_m: float,
    height_m: float,
    mask: np.ndarray,
    rgb: np.ndarray,
    mesh_override: str | None = None,
) -> dict:
    obj_dir.mkdir(parents=True, exist_ok=True)
    tex_path = obj_dir / "texture.png"
    dom_rgb = _make_parametric_texture(rgb, mask, tex_path)
    obj_path = obj_dir / "visual.obj"
    r_out = diameter_m * 0.5
    h_half = height_m * 0.5
    cat = category.lower()

    if mesh_override and Path(mesh_override).exists():
        m = trimesh.load(mesh_override, force="mesh")
        m = _normalize_neural_mesh(m, diameter_m=diameter_m, height_m=height_m)
        _bake_vertex_color_uv_obj(m, obj_path, tex_path, dom_rgb)
    else:
        cyl = trimesh.creation.cylinder(radius=r_out, height=height_m, sections=32)
        _bake_vertex_color_uv_obj(cyl, obj_path, tex_path, dom_rgb)

    col_xml = (
        f'<geom type="cylinder" pos="0 0 0" size="{r_out:.5f} {h_half:.5f}" '
        f'group="0" friction="1.3 0.3 0.1" density="160" rgba="0 0 0 0" />'
    )
    xml_text = f"""<mujoco model="{obj_id}">
  <asset>
    <texture file="texture.png" name="tex-{obj_id}" type="2d" />
    <material name="mat-{obj_id}" reflectance="0.12" shininess="0.25" texrepeat="1 1" texture="tex-{obj_id}" texuniform="false" rgba="1 1 1 1" />
    <mesh file="visual.obj" name="{obj_id}_vis" scale="1 1 1" />
  </asset>
  <worldbody>
    <body>
      <body name="object">
        <geom type="mesh" mesh="{obj_id}_vis" conaffinity="0" contype="0" group="1" material="mat-{obj_id}" rgba="1 1 1 1" />
        {col_xml}
      </body>
      <site rgba="0 0 0 0" size="0.005" pos="0 0 {-h_half:.5f}" name="bottom_site" />
      <site rgba="0 0 0 0" size="0.005" pos="0 0 {h_half:.5f}" name="top_site" />
      <site rgba="0 0 0 0" size="0.005" pos="{r_out:.5f} 0 0" name="horizontal_radius_site" />
    </body>
  </worldbody>
</mujoco>
"""
    xml_path = obj_dir / "model.xml"
    xml_path.write_text(xml_text, encoding="utf-8")
    return {
        "mesh_backend": "override" if mesh_override else "parametric",
        "xml_path": str(xml_path.resolve()),
        "obj_path": str(obj_path.resolve()),
        "texture_path": str(tex_path.resolve()),
        "dominant_rgb": dom_rgb,
    }


def _map_layout_to_workspace(objects_meta: list[dict], img_w: int, img_h: int) -> None:
    u_vals = np.array([o["u_contact"] / float(img_w) for o in objects_meta], dtype=np.float64)
    d_vals = np.array([o["table_disparity"] for o in objects_meta], dtype=np.float64)
    u_min, u_max = float(u_vals.min()), float(u_vals.max())
    d_min, d_max = float(d_vals.min()), float(d_vals.max())

    for o in objects_meta:
        u_norm = (o["u_contact"] / float(img_w) - u_min) / max(0.15, u_max - u_min) if len(objects_meta) > 1 else 0.5
        d_norm = (o["table_disparity"] - d_min) / max(0.08, d_max - d_min) if len(objects_meta) > 1 else 0.5
        y_w = -0.15 + 0.30 * float(np.clip(u_norm, 0.0, 1.0))
        x_w = -0.10 + 0.18 * float(np.clip(d_norm, 0.0, 1.0))
        o["world_xy"] = [round(x_w, 4), round(y_w, 4)]

    for _ in range(30):
        moved = False
        for i in range(len(objects_meta)):
            for j in range(i + 1, len(objects_meta)):
                p1 = np.array(objects_meta[i]["world_xy"], dtype=np.float64)
                p2 = np.array(objects_meta[j]["world_xy"], dtype=np.float64)
                min_sep = 0.5 * (objects_meta[i]["diameter_m"] + objects_meta[j]["diameter_m"]) + 0.045
                diff = p2 - p1
                dist = float(np.linalg.norm(diff))
                if dist < min_sep:
                    vec = diff / max(1e-4, dist) if dist > 1e-4 else np.array([0.0, 1.0])
                    push = 0.5 * (min_sep - dist + 0.005) * vec
                    p1 = np.clip(p1 - push, [-0.14, -0.20], [0.12, 0.20])
                    p2 = np.clip(p2 + push, [-0.14, -0.20], [0.12, 0.20])
                    objects_meta[i]["world_xy"] = [round(float(p1[0]), 4), round(float(p1[1]), 4)]
                    objects_meta[j]["world_xy"] = [round(float(p2[0]), 4), round(float(p2[1]), 4)]
                    moved = True
        if not moved:
            break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Path to real desktop photo (.jpg/.png) or video (.mp4/.mov)")
    ap.add_argument("--out", required=True, help="Output scene directory")
    ap.add_argument("--task", default=None, help="Optional natural language task instruction")
    ap.add_argument("--mesh-backend", choices=["triposr", "parametric"], default="triposr")
    ap.add_argument("--triposr-res", type=int, default=160)
    ap.add_argument("--pose-jitter-xy", type=float, default=0.030, help="Default randomization jitter radius (m)")
    ap.add_argument("--sam3-url", default="http://127.0.0.1:8114")
    ap.add_argument("--llm-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--llm-model", default=None)
    ap.add_argument("--mesh-override", action="append", default=[], help="Optional obj_id=/path/to/mesh.obj")
    args = ap.parse_args()

    out_dir = Path(args.out).resolve()
    assets_dir = out_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    overrides = {}
    for item in args.mesh_override:
        if "=" in item:
            k, v = item.split("=", 1)
            overrides[k.strip()] = v.strip()

    print(f"[Video2Sim] Step 1/5: Loading input {args.input} ...", flush=True)
    rgb, frame_info = _extract_keyframe(Path(args.input))
    h, w = rgb.shape[:2]
    keyframe_path = out_dir / "keyframe.png"
    Image.fromarray(rgb).save(keyframe_path)

    print("[Video2Sim] Step 2/5: Parsing scene objects & goal with local VLM ...", flush=True)
    parsed = _parse_scene_with_vlm(rgb, args.llm_url, args.llm_model, args.task)
    print("  VLM Task:", parsed.get("task_language"))
    print("  VLM Objects:", [o["id"] for o in parsed.get("objects", [])])

    print("[Video2Sim] Step 3/5: Segmenting real objects via live SAM3 (:8114) ...", flush=True)
    seg_objects, used_masks = [], []
    union_mask = np.zeros((h, w), dtype=bool)
    overlay = rgb.copy()
    palette = [(235, 64, 52), (52, 168, 83), (66, 133, 244), (251, 188, 5), (171, 71, 188)]

    for idx, obj in enumerate(parsed.get("objects", [])):
        prompt = obj.get("sam3_prompt") or obj["id"].replace("_", " ")
        mask, box, score = _segment_sam3(rgb, prompt, args.sam3_url)
        if mask is None:
            print(f"  [WARN] SAM3 missed {obj['id']} ({prompt!r}), skipping.")
            continue
        if any(int((mask & pm).sum()) / max(1, int((mask | pm).sum())) > 0.50 for pm in used_masks):
            continue
        used_masks.append(mask)
        union_mask |= mask
        col = palette[idx % len(palette)]
        overlay[mask] = (0.55 * overlay[mask] + 0.45 * np.array(col)).astype(np.uint8)
        seg_objects.append((obj, mask, box, score))
        print(f"  OK SAM3 {obj['id']:14s} | prompt={prompt!r:18s} | score={score:.3f} | px={int(mask.sum())}")

    if len(seg_objects) < 2:
        raise RuntimeError(f"Need at least 2 segmented objects, got {len(seg_objects)}")

    ov_pil = Image.fromarray(overlay)
    draw = ImageDraw.Draw(ov_pil)
    for idx, (obj, mask, box, score) in enumerate(seg_objects):
        col = palette[idx % len(palette)]
        draw.rectangle(box, outline=col, width=3)
        draw.text((box[0] + 4, max(2, box[1] - 16)), f"{obj['id']} ({score:.2f})", fill=col)
    ov_pil.save(out_dir / "debug_sam3_overlay.png")

    print("[Video2Sim] Step 4/5: Estimating monocular depth & tabletop layout (Depth-Anything-V2) ...", flush=True)
    disp = _estimate_depth_v2(rgb)
    cv2.imwrite(str(out_dir / "debug_depth.png"), cv2.applyColorMap((disp * 255).astype(np.uint8), cv2.COLORMAP_INFERNO))
    table_tex_path = assets_dir / "table_texture.png"
    table_rgb = _extract_table_texture(rgb, union_mask, table_tex_path)

    scene_objs = []
    for obj, mask, box, score in seg_objects:
        ys, xs = np.where(mask)
        y_cut = float(np.percentile(ys, 85))
        bot = ys >= y_cut
        u_c, v_c = float(xs[bot].mean()), float(ys[bot].mean())
        d_c = float(np.median(disp[ys[bot], xs[bot]]))

        cat = str(obj.get("category", "other")).lower()
        diam = float(obj.get("approx_diameter_m") or 0.072)
        ht = float(obj.get("approx_height_m") or 0.085)
        if cat in ("plate", "tray"):
            diam = float(np.clip(diam, 0.17, 0.22))
            ht = float(np.clip(ht, 0.018, 0.028))
        elif cat in ("bowl",):
            diam = float(np.clip(diam, 0.10, 0.14))
            ht = float(np.clip(ht, 0.048, 0.068))
        elif cat in ("mug", "cup"):
            # Keep mug body ~6.4-7.0cm so Franka 8cm parallel jaw grasps reliably even with handle!
            diam = float(np.clip(diam, 0.064, 0.070))
            ht = float(np.clip(ht, 0.075, 0.092))
        elif cat in ("can", "bottle"):
            diam = float(np.clip(diam, 0.056, 0.068))
            ht = float(np.clip(ht, 0.075, 0.115))
        else:
            diam = float(np.clip(diam, 0.050, 0.068))
            ht = float(np.clip(ht, 0.050, 0.090))

        scene_objs.append({
            "id": obj["id"],
            "sam3_prompt": obj.get("sam3_prompt") or obj["id"].replace("_", " "),
            "category": cat,
            "role": obj.get("role", "distractor"),
            "hollow": bool(obj.get("hollow", cat in ("mug", "cup", "bowl", "plate", "tray"))),
            "diameter_m": round(diam, 4),
            "height_m": round(ht, 4),
            "u_contact": round(u_c, 1),
            "v_contact": round(v_c, 1),
            "table_disparity": round(d_c, 4),
            "sam3_score": round(score, 4),
            "bbox_xyxy": [round(x, 1) for x in box],
        })

    _map_layout_to_workspace(scene_objs, w, h)

    print(f"[Video2Sim] Step 5/5: Building 3D meshes & MuJoCo collision XMLs (backend={args.mesh_backend}) ...", flush=True)
    triposr_model, triposr_dev = (None, None)
    if args.mesh_backend == "triposr":
        triposr_model, triposr_dev = _load_triposr_model()

    # Process flat dishes (plate/tray/bowl) first so their PCA normal estimates the exact camera elevation pitch for all objects
    order = sorted(range(len(scene_objs)), key=lambda i: 0 if scene_objs[i]["category"] in ("plate", "tray", "bowl") else 1)
    scene_pitch_rad = None
    for idx_i in order:
        item = scene_objs[idx_i]
        _, mask, _, _ = seg_objects[idx_i]
        if item["id"] in overrides or args.mesh_backend == "parametric":
            asset_info = _build_parametric_asset(
                assets_dir / item["id"], item["id"], item["category"],
                item["diameter_m"], item["height_m"], mask, rgb,
                mesh_override=overrides.get(item["id"]),
            )
        else:
            asset_info, scene_pitch_rad = _build_triposr_asset(
                triposr_model, triposr_dev,
                assets_dir / item["id"], item["id"], item["category"],
                item["diameter_m"], item["height_m"], mask, rgb,
                resolution=args.triposr_res,
                scene_pitch_rad=scene_pitch_rad,
            )
        item.update(asset_info)
        print(f"  Built {item['id']:14s} | backend={item['mesh_backend']:13s} | xy={item['world_xy']} | d={item['diameter_m']}m h={item['height_m']}m")

    goal = parsed.get("goal") or {}
    valid_ids = {o["id"] for o in scene_objs}
    if goal.get("target_id") not in valid_ids:
        targs = [o["id"] for o in scene_objs if o["role"] == "target"] or [scene_objs[0]["id"]]
        goal["target_id"] = targs[0]
    if goal.get("destination_id") not in valid_ids or goal.get("destination_id") == goal["target_id"]:
        dests = [o["id"] for o in scene_objs if o["role"] == "destination" and o["id"] != goal["target_id"]]
        goal["destination_id"] = (dests or [o["id"] for o in scene_objs if o["id"] != goal["target_id"]])[0]
    goal.setdefault("predicate", "on")

    scene_spec = {
        "schema_version": "video2sim_v2_triposr",
        "scene_name": out_dir.name,
        "mesh_backend": args.mesh_backend,
        "source_info": frame_info,
        "keyframe_path": str(keyframe_path),
        "task_language": parsed.get("task_language") or f"Pick the {goal['target_id'].replace('_', ' ')} and place it on the {goal['destination_id'].replace('_', ' ')}",
        "goal": goal,
        "table": {
            "full_size": [1.0, 1.0, 0.05],
            "offset": [0.0, 0.0, 0.80],
            "texture_path": str(table_tex_path.resolve()),
            "dominant_rgb": table_rgb,
        },
        "randomization": {
            "pose_jitter_xy": float(args.pose_jitter_xy),
            "yaw_jitter_rad": 0.45,
            "min_clearance_m": 0.040,
            "target_xy_override": None,
        },
        "objects": scene_objs,
    }
    spec_path = out_dir / "scene_spec.json"
    spec_path.write_text(json.dumps(scene_spec, indent=2), encoding="utf-8")
    print(f"\n[Video2Sim] SUCCESS! Scene spec written to {spec_path}")


if __name__ == "__main__":
    main()
