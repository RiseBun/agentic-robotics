#!/usr/bin/env python3
"""Video2Sim Reconstruction Pipeline (P2): Real Desktop Photo/Video -> Parameterized MuJoCo Scene.

Pipeline (zero privileged simulator info, runs in .venv on Thor):
  1. Keyframe extraction (sharpest frame via Laplacian variance if input is a video)
  2. VLM semantic scene parsing (local Qwen3.8-27B-FP8 on :8000) -> objects, roles, categories, goal
  3. Open-vocabulary instance segmentation (live SAM3 on :8114) -> masks, boxes, RGBA crops, interior RGB
  4. Monocular metric-scale depth & tabletop plane fitting (Depth-Anything-V2-Small on CUDA) -> 3D layout & table texture
  5. Real-photo UV-textured 3D .obj mesh + concave multi-part MuJoCo XML asset compilation (trimesh)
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
import urllib.request
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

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
        best_frame = None
        best_score = -1.0
        best_idx = 0
        for idx in sample_ids:
            if total > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            if sharp > best_score:
                best_score = sharp
                best_frame = frame
                best_idx = int(idx)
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
        "- category: one of ['mug', 'cup', 'bowl', 'plate', 'tray', 'can', 'bottle', 'box', 'cube']\n"
        "- role: one of ['target', 'destination', 'distractor']\n"
        "- hollow: true for mug/cup/bowl/plate/tray, false for solid can/bottle/box/cube\n"
        "- approx_diameter_m: realistic physical width/diameter in meters (e.g., mug=0.08, can=0.07, plate=0.20, bowl=0.12)\n"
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
    # Depth-Anything-V2 outputs relative disparity (higher = closer); normalize to [0, 1]
    d_min, d_max = float(np.percentile(depth, 2)), float(np.percentile(depth, 98))
    disp_norm = np.clip((depth - d_min) / max(1e-5, d_max - d_min), 0.0, 1.0)
    return disp_norm


def _extract_table_texture(rgb: np.ndarray, union_mask: np.ndarray, out_png: Path) -> list[int]:
    h, w = rgb.shape[:2]
    kernel = np.ones((25, 25), np.uint8)
    dil = cv2.dilate(union_mask.astype(np.uint8), kernel, iterations=1) > 0
    table_mask = np.zeros((h, w), dtype=bool)
    table_mask[int(h * 0.40): int(h * 0.92), int(w * 0.08): int(w * 0.92)] = True
    table_mask &= ~dil

    # Find cleanest 128x128 tabletop patch for realistic MuJoCo table texture!
    patch_sz = min(160, h // 4, w // 4)
    best_patch = None
    best_cov = -1.0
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


def _make_object_texture(rgb: np.ndarray, mask: np.ndarray, out_png: Path) -> list[int]:
    ys, xs = np.where(mask)
    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    # Shrink inward to sample pure clean interior object surface color (no shadow/background rim)
    eroded = cv2.erode(mask.astype(np.uint8), np.ones((11, 11), np.uint8), iterations=1) > 0
    pts = rgb[eroded] if int(eroded.sum()) > 50 else rgb[mask]
    dom = np.median(pts, axis=0).astype(np.uint8)

    # Extract central 50% horizontal strip of the object crop for seamless cylindrical wrapping
    bw = max(4, x2 - x1 + 1)
    cx1 = x1 + int(bw * 0.25)
    cx2 = max(cx1 + 2, x2 - int(bw * 0.25))
    crop = rgb[y1: y2 + 1, cx1: cx2 + 1].copy()
    sub_m = eroded[y1: y2 + 1, cx1: cx2 + 1]
    crop[~sub_m] = dom
    # Soften horizontal transitions so revolved UV wrap looks smoothly shaded like real ceramic/metal
    mirrored = np.concatenate([crop, crop[:, ::-1, :]], axis=1)
    tex = np.asarray(Image.fromarray(mirrored).resize((256, 256), Image.Resampling.BILINEAR), dtype=np.uint8)
    tex = cv2.GaussianBlur(tex, (9, 9), 0)
    # Blend 55% real photo shading + 45% clean interior median color for uniform photorealistic appearance
    tex = np.clip(0.55 * tex.astype(np.float32) + 0.45 * dom.astype(np.float32), 0, 255).astype(np.uint8)
    Image.fromarray(tex).save(out_png)
    return [int(dom[0]), int(dom[1]), int(dom[2])]


def _silhouette_profile_from_mask(mask: np.ndarray, n_slices: int = 18) -> np.ndarray:
    """Measure normalized radius r(z) in [0.45, 1.0] from real SAM3 mask silhouette (bottom -> top)."""
    ys, xs = np.where(mask)
    y1, y2 = int(ys.min()), int(ys.max())
    h = max(4, y2 - y1)
    widths = []
    for i in range(n_slices):
        # z goes bottom (y2) -> top (y1)
        frac = i / max(1, n_slices - 1)
        yy = int(round(y2 - frac * h))
        row_xs = np.where(mask[max(0, yy - 1): min(mask.shape[0], yy + 2), :])[1]
        widths.append(float(row_xs.max() - row_xs.min()) if len(row_xs) > 2 else 0.0)
    w_arr = np.asarray(widths, dtype=np.float64)
    # Trim extreme handle spike by taking 85th percentile reference width
    w_ref = float(np.percentile(w_arr[w_arr > 0], 85)) if np.any(w_arr > 0) else 1.0
    prof = np.clip(w_arr / max(1.0, w_ref), 0.55, 1.0)
    # Smooth lightly
    if len(prof) >= 5:
        prof = np.convolve(np.pad(prof, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
    return prof


def _write_revolved_obj(
    obj_path: Path,
    radii_z_pairs: list[tuple[float, float]],
    n_theta: int = 32,
    add_handle: bool = False,
    handle_radius: float = 0.04,
    handle_height: float = 0.085,
):
    """Build a UV-mapped 3D .obj mesh by revolving (radius, z) contour around Z axis."""
    verts = []
    uvs = []
    faces = []
    n_rings = len(radii_z_pairs)
    z_vals = [p[1] for p in radii_z_pairs]
    z_min, z_max = min(z_vals), max(z_vals)
    z_span = max(1e-4, z_max - z_min)

    for r_i, (rad, z) in enumerate(radii_z_pairs):
        v_coord = (z - z_min) / z_span
        for t_i in range(n_theta + 1):
            u_coord = t_i / float(n_theta)
            ang = 2.0 * math.pi * u_coord
            verts.append((rad * math.cos(ang), rad * math.sin(ang), z))
            uvs.append((u_coord, v_coord))

    stride = n_theta + 1
    for r_i in range(n_rings - 1):
        for t_i in range(n_theta):
            a = r_i * stride + t_i + 1
            b = a + 1
            c = (r_i + 1) * stride + t_i + 1
            d = c + 1
            faces.append((a, b, d))
            faces.append((a, d, c))

    # Optional D-shaped mug handle along +X side
    if add_handle:
        base_v = len(verts)
        n_arc = 14
        n_tube = 10
        tube_r = 0.0065
        h_mid = 0.0
        h_half_z = handle_height * 0.28
        h_out = handle_radius * 0.62
        for i in range(n_arc + 1):
            phi = -math.pi * 0.48 + (math.pi * 0.96) * (i / float(n_arc))
            cx = handle_radius * 0.92 + h_out * math.cos(phi)
            cz = h_mid + h_half_z * math.sin(phi)
            tx = -h_out * math.sin(phi)
            tz = h_half_z * math.cos(phi)
            tn = max(1e-6, math.hypot(tx, tz))
            nx, nz = tz / tn, -tx / tn
            for j in range(n_tube + 1):
                psi = 2.0 * math.pi * (j / float(n_tube))
                vx = cx + tube_r * math.cos(psi) * nx
                vy = tube_r * math.sin(psi)
                vz = cz + tube_r * math.cos(psi) * nz
                verts.append((vx, vy, vz))
                uvs.append((0.5, 0.5))
        t_stride = n_tube + 1
        for i in range(n_arc):
            for j in range(n_tube):
                a = base_v + i * t_stride + j + 1
                b = a + 1
                c = base_v + (i + 1) * t_stride + j + 1
                d = c + 1
                faces.append((a, b, d))
                faces.append((a, d, c))

    lines = ["# Video2Sim reconstructed 3D mesh"]
    for x, y, z in verts:
        lines.append(f"v {x:.5f} {y:.5f} {z:.5f}")
    for u, v in uvs:
        lines.append(f"vt {u:.5f} {v:.5f}")
    for a, b, c in faces:
        lines.append(f"f {a}/{a} {b}/{b} {c}/{c}")
    obj_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_box_obj(obj_path: Path, sx: float, sy: float, sz: float):
    box = trimesh.creation.box(extents=(sx, sy, sz))
    verts = box.vertices
    faces = box.faces
    lines = ["# Video2Sim reconstructed box mesh"]
    for x, y, z in verts:
        lines.append(f"v {x:.5f} {y:.5f} {z:.5f}")
    # Simple planar UV per vertex
    for x, y, z in verts:
        u = 0.5 + x / max(1e-4, sx)
        v = 0.5 + z / max(1e-4, sz)
        lines.append(f"vt {u:.5f} {v:.5f}")
    for a, b, c in faces:
        lines.append(f"f {a+1}/{a+1} {b+1}/{b+1} {c+1}/{c+1}")
    obj_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _build_object_asset(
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
    dom_rgb = _make_object_texture(rgb, mask, tex_path)
    obj_path = obj_dir / "visual.obj"

    r_out = diameter_m * 0.5
    h_half = height_m * 0.5
    cat = category.lower()

    if mesh_override and Path(mesh_override).exists():
        m = trimesh.load(mesh_override, force="mesh")
        ext = m.bounds[1] - m.bounds[0]
        scale = diameter_m / max(1e-4, float(max(ext[0], ext[1])))
        m.apply_translation(-m.centroid)
        m.apply_scale(scale)
        m.export(obj_path)
    elif cat in ("plate", "tray"):
        # Shallow concave dish: flat base + gentle flared rim
        wall_t = 0.005
        r_base = r_out * 0.72
        contour = [
            (0.001, -h_half),
            (r_base, -h_half),
            (r_out, h_half),
            (r_out - wall_t, h_half),
            (r_base - wall_t, -h_half + wall_t),
            (0.001, -h_half + wall_t),
        ]
        _write_revolved_obj(obj_path, contour, n_theta=36)
    elif cat in ("mug", "cup", "bowl"):
        prof = _silhouette_profile_from_mask(mask, n_slices=14)
        wall_t = 0.007
        base_t = 0.008
        contour = [(0.001, -h_half)]
        for i, pf in enumerate(prof):
            z = -h_half + height_m * (i / max(1, len(prof) - 1))
            r_cur = r_out * (0.85 + 0.15 * float(pf)) if cat in ("mug", "cup") else r_out * float(pf)
            contour.append((r_cur, z))
        # Inner cavity top -> bottom
        for i in range(len(prof) - 1, -1, -1):
            z = -h_half + base_t + (height_m - base_t) * (i / max(1, len(prof) - 1))
            r_cur = max(0.006, (r_out * (0.85 + 0.15 * float(prof[i])) if cat in ("mug", "cup") else r_out * float(prof[i])) - wall_t)
            contour.append((r_cur, z))
        contour.append((0.001, -h_half + base_t))
        _write_revolved_obj(obj_path, contour, n_theta=32, add_handle=(cat == "mug"), handle_radius=r_out, handle_height=height_m)
    elif cat in ("can", "bottle"):
        prof = _silhouette_profile_from_mask(mask, n_slices=14)
        contour = [(0.001, -h_half)]
        for i, pf in enumerate(prof):
            z = -h_half + height_m * (i / max(1, len(prof) - 1))
            r_cur = r_out * (0.92 + 0.08 * float(pf)) if cat == "can" else r_out * float(pf)
            contour.append((r_cur, z))
        contour.append((0.001, h_half))
        _write_revolved_obj(obj_path, contour, n_theta=32)
    else:
        _write_box_obj(obj_path, diameter_m, diameter_m * 0.85, height_m)

    # Build multi-part physically accurate MuJoCo XML collision geoms (invisible rgba="0 0 0 0" so only textured visual mesh renders!)
    col_geoms = []
    if cat in ("plate", "tray"):
        # Solid flat plate base + 10 low rim boxes so objects sit stably inside
        base_h = max(0.004, height_m * 0.35)
        col_geoms.append(
            f'<geom type="cylinder" pos="0 0 {-h_half + base_h * 0.5:.5f}" size="{r_out * 0.78:.5f} {base_h * 0.5:.5f}" '
            f'group="0" friction="1.0 0.3 0.1" density="300" rgba="0 0 0 0" />'
        )
        n_seg = 10
        seg_w = (2.0 * math.pi * r_out * 0.90) / n_seg * 0.52
        for k in range(n_seg):
            ang = 2.0 * math.pi * k / n_seg
            px, py = r_out * 0.90 * math.cos(ang), r_out * 0.90 * math.sin(ang)
            qz = math.sin(ang * 0.5)
            qw = math.cos(ang * 0.5)
            col_geoms.append(
                f'<geom type="box" pos="{px:.5f} {py:.5f} {0.0:.5f}" quat="{qw:.5f} 0 0 {qz:.5f}" '
                f'size="0.005 {seg_w:.5f} {h_half * 0.85:.5f}" group="0" friction="1.0 0.3 0.1" density="200" rgba="0 0 0 0" />'
            )
    elif cat in ("mug", "cup", "bowl"):
        # Concave multi-part collider: flat bottom disk + 8-segment thin hollow wall ring
        # Allows BOTH rim grasping (for wide bowls) AND body/rim grasping (for 7.2cm mugs)!
        base_h = 0.009
        col_geoms.append(
            f'<geom type="cylinder" pos="0 0 {-h_half + base_h * 0.5:.5f}" size="{r_out * 0.88:.5f} {base_h * 0.5:.5f}" '
            f'group="0" friction="1.4 0.3 0.1" density="180" solimp="0.998 0.998 0.001" solref="0.002 1" rgba="0 0 0 0" />'
        )
        n_seg = 8
        wall_r = r_out * 0.92
        seg_half_w = (2.0 * math.pi * wall_r) / n_seg * 0.48
        wall_half_t = 0.0045
        wall_h = height_m - base_h
        for k in range(n_seg):
            ang = 2.0 * math.pi * k / n_seg
            px, py = wall_r * math.cos(ang), wall_r * math.sin(ang)
            qw, qz = math.cos(ang * 0.5), math.sin(ang * 0.5)
            col_geoms.append(
                f'<geom type="box" pos="{px:.5f} {py:.5f} {-h_half + base_h + wall_h * 0.5:.5f}" '
                f'quat="{qw:.5f} 0 0 {qz:.5f}" size="{wall_half_t:.5f} {seg_half_w:.5f} {wall_h * 0.5:.5f}" '
                f'group="0" friction="1.4 0.3 0.1" density="120" solimp="0.998 0.998 0.001" solref="0.002 1" rgba="0 0 0 0" />'
            )
    elif cat in ("can", "bottle"):
        col_geoms.append(
            f'<geom type="cylinder" pos="0 0 0" size="{r_out:.5f} {h_half:.5f}" '
            f'group="0" friction="1.3 0.3 0.1" density="160" solimp="0.998 0.998 0.001" solref="0.002 1" rgba="0 0 0 0" />'
        )
    else:
        col_geoms.append(
            f'<geom type="box" pos="0 0 0" size="{r_out:.5f} {r_out * 0.85:.5f} {h_half:.5f}" '
            f'group="0" friction="1.3 0.3 0.1" density="160" solimp="0.998 0.998 0.001" solref="0.002 1" rgba="0 0 0 0" />'
        )

    col_xml = "\n        ".join(col_geoms)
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
        "xml_path": str(xml_path.resolve()),
        "obj_path": str(obj_path.resolve()),
        "texture_path": str(tex_path.resolve()),
        "dominant_rgb": dom_rgb,
    }


def _map_layout_to_workspace(objects_meta: list[dict], img_w: int, img_h: int) -> None:
    """Project real-photo (u_contact, v_contact, disparity) into reachable Franka tabletop world XY."""
    # In robosuite TableArena (table center = (0,0,0.8), Panda base = (-0.56, 0, ...), agentview at (+0.59, 0, 1.49)):
    # - Real photo left -> right maps cleanly to agentview left -> right (which is world y: -0.22 -> +0.22? Wait:
    #   camera at +x looking toward -x with +z up has camera_right = cross(forward=(-1,0,0), up=(0,0,1)) = (0,+1,0) = +y!
    #   So photo left (u=0) -> world y = -0.20, photo right (u=W) -> world y = +0.20!
    # - Real photo near (bottom / higher disparity) -> camera near (+x_world = +0.10)
    #   Real photo far (top / lower disparity) -> robot side (-x_world = -0.14)!
    #   Wait: let's keep x_world in [-0.12, +0.10] so robot_base x = x_world + 0.56 is in [0.44, 0.66] (ideal Panda reach!)
    u_vals = np.array([o["u_contact"] / float(img_w) for o in objects_meta], dtype=np.float64)
    d_vals = np.array([o["table_disparity"] for o in objects_meta], dtype=np.float64)

    u_min, u_max = float(u_vals.min()), float(u_vals.max())
    d_min, d_max = float(d_vals.min()), float(d_vals.max())

    for o in objects_meta:
        u_norm = (o["u_contact"] / float(img_w) - u_min) / max(0.15, u_max - u_min) if len(objects_meta) > 1 else 0.5
        d_norm = (o["table_disparity"] - d_min) / max(0.08, d_max - d_min) if len(objects_meta) > 1 else 0.5
        # Map cleanly into Franka sweet spot: y in [-0.18, +0.18], x in [-0.11, +0.09]
        y_w = -0.17 + 0.34 * float(np.clip(u_norm, 0.0, 1.0))
        x_w = -0.11 + 0.19 * float(np.clip(d_norm, 0.0, 1.0))
        o["world_xy"] = [round(x_w, 4), round(y_w, 4)]

    # Iterative collision separation so reconstructed objects never overlap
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
                    p1 = np.clip(p1 - push, [-0.14, -0.22], [0.12, 0.22])
                    p2 = np.clip(p2 + push, [-0.14, -0.22], [0.12, 0.22])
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
    seg_objects = []
    used_masks = []
    union_mask = np.zeros((h, w), dtype=bool)
    overlay = rgb.copy()
    palette = [(235, 64, 52), (52, 168, 83), (66, 133, 244), (251, 188, 5), (171, 71, 188)]

    for idx, obj in enumerate(parsed.get("objects", [])):
        prompt = obj.get("sam3_prompt") or obj["id"].replace("_", " ")
        mask, box, score = _segment_sam3(rgb, prompt, args.sam3_url)
        if mask is None:
            print(f"  [WARN] SAM3 missed {obj['id']} ({prompt!r}), skipping.")
            continue
        # Deduplicate overlapping masks (IoU > 0.50)
        dup = False
        for prev_m in used_masks:
            inter = int((mask & prev_m).sum())
            union = int((mask | prev_m).sum())
            if union > 0 and inter / union > 0.50:
                dup = True
                break
        if dup:
            print(f"  [WARN] Duplicate mask for {obj['id']}, skipping.")
            continue
        used_masks.append(mask)
        union_mask |= mask
        col = palette[idx % len(palette)]
        overlay[mask] = (0.55 * overlay[mask] + 0.45 * np.array(col)).astype(np.uint8)
        seg_objects.append((obj, mask, box, score))
        print(f"  OK SAM3 {obj['id']:14s} | prompt={prompt!r:18s} | score={score:.3f} | px={int(mask.sum())}")

    if len(seg_objects) < 2:
        raise RuntimeError(f"Need at least 2 segmented objects to build a manipulation scene, got {len(seg_objects)}")

    # Draw labels onto SAM3 debug overlay
    ov_pil = Image.fromarray(overlay)
    draw = ImageDraw.Draw(ov_pil)
    for idx, (obj, mask, box, score) in enumerate(seg_objects):
        col = palette[idx % len(palette)]
        draw.rectangle(box, outline=col, width=3)
        draw.text((box[0] + 4, max(2, box[1] - 16)), f"{obj['id']} ({score:.2f})", fill=col)
    ov_pil.save(out_dir / "debug_sam3_overlay.png")

    print("[Video2Sim] Step 4/5: Estimating monocular depth & tabletop layout (Depth-Anything-V2) ...", flush=True)
    disp = _estimate_depth_v2(rgb)
    depth_vis = cv2.applyColorMap((disp * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    cv2.imwrite(str(out_dir / "debug_depth.png"), depth_vis)

    table_tex_path = assets_dir / "table_texture.png"
    table_rgb = _extract_table_texture(rgb, union_mask, table_tex_path)

    # Extract per-object tabletop contact point & physically clamped graspable sizes
    scene_objs = []
    for obj, mask, box, score in seg_objects:
        ys, xs = np.where(mask)
        # Contact point = bottom 15% centroid of the object mask
        y_cut = float(np.percentile(ys, 85))
        bot = ys >= y_cut
        u_c = float(xs[bot].mean())
        v_c = float(ys[bot].mean())
        d_c = float(np.median(disp[ys[bot], xs[bot]]))

        cat = str(obj.get("category", "mug")).lower()
        diam = float(obj.get("approx_diameter_m") or 0.08)
        ht = float(obj.get("approx_height_m") or 0.08)
        # Keep sizes physically realistic & Franka Panda 8cm-jaw compatible!
        if cat in ("plate", "tray"):
            diam = float(np.clip(diam, 0.17, 0.22))
            ht = float(np.clip(ht, 0.018, 0.028))
        elif cat in ("bowl",):
            diam = float(np.clip(diam, 0.11, 0.145))
            ht = float(np.clip(ht, 0.048, 0.068))
        elif cat in ("mug", "cup"):
            diam = float(np.clip(diam, 0.066, 0.074))
            ht = float(np.clip(ht, 0.075, 0.095))
        elif cat in ("can", "bottle"):
            diam = float(np.clip(diam, 0.056, 0.068))
            ht = float(np.clip(ht, 0.075, 0.12))
        else:
            diam = float(np.clip(diam, 0.052, 0.068))
            ht = float(np.clip(ht, 0.052, 0.090))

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

    print("[Video2Sim] Step 5/5: Compiling real-textured 3D .obj meshes & MuJoCo XMLs ...", flush=True)
    for item, (_, mask, _, _) in zip(scene_objs, seg_objects):
        asset_info = _build_object_asset(
            assets_dir / item["id"],
            item["id"],
            item["category"],
            item["diameter_m"],
            item["height_m"],
            mask,
            rgb,
            mesh_override=overrides.get(item["id"]),
        )
        item.update(asset_info)
        print(f"  Built asset {item['id']:14s} | cat={item['category']:6s} | xy={item['world_xy']} | d={item['diameter_m']}m h={item['height_m']}m")

    goal = parsed.get("goal") or {}
    valid_ids = {o["id"] for o in scene_objs}
    if goal.get("target_id") not in valid_ids:
        targs = [o["id"] for o in scene_objs if o["role"] == "target"] or [scene_objs[0]["id"]]
        goal["target_id"] = targs[0]
    if goal.get("destination_id") not in valid_ids or goal.get("destination_id") == goal["target_id"]:
        dests = [o["id"] for o in scene_objs if o["role"] == "destination" and o["id"] != goal["target_id"]]
        if not dests:
            dests = [o["id"] for o in scene_objs if o["id"] != goal["target_id"]]
        goal["destination_id"] = dests[0]
    goal.setdefault("predicate", "on")

    scene_spec = {
        "schema_version": "video2sim_v1",
        "scene_name": out_dir.name,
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
            "pose_jitter_xy": 0.040,
            "yaw_jitter_rad": 0.6,
            "min_clearance_m": 0.040,
            "target_xy_override": None,
        },
        "objects": scene_objs,
    }
    spec_path = out_dir / "scene_spec.json"
    spec_path.write_text(json.dumps(scene_spec, indent=2), encoding="utf-8")
    print(f"\n[Video2Sim] SUCCESS! Scene spec written to {spec_path}")
    print(f"  Task: {scene_spec['task_language']}")
    print(f"  Goal: {scene_spec['goal']}")


if __name__ == "__main__":
    main()
