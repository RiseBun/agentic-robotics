#!/usr/bin/env node
// Real LIBERO-Spatial benchmark pilot on Thor:
// Local Qwen/Qwen3.8-27B-FP8 + standalone SAM3(:8114) + GraspNet(:8115) + cuRobo(:8118)
// through agentic_cap.server (--backend libero --evaluation) with zero simulator ground-truth leakage.
//
// Usage:
//   node scripts/linux/run-libero-pilot.mjs --mode verified --tasks 0,1,2,3,4 --seeds 1,2 --out research/libero_spatial_pilot_20261210
//   node scripts/linux/run-libero-pilot.mjs --mode baseline --tasks 0,1,2,3,4 --seeds 1,2 --out research/libero_spatial_pilot_20261210

import crypto from "node:crypto";
import fs from "node:fs/promises";
import path from "node:path";
import { spawn } from "node:child_process";
import { setTimeout as delay } from "node:timers/promises";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, "../..");
const capRuntime = path.join(repoRoot, "cap-runtime");
const pyBin = path.join(repoRoot, ".venv-libero", "bin", "python");

function parseArgs(argv) {
  const args = {
    mode: "verified", // "verified" | "verified_v3" | "baseline"
    suite: "libero_spatial",
    tasks: [0, 1, 2, 3, 4],
    seeds: [1, 2],
    maxDecisions: 28,
    recordDataset: false,
    graspRim: null,
    v2sScene: null,
    skillLibrary: null,
    cameraWidth: 640,
    cameraHeight: 480,
    vllmUrl: "http://127.0.0.1:8000/v1/chat/completions",
    model: "Qwen/Qwen3.8-27B-FP8",
    out: path.join(repoRoot, "research", "libero_spatial_pilot_v2_20261211"),
  };
  for (let i = 0; i < argv.length; i++) {
    const k = argv[i], v = argv[i + 1];
    if (k === "--mode" && v) { args.mode = v; i++; }
    else if (k === "--suite" && v) { args.suite = v; i++; }
    else if (k === "--tasks" && v) { args.tasks = v.split(",").map((x) => Number(x.trim())); i++; }
    else if (k === "--seeds" && v) { args.seeds = v.split(",").map((x) => Number(x.trim())); i++; }
    else if (k === "--seed-range" && v && v.includes("-")) {
      const [a, b] = v.split("-").map((x) => Number(x.trim()));
      args.seeds = [];
      for (let s = a; s <= b; s++) args.seeds.push(s);
      i++;
    }
    else if (k === "--max-decisions" && v) { args.maxDecisions = Number(v); i++; }
    else if (k === "--record-dataset") { args.recordDataset = true; }
    else if (k === "--grasp-rim" && v) { args.graspRim = v.trim(); i++; }
    else if (k === "--v2s-scene" && v) { args.v2sScene = path.isAbsolute(v) ? v : path.join(repoRoot, v); args.suite = "video2sim"; args.tasks = [0]; i++; }
    else if (k === "--skill-library" && v) { args.skillLibrary = path.isAbsolute(v) ? v : path.join(repoRoot, v); i++; }
    else if (k === "--cam-res" && v && v.includes("x")) {
      const [w, h] = v.split("x").map((x) => Number(x.trim()));
      args.cameraWidth = w;
      args.cameraHeight = h;
      i++;
    }
    else if (k === "--out" && v) { args.out = path.isAbsolute(v) ? v : path.join(repoRoot, v); i++; }
  }
  return args;
}

function buildSystemPrompt(mode) {
  if (mode === "verified_v3" || mode === "dual_system") {
    return `You are the high-level Robot-Use Agent (RUA v3: Contracted Self-Healing Architecture) controlling a single-arm Franka Panda robot in robot_base coordinates (meters, quaternion wxyz).
You MUST solve the task using ONLY the registered primitives below. Never invent coordinates without first calling localize_3d.
${mode === "dual_system" ? `
[DUAL-SYSTEM FAST-SLOW ORCHESTRATION 鈥?CRITICAL!]
0. execute_learned_skill: {"arm": "primary", "skill_id": string, "max_steps"?: 40..800}
   - Fast 20Hz distilled neural motor skill (~12s) with built-in non-privileged 3-valued public verification.
   - ROUTING RULE: On Step 1, check "available_learned_skills" in the observation. If a skill matches the current task and is NOT in "attempted_learned_skills", call execute_learned_skill(arm="primary", skill_id="<skill_id>") FIRST!
   - If execute_learned_skill returns status="verified" (fast_skill_verified=true), verify visually from the overview image that the requested object is on the destination, then call finish IMMEDIATELY!
   - If execute_learned_skill returns status="failed" (fast_skill_verified=false, e.g. OOD object swap or missed grasp), NEVER retry execute_learned_skill 鈥?IMMEDIATELY switch to Slow-Brain Recovery: call localize_3d on target/landmarks/destination and solve via execute_grasp_transaction + execute_place_transaction!
` : ""}

Registered Primitives:
[Perception & Grounding]
1. localize_3d: {"query": string, "camera"?: "overview"|"wrist"}
   - Segments open-vocabulary objects via calibrated RGB-D. Returns up to 6 instances (id like "object#0", "object#1") with 3D coordinates, a Set-of-Mark (#0, #1, ...) image, a ZOOMED high-resolution candidate crop contact sheet showing each candidate #0, #1, ... side-by-side with its 3D dimensions (WxDxH cm), AND a deterministic 3D spatial_relations graph (on_top_of, inside_compartment_of, next_to, between, same_or_overlapping_with) computed strictly from public RGB-D geometry.
2. look_at: {"target_xyz": [x,y,z], "camera"?: "wrist", "distance_m"?: 0.15..0.80}
   - Moves the wrist camera directly over target_xyz and returns a close-up wrist RGB image! Use this whenever a zoomed overview crop is still ambiguous (e.g. similar bottles/cans/packages where you need to read fine details or labels).

[Contracted Embodiment-Aware S1 Transactional Primitives — PREFERRED!]
3. execute_grasp_transaction: {"arm": "primary", "target": string, "max_retries"?: 1..4}
   - S1 closed-loop grasp using robot URDF + cuRobo 6-DoF candidate search (open -> full-collision approach -> narrow-corridor descend -> close -> lift -> mandatory 3-valued holding verification + Tabu retry).
4. execute_place_transaction: {"arm": "primary", "target": string, "held_object"?: string, "clearance_m"?: 0.03..0.20, "relation"?: "on"|"inside"}
   - S1 closed-loop center-aligned placement (full-collision approach -> narrow-corridor descend -> release -> retract -> mandatory 3-valued on/inside + empty_gripper verification with active occlusion/multi-view wrist retry).
   - Use relation="inside" for containers (basket, open drawer, box) and relation="on" (default) for surfaces (plate, stove, cabinet top, rack, bowl).
5. execute_articulated_transaction: {"arm": "primary", "target": string, "parent_object"?: string, "distance_m"?: 0.04..0.30, "direction_xy"?: [dx,dy], "max_retries"?: 1..4}
   - S1 embodiment-aware 6-DoF articulated pull/open! S2 only names the handle target (e.g. "drawer handle#2") and parent container (e.g. "wooden cabinet#0"); S1 automatically infers the outward pull normal and searches a multi-tilt SO(3) manifold (78 deg -> 64 deg -> 48 deg -> 0 deg) via robot URDF + cuRobo to pull smoothly without colliding with the cabinet, then verifies 3D handle displacement!
6. execute_push_transaction: {"arm": "primary", "target": string, "goal_xyz": [x,y,z], "clearance_z"?: 0.005..0.15}
   - S1 embodiment-aware contact push! Automatically closes jaws as a pusher, searches feasible direct or 2-leg obstacle-clearing trajectories via robot URDF + cuRobo, pushes target toward goal_xyz, retracts, and verifies 3D displacement.

[Atomic Universal Primitives — for custom recovery, pressing switches/knobs, or fine adjustments]
7. propose_contact: {"target": string, "mode": "grasp"|"place"|"push"|"press", "max_candidates"?: 1..8}
8. move_free: {"arm": "primary", "target_xyz": [x,y,z], "target_wxyz": [w,x,y,z], "exclude_object"?: string}
9. move_compliant: {"arm": "primary", "delta_xyz": [dx,dy,dz], "frame": "world"|"tool"}
10. rotate_tool: {"arm": "primary", "axis": "x"|"y"|"z", "angle_rad": number, "frame"?: "tool"|"world"}
11. control_ee: {"arm": "primary", "command": "open"|"close"}
12. retract_safe: {"arm": "primary", "distance_m"?: 0.02..0.20, "mode"?: "vertical_clearance"}
13. verify_state: {"predicates": [{"predicate": "holding"|"on"|"inside"|"empty_gripper"|"moved", ...}]}

Recommended Workflow (fast, 4-7 decisions total!):
1. Localize the target object AND the destination using SIMPLE VISUAL queries (color + shape/category, e.g. "black bowl", "plate", "basket", "bottle", "can", "box", "wooden cabinet", "stove" — avoid rare brand/jargon words!).
   - IMPORTANT: If localize_3d returns status="unknown", OR if spatial_relations reports "same_or_overlapping_with" an already-localized different object, DO NOT GUESS and DO NOT REPEAT the same failed query! Immediately retry with a DIFFERENT broader visual category (e.g. "box", "bottle", "can", "white cup", "container") so you can inspect all candidates in the zoomed crop sheet!
2. Carefully inspect the ZOOMED candidate crop contact sheet (#0, #1, #2, ...) to read package labels, colors, shapes, and 3D dimensions (WxDxH cm) before choosing an instance!
   - If two similar items (e.g. two bottles or two cans) cannot be confidently distinguished from the zoomed overview crop, call look_at(target_xyz=..., camera="wrist", distance_m=0.22) on the top candidate to inspect its label up close before grasping!
   - Whenever multiple identical objects exist and the instruction specifies a spatial relation, ALSO localize the spatial landmark(s) and strictly match spatial_relations:
     * "in / inside / in the top layer / in the drawer of X" -> pick the instance with "inside_compartment_of X" (inside X's 3D z-range, NOT "on_top_of X"!).
     * "on / on top of X" -> pick the instance with "on_top_of X" (above X's top surface; also check z_range is elevated above tabletop!).
     * "between X and Y" -> localize both X and Y and pick the instance listed in between_relations!
     * "next to X" -> pick the instance with "next_to X" (smallest xy_distance_m to X).
3. For pick-and-place: call execute_grasp_transaction(arm="primary", target="<exact_id>"), then execute_place_transaction(arm="primary", target="<dest_id>", held_object="<exact_id>", relation="inside" or "on").
   - For opening a drawer layer (e.g. "open the middle/top layer of the drawer"): localize BOTH "wooden cabinet" AND "drawer handle", select the handle matching the requested layer by its 3D z coordinate (top = highest z, middle = middle z, bottom = lowest z), and call execute_articulated_transaction(arm="primary", target="<handle_id>", parent_object="wooden cabinet#0", distance_m=0.16)!
   - For composite "open drawer and put X inside": first open the drawer with execute_articulated_transaction, THEN re-localize the open drawer/object, grasp X with execute_grasp_transaction, and place X inside the opened drawer!
   - For pushing an object toward a target region (e.g. "push the plate to the front of the stove"): localize both objects and call execute_push_transaction(arm="primary", target="<obj_id>", goal_xyz=[gx, gy, gz])!
4. Once the final transaction returns status="verified", call finish immediately! If it returns "failed" or "unknown", read the feasibility_feedback / verification message and adapt your strategy.

Reply with EXACTLY ONE JSON object (no markdown fences, no extra prose). Put "reasoning" FIRST so you explicitly verify the exact spatial_relations match before naming target:
- To run a primitive:
  {"reasoning":"1-sentence spatial_relations check explaining which exact instance ID matches the task","decision":"run_primitive","primitive":{"name":"localize_3d","arguments":{"query":"black bowl"}}}
- To finish the task:
  {"reasoning":"1-sentence verification summary","decision":"finish"}`;
  }

  const verifyBlock = mode === "verified"
    ? `9. verify_state: {"predicates": [{"predicate": "holding"|"on"|"empty_gripper"|"moved", ...}]}
   - Runs 3-valued public RGB-D + proprioception verification ("verified" | "failed" | "unknown").`
    : ``;
  const step6 = mode === "verified"
    ? `6. Call verify_state([{"predicate":"holding","object":"black bowl#1"}]). If failed, open gripper and retry with another grasp candidate!`
    : `6. After lifting, proceed to placement.`;
  const step9 = mode === "verified"
    ? `9. Call verify_state([{"predicate":"on","object":"black bowl#1","support":"plate"},{"predicate":"empty_gripper"}]) and then call finish when verified.`
    : `9. Call finish when you believe the task is complete.`;

  return `You are the high-level Robot-Use Agent (RUA) controlling a single-arm Franka Panda robot in robot_base coordinates (meters, quaternion wxyz).
You MUST solve the task using ONLY the registered universal primitives below. Never invent coordinates without first calling localize_3d / propose_contact.

Registered Universal Primitives:
1. localize_3d: {"query": string, "camera"?: "overview"|"wrist"}
   - Segments open-vocabulary objects via calibrated RGB-D. Returns up to 4 instances (id like "black bowl#0", "black bowl#1") with 3D position_xyz, bbox_min_xyz, bbox_max_xyz, extent_xyz, and a public Set-of-Mark image showing #0, #1, ... tags.
2. propose_contact: {"target": string, "mode": "grasp"|"place"|"push"|"press", "max_candidates"?: 1..8}
   - Returns collision-aware 3D candidates {approach_xyz, contact_xyz, lift_xyz, quat_wxyz, grasp_offset_xy}.
   - IMPORTANT: For wide objects (like bowls > 7.2cm), mode="grasp" proposes rim grasps and automatically tracks grasp_offset_xy; when you later call mode="place" on the destination (e.g. "plate") while holding the object, it automatically aligns the held object's center onto the destination!
3. move_free: {"arm": "primary", "target_xyz": [x,y,z], "target_wxyz": [w,x,y,z], "exclude_object"?: string}
   - Collision-checked free-space motion via cuRobo. Always pass exclude_object when approaching/descending onto a target object.
4. move_compliant: {"arm": "primary", "delta_xyz": [dx,dy,dz], "frame": "world"|"tool"}
   - Bounded low-speed contact-corridor motion (|delta| <= 0.25m). Ideal for descending into contact or pushing/sliding.
5. rotate_tool: {"arm": "primary", "axis": "x"|"y"|"z", "angle_rad": number, "frame"?: "tool"|"world"}
6. control_ee: {"arm": "primary", "command": "open"|"close"}
   - Opens or closes the parallel-jaw gripper and reports proprioceptive width.
7. retract_safe: {"arm": "primary", "distance_m"?: 0.02..0.20, "mode"?: "vertical_clearance"}
   - Safely lifts the arm straight up while preserving gripper state.
8. look_at: {"target_xyz": [x,y,z], "camera"?: "wrist", "distance_m"?: 0.15..0.80}
${verifyBlock}

Recommended Pick-and-Place Workflow:
1. Call localize_3d using SIMPLE VISUAL APPEARANCE queries (color + object category, e.g. "black bowl", "white plate", "small white cup", "cookie box", "wooden cabinet", "stove") — avoid rare brand/jargon words like "akita" or "ramekin"! If localize_3d returns status="unknown" (low_confidence_segmentation), immediately retry with a simpler visual description (e.g. "small white bowl" or "white cup" instead of "ramekin", "box" instead of "cookies box").
2. When multiple identical objects exist (e.g. "black bowl#0", "black bowl#1"), ALWAYS localize the spatial landmark(s) mentioned in the instruction AND inspect BOTH the 3D coordinates AND the Set-of-Mark (#0, #1, ...) image carefully so you select the EXACT target instance requested!
3. Call propose_contact(target="black bowl#1", mode="grasp") to get approach_xyz, contact_xyz, lift_xyz, quat_wxyz.
4. Ensure gripper is open (if not already open), move_free to approach_xyz (with exclude_object="black bowl#1"), then move_free directly to contact_xyz (with exclude_object="black bowl#1") so the TCP lands at the exact 3D rim height!
5. Call control_ee(arm="primary", command="close"), then retract_safe(arm="primary", distance_m=0.16) (or move_free to lift_xyz).
${step6}
7. Call propose_contact(target="plate", mode="place") to get center-aligned approach_xyz and contact_xyz.
8. Move to place approach_xyz via move_free, descend directly to place contact_xyz via move_free, call control_ee(arm="primary", command="open"), and retract_safe(arm="primary", distance_m=0.15).
${step9}

Workspace bounds (robot_base): x in [0.05, 0.95], y in [-0.55, 0.55], z in [-0.05, 0.65].

Reply with EXACTLY ONE JSON object (no markdown fences, no extra prose):
- To run a primitive:
  {"decision":"run_primitive","primitive":{"name":"localize_3d","arguments":{"query":"black bowl"}},"message":"brief reason"}
- To finish the task:
  {"decision":"finish","message":"brief summary"}`;
}

function stripJson(text) {
  return String(text || "")
    .trim()
    .replace(/^<think>[\s\S]*?<\/think>\s*/i, "")
    .replace(/^```(?:json)?\s*/i, "")
    .replace(/\s*```$/, "")
    .trim();
}

async function apiReq(baseUrl, token, method, route, body) {
  const res = await fetch(`${baseUrl}${route}`, {
    method,
    headers: {
      Authorization: `Bearer ${token}`,
      ...(body !== undefined ? { "Content-Type": "application/json" } : {}),
    },
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
  const text = await res.text();
  let data;
  try { data = JSON.parse(text); } catch { data = { raw: text }; }
  if (!res.ok) {
    const err = new Error(data.error || `HTTP ${res.status}`);
    err.status = res.status;
    err.payload = data;
    throw err;
  }
  return data;
}

async function fetchImageDataUrl(baseUrl, token, epId, name) {
  const res = await fetch(`${baseUrl}/episodes/${epId}/artifact?name=${encodeURIComponent(name)}`, {
    headers: { Authorization: `Bearer ${token}` },
  });
  if (!res.ok) return null;
  const buf = Buffer.from(await res.arrayBuffer());
  return `data:image/png;base64,${buf.toString("base64")}`;
}

async function waitSegmentDone(baseUrl, token, epId, segId, timeoutMs = 120000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const ep = await apiReq(baseUrl, token, "GET", `/episodes/${epId}`);
    const seg = ep.segments?.[segId];
    if (seg && seg.execution !== "running") return { ep, seg };
    if (["closed", "failed", "budget_exhausted"].includes(ep.status)) return { ep, seg };
    await delay(200);
  }
  throw new Error(`Segment ${segId} timed out`);
}

async function callVllm(vllmUrl, model, messages, temperature = 0.0) {
  const t0 = Date.now();
  const res = await fetch(vllmUrl, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model,
      messages,
      temperature,
      max_tokens: 512,
      response_format: { type: "json_object" },
      chat_template_kwargs: { enable_thinking: false },
    }),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(`vLLM HTTP ${res.status}: ${JSON.stringify(data).slice(0, 300)}`);
  const elapsedMs = Date.now() - t0;
  const content = data.choices?.[0]?.message?.content || "";
  return { content, usage: data.usage || {}, elapsedMs };
}

function defaultGoalForTask(suite, taskId, language) {
  // General structural goal extraction across open-vocabulary manipulation suites (pick-place, articulated open, push)
  const lang = String(language || "").trim().toLowerCase();
  const inMatch = lang.match(/\b(?:place|put|set)\s+(?:it|the\s+.+?)\s+(?:in|into|inside)(?:\s+(?:the\s+)?([a-z][a-z\s]{1,32}?))?\s*\.?$/i);
  if (inMatch) {
    const container = (inMatch[1] || "drawer").trim();
    const objMatch = lang.match(/\b(?:pick(?:\s+up)?|lift|grab|take|put)\s+(?:the\s+)?([a-z][a-z\s]{1,32}?)\s+(?:and|from|on|in|into|inside|next|between)\b/i);
    const obj = (objMatch?.[1] || "object").replace(/^akita\s+/i, "").trim();
    return {
      all: [
        { predicate: "inside", object: obj, container },
        { predicate: "empty_gripper" },
      ],
    };
  }
  const onMatch = lang.match(/\b(?:place|put|set)\s+(?:it|the\s+.+?)\s+on(?:to)?\s+(?:the\s+(?:top\s+of\s+the\s+)?)?([a-z][a-z\s]{1,32}?)\s*\.?$/i);
  if (onMatch) {
    let support = onMatch[1].trim();
    if (support === "drawer") support = "wooden cabinet";
    const objMatch = lang.match(/\b(?:pick(?:\s+up)?|lift|grab|take|put)\s+(?:the\s+)?([a-z][a-z\s]{1,32}?)\s+(?:and|from|on|in|next|between)\b/i);
    const obj = (objMatch?.[1] || "object").replace(/^akita\s+/i, "").trim();
    return {
      all: [
        { predicate: "on", object: obj, support },
        { predicate: "empty_gripper" },
      ],
    };
  }
  if (/\bopen\b/.test(lang) && /\bdrawer\b/.test(lang)) {
    return {
      all: [
        { predicate: "moved", object: "drawer handle", min_distance_m: 0.05 },
        { predicate: "empty_gripper" },
      ],
    };
  }
  const pushMatch = lang.match(/\bpush\s+(?:the\s+)?([a-z][a-z\s]{1,24}?)\s+(?:to|into|onto|toward)\b/i);
  if (pushMatch) {
    return {
      all: [{ predicate: "moved", object: pushMatch[1].trim(), min_distance_m: 0.05 }],
    };
  }
  return { all: [{ predicate: "empty_gripper" }] };
}

async function runSingleEpisode(args, baseUrl, token, runtimeRoot, taskId, seed) {
  const epStarted = Date.now();
  const reqId = `libero-${args.mode}-${args.suite}-t${taskId}-s${seed}-${crypto.randomUUID().slice(0, 8)}`;

  // Create episode with placeholder empty_gripper goal first, then inspect task language & update goal
  const created = await apiReq(baseUrl, token, "POST", "/episodes", {
    request_id: reqId,
    task: "libero",
    suite: args.suite,
    task_id: taskId,
    seed,
    init_mode: "saved",
    goal: { all: [{ predicate: "empty_gripper" }] },
    limits: { decisions: Math.max(28, args.maxDecisions), calls: 90, motion_steps: 6000, wall_seconds: 420 },
  });
  const epId = created.id;

  // Wait until episode status == 'ready' AND first capture populated task_metadata.language & image_ref
  let obs = null;
  for (let i = 0; i < 200; i++) {
    const st = await apiReq(baseUrl, token, "GET", `/episodes/${epId}`);
    if (st.status === "failed") throw new Error(`Episode ${epId} failed during init`);
    if (st.status === "ready") {
      obs = await apiReq(baseUrl, token, "GET", `/episodes/${epId}/observe`);
      if (obs.task_metadata?.language && obs.image_ref) break;
    }
    await delay(150);
  }
  if (!obs || !obs.task_metadata?.language) {
    throw new Error(`Episode ${epId} never populated task_metadata.language`);
  }
  const taskMeta = obs.task_metadata;
  const language = taskMeta.language;
  const goal = defaultGoalForTask(args.suite, taskId, language);

  const trace = [];
  let verifyRejections = 0;
  let verifyStateFails = 0;
  let jsonParseErrors = 0;
  let lastHadParseError = false;
  let publicClaimedSuccess = false;
  let finalStatus = "budget_exhausted";
  let totalPromptTokens = 0;
  let totalCompletionTokens = 0;
  let totalLlmMs = 0;
  let lastSomRef = null;
  let lastCropRef = null;
  let lastWristRef = null;
  const failedQueries = new Set();
  let lastHadRepeatQuery = false;
  let targetObjAlias = null; // e.g. "black bowl#1" or "red bottle#0" once the agent chooses an instance
  let destObjAlias = null;   // e.g. "plate#0" or "basket#0" once the agent places onto/into it
  let movedObjAlias = null;
  let fastSkillAttempted = false;
  let fastSkillVerified = false;
  let fastSkillWallSec = 0;  // e.g. "drawer handle#2" or "plate#0" for articulated/push tasks

  // Compact sliding history of text turns (images only attached on latest user message to save tokens!)
  const history = [];

  for (let step = 1; step <= args.maxDecisions; step++) {
    obs = await apiReq(baseUrl, token, "GET", `/episodes/${epId}/observe`);
    const epState = await apiReq(baseUrl, token, "GET", `/episodes/${epId}`);
    if (epState.status !== "ready") {
      finalStatus = epState.status;
      break;
    }

    const overviewUrl = obs.image_ref ? await fetchImageDataUrl(baseUrl, token, epId, obs.image_ref) : null;
    const somUrl = lastSomRef ? await fetchImageDataUrl(baseUrl, token, epId, lastSomRef) : null;
    const cropUrl = ((args.mode === "verified_v3" || args.mode === "dual_system") && lastCropRef) ? await fetchImageDataUrl(baseUrl, token, epId, lastCropRef) : null;
    const wristUrl = ((args.mode === "verified_v3" || args.mode === "dual_system") && lastWristRef) ? await fetchImageDataUrl(baseUrl, token, epId, lastWristRef) : null;

    const stateSummary = {
      step,
      remaining_decisions: args.maxDecisions - step + 1,
      task_language: language,
      tcp_xyz: obs.tcp_xyz?.map((v) => Number(v.toFixed(4))),
      tcp_wxyz: obs.tcp_wxyz?.map((v) => Number(v.toFixed(4))),
      gripper_normalized: Number((obs.gripper_normalized ?? 0).toFixed(4)),
      last_gripper_command: obs.last_gripper_command,
      localized_objects: obs.localized_objects || {},
      ...((args.mode === "verified_v3" || args.mode === "dual_system")
        ? {
            spatial_relations: {
              relations: obs.spatial_relations?.relations || [],
              between_relations: obs.spatial_relations?.between_relations || [],
            },
          }
        : {}),
      ...(args.mode === "dual_system"
        ? {
            available_learned_skills: obs.available_learned_skills || [],
            attempted_learned_skills: obs.attempted_learned_skills || [],
          }
        : {}),
    };

    const userContent = [];
    const imgNotes = [];
    if (overviewUrl) {
      userContent.push({ type: "image_url", image_url: { url: overviewUrl } });
      imgNotes.push(`Image ${userContent.length}: live overview RGB`);
    }
    if (somUrl) {
      userContent.push({ type: "image_url", image_url: { url: somUrl } });
      imgNotes.push(`Image ${userContent.length}: Set-of-Mark (#0, #1, ...) overlay from localize_3d`);
    }
    if (cropUrl) {
      userContent.push({ type: "image_url", image_url: { url: cropUrl } });
      imgNotes.push(`Image ${userContent.length}: ZOOMED high-resolution candidate crop contact sheet (#0, #1, ... with WxDxH cm)`);
    }
    if (wristUrl) {
      userContent.push({ type: "image_url", image_url: { url: wristUrl } });
      imgNotes.push(`Image ${userContent.length}: close-up WRIST camera image from look_at`);
    }
    userContent.push({
      type: "text",
      text: `Current observation (robot_base frame):\n${JSON.stringify(stateSummary)}\n` +
        (imgNotes.length > 1 ? `Attached images: ${imgNotes.join(" | ")}.\n` : "") +
        `Choose the next single primitive or finish. Output strictly one JSON object.`,
    });

    const messages = [
      { role: "system", content: buildSystemPrompt(args.mode) },
      ...history.slice(-14),
      { role: "user", content: userContent },
    ];

    let llm;
    try {
      const temp = (lastHadParseError || lastHadRepeatQuery) ? 0.25 : 0.0;
      llm = await callVllm(args.vllmUrl, args.model, messages, temp);
      lastHadRepeatQuery = false;
    } catch (err) {
      trace.push({ step, error: `vllm_error: ${err.message}` });
      finalStatus = "llm_error";
      break;
    }
    totalPromptTokens += llm.usage.prompt_tokens || 0;
    totalCompletionTokens += llm.usage.completion_tokens || 0;
    totalLlmMs += llm.elapsedMs;

    let parsed;
    try {
      parsed = JSON.parse(stripJson(llm.content));
      lastHadParseError = false;
    } catch (err) {
      jsonParseErrors += 1;
      lastHadParseError = true;
      trace.push({ step, raw: llm.content.slice(0, 300), error: "json_parse_error", elapsedMs: llm.elapsedMs });
      history.push(
        { role: "user", content: `Step ${step} observation: tcp=${JSON.stringify(stateSummary.tcp_xyz)}, grip=${stateSummary.last_gripper_command}` },
        { role: "assistant", content: llm.content.slice(0, 300) },
        { role: "user", content: `PROTOCOL ERROR: Invalid JSON (${err.message}). Return ONLY a single valid JSON object.` },
      );
      continue;
    }

    history.push(
      { role: "user", content: `Step ${step} state: tcp=${JSON.stringify(stateSummary.tcp_xyz)}, grip=${stateSummary.last_gripper_command}(${stateSummary.gripper_normalized})` },
      { role: "assistant", content: JSON.stringify(parsed) },
    );

    if (parsed.decision === "finish") {
      if (args.mode === "baseline") {
        // Arm A: Unverified self-reported completion
        publicClaimedSuccess = true;
        finalStatus = "completed_unverified";
        trace.push({ step, decision: "finish", mode: "baseline", message: parsed.message, elapsedMs: llm.elapsedMs });
        break;
      }

      // Arm B: 3-valued public verification gate via runtime!
      // Verify using the exact public localized object & destination aliases so anti-FP checks the exact origin & open-vocab visual query!
      const verifyPreds = goal.all.map((c) => {
        if (c.predicate === "on") {
          return { ...c, object: targetObjAlias || c.object, support: destObjAlias || c.support };
        }
        if (c.predicate === "inside") {
          return { ...c, object: targetObjAlias || c.object, container: destObjAlias || c.container };
        }
        if (c.predicate === "moved") {
          return { ...c, object: movedObjAlias || targetObjAlias || c.object };
        }
        return c;
      });
      let verRes;
      try {
        // Run verify_state through the runtime plan + skill execution so it's recorded cleanly in episode trace!
        const planId = `p-ver-${step}`;
        const pResp = await apiReq(baseUrl, token, "POST", `/episodes/${epId}/plan`, {
          request_id: `plan-${planId}`,
          revision: epState.revision,
          plan: { nodes: [{ id: "verify_finish", skill: { name: "verify_state", arguments: { predicates: verifyPreds } }, depends_on: [] }] },
        });
        const freshObs = await apiReq(baseUrl, token, "GET", `/episodes/${epId}/observe`);
        const node = freshObs.system.task.nodes[0];
        const sResp = await apiReq(baseUrl, token, "POST", `/episodes/${epId}/skills`, {
          request_id: `skill-${planId}`,
          revision: freshObs.revision,
          state_id: freshObs.system.state_id,
          task_node: node.id,
          skill: { name: "verify_state", arguments: { predicates: verifyPreds } },
        });
        const { seg } = await waitSegmentDone(baseUrl, token, epId, sResp.segment_id);
        verRes = seg?.primitive_result || { status: "unknown", reason: "missing_verify_result" };
      } catch (err) {
        verRes = { status: "unknown", reason: err.message };
      }

      if (verRes.status === "verified") {
        publicClaimedSuccess = true;
        finalStatus = "completed_verified";
        trace.push({ step, decision: "finish", verification: verRes, elapsedMs: llm.elapsedMs });
        break;
      } else {
        verifyRejections += 1;
        trace.push({ step, decision: "finish_rejected", verification: verRes, elapsedMs: llm.elapsedMs });
        history.push({
          role: "user",
          content: `FINISH REJECTED by 3-valued public verifier (status=${verRes.status}): ${JSON.stringify(verRes.checks || verRes)}.\n` +
            `Do NOT call finish again until the physical failure or occlusion is resolved (e.g., retract_safe if occluded, re-localize, re-grasp or re-place if missed).`,
        });
        continue;
      }
    }

    if (parsed.decision !== "run_primitive" || !parsed.primitive?.name) {
      trace.push({ step, decision: parsed.decision, error: "invalid_decision_schema", elapsedMs: llm.elapsedMs });
      history.push({
        role: "user",
        content: `PROTOCOL ERROR: decision must be "run_primitive" (with primitive:{name,arguments}) or "finish".`,
      });
      continue;
    }

    const prim = parsed.primitive;
    if (args.mode === "baseline" && prim.name === "verify_state") {
      trace.push({ step, primitive: prim.name, arguments: prim.arguments, error: "verify_state_disabled_in_baseline", elapsedMs: llm.elapsedMs });
      history.push({ role: "user", content: `Primitive verify_state is not available in baseline mode. Choose an action/perception primitive or finish.` });
      continue;
    }
    if (prim.name === "localize_3d" && (args.mode === "verified_v3" || args.mode === "dual_system")) {
      const qKey = `${String(prim.arguments?.query || "").trim().toLowerCase()}|${prim.arguments?.camera || "overview"}`;
      if (failedQueries.has(qKey)) {
        lastHadRepeatQuery = true;
        trace.push({ step, reasoning: parsed.reasoning || null, primitive: prim.name, arguments: prim.arguments, error: "duplicate_failed_query_blocked", elapsedMs: llm.elapsedMs });
        history.push({
          role: "user",
          content: `QUERY GUARD: localize_3d(${JSON.stringify(prim.arguments)}) ALREADY returned no detections earlier! Do NOT repeat failed queries. Use a DIFFERENT broader visual category (e.g. "box", "bottle", "can", "package", "container") or select from already localized_objects: ${JSON.stringify(Object.keys(obs.localized_objects || {}))}.`,
        });
        continue;
      }
    }
    if (
      ((prim.name === "propose_contact" && prim.arguments?.mode === "grasp") || prim.name === "execute_grasp_transaction") &&
      typeof prim.arguments?.target === "string"
    ) {
      targetObjAlias = prim.arguments.target;
    }
    if (
      ((prim.name === "propose_contact" && prim.arguments?.mode === "place") || prim.name === "execute_place_transaction") &&
      typeof prim.arguments?.target === "string"
    ) {
      destObjAlias = prim.arguments.target;
    }
    if (
      ["execute_articulated_transaction", "execute_push_transaction"].includes(prim.name) &&
      typeof prim.arguments?.target === "string"
    ) {
      movedObjAlias = prim.arguments.target;
    }

    try {
      const planId = `p-${step}-${crypto.randomUUID().slice(0, 6)}`;
      await apiReq(baseUrl, token, "POST", `/episodes/${epId}/plan`, {
        request_id: `plan-${planId}`,
        revision: epState.revision,
        plan: { nodes: [{ id: `n${step}`, skill: { name: prim.name, arguments: prim.arguments || {} }, depends_on: [] }] },
      });
      const freshObs = await apiReq(baseUrl, token, "GET", `/episodes/${epId}/observe`);
      const node = freshObs.system.task.nodes[0];
      const sResp = await apiReq(baseUrl, token, "POST", `/episodes/${epId}/skills`, {
        request_id: `skill-${planId}`,
        revision: freshObs.revision,
        state_id: freshObs.system.state_id,
        task_node: node.id,
        skill: { name: prim.name, arguments: node.arguments },
      });
      const { seg } = await waitSegmentDone(baseUrl, token, epId, sResp.segment_id);
      const pres = seg?.primitive_result || { status: seg?.execution === "completed" ? "verified" : "failed", error: seg?.error };
      if (["verify_state", "execute_grasp_transaction", "execute_place_transaction", "execute_articulated_transaction", "execute_push_transaction"].includes(prim.name) && pres.status && pres.status !== "verified") {
        verifyStateFails += 1;
      }
      if (prim.name === "execute_learned_skill") {
        fastSkillAttempted = true;
        fastSkillWallSec += Number(pres.wall_sec || 0);
        if (pres.fast_skill_verified) {
          fastSkillVerified = true;
          if (pres.verified_target) targetObjAlias = pres.verified_target;
          if (pres.verified_dest) destObjAlias = pres.verified_dest;
        }
        lastSomRef = null;
        lastCropRef = null;
        lastWristRef = null;
      } else if (prim.name === "localize_3d") {
        if (pres.status !== "verified") {
          const qKey = `${String(prim.arguments?.query || "").trim().toLowerCase()}|${prim.arguments?.camera || "overview"}`;
          failedQueries.add(qKey);
        }
        if (pres.som_image_ref) lastSomRef = pres.som_image_ref;
        if (pres.crop_image_ref) lastCropRef = pres.crop_image_ref;
      } else if (prim.name === "look_at") {
        if (pres.wrist_image_ref) lastWristRef = pres.wrist_image_ref;
      } else if (["move_free", "move_compliant", "retract_safe", "control_ee", "execute_grasp_transaction", "execute_place_transaction", "execute_articulated_transaction", "execute_push_transaction"].includes(prim.name)) {
        lastSomRef = null; // clear stale SoM/crops after physical motion
        lastCropRef = null;
        lastWristRef = null;
        failedQueries.clear();
      }
      trace.push({
        step,
        reasoning: parsed.reasoning || parsed.message || null,
        primitive: prim.name,
        arguments: prim.arguments,
        execution: seg?.execution,
        result: pres,
        error: seg?.error || null,
        elapsedMs: llm.elapsedMs,
      });
      const histRes =
        (args.mode === "verified_v3" || args.mode === "dual_system") && prim.name === "localize_3d" && pres.spatial_relations
          ? {
              ...pres,
              spatial_relations: {
                relations: pres.spatial_relations.relations || [],
                between_relations: pres.spatial_relations.between_relations || [],
              },
            }
          : pres;
      history.push({
        role: "user",
        content: `Primitive ${prim.name} result: ${JSON.stringify(histRes)}${seg?.error ? ` | error=${seg.error}` : ""}`,
      });
    } catch (err) {
      trace.push({ step, primitive: prim.name, arguments: prim.arguments, error: err.message, elapsedMs: llm.elapsedMs });
      history.push({
        role: "user",
        content: `Primitive ${prim.name} REJECTED by runtime guard: ${err.message}. Fix arguments or strategy.`,
      });
    }
  }

  // Close episode cleanly (triggers final offline _private_score())
  await apiReq(baseUrl, token, "POST", `/episodes/${epId}/close`, {}).catch(() => {});

  // Read offline ground truth STRICTLY AFTER episode close
  const privPath = path.join(runtimeRoot, epId, "evaluation-private.jsonl");
  const privLines = (await fs.readFile(privPath, "utf8").catch(() => ""))
    .trim().split("\n").filter(Boolean).map((l) => JSON.parse(l));
  const lastPriv = privLines[privLines.length - 1] || {};
  const offlineSuccess = Boolean(lastPriv.check_success);
  const everSucceeded = privLines.some((r) => Boolean(r.check_success));
  const wallSec = Number(((Date.now() - epStarted) / 1000).toFixed(2));
  const decisions = trace.length;

  return {
    mode: args.mode,
    suite: args.suite,
    taskId,
    seed,
    language,
    episodeId: epId,
    finalStatus,
    publicClaimedSuccess,
    offlineSuccess,
    everSucceeded,
    falseCompletion: publicClaimedSuccess && !offlineSuccess,
    verifyRejections,
    verifyStateFails,
    jsonParseErrors,
    recoveredAfterVerifyFail: (verifyRejections > 0 || verifyStateFails > 0) && offlineSuccess,
    recoveredAfterReject: verifyRejections > 0 && offlineSuccess,
    fastSkillAttempted,
    fastSkillVerified,
    slowBrainRescue: fastSkillAttempted && !fastSkillVerified && offlineSuccess,
    fastSkillWallSec: Number(fastSkillWallSec.toFixed(2)),
    decisions,
    wallSec,
    avgLlmSec: decisions ? Number((totalLlmMs / decisions / 1000).toFixed(2)) : 0,
    totalPromptTokens,
    totalCompletionTokens,
    trace,
  };
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const armDir = path.join(args.out, `arm_${args.mode}`);
  await fs.rm(armDir, { recursive: true, force: true }).catch(() => {});
  await fs.mkdir(armDir, { recursive: true });
  const runtimeRoot = path.join(armDir, "runtime-records");
  await fs.mkdir(runtimeRoot, { recursive: true });
  const token = `libero-pilot-token-${crypto.randomUUID()}`;

  const serverProgram = `from agentic_cap.core import Manager
from agentic_cap.server import serve, runtime_provenance
from agentic_cap.libero_backend import LiberoBackend
import sys, json
mgr = Manager(sys.argv[1], lambda ep: LiberoBackend(ep, evaluation=True))
s = serve(mgr, '127.0.0.1', 0, sys.argv[2], runtime_provenance('libero'))
print(json.dumps({'port': s.server_address[1]}), flush=True)
s.serve_forever()`;

  const child = spawn(pyBin, ["-u", "-c", serverProgram, runtimeRoot, token], {
    cwd: capRuntime,
    env: {
      ...process.env,
      PYTHONPATH: capRuntime,
      MUJOCO_GL: "egl",
      PYOPENGL_PLATFORM: "egl",
      TABLETOP_UNIVERSAL_PRIMITIVES: "1",
      LIBERO_RECORD_DATASET: args.recordDataset ? "1" : "0",
      LIBERO_CAM_WIDTH: String(args.cameraWidth),
      LIBERO_CAM_HEIGHT: String(args.cameraHeight),
      ...(args.graspRim ? { LIBERO_GRASP_RIM: args.graspRim } : {}),
      ...(args.v2sScene ? { LIBERO_V2S_SCENE: args.v2sScene } : {}),
      ...(args.skillLibrary ? { LIBERO_SKILL_LIBRARY: args.skillLibrary } : {}),
    },
    stdio: ["ignore", "pipe", "pipe"],
  });

  let out = "", err = "";
  child.stdout.on("data", (b) => { out += b; });
  child.stderr.on("data", (b) => { err += b; });

  const results = [];
  try {
    for (let i = 0; i < 200 && !out.includes("\n"); i++) await delay(100);
    if (!out.includes("\n")) throw new Error("LIBERO runtime server failed to start: " + err);
    const { port } = JSON.parse(out.split("\n")[0]);
    const baseUrl = `http://127.0.0.1:${port}`;
    console.log(`[LIBERO Pilot] mode=${args.mode} suite=${args.suite} tasks=${args.tasks} seeds=${args.seeds} server=:${port}`);

    for (const taskId of args.tasks) {
      for (const seed of args.seeds) {
        console.log(`\n--- Running ${args.suite}:${taskId} seed=${seed} (${args.mode}) ---`);
        const res = await runSingleEpisode(args, baseUrl, token, runtimeRoot, taskId, seed);
        results.push(res);
        console.log(
          `Result ${args.suite}:${taskId} s=${seed} | status=${res.finalStatus} | ` +
          `claimed=${res.publicClaimedSuccess} | offlineSR=${res.offlineSuccess} | ` +
          `FCR=${res.falseCompletion} | rejects=${res.verifyRejections} | ` +
          `decisions=${res.decisions} | wall=${res.wallSec}s | tok=${res.totalPromptTokens + res.totalCompletionTokens}`
        );
        // Save incremental progress after every episode
        await fs.writeFile(path.join(armDir, `ep_t${taskId}_s${seed}.json`), JSON.stringify(res, null, 2));
      }
    }

    const n = results.length;
    const offlineSuccesses = results.filter((r) => r.offlineSuccess).length;
    const claimedSuccesses = results.filter((r) => r.publicClaimedSuccess).length;
    const falseCompletions = results.filter((r) => r.falseCompletion).length;
    const totalRejects = results.reduce((s, r) => s + r.verifyRejections, 0);
    const totalVerifyStateFails = results.reduce((s, r) => s + r.verifyStateFails, 0);
    const totalJsonParseErrors = results.reduce((s, r) => s + r.jsonParseErrors, 0);
    const recovered = results.filter((r) => r.recoveredAfterVerifyFail).length;

    const summary = {
      mode: args.mode,
      suite: args.suite,
      model: args.model,
      episodes: n,
      offlineSuccessCount: offlineSuccesses,
      offlineSuccessRate: n ? Number((offlineSuccesses / n).toFixed(4)) : 0,
      claimedSuccessCount: claimedSuccesses,
      falseCompletionCount: falseCompletions,
      falseCompletionRateOverClaimed: claimedSuccesses ? Number((falseCompletions / claimedSuccesses).toFixed(4)) : 0,
      falseCompletionRateOverAll: n ? Number((falseCompletions / n).toFixed(4)) : 0,
      totalVerifyRejections: totalRejects,
      totalVerifyStateFails,
      totalJsonParseErrors,
      recoveredAfterVerifyFailCount: recovered,
      fastSkillAttemptedCount: results.filter((r) => r.fastSkillAttempted).length,
      fastSkillVerifiedCount: results.filter((r) => r.fastSkillVerified).length,
      slowBrainRescueCount: results.filter((r) => r.slowBrainRescue).length,
      avgDecisions: n ? Number((results.reduce((s, r) => s + r.decisions, 0) / n).toFixed(2)) : 0,
      avgWallSec: n ? Number((results.reduce((s, r) => s + r.wallSec, 0) / n).toFixed(2)) : 0,
      avgLlmSec: n ? Number((results.reduce((s, r) => s + r.avgLlmSec, 0) / n).toFixed(2)) : 0,
      avgTotalTokens: n ? Math.round(results.reduce((s, r) => s + r.totalPromptTokens + r.totalCompletionTokens, 0) / n) : 0,
      episodesSummary: results.map(({ trace, ...rest }) => rest),
    };
    await fs.writeFile(path.join(armDir, "summary.json"), JSON.stringify(summary, null, 2));
    console.log("\n=== SUMMARY ===\n" + JSON.stringify(summary, null, 2));
  } finally {
    child.kill();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
