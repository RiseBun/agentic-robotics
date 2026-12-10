#!/usr/bin/env node
// Live REAL MuJoCo + SAM3 + GraspNet + cuRobo + local Thor Qwen3.8-27B-FP8 evaluation:
//   Task A: Classic tabletop support placement (block_a -> platform, empty_gripper)
//   Task B: Unseen universal-primitive push task (localize_3d -> propose_contact(push) -> move_free -> move_compliant -> retract_safe)
import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { spawn } from "node:child_process";
import { setTimeout as delay } from "node:timers/promises";
import { fileURLToPath } from "node:url";
import { RobotCoordinator } from "../../runtime/robot/coordinator.mjs";
import { RuntimeClient } from "../../runtime/robot/runtime-client.mjs";
import { materializeChannel } from "../../runtime/channels.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, "../..");
const capRuntime = path.join(repoRoot, "cap-runtime");
const pyBin = path.join(repoRoot, ".venv", "bin", "python");

const outDir = path.join(repoRoot, "research", "qwen38_local_mujoco_eval_20261210");
await fs.mkdir(outDir, { recursive: true });
const token = "qwen38-mujoco-eval-token-2026";

const serverProgram = `from agentic_cap.core import Manager
from agentic_cap.server import serve
from agentic_cap.tabletop_backend import TabletopBackend
import sys, json
s = serve(Manager(sys.argv[1], lambda ep: TabletopBackend(ep, evaluation=True)), '127.0.0.1', 0, sys.argv[2])
print(json.dumps({'port': s.server_address[1]}), flush=True)
s.serve_forever()`;

const runtimeRoot = path.join(outDir, "runtime-records");
await fs.mkdir(runtimeRoot, { recursive: true });

const child = spawn(pyBin, ["-u", "-c", serverProgram, runtimeRoot, token], {
  cwd: capRuntime,
  env: {
    ...process.env,
    PYTHONPATH: capRuntime,
    MUJOCO_GL: "egl",
    JAX_PLATFORMS: "cpu",
    TABLETOP_UNIVERSAL_PRIMITIVES: "1",
    TABLETOP_MULTIVIEW: "1",
    TABLETOP_EDGE_SUPPORT: "1",
  },
  stdio: ["ignore", "pipe", "pipe"],
});

let out = "", err = "";
child.stdout.on("data", (b) => { out += b; });
child.stderr.on("data", (b) => { err += b; });

async function readPrivateDisplacement(episodeId, objectName) {
  const privPath = path.join(runtimeRoot, episodeId, "evaluation-private.jsonl");
  const raw = await fs.readFile(privPath, "utf8").catch(() => "");
  const rows = raw.trim().split("\n").filter(Boolean).map((l) => JSON.parse(l));
  if (!rows.length) return { samples: 0 };
  const first = rows[0].objects?.[objectName]?.position;
  const last = rows[rows.length - 1].objects?.[objectName]?.position;
  const plat = rows[rows.length - 1].objects?.platform?.position;
  let dispMm = null;
  if (first && last) {
    dispMm = Number((Math.hypot(last[0] - first[0], last[1] - first[1], last[2] - first[2]) * 1000).toFixed(2));
  }
  const onPlatform = Boolean(
    last && plat &&
    Math.abs(last[0] - plat[0]) < 0.08 &&
    Math.abs(last[1] - plat[1]) < 0.08 &&
    last[2] > plat[2] + 0.02
  );
  return {
    samples: rows.length,
    startPos: first ? first.map((v) => Number(v.toFixed(4))) : null,
    endPos: last ? last.map((v) => Number(v.toFixed(4))) : null,
    displacementMm: dispMm,
    blockOnPlatformApprox: onPlatform,
    finalGripperCommand: rows[rows.length - 1].gripper_command,
  };
}

async function runCase(name, text, seed = 201) {
  const client = new RuntimeClient(`http://127.0.0.1:${port}`, token);
  const qwenChannel = materializeChannel("local-qwen", {
    model: "Qwen/Qwen3.8-27B-FP8",
    reasoningEffort: "off",
  });
  const wbRoot = path.join(outDir, `wb-${name}`);
  const startedAt = Date.now();
  const coordinator = new RobotCoordinator({
    root: wbRoot,
    client,
    configuration: async () => ({ channel: "local-qwen", active: qwenChannel, channels: { "local-qwen": qwenChannel } }),
  });
  try {
    await coordinator.start({ task: "tabletop", scene: "tabletop_v1", seed, text });
    await coordinator.loopPromise;
  } finally {
    await coordinator.close().catch(() => {});
  }
  const episodeId = coordinator.state.episode?.id;
  const totalSec = Number(((Date.now() - startedAt) / 1000).toFixed(2));
  const logLines = (await fs.readFile(path.join(coordinator.recordDir, "workbench.jsonl"), "utf8"))
    .trim().split("\n").filter(Boolean).map((l) => JSON.parse(l));
  const responses = logLines.filter((r) => r.kind === "model_response");
  const priv = episodeId ? await readPrivateDisplacement(episodeId, "block_a") : null;
  return {
    case: name,
    episodeId,
    finalStatus: coordinator.state.status,
    publicVerification: coordinator.state.verification?.status,
    totalWallSeconds: totalSec,
    decisions: responses.length,
    avgDecisionSeconds: responses.length ? Number((responses.reduce((s, r) => s + r.elapsed_ms, 0) / responses.length / 1000).toFixed(2)) : 0,
    totalPromptTokens: responses.reduce((s, r) => s + (r.response?.usage?.prompt_tokens || 0), 0),
    totalCompletionTokens: responses.reduce((s, r) => s + (r.response?.usage?.completion_tokens || 0), 0),
    executedSegments: coordinator.state.history.map((h) => ({
      skill: h.skill?.name,
      arguments: h.skill?.arguments,
      execution: h.execution,
      nodeVerification: h.node_verification?.status,
      error: h.error || null,
      primitiveResult: h.primitive_result ? { status: h.primitive_result.status, primitive: h.primitive_result.primitive, reason: h.primitive_result.reason } : undefined,
    })),
    offlinePhysical: priv,
    error: coordinator.state.error || null,
  };
}

let port;
try {
  for (let i = 0; i < 150 && !out.includes("\n"); i++) await delay(100);
  if (!out.includes("\n")) throw new Error("MuJoCo Runtime failed to start: " + err);
  port = JSON.parse(out.split("\n")[0]).port;

  const resClassic = await runCase(
    "classic_support_seed201",
    "把蓝色方块(block_a)放到灰色支撑台(platform)上，最后保持空夹爪。",
    201,
  );
  console.log("=== CLASSIC RESULT ===");
  console.log(JSON.stringify(resClassic, null, 2));

  const resPush = await runCase(
    "unseen_push_primitives_seed201",
    "不要抓起蓝色方块(block_a)。请使用通用原语（localize_3d、propose_contact(mode='push')、move_free、move_compliant、retract_safe），在不抓取的情况下把蓝色方块沿桌面水平轻轻推动约 5 厘米，最后保持空夹爪并 finish。",
    201,
  );
  console.log("=== UNSEEN PUSH RESULT ===");
  console.log(JSON.stringify(resPush, null, 2));

  await fs.writeFile(
    path.join(outDir, "summary.json"),
    JSON.stringify({ classic: resClassic, unseen_push: resPush }, null, 2),
  );
} finally {
  child.kill();
}
