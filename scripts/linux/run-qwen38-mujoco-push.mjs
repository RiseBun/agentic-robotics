#!/usr/bin/env node
// Real MuJoCo + SAM3 + cuRobo + local Thor Qwen3.8-27B-FP8 unseen push test with public `moved` predicate.
import fs from "node:fs/promises";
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

const outDir = path.join(repoRoot, "research", "qwen38_local_mujoco_push_20261210");
await fs.rm(outDir, { recursive: true, force: true }).catch(() => {});
await fs.mkdir(outDir, { recursive: true });
const runtimeRoot = path.join(outDir, "runtime-records");
await fs.mkdir(runtimeRoot, { recursive: true });
const token = "qwen38-mujoco-push-token-2026";

const serverProgram = `from agentic_cap.core import Manager
from agentic_cap.server import serve
from agentic_cap.tabletop_backend import TabletopBackend
import sys, json
s = serve(Manager(sys.argv[1], lambda ep: TabletopBackend(ep, evaluation=True)), '127.0.0.1', 0, sys.argv[2])
print(json.dumps({'port': s.server_address[1]}), flush=True)
s.serve_forever()`;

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

let coordinator;
try {
  for (let i = 0; i < 150 && !out.includes("\n"); i++) await delay(100);
  if (!out.includes("\n")) throw new Error("MuJoCo Runtime failed to start: " + err);
  const { port } = JSON.parse(out.split("\n")[0]);
  const client = new RuntimeClient(`http://127.0.0.1:${port}`, token);
  const qwenChannel = materializeChannel("local-qwen", {
    model: "Qwen/Qwen3.8-27B-FP8",
    reasoningEffort: "off",
  });
  const startedAt = Date.now();
  coordinator = new RobotCoordinator({
    root: path.join(outDir, "wb-push"),
    client,
    configuration: async () => ({ channel: "local-qwen", active: qwenChannel, channels: { "local-qwen": qwenChannel } }),
  });

  await coordinator.start({
    task: "tabletop",
    scene: "tabletop_v1",
    seed: 201,
    text: "不要抓起蓝色方块(block_a)。请把目标设为 block_a 水平位移至少 3 厘米（moved 谓词）且最后保持空夹爪（empty_gripper），并用通用原语先定位并获取 push 候选，再合拢夹爪从侧面贴近并水平推动 block_a，最后安全撤离并打开夹爪。",
  });
  await coordinator.loopPromise;

  const finalStatus = coordinator.state.status;
  const publicVerification = coordinator.state.verification;
  const episodeId = coordinator.state.episode?.id;
  await coordinator.close().catch(() => {});

  const totalSec = Number(((Date.now() - startedAt) / 1000).toFixed(2));
  const logLines = (await fs.readFile(path.join(coordinator.recordDir, "workbench.jsonl"), "utf8"))
    .trim().split("\n").filter(Boolean).map((l) => JSON.parse(l));
  const responses = logLines.filter((r) => r.kind === "model_response");
  const planRejects = logLines.filter((r) => r.kind === "plan_rejected").map((r) => r.error);

  const privPath = path.join(runtimeRoot, episodeId, "evaluation-private.jsonl");
  const rows = (await fs.readFile(privPath, "utf8").catch(() => "")).trim().split("\n").filter(Boolean).map((l) => JSON.parse(l));
  const first = rows[0]?.objects?.block_a?.position;
  const last = rows[rows.length - 1]?.objects?.block_a?.position;
  const dispXyMm = first && last ? Number((Math.hypot(last[0] - first[0], last[1] - first[1]) * 1000).toFixed(2)) : null;

  const summary = {
    case: "unseen_push_moved_seed201",
    episodeId,
    finalStatus,
    publicVerification,
    totalWallSeconds: totalSec,
    decisions: responses.length,
    avgDecisionSeconds: responses.length ? Number((responses.reduce((s, r) => s + r.elapsed_ms, 0) / responses.length / 1000).toFixed(2)) : 0,
    totalPromptTokens: responses.reduce((s, r) => s + (r.response?.usage?.prompt_tokens || 0), 0),
    totalCompletionTokens: responses.reduce((s, r) => s + (r.response?.usage?.completion_tokens || 0), 0),
    planRejects,
    executedSegments: coordinator.state.history.map((h) => ({
      skill: h.skill?.name,
      arguments: h.skill?.arguments,
      execution: h.execution,
      nodeVerification: h.node_verification?.status,
      error: h.error || null,
      primitiveStatus: h.primitive_result?.status,
    })),
    offlinePhysical: {
      samples: rows.length,
      startPos: first ? first.map((v) => Number(v.toFixed(4))) : null,
      endPos: last ? last.map((v) => Number(v.toFixed(4))) : null,
      displacementXyMm: dispXyMm,
      finalGripperCommand: rows[rows.length - 1]?.gripper_command,
    },
    error: coordinator.state.error || null,
  };
  await fs.writeFile(path.join(outDir, "summary.json"), JSON.stringify(summary, null, 2));
  console.log(JSON.stringify(summary, null, 2));
} finally {
  if (coordinator) await coordinator.close().catch(() => {});
  child.kill();
}
