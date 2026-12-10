#!/usr/bin/env node
// Live end-to-end smoke test: embuddies S2 + local Thor Qwen3.8-27B-FP8 + Python Runtime (TABLETOP_UNIVERSAL_PRIMITIVES=1)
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

const folder = await fs.mkdtemp(path.join(os.tmpdir(), "qwen38-live-"));
const token = "qwen38-live-smoke-token";
const serverProgram = `from agentic_cap.core import Manager
from agentic_cap.server import serve
from agentic_cap.tabletop_fixture import TabletopFixtureBackend
import sys, json
s = serve(Manager(sys.argv[1], TabletopFixtureBackend), '127.0.0.1', 0, sys.argv[2])
print(json.dumps({'port': s.server_address[1]}), flush=True)
s.serve_forever()`;

const child = spawn(pyBin, ["-u", "-c", serverProgram, path.join(folder, "runtime"), token], {
  cwd: capRuntime,
  env: { ...process.env, PYTHONPATH: capRuntime, TABLETOP_UNIVERSAL_PRIMITIVES: "1" },
  stdio: ["ignore", "pipe", "pipe"],
});

let out = "", err = "";
child.stdout.on("data", (b) => { out += b; });
child.stderr.on("data", (b) => { err += b; });

let coordinator;
try {
  for (let i = 0; i < 100 && !out.includes("\n"); i++) await delay(100);
  if (!out.includes("\n")) throw new Error("Python fixture failed to start: " + err);
  const { port } = JSON.parse(out.split("\n")[0]);
  const client = new RuntimeClient(`http://127.0.0.1:${port}`, token);
  const qwenChannel = materializeChannel("local-qwen", {
    model: process.env.QWEN_MODEL || "Qwen/Qwen3.8-27B-FP8",
    reasoningEffort: process.env.QWEN_REASONING || "off",
  });

  const startedAt = Date.now();
  coordinator = new RobotCoordinator({
    root: path.join(folder, "workbench"),
    client,
    configuration: async () => ({ channel: "local-qwen", active: qwenChannel, channels: { "local-qwen": qwenChannel } }),
  });

  await coordinator.start({
    task: "tabletop",
    scene: "tabletop_v1",
    seed: 201,
    text: "把蓝色方块(block_a)放到灰色支撑台(platform)上，最后保持空夹爪。",
  });
  await coordinator.loopPromise;

  const totalSec = ((Date.now() - startedAt) / 1000).toFixed(2);
  const logLines = (await fs.readFile(path.join(coordinator.recordDir, "workbench.jsonl"), "utf8"))
    .trim().split("\n").map((l) => JSON.parse(l));
  const responses = logLines.filter((r) => r.kind === "model_response");
  const protocolErrors = logLines.filter((r) => r.kind === "model_decision_error" || r.kind === "model_protocol_error");
  const summary = {
    model: qwenChannel.model,
    reasoningEffort: qwenChannel.reasoningEffort,
    finalStatus: coordinator.state.status,
    verification: coordinator.state.verification?.status,
    totalWallSeconds: Number(totalSec),
    decisions: responses.length,
    avgDecisionSeconds: responses.length ? Number((responses.reduce((s, r) => s + r.elapsed_ms, 0) / responses.length / 1000).toFixed(2)) : 0,
    totalPromptTokens: responses.reduce((s, r) => s + (r.response?.usage?.prompt_tokens || 0), 0),
    totalCompletionTokens: responses.reduce((s, r) => s + (r.response?.usage?.completion_tokens || 0), 0),
    perTurn: responses.map((r, i) => ({
      turn: i + 1,
      elapsedSec: Number((r.elapsed_ms / 1000).toFixed(2)),
      promptTokens: r.response?.usage?.prompt_tokens,
      completionTokens: r.response?.usage?.completion_tokens,
      contentPreview: (r.response?.choices?.[0]?.message?.content || "").slice(0, 140),
    })),
    executedSegments: coordinator.state.history.map((h) => ({
      skill: h.skill?.name,
      execution: h.execution,
      nodeVerification: h.node_verification?.status,
    })),
    protocolErrors: protocolErrors.length,
    error: coordinator.state.error || null,
  };
  console.log(JSON.stringify(summary, null, 2));
} finally {
  if (coordinator) await coordinator.close().catch(() => {});
  child.kill();
  await fs.rm(folder, { recursive: true, force: true }).catch(() => {});
}
