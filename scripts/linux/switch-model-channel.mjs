#!/usr/bin/env node
// Switch active embuddies model channel cleanly (e.g. local-qwen <-> gc) without touching secrets.json.
import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { BUILTIN_IDS, findPreset, materializeChannel } from "../../runtime/channels.mjs";

const dataRoot =
  process.env.EMBUDDIES_DATA_ROOT ||
  path.join(os.homedir(), ".local", "share", "agentic-robotics", "data");
const configPath = path.join(dataRoot, "config.json");

const args = process.argv.slice(2);
const action = args[0] || "status";
const modelOverride = args[1];

let raw = {};
try {
  raw = JSON.parse(await fs.readFile(configPath, "utf8"));
} catch (error) {
  if (error?.code !== "ENOENT") throw error;
}
const storedChannels = { ...(raw.channels || {}) };
const allIds = [...new Set([...BUILTIN_IDS, ...Object.keys(storedChannels)])];
const resolved = Object.fromEntries(
  allIds.map((id) => [id, materializeChannel(id, storedChannels[id] || {})]),
);

if (action === "status") {
  const activeId = resolved[raw.channel] ? raw.channel : "gc";
  const active = resolved[activeId];
  console.log(
    JSON.stringify(
      {
        configPath,
        activeChannel: activeId,
        activeModel: active?.model,
        activeBaseURL: active?.baseURL,
        api: active?.api,
        reasoningEffort: active?.reasoningEffort,
        availableChannels: allIds.map((id) => ({
          id,
          model: resolved[id].model,
          baseURL: resolved[id].baseURL,
          localLoopback: Boolean(resolved[id].localLoopback),
        })),
      },
      null,
      2,
    ),
  );
  process.exit(0);
}

if (!resolved[action]) {
  console.error(`Unknown channel: ${action}. Available: ${allIds.join(", ")}`);
  process.exit(1);
}

const preset = findPreset(action);
const entry = { ...(storedChannels[action] || {}) };
if (preset) {
  entry.label = entry.label || preset.label;
  entry.baseURL = entry.baseURL || preset.baseURL;
  entry.api = entry.api || preset.api;
  entry.model = modelOverride || entry.model || preset.defaultModel;
  entry.reasoningEffort = entry.reasoningEffort || preset.defaultReasoningEffort || "off";
} else if (modelOverride) {
  entry.model = modelOverride;
}
storedChannels[action] = entry;

const next = {
  version: 2,
  provider: raw.provider || "embuddies-native",
  channel: action,
  workspace: raw.workspace || undefined,
  channels: storedChannels,
  updatedAt: new Date().toISOString(),
};
await fs.mkdir(dataRoot, { recursive: true });
const tmp = `${configPath}.${process.pid}.tmp`;
await fs.writeFile(tmp, JSON.stringify(next, null, 2), "utf8");
await fs.rename(tmp, configPath);

const finalChannel = materializeChannel(action, storedChannels[action]);
console.log(
  JSON.stringify(
    {
      switchedTo: action,
      model: finalChannel.model,
      baseURL: finalChannel.baseURL,
      api: finalChannel.api,
      reasoningEffort: finalChannel.reasoningEffort,
      secretsTouched: false,
    },
    null,
    2,
  ),
);
