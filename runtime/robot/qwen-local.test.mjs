import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createConfigStore } from '../config-store.mjs';
import { compactModelContext, parseDecision, requestDecision } from './model.mjs';
import { stripReasoningTags } from './tabletop-model.mjs';

const runtimeRoot = fileURLToPath(new URL('../', import.meta.url));

test('stripReasoningTags and parsers handle Qwen3.8 <think> blocks cleanly', () => {
  const raw = `<think>
Let me inspect the tabletop scene first.
The red button is visible on the left.
</think>
\`\`\`json
{"decision":"observe","message":"Inspecting scene","subgoal":"Observe","remaining_steps":[],"goal":{"all":[{"predicate":"empty_gripper"}]}}
\`\`\``;
  assert.ok(stripReasoningTags(raw).startsWith('{'));
  const parsed = parseDecision(raw, { scenario: 'tabletop', mode: 'interpretation' });
  assert.equal(parsed.decision, 'observe');
  assert.equal(parsed.goal.all[0].predicate, 'empty_gripper');

  const legacyRaw = `<think>reasoning</think>{"decision":"finish","message":"done","subgoal":"done","remaining_steps":[]}`;
  const legacyParsed = parseDecision(legacyRaw, { scenario: 'cube_lifting' });
  assert.equal(legacyParsed.decision, 'finish');
});

test('built-in local-qwen channel allows loopback HTTP while custom channels keep SSRF guards', async () => {
  const temp = await fs.mkdtemp(path.join(os.tmpdir(), 'qwen-channel-'));
  try {
    const store = createConfigStore(runtimeRoot, temp);
    const initial = await store.read();
    assert.ok(initial.channels['local-qwen'], 'local-qwen preset should be built-in');
    assert.equal(initial.channels['local-qwen'].model, 'Qwen/Qwen3.8-27B-FP8');
    assert.equal(initial.channels['local-qwen'].baseURL, 'http://127.0.0.1:8000/v1');
    assert.equal(initial.channels['local-qwen'].localLoopback, true);

    const updated = await store.update({
      activeChannel: 'local-qwen',
      channelPatch: { id: 'local-qwen', baseURL: 'http://127.0.0.1:8001/v1', model: 'Qwen/Qwen3.8-27B' },
    });
    assert.equal(updated.channel, 'local-qwen');
    assert.equal(updated.active.baseURL, 'http://127.0.0.1:8001/v1');

    await assert.rejects(
      () => store.update({
        channelPatch: { id: 'custom-1', baseURL: 'http://127.0.0.1:8000/v1', models: ['Qwen/Qwen3.8-27B'] },
      }),
      /HTTPS/,
    );
  } finally {
    await fs.rm(temp, { recursive: true, force: true });
  }
});

test('local Qwen3.8 request omits required cloud key, passes enable_thinking toggle, and compacts context', async () => {
  const verboseFacts = {};
  for (let i = 0; i < 20; i++) {
    verboseFacts[`visible:obj_${i}`] = {
      status: 'verified',
      result: { status: 'verified', reason: 'public_rgbd_visible_surface_measured_in_frame', details: 'x'.repeat(200) },
      source: { evidence_ref: 'ev-1', captured_at: 123456.7, control_step: 100 },
    };
  }
  verboseFacts.goal = { status: 'unknown', result: { status: 'unknown', reason: 'support_occluded' } };

  const bigContext = {
    mode: 'execution',
    scenario: 'tabletop',
    user_goal: 'Move blue block to platform',
    system_description: { schema: 2, primitives: { localize_3d: {}, move_compliant: {} } },
    latest_observation: { evidence_ref: 'ev-1', system: { duplicate_blob: 'y'.repeat(2000) } },
    robot_system: {
      contract_version: 2,
      state_id: 'a'.repeat(64),
      description: { schema: 2, duplicate_desc: 'z'.repeat(2000) },
      world: { fresh: true, facts: verboseFacts },
      task: { nodes: [{ id: '1:p1_loc', status: 'ready' }] },
    },
    recent_attempts: Array.from({ length: 6 }, (_, i) => ({
      id: `seg-${i}`,
      execution: 'completed',
      code: 'x=1',
      huge_extra: 'w'.repeat(1000),
      node_verification: { status: 'verified', reason: 'ok', conditions: ['big'] },
    })),
  };

  const compacted = compactModelContext(bigContext);
  assert.ok(JSON.stringify(compacted).length < JSON.stringify(bigContext).length * 0.35);
  assert.equal(compacted.robot_system.state_id, 'a'.repeat(64));
  assert.equal(compacted.robot_system.world.facts['visible:obj_0'], 'verified');
  assert.deepEqual(compacted.robot_system.world.facts.goal, { status: 'unknown', reason: 'support_occluded' });
  assert.equal(compacted.recent_attempts.length, 4);

  let capturedBody, capturedHeaders;
  const fakeFetch = async (_url, init) => {
    capturedHeaders = init.headers;
    capturedBody = JSON.parse(init.body);
    return {
      ok: true,
      status: 200,
      json: async () => ({
        choices: [{ message: { content: '<think>brief</think>{"decision":"finish","message":"verified","subgoal":"done","remaining_steps":[]}' } }],
      }),
    };
  };

  const records = [];
  const decision = await requestDecision(
    {
      id: 'local-qwen',
      api: 'openai-completions',
      baseURL: 'http://127.0.0.1:8000/v1',
      model: 'Qwen/Qwen3.8-27B-FP8',
      reasoningEffort: 'off',
      apiKey: '',
    },
    bigContext,
    [],
    new AbortController().signal,
    async (kind, val) => records.push({ kind, val }),
    fakeFetch,
  );
  assert.equal(decision.decision, 'finish');
  assert.equal(capturedHeaders.Authorization, undefined);
  assert.deepEqual(capturedBody.chat_template_kwargs, { enable_thinking: false });
  assert.ok(capturedBody.messages[1].content[0].text.length < JSON.stringify(bigContext).length * 0.4);
});
