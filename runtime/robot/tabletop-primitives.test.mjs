import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawn } from 'node:child_process';
import { setTimeout as delay } from 'node:timers/promises';
import { parseDecision, promptForContext } from './model.mjs';
import { RobotCoordinator } from './coordinator.mjs';
import { RuntimeClient } from './runtime-client.mjs';

const capRuntime = fileURLToPath(new URL('../../cap-runtime/', import.meta.url));

test('prompt advertises universal primitives only when runtime capability manifest includes them', () => {
  const withoutPrims = promptForContext({ scenario: 'tabletop', system_description: { schema: 2 } });
  assert.doesNotMatch(withoutPrims, /Universal upper-body primitives are enabled/);

  const withPrims = promptForContext({
    scenario: 'tabletop',
    system_description: { schema: 2, primitives: { localize_3d: {}, move_compliant: {} } },
  });
  assert.match(withPrims, /Universal upper-body primitives are enabled/);
  assert.match(withPrims, /Never call bimanual primitives on a single-arm robot/);
});

test('tabletop parser accepts universal primitive plans and skill dispatches', () => {
  const base = { message: 'compose press sequence', subgoal: 'press button', remaining_steps: [] };
  const state_id = 'b'.repeat(64);
  const task_node = '1:p1_press';
  const planned = parseDecision(JSON.stringify({
    ...base,
    decision: 'propose_plan',
    plan: {
      nodes: [
        { id: 'loc', skill: { name: 'localize_3d', arguments: { query: 'red button' } }, depends_on: [] },
        { id: 'press', skill: { name: 'move_compliant', arguments: { arm: 'primary', delta_xyz: [0, 0, -0.05], frame: 'world' } }, depends_on: ['loc'] },
      ],
    },
  }), { scenario: 'tabletop' });
  assert.equal(planned.plan.nodes.length, 2);

  const dispatched = parseDecision(JSON.stringify({
    ...base,
    decision: 'run_skill',
    state_id,
    task_node,
    skill: { name: 'move_compliant', arguments: { arm: 'primary', delta_xyz: [0, 0, -0.05], frame: 'world' } },
  }), { scenario: 'tabletop' });
  assert.equal(dispatched.skill.name, 'move_compliant');
});

test('S2 coordinator executes capability-gated universal primitive plan over HTTP', async () => {
  const folder = await fs.mkdtemp(path.join(os.tmpdir(), 'universal-prims-'));
  const token = 'universal-primitives-test-token';
  const program = `from agentic_cap.core import Manager
from agentic_cap.server import serve
from agentic_cap.tabletop_fixture import TabletopFixtureBackend
import sys, json
s = serve(Manager(sys.argv[1], TabletopFixtureBackend), '127.0.0.1', 0, sys.argv[2])
print(json.dumps({'port': s.server_address[1]}), flush=True)
s.serve_forever()`;
  const child = spawn(
    process.env.ROBOT_TEST_PYTHON || 'python',
    ['-u', '-c', program, path.join(folder, 'runtime'), token],
    {
      cwd: capRuntime,
      windowsHide: true,
      env: { ...process.env, PYTHONPATH: capRuntime, TABLETOP_UNIVERSAL_PRIMITIVES: '1' },
      stdio: ['ignore', 'pipe', 'pipe'],
    },
  );
  let output = '', errors = '', failure;
  child.on('error', err => { failure = err; });
  child.stdout.on('data', b => { output += b; });
  child.stderr.on('data', b => { errors += b; });
  let coordinator;
  try {
    for (let i = 0; i < 150 && !output.includes('\n'); i++) {
      if (failure || child.exitCode !== null) throw failure || new Error(errors);
      await delay(100);
    }
    assert.ok(output.includes('\n'), 'Python fixture did not start: ' + errors);
    const client = new RuntimeClient('http://127.0.0.1:' + JSON.parse(output.split('\n')[0]).port, token);
    const sysDesc = await client.request('/system');
    assert.ok(sysDesc.capabilities, 'GET /system should expose capabilities manifest');
    assert.ok(sysDesc.primitives.move_compliant, 'move_compliant should be advertised');
    assert.equal(sysDesc.primitives.move_sync, undefined, 'bimanual move_sync should be gated off on single-arm Panda');

    coordinator = new RobotCoordinator({
      root: path.join(folder, 'workbench'),
      client,
      configuration: async () => ({ active: {} }),
      model: async (_channel, ctx) => {
        const b = { message: 'primitive step', subgoal: 'press', remaining_steps: [] };
        if (ctx.mode === 'interpretation') {
          return { ...b, decision: 'observe', goal: { all: [{ predicate: 'empty_gripper' }] } };
        }
        assert.ok(ctx.system_description?.primitives?.localize_3d);
        const nodes = ctx.robot_system.task.nodes;
        if (!nodes.length) {
          return {
            ...b,
            decision: 'propose_plan',
            plan: {
              nodes: [
                { id: 'loc', skill: { name: 'localize_3d', arguments: { query: 'red button' } }, depends_on: [] },
                { id: 'press', skill: { name: 'move_compliant', arguments: { arm: 'primary', delta_xyz: [0, 0, -0.04], frame: 'world' } }, depends_on: ['loc'] },
              ],
            },
          };
        }
        const ready = nodes.find(n => n.status === 'ready');
        if (ready) {
          return {
            ...b,
            decision: 'run_skill',
            state_id: ctx.robot_system.state_id,
            task_node: ready.id,
            skill: { name: ready.skills[0], arguments: ready.arguments },
          };
        }
        return { ...b, decision: 'finish' };
      },
    });
    await coordinator.start({ task: 'tabletop', scene: 'tabletop_v1', seed: 201, text: 'Press the red button and keep gripper empty' });
    await coordinator.loopPromise;
    assert.equal(coordinator.state.status, 'completed');
    assert.equal(coordinator.state.verification.status, 'verified');
    assert.equal(coordinator.state.history.length, 2);
  } finally {
    if (coordinator) await coordinator.close().catch(() => {});
    child.kill();
    await fs.rm(folder, { recursive: true, force: true }).catch(() => {});
  }
});
