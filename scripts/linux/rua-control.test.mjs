import assert from "node:assert/strict";
import test from "node:test";
import { waitForIdleSegment } from "./rua-control.mjs";

function state(execution, active = "id") {
  return {status: "ready", active_segment: active, segments: {id: {execution}}};
}

test("a long grasp returns its actual outcome after 182s, once the arm is idle", async () => {
  let elapsed = 0;
  const read = async () => elapsed < 182000 ? state("running") : state("failed", null);
  const {seg} = await waitForIdleSegment(read, "id", 600000, () => elapsed, async () => { elapsed += 1000; });
  assert.equal(seg.execution, "failed");
  assert.equal(elapsed, 182000);
});

test("a completed record with an active owner cannot admit another request", async () => {
  let n = 0;
  const read = async () => state("completed", ++n === 1 ? "id" : null);
  const {seg} = await waitForIdleSegment(read, "id", Date.now() + 1000, Date.now, async () => {});
  assert.equal(seg.execution, "completed");
  assert.equal(n, 2);
});

test("a stalled motion cannot extend the episode deadline", async () => {
  let elapsed = 0;
  await assert.rejects(waitForIdleSegment(async () => state("running"), "id", 390,
    () => elapsed, async ms => { elapsed += ms; }), /time budget/);
  assert.equal(elapsed, 390);
});

test("runtime termination prevents use of stale results", async () => {
  for (const status of ["closed", "budget_exhausted", "failed"]) {
    await assert.rejects(waitForIdleSegment(async () => ({...state("completed", null), status}),
      "id", Date.now() + 1000), /Episode ended/);
  }
});
