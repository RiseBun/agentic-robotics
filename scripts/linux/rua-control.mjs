import { setTimeout as delay } from "node:timers/promises";

// Runtime status may remain "ready" while active_segment still owns the arm.
export async function waitForIdleSegment(read, segmentId, deadline, now = Date.now, pause = delay) {
  for (;;) {
    const remaining = deadline - now();
    if (remaining <= 0) throw new Error("Episode time budget exhausted during " + segmentId);
    const ep = await read(AbortSignal.timeout(remaining));
    const seg = ep.segments?.[segmentId];
    if (["closed", "failed", "budget_exhausted"].includes(ep.status)) {
      throw new Error("Episode ended during " + segmentId + " (" + ep.status + ")");
    }
    if (!ep.active_segment && seg?.execution && seg.execution !== "running") {
      return { ep, seg };
    }
    await pause(Math.min(200, remaining));
  }
}
