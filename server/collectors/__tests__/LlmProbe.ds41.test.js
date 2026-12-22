/**
 * Unit tests for ds41-serve (ds41-fast, janght-cuda) detection and metrics.
 */
import { test } from "node:test";
import { strict as assert } from "node:assert";
import { LlmProbe } from "../LlmProbe.js";

const metrics = ({ emitted = 100, kv = 2560, active = 1, queued = 0, slots } = {}) => `# TYPE ds41_draft_tokens_total counter
ds41_draft_tokens_total 200
# TYPE ds41_accepted_tokens_total counter
ds41_accepted_tokens_total 150
# TYPE ds41_emitted_tokens_total counter
ds41_emitted_tokens_total ${emitted}
# TYPE ds41_active_slots gauge
ds41_active_slots ${active}
# TYPE ds41_queue_depth gauge
ds41_queue_depth ${queued}
# TYPE ds41_kv_used_tokens gauge
ds41_kv_used_tokens ${kv}
${slots == null ? "" : `# TYPE ds41_max_slots gauge\nds41_max_slots ${slots}\n`}`;
const newProbe = () => new LlmProbe({ lanIp: "localhost" }, 8080);
/** `state.status` answers /metrics; "refused" throws as a dropped connection does. */
const serve = (probe, state) => {
  probe._fetch = async (url) => {
    const u = String(url);
    if (u.endsWith("/v1/models")) {
      return { ok: true, status: 200, json: async () => ({ data: [{ id: "m", max_model_len: 1048576 }] }) };
    }
    if (u.endsWith("/metrics")) {
      if (state.status === "refused") throw new Error("ECONNREFUSED");
      return { ok: state.status === 200, status: state.status, text: async () => state.body ?? metrics(state) };
    }
    return { ok: false, status: 404, json: async () => ({}), text: async () => "" };
  };
};
/** Probe as if the last read was two seconds ago. */
const poll = (probe) => {
  if (probe.lastProbeTime) probe.lastProbeTime = Date.now() - 2000;
  return probe.probe();
};

test("OpenAI models without owned_by + ds41_* /metrics → ds41", async () => {
  const probe = newProbe();
  serve(probe, { status: 200 });
  await probe._detectServerType();
  assert.equal(probe.backendType, "ds41");
});

test("other engines' series are not taken for ds41", () => {
  assert.equal(LlmProbe._metricsLookLikeDs41("ds4_tokens_decoded_total 5\n"), false);
  assert.equal(LlmProbe._metricsLookLikeDs41("vllm:generation_tokens_total 5\n"), false);
});

test("the first sample is unmeasured but reports requests and draft acceptance", () => {
  const probe = newProbe();
  probe._applyDs41Metrics(metrics({ active: 2, queued: 3 }), 2);
  assert.equal(probe.measurementValid, false);
  assert.equal(probe.requestsRunning, 2);
  assert.equal(probe.requestsWaiting, 3);
  assert.equal(probe.slotsActive, 2);
  assert.equal(probe.slotsTotal, 0);
  assert.equal(probe.totalOutputTokens, 100);
  assert.equal(probe.mtpAcceptanceRate, 0.75);
});

test("the slot total is ds41_max_slots, and unknown again when the build or the scrape lacks it", () => {
  const probe = newProbe();
  probe._applyDs41Metrics(metrics({ slots: 24 }), 2);
  assert.equal(probe.slotsTotal, 24);
  probe._applyDs41Metrics(metrics(), 2);
  assert.equal(probe.slotsTotal, 0);
  probe._applyDs41Metrics(metrics({ slots: 24 }), 2);
  probe._applyDs41Metrics("# starting\n", 2);
  assert.equal(probe.slotsTotal, 0);
});

test("without ds41_max_slots, a local server's slot total comes from its command line", () => {
  const probe = new LlmProbe({ lanIp: "localhost", isLocal: true }, 8080);
  let slots = 4;
  let reads = 0;
  probe._readDs41ServeSlots = (port) => (reads++, port === 8080 ? slots : null);
  probe._applyDs41Metrics(metrics(), 2);
  assert.equal(probe.slotsTotal, 4);
  probe._applyDs41Metrics(metrics({ emitted: 120 }), 2);
  assert.equal(probe.slotsTotal, 4);
  assert.equal(reads, 1);
  slots = 8;
  probe._applyDs41Metrics(metrics({ emitted: 5 }), 2);
  assert.equal(probe.slotsTotal, 8);
  probe._applyDs41Metrics(metrics({ emitted: 6, slots: 24 }), 2);
  assert.equal(probe.slotsTotal, 24);
});

test("a remote server's command line is not looked up on this host", () => {
  const probe = newProbe();
  probe._readDs41ServeSlots = () => 4;
  probe._applyDs41Metrics(metrics(), 2);
  assert.equal(probe.slotsTotal, 0);
});

test("decode is the emitted-token delta; KV growth is never a prefill rate", () => {
  const probe = newProbe();
  probe._applyDs41Metrics(metrics(), 2);
  probe._applyDs41Metrics(metrics({ emitted: 101, kv: 2585 }), 2);
  assert.equal(probe.measurementValid, true);
  assert.equal(probe.generationTps, 0.5);
  assert.equal(probe.prefillTps, 0);
  probe._applyDs41Metrics(metrics({ emitted: 101, kv: 10777 }), 2);
  assert.equal(probe.generationTps, 0);
  assert.equal(probe.prefillTps, 0);
  assert.equal(probe.prefillActive, false);
});

test("a restarted server and a long gap are unmeasured, then measured again", () => {
  const probe = newProbe();
  probe._applyDs41Metrics(metrics(), 2);
  probe._applyDs41Metrics(metrics({ emitted: 5 }), 2);
  assert.equal(probe.measurementValid, false);
  probe._applyDs41Metrics(metrics({ emitted: 25 }), 2);
  assert.equal(probe.measurementValid, true);
  assert.equal(probe.generationTps, 10);
  probe._applyDs41Metrics(metrics({ emitted: 900 }), 30);
  assert.equal(probe.measurementValid, false);
  assert.equal(probe.generationTps, 0);
});

for (const [name, broken] of [
  ["HTTP 500", { status: 500 }],
  ["a refused connection", { status: "refused" }],
  ["a body without the counters", { status: 200, body: "# starting\n" }],
]) {
  test(`${name} on /metrics clears rates, requests and slots, then recovers`, async () => {
    const probe = newProbe();
    const state = { status: 200, active: 2 };
    serve(probe, state);
    await poll(probe);
    Object.assign(state, { emitted: 120 });
    assert.ok((await poll(probe)).generationTps > 0);
    serve(probe, broken);
    const down = await poll(probe);
    assert.equal(down.backend, "ds41");
    assert.equal(down.measurementValid, false);
    assert.equal(down.generationTps, 0);
    assert.equal(down.requestsRunning, null);
    assert.equal(down.slotsActive, 0);
    serve(probe, { status: 200, emitted: 900000 });
    const seed = await poll(probe);
    assert.equal(seed.measurementValid, false);
    assert.equal(seed.generationTps, 0);
    assert.equal((await poll(probe)).measurementValid, true);
  });
}

test("re-detection keeps ds41, unmeasured, until /metrics is usable again", async () => {
  const probe = newProbe();
  serve(probe, { status: 200, active: 2 });
  await poll(probe);
  serve(probe, { status: 200, active: 2, emitted: 120 });
  assert.ok((await poll(probe)).generationTps > 0);
  for (const broken of [{ status: 500 }, { status: "refused" }, { status: 404 }, { status: 200, body: "# starting\n" }]) {
    serve(probe, broken);
    probe._lastDetectAt = 0;
    for (let i = 0; i < 2; i++) {
      const down = await poll(probe);
      assert.equal(down.backend, "ds41");
      assert.equal(down.measurementValid, false);
      assert.equal(down.generationTps, 0);
      assert.equal(down.slotsActive, 0);
    }
  }
  serve(probe, { status: 200, emitted: 900000 });
  const seed = await poll(probe);
  assert.equal(seed.measurementValid, false);
  assert.equal(seed.generationTps, 0);
  serve(probe, { status: 200, emitted: 900020 });
  const back = await poll(probe);
  assert.equal(back.measurementValid, true);
  assert.ok(back.generationTps > 0 && back.generationTps < 20);
});

for (const [backend, body, redetect] of [
  ["q27", "q27_decode_tokens_total 5\nq27_slots_total 8\n", false],
  ["q27", "q27_decode_tokens_total 5\nq27_slots_total 8\n", true],
  ["ds4", "ds4_tokens_decoded_total 5\n", false],
  ["vllm", "vllm:generation_tokens_total 5000\nvllm:kv_cache_usage_perc 0.7\n", true],
]) {
  test(`ds41 → ${backend} → ds41 carries nothing over (${redetect ? "re-detected" : "inline"})`, async () => {
    const probe = newProbe();
    serve(probe, { status: 200, active: 2 });
    await poll(probe);
    serve(probe, { status: 200, active: 2, emitted: 120 });
    assert.ok((await poll(probe)).generationTps > 0);

    serve(probe, { status: 200, body });
    if (redetect) probe._lastDetectAt = 0;
    const other = await poll(probe);
    assert.equal(other.backend, backend);
    assert.equal(other.generationTps, 0);
    assert.equal(other.slotsActive, 0);
    assert.equal(other.mtpAcceptanceRate, null);

    serve(probe, { status: 200, emitted: 900000 });
    probe._lastDetectAt = 0;
    const seed = await poll(probe);
    assert.equal(seed.backend, "ds41");
    assert.equal(seed.measurementValid, false);
    assert.equal(seed.generationTps, 0);
    serve(probe, { status: 200, emitted: 900020 });
    const back = await poll(probe);
    assert.equal(back.measurementValid, true);
    assert.ok(back.generationTps > 0 && back.generationTps < 20);
    for (const snap of [seed, back]) {
      assert.equal(snap.slotsTotal, 0);
      assert.equal(snap.kvCacheUsage, null);
    }
  });
}
