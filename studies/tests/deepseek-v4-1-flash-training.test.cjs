const test = require("node:test");
const assert = require("node:assert/strict");
const { layers, totalParams, logicalParams } = require("../deepseek-v4-1-flash-shapes.js");
const { simulate, trace } = require("../deepseek-v4-1-flash-schedule.js");
const { compare, work, attention, packet, lookup, overlap, gemm, defaults } = require("../deepseek-v4-1-flash-training.js");

test("the text backbone stores all experts and pads each Engram table separately", () => {
  assert.equal(logicalParams, 748_494_654_064);
  const padded = [384006168, 384016682].map((rows) => Math.ceil(rows / 1024) * 1024 * 256);
  assert.deepEqual(
    layers.filter((l) => l.table).map((l) => l.table),
    padded
  );
  assert.equal(totalParams - logicalParams, padded[0] + padded[1] - 196_613_849_600);
  for (const l of layers) assert.equal(l.routed, 384 * 3 * 5120 * 2304);
});

test("enumerating causal pairs reproduces the per-token attention work across all 40 layers", () => {
  for (const length of [127, 1025, 65536]) {
    let reads = 0,
      scans = 0,
      trained = 0;
    for (let p = 1; p <= length; p++) {
      const pairs = Math.floor(p / 2);
      const enc = Math.min(pairs, 512);
      const dec = Math.min(p, 512);
      reads += 40 * Math.min(p, 128) + 18 * enc + 20 * dec;
      scans += 3 * pairs + p + 4 * Math.min(p, 16384);
      trained += 3 * enc + 5 * dec;
    }
    const w = work(length);
    assert.ok(Math.abs(w.main - (6 * 64 * 1024 * reads) / length) < 1e-4);
    assert.ok(Math.abs(w.search - (2 * 32 * 128 * scans) / length) < 1e-4);
    assert.ok(Math.abs(w.scoreGrad - (4 * 32 * 128 * trained) / length) < 1e-4);
  }
});

test("the decoder scores rectangular tiles before masking, then rescores selected keys", () => {
  const full = attention(layers[20], 65536);
  const reindex = attention(layers[24], 65536);
  const reuse = attention(layers[25], 65536);
  assert.equal(full.fpForward, 2 * 32 * 128 * (65536 + 512));
  assert.equal(reindex.fpForward, 2 * 32 * 128 * (16384 + 512));
  assert.equal(reuse.fpForward, 0);
  assert.equal(reuse.main, full.main);
  assert.equal(reuse.bfForward, reuse.main / 3 + 2 * 64 * 512 * 512);
  assert.equal(reuse.bfBackward, reuse.bfForward + (5 * reuse.main) / 6);
});

test("packing two documents resets causal attention while leaving tokenwise projections unchanged", () => {
  const packed = compare({ context: 4096, docs: 2 });
  const whole = compare({ context: 8192, docs: 1 });
  assert.equal(packed.work.linear, whole.work.linear);
  assert.ok(packed.work.main < whole.work.main);
  assert.equal(packed.candidates[0].tokens, whole.candidates[0].tokens);
});

test("an index query replays the projection and computes weight gradients only", () => {
  const query = layers[20].gemms.find((g) => g.name === "Index query");
  const cost = gemm(query, 8192, 64, defaults);
  const forward = (2 * 8192 * 1280 * 32 * 128) / (defaults.bf16 * 1e12);
  assert.equal(cost.forward, forward);
  assert.equal(cost.backward, 2 * forward);
});

test("pipeline cuts carry only complete encoder pairs and never send integer gradients", () => {
  const tokens = 8192;
  const stream = tokens * (4 * 5120 * 2 + 4 * 4);
  const scores = tokens * 512 * 4;
  assert.equal(packet(layers[1], tokens, tokens).forward, stream);
  const encoder = packet(layers[19], tokens, tokens);
  assert.equal(encoder.forward, stream + (tokens / 2) * 640 * 2 + 2 * scores);
  const decoder = packet(layers[20], tokens, tokens);
  assert.equal(decoder.backward, stream + tokens * 640 * 2 + scores);
  assert.equal(decoder.forward - decoder.backward, scores + tokens * tokens * 4);
  assert.equal(packet(layers[39], 65536, 65536).candidates, 4 * 2 ** 30);
});

test("Engram wire shapes reserve slots even when requests alias the same owner", () => {
  const { slots, request, response } = lookup(0, 64, 4096);
  assert.equal(slots, 2 * 4096);
  assert.equal(request, 63 * (slots + 1) * 8);
  assert.equal(response, 63 * slots * 256 * 2);
});

test("Engram backward holds both BF16 gradients through the FP32 cast and the step retains routing metadata", () => {
  const { candidates } = compare({ world: 512, context: 65536, batch: 2 ** 25 });
  const fsdp = candidates.find((x) => x.pp === 1);
  const replay = fsdp.options.find((x) => x.policy === "replay");
  const slots = 512 * 2 * 65536;
  assert.equal(replay.peak.memory.transient, slots * 256 * (2 + 2 + 4));
  assert.equal(replay.fits, false);
  assert.equal(fsdp.policy, "offload");
  const pp2 = candidates.find((x) => x.pp === 2 && x.vp === 1);
  for (const r of pp2.ranks) {
    assert.equal(r.memory.metadata, 2 * 2 * 8 * (256 * 2 * 65536 + 48 * 65536));
  }
});

test("every split preserves AdamW state and tokens, including expert FSDP and virtual chunks", () => {
  const { candidates } = compare({ world: 512, context: 8192, batch: 2 ** 25 });
  for (const c of candidates) {
    const state = c.ranks.reduce((sum, { memory: m }) => sum + m.experts + m.dense + m.tables, 0);
    assert.equal(state * c.dp, 16 * totalParams);
    assert.equal(c.dp * c.mbs * c.tokens, 2 ** 25);
    assert.equal(c.expertRows * (384 / c.ep), 8192 * 6);
    assert.ok(Math.abs(Object.values(c.times).reduce((s, v) => s + v, 0) - c.seconds) < 1e-8);
  }
});

test("two virtual chunks split the Engram tables across PP2 ranks and change the feasible layouts", () => {
  assert.equal(
    compare({ world: 32 }).candidates.some((x) => x.fits),
    false
  );
  const ideal = compare().candidates;
  const plain = ideal.find((x) => x.pp === 2 && x.vp === 1);
  const interleaved = ideal.find((x) => x.pp === 2 && x.vp === 2);
  const tableState = layers.filter((l) => l.table).map((l) => (16 * l.table) / 32);
  assert.deepEqual(
    plain.ranks.map((r) => r.memory.tables),
    [tableState[0] + tableState[1], 0]
  );
  assert.deepEqual(
    interleaved.ranks.map((r) => r.memory.tables),
    tableState
  );
  assert.equal(plain.fits, false);
  assert.equal(interleaved.fits, true);
  const stress = compare({ overlap: "stress" }).candidates;
  assert.equal(ideal[0].pp, 1);
  assert.equal(stress[0].seconds, interleaved.seconds);
  assert.ok(stress.find((x) => x.pp === 1).seconds > interleaved.seconds);
});

test("auto policy checks both memory budgets before ranking on time", () => {
  const layout = (host) => compare({ world: 64, context: 4096, capacity: 211, host }).candidates.find((c) => c.pp === 1);
  const allowed = layout(10);
  assert.ok(allowed.fits);
  assert.equal(allowed.policy, "offload");
  assert.equal(allowed.hostPeak, 39 * 4096 * 4 * 5120 * 2);
  assert.equal(layout(0).fits, false);
  for (const config of [{ context: 65536, docs: 2 }, { batch: 4194305 }, { hbm: 0 }, { host: -1 }]) assert.throws(() => compare(config), RangeError);
});

test("slowdown applies only while compute and communication overlap", () => {
  assert.equal(overlap(10, 15, 1, 1), 15);
  assert.equal(overlap(10, 15, 1.2, 1.5), 12 + 7);
  assert.equal(overlap(15, 10, 1.5, 1.2), 12 + 7);
});

test("asymmetric pipeline waits for each direction of a hop and releases stashes at backward", () => {
  const chunks = [
    { forward: 2, backward: 3, sendForward: 5, sendBackward: 7, saved: 9 },
    { forward: 4, backward: 6, sendForward: 0, sendBackward: 0, saved: 12 },
  ];
  const run = simulate(chunks, 2, 2);
  // Rank 1 starts at 7, finishes both microbatches at 27. The final gradient reaches rank 0 at 34.
  assert.equal(run.seconds, 37);
  assert.deepEqual(run.peaks, [18, 12]);
});

test("interleaved 1F1B weights each in-flight chunk by its own saved bytes", () => {
  const chunks = [3, 1, 1, 5].map((saved) => ({ forward: 1, backward: 2, sendForward: 0, sendBackward: 0, saved }));
  const run = simulate(chunks, 2, 8);
  assert.equal(run.seconds, (8 * 2 + 1) * 3);
  assert.deepEqual(run.live, [
    [4, 1],
    [2, 1],
  ]);
  assert.deepEqual(run.peaks, [13, 7]);
  assert.throws(() => simulate(chunks, 2, 5), RangeError);
});

test("an interleaved trace waits for each hop and drains every microbatch's saved activations", () => {
  const chunks = [3, 1, 2, 5].map((saved, i) => ({
    forward: 1,
    backward: 2,
    sendForward: [3, 4, 5, 0][i],
    sendBackward: [8, 7, 6, 0][i],
    saved,
  }));
  const { events, ...totals } = trace(chunks, 2, 4);
  assert.deepEqual(totals, simulate(chunks, 2, 4));
  assert.equal(events.length, 32);
  for (let mb = 0; mb < 4; mb++) {
    const path = events.filter((e) => e.microbatch === mb);
    assert.deepEqual(
      path.map((e) => e.chunk),
      [0, 1, 2, 3, 3, 2, 1, 0]
    );
    const hops = [3, 4, 5, 0, 6, 7, 8];
    for (let i = 0; i < path.length; i++) {
      assert.equal(path[i].backward, i >= 4);
      if (i) assert.ok(path[i].start >= path[i - 1].end + hops[i - 1]);
    }
  }
  const saved = [0, 0];
  const peaks = [0, 0];
  let start = 0;
  for (const e of events) {
    assert.ok(e.start >= start);
    start = e.start;
    assert.equal(e.rank, e.chunk % 2);
    saved[e.rank] += (e.backward ? -1 : 1) * chunks[e.chunk].saved;
    assert.equal(e.saved, saved[e.rank]);
    peaks[e.rank] = Math.max(peaks[e.rank], e.saved);
  }
  assert.deepEqual(peaks, totals.peaks);
  assert.deepEqual(saved, [0, 0]);
  assert.equal(events.at(-1).end, totals.seconds);
});
