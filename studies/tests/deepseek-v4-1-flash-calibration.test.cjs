const test = require("node:test");
const assert = require("node:assert/strict");
const { compare, evaluateRecipe } = require("../deepseek-v4-1-flash-training.js");
const { rank, template, validate, compareRows, explain } = require("../deepseek-v4-1-flash-calibration.js");

const catalog = template();
const sample = (entries) => ({ ...catalog, source: "synthetic test", entries });
const matrix = catalog.entries.find((e) => e.name.startsWith("Routed gate/up") && e.name.endsWith("forward"));

test("a measured grouped forward replaces that exact shape and its replay only", () => {
  const study = compare();
  const profile = sample([{ ...matrix, analytical: 0, value: matrix.analytical + 1000 }]);
  const [a, b] = compareRows(study, validate(catalog, profile), study.candidates);
  const extra = 40 * 2 * a.analytical.mbs * 0.001;
  assert.ok(Math.abs(a.calibrated.seconds - a.analytical.seconds - extra) < 1e-10);
  assert.deepEqual(a.analytical.peak.memory, a.calibrated.peak.memory);
  assert.equal(a.used.length, 1);
  assert.equal(b.calibrated, null);
  assert.equal(b.calibratedRank, null);
});

test("all policies pass both resource tests before ranking and calibration can change the leader", () => {
  const profile = sample(
    catalog.entries
      .filter((e) => e.name.startsWith("Routed gate/up") && e.name.endsWith("forward"))
      .map((e) => ({ ...e, value: e.analytical * (e === matrix ? 4 : 1.1) }))
  );
  const rows = rank({}, profile);
  assert.equal(rows.length, 21);
  assert.equal(rows[0].recipe.pp, 1);
  const winner = rows.find((r) => r.calibratedRank === 1);
  assert.equal(winner.recipe.pp, 2);
  assert.equal(winner.recipe.vp, 2);
  assert.equal(winner.analyticalSeconds, evaluateRecipe(winner.recipe).seconds);
  for (const r of rows.filter((r) => !r.fits)) {
    assert.equal(r.calibratedRank, null);
    assert.equal(r.analyticalSeconds, null);
    assert.ok(r.violations.every((v) => v.excessBytes > 0) && r.violations.length);
  }
  const offloaded = rank({ host: 0, policy: "offload" });
  assert.ok(offloaded.every((r) => !r.fits && r.violations.some((v) => v.resource === "host")));
  assert.throws(() => evaluateRecipe({ ...winner.recipe, tp: 2 }), RangeError);
});

test("step times stay independent and never create a component prediction", () => {
  const step = catalog.entries.find((e) => e.family === "step" && e.name === "PP1 V1 · retain");
  const rows = rank({}, sample([{ ...step, value: 9 }]));
  assert.equal(rows[0].observedSeconds, 9);
  assert.ok(rows.slice(1).every((r) => r.observedSeconds === null));
  assert.ok(rows.every((r) => r.calibratedSeconds === null));
});

test("changes through overlap, pipeline waits and optimization sum to the calibrated update", () => {
  const study = compare();
  const profile = sample(catalog.entries.filter((e) => e.family !== "step").map((e) => ({ ...e, value: e.analytical * 1.25 || 50 })));
  const values = validate(catalog, profile);
  for (const row of compareRows(study, values, study.candidates).filter((r) => r.analytical.fits)) {
    assert.equal(row.used.length, row.required.length);
    const diff = explain(study.config, row.analytical, values).reduce((s, d) => s + d.delta, 0);
    assert.ok(Math.abs(row.analytical.seconds + diff - row.calibrated.seconds) < 1e-8);
    assert.ok(Math.abs(Object.values(row.calibrated.times).reduce((s, t) => s + t, 0) - row.calibrated.seconds) < 1e-8);
  }
});

test("timings require provenance and matching workloads, names and units", () => {
  const valid = { ...matrix, value: 200 };
  for (const item of [{ unit: "s" }, { name: "wrong" }, { value: 0 }, { value: NaN }, { value: "200" }, { value: -50 }]) {
    assert.throws(() => validate(catalog, sample([{ ...valid, ...item }])));
  }
  const slowdown = catalog.entries.find((e) => e.family === "overlap");
  assert.throws(() => validate(catalog, sample([{ ...slowdown, value: 0.5 }])));
  assert.throws(() => validate(catalog, sample([valid, valid])));
  assert.throws(() => validate(catalog, { ...sample([valid]), source: "" }));
  for (const k of Object.keys(catalog.workload))
    assert.throws(() => validate(catalog, { ...sample([valid]), workload: { ...catalog.workload, [k]: -1 } }));
  const serial = template({ overlap: "serial" });
  const step = serial.entries.find((e) => e.family === "step" && e.name === "PP1 V1 · retain");
  assert.equal(step.analytical, evaluateRecipe({ pp: 1, vp: 1, policy: "retain", overlap: "serial" }).seconds);
  const factors = sample([{ ...slowdown, value: 2 }]);
  assert.equal(validate(serial, factors).size, 1);
  assert.ok(rank({ overlap: "serial" }, factors).every((r) => r.calibratedSeconds === null));
});

test("a slower kernel cannot shrink the total by hiding the same time twice under FSDP and C2C", () => {
  const recipe = { world: 256, pp: 1, vp: 1, policy: "offload", c2c: 40 };
  const normal = evaluateRecipe(recipe);
  const slower = evaluateRecipe(recipe, (family, name, value) => (family === "matrix" ? value * 1.1 : value));
  assert.ok(slower.seconds >= normal.seconds - 1e-10);
});

test("calibration charges dispatch metadata once per dispatch and rejects different exchange strategies", () => {
  const dispatch = catalog.entries.find((e) => e.name.startsWith("Dispatch metadata · EP64"));
  const profile = sample([{ ...dispatch, value: 100 }]);
  const rows = rank({}, profile).filter((r) => r.recipe.pp === 1);
  for (const r of rows) {
    const calls = r.recipe.policy === "retain" ? 1 : 2;
    const overhead = r.microbatches * 40 * calls * 100e-6;
    assert.ok(Math.abs(r.calibratedSeconds - r.analyticalSeconds - overhead) < 1e-10);
    assert.equal(r.gpuHeadroomBytes, r.recipe.capacity * 2 ** 30 - r.gpuBytes);
    assert.equal(r.hostHeadroomBytes, r.recipe.host * 2 ** 30 - r.hostBytes);
  }
  assert.throws(() => rank({ exchange: "balanced" }, profile), /Workload mismatch/);
  assert.throws(() => rank({ optimizer: "mixed" }, profile), /Workload mismatch/);
});
