((root) => {
  const node = typeof module === "object" && module.exports;
  const training = node ? require("./deepseek-v4-1-flash-training.js") : root.DeepSeekV41Training;
  const families = {
    matrix: "Matrix multiplies",
    attention: "Attention and search",
    other: "Other layer work",
    communication: "Transfers and collectives",
    overlap: "FSDP contention",
    optimizer: "Optimizer",
  };
  const scope = [
    "world",
    "domain",
    "ep",
    "context",
    "docs",
    "batch",
    "optimizer",
    "exchange",
    "gradient",
    "candidates",
    "tiles",
    "hostPool",
    "sends",
  ];
  const key = (family, name) => family + " / " + name;
  const id = (x) => `PP${x.pp} V${x.vp} · ${x.policy}`;

  // Let the simulator describe its own inputs, including shapes used by only one policy.
  function template(input = {}) {
    const entries = new Map();
    function collect(family, name, value) {
      const unit = family === "overlap" ? "x" : "us";
      const analytical = unit === "us" ? value * 1e6 : value;
      entries.set(key(family, name), { family, name, unit, analytical, value: null });
      return value;
    }
    const study = training.compare({ ...input, policy: "auto" }, collect);
    // Keep the overlap inputs available when switching modes, even though serial runs ignore them.
    if (study.config.overlap === "serial") {
      training.evaluateRecipe({ ...study.config, pp: 1, vp: 1, policy: "replay", overlap: "ideal" }, collect);
    }
    for (const x of study.candidates.flatMap((l) => l.options)) {
      const name = id(x);
      entries.set(key("step", name), { family: "step", name, unit: "s", analytical: x.seconds, value: null });
    }
    const workload = Object.fromEntries(scope.map((k) => [k, study.config[k]]));
    return { schema: "deepseek-v4.1-flash/2", workload, source: "", entries: Array.from(entries.values()) };
  }

  function matches(config, profile) {
    return scope.every((k) => profile.workload?.[k] === config[k]);
  }

  function validate(catalog, profile) {
    if (!profile || profile.schema !== catalog.schema || !Array.isArray(profile.entries)) throw new Error("Choose a Flash timing template.");
    if (!matches(catalog.workload, profile))
      throw new Error("Workload mismatch. Check the hardware layout, batch, document size and execution settings.");
    const expected = new Map(catalog.entries.map((e) => [key(e.family, e.name), e]));
    const values = new Map();
    for (const record of profile.entries) {
      const { family, name, unit, value } = record || {};
      const k = key(family, name);
      const entry = expected.get(k);
      if (!entry || family !== entry.family || name !== entry.name || unit !== entry.unit)
        throw new Error("Unknown timing, duplicate or wrong unit. Download a fresh template.");
      expected.delete(k);
      if (value === null) continue;
      if (!Number.isFinite(value) || value <= 0 || (unit === "x" && value < 1) || value > Number.MAX_SAFE_INTEGER)
        throw new Error("Times must be positive numbers. Slowdown factors must be at least 1.");
      values.set(k, value);
    }
    if (values.size && (typeof profile.source !== "string" || !profile.source.trim())) throw new Error("Add a source for the measurements.");
    return values;
  }

  function evaluate(config, x, values, enabled, coverage) {
    return training.evaluateRecipe({ ...config, pp: x.pp, vp: x.vp, policy: x.policy }, (family, name, fallback) => {
      const k = key(family, name);
      if (coverage) coverage.add(k);
      if (!values.has(k) || !enabled.has(family)) return fallback;
      return values.get(k) / (family === "overlap" ? 1 : 1e6);
    });
  }

  // Substitute families cumulatively. Replaying the schedule captures any change of critical rank.
  function explain(config, x, values) {
    const enabled = new Set();
    let previous = x.seconds;
    const changes = [];
    for (const [family, label] of Object.entries(families)) {
      enabled.add(family);
      const seconds = evaluate(config, x, values, enabled).seconds;
      changes.push({ family, label, delta: seconds - previous, seconds });
      previous = seconds;
    }
    return changes;
  }

  function compareRows(study, values, layouts) {
    const { config } = study;
    const enabled = new Set(Object.keys(families));
    const rows = layouts.map((x) => {
      const required = new Set();
      const calibrated = x.fits ? evaluate(config, x, values, enabled, required) : null;
      const used = [...required].filter((k) => values.has(k));
      return {
        analytical: x,
        calibrated: used.length ? calibrated : null,
        observed: values.get(key("step", id(x))) ?? null,
        used,
        required: [...required],
        analyticalRank: null,
        calibratedRank: null,
      };
    });
    for (const level of ["analytical", "calibrated"]) {
      const eligible = rows.filter((row) => row[level]?.fits);
      eligible.sort((a, b) => a[level].seconds - b[level].seconds);
      eligible.forEach((row, index) => {
        row[level + "Rank"] = index + 1;
      });
    }
    return rows;
  }

  // Compact, JSON-serializable results for a sweep. Keep rejected rows for diagnosis.
  function rank(input = {}, profile = null) {
    const study = training.compare(input);
    const c = study.config;
    const values = profile ? validate(template(c), profile) : new Map();
    const rows = compareRows(
      study,
      values,
      study.candidates.flatMap((x) => x.options)
    );
    return rows
      .map(({ analytical: x, calibrated: y, observed, used, required, analyticalRank, calibratedRank }) => {
        const violations = [];
        for (const rank of x.ranks) {
          for (const [resource, bytes, budget] of [
            ["gpu", rank.bytes, c.capacity],
            ["host", rank.host, c.host],
          ]) {
            if (bytes > budget * 2 ** 30) violations.push({ rank: rank.rank, resource, excessBytes: bytes - budget * 2 ** 30 });
          }
        }
        return {
          recipe: { ...c, pp: x.pp, vp: x.vp, policy: x.policy },
          dp: x.dp,
          ep: x.ep,
          expertFsdp: x.expertFsdp,
          microbatches: x.mbs,
          fits: x.fits,
          violations,
          gpuBytes: x.peak.bytes,
          hostBytes: x.hostPeak,
          gpuHeadroomBytes: c.capacity * 2 ** 30 - x.peak.bytes,
          hostHeadroomBytes: c.host * 2 ** 30 - x.hostPeak,
          analyticalRank,
          analyticalSeconds: x.fits ? x.seconds : null,
          calibratedRank,
          calibratedSeconds: y?.seconds ?? null,
          observedSeconds: observed,
          measured: used,
          missing: required.filter((k) => !values.has(k)),
        };
      })
      .sort((a, b) => (a.analyticalRank ?? Infinity) - (b.analyticalRank ?? Infinity));
  }

  const api = { families, key, id, template, matches, validate, compareRows, explain, rank };
  if (node) module.exports = api;
  else root.DeepSeekV41Calibration = api;
})(typeof globalThis === "object" ? globalThis : this);
