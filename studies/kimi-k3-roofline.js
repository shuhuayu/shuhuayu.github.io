(() => {
  const A = window.KimiK3Model;
  const R = window.KimiK3Roofline;
  const keys = Object.keys(R.defaults);
  const controls = Object.fromEntries(keys.map((key) => [key, document.getElementById(`roof-${key}`)]));
  const get = (id) => document.getElementById(id);
  const number = (value, digits = 2) => value.toLocaleString("en-US", { maximumFractionDigits: digits });
  const bytes = (value) =>
    value >= 2 ** 30 ? `${number(value / 2 ** 30)} GiB` : value >= 2 ** 20 ? `${number(value / 2 ** 20)} MiB` : `${number(value)} B`;
  const seconds = (value) => `${number(value, 3)} s`;
  let selectedGemm = "Routed gate/up";
  let selectedStage = 3;
  let current;

  function readConfig() {
    return Object.fromEntries(keys.map((key) => [key, typeof R.defaults[key] === "number" ? Number(controls[key].value) : controls[key].value]));
  }

  function normalizeAxes() {
    const ranks = Number(controls.world.value) / Number(controls.pp.value);
    const changes = [];
    for (const key of ["cp", "ep", "domain"]) {
      const control = controls[key];
      for (const option of control.options) option.disabled = Number(option.value) > ranks;
      if (Number(control.value) > ranks) {
        const before = control.value;
        control.value = [...control.options].filter((option) => !option.disabled).at(-1).value;
        changes.push(`${key.toUpperCase()} ${before} -> ${control.value}`);
      }
    }
    const vp = controls.vp;
    const vpOptions = [...vp.options];
    for (const option of vpOptions) {
      try {
        R.virtualChunks({ pp: Number(controls.pp.value), vp: Number(option.value) });
        option.disabled = false;
      } catch {
        option.disabled = true;
      }
    }
    if (vpOptions.find((option) => option.value === String(vp.value))?.disabled) {
      const before = vp.value;
      vp.value = vpOptions.filter((option) => !option.disabled).at(-1).value;
      changes.push(`VPP ${before} -> ${vp.value} to keep decoder chunks nonempty`);
    }
    // Region choices apply only to selective checkpointing.
    for (const region of R.regionKeys) controls[region].disabled = controls.ac.value !== "selective";
    selectedStage = Math.min(selectedStage, Number(controls.pp.value) - 1);
    return changes;
  }

  function text(id, value) {
    get(id).textContent = value;
  }

  function makeRow(cells) {
    const row = document.createElement("tr");
    cells.forEach((value) => {
      const cell = document.createElement("td");
      cell.textContent = value;
      row.appendChild(cell);
    });
    return row;
  }

  function svgElement(name, attributes, content) {
    const element = document.createElementNS("http://www.w3.org/2000/svg", name);
    Object.entries(attributes).forEach(([key, value]) => element.setAttribute(key, value));
    if (content !== undefined) element.textContent = content;
    return element;
  }

  function renderRoofline(result) {
    const svg = get("roof-chart");
    svg.querySelectorAll("g, path, line, circle, text").forEach((element) => element.remove());
    const left = 76,
      right = 810,
      top = 34,
      bottom = 371;
    const x = (intensity) => left + (Math.log2(intensity) / 13) * (right - left);
    const y = (tf) => bottom - (Math.log10(tf / 0.1) / Math.log10(50000)) * (bottom - top);
    const rate = result.config.gemm;
    const ridge = rate / result.config.hbm;
    const expertRate = result.config.precision === "mxfp8-experts" ? result.config.fp8Gemm : rate;
    const expertRidge = expertRate / result.config.hbm;
    const low = result.config.hbm;
    const roofPoints = `${left},${y(low)} ${x(ridge)},${y(rate)} ${right},${y(rate)}`;
    svg.appendChild(svgElement("path", { class: "plot-area", d: `M${left},${bottom} L${roofPoints.replaceAll(" ", " L")} L${right},${bottom} Z` }));
    for (const tick of [1, 4, 16, 64, 256, 1024, 4096]) {
      svg.appendChild(svgElement("line", { class: "plot-grid", x1: x(tick), x2: x(tick), y1: top, y2: bottom }));
      svg.appendChild(svgElement("text", { x: x(tick), y: bottom + 23, "text-anchor": "middle" }, number(tick, 0)));
    }
    for (const tick of [0.1, 1, 10, 100, 1000]) {
      svg.appendChild(svgElement("line", { class: "plot-grid", x1: left, x2: right, y1: y(tick), y2: y(tick) }));
      svg.appendChild(svgElement("text", { x: left - 12, y: y(tick) + 4, "text-anchor": "end" }, number(tick, 1)));
    }
    svg.appendChild(svgElement("line", { class: "plot-ceiling", x1: left, x2: right, y1: y(rate), y2: y(rate) }));
    svg.appendChild(svgElement("text", { x: right, y: y(rate) - 10, "text-anchor": "end" }, `Practical BF16 SOL: ${number(rate, 0)} TF/s`));
    svg.appendChild(svgElement("path", { class: "plot-roof", d: `M${roofPoints.replaceAll(" ", " L")}` }));
    if (result.config.precision === "mxfp8-experts") {
      const expertPoints = `${left},${y(low)} ${x(expertRidge)},${y(expertRate)} ${right},${y(expertRate)}`;
      svg.appendChild(
        svgElement("path", { class: "plot-roof", d: `M${expertPoints.replaceAll(" ", " L")}`, style: "stroke:var(--moe);stroke-dasharray:7 4" })
      );
      svg.appendChild(
        svgElement("text", { x: right, y: y(expertRate) - 10, "text-anchor": "end" }, `MXFP8 expert roof: ${number(expertRate, 0)} TF/s`)
      );
    }
    svg.appendChild(
      svgElement(
        "text",
        { class: "plot-label", x: (left + right) / 2, y: bottom + 60, "text-anchor": "middle" },
        "HBM arithmetic intensity / FLOP per byte (log scale)"
      )
    );
    svg.appendChild(
      svgElement(
        "text",
        { class: "plot-label", transform: "translate(20 205) rotate(-90)", "text-anchor": "middle" },
        "Attainable TFLOP/s (log scale)"
      )
    );
    svg.appendChild(svgElement("text", { x: x(16), y: y(result.config.hbm * 16) - 14 }, `${result.config.hbm} TB/s HBM slope`));
    const buttons = get("roof-gemm-buttons");
    buttons.replaceChildren();
    for (const [index, gemm] of result.forwardGemmPoints.entries()) {
      const tf = Math.min(gemm.rate, result.config.hbm * gemm.intensity);
      const chosen = selectedGemm === gemm.name;
      if (chosen) svg.appendChild(svgElement("circle", { class: "plot-halo", cx: x(gemm.intensity), cy: y(tf), r: 12 }));
      const dot = svgElement("circle", { class: `plot-dot${chosen ? " selected" : ""}`, cx: x(gemm.intensity), cy: y(tf), r: chosen ? 6 : 4 });
      dot.appendChild(
        svgElement("title", {}, `${gemm.name} / ${gemm.precision}: ${number(gemm.intensity)} FLOP/B, ${number(tf)} TF/s roof, ${gemm.bound}-limited`)
      );
      svg.appendChild(dot);
      if (chosen)
        svg.appendChild(svgElement("text", { class: "point-label", x: x(gemm.intensity), y: y(tf) + 26, "text-anchor": "middle" }, gemm.name));
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = `${index + 1}. ${gemm.name}`;
      button.setAttribute("aria-pressed", String(chosen));
      button.addEventListener("click", () => {
        selectedGemm = gemm.name;
        renderRoofline(current);
      });
      buttons.appendChild(button);
    }
    const chosen = result.forwardGemmPoints.find((gemm) => gemm.name === selectedGemm);
    const inspector = get("roof-inspector");
    inspector.replaceChildren();
    const heading = document.createElement("h3");
    heading.textContent = `${chosen.name} / ${chosen.precision}: [M,K] x [K,N], M=${number(chosen.m)}, K=${number(chosen.k, 0)}, N=${number(
      chosen.n,
      0
    )}`;
    const stats = document.createElement("div");
    stats.className = "gemm-stats";
    for (const [value, label] of [
      [`${number(chosen.flops / 1e9)} GFLOP`, "One forward GEMM / one expert if grouped"],
      [bytes(chosen.bytes), `Modeled ${chosen.precision} forward traffic`],
      [`${number(chosen.intensity)} FLOP/B`, `${chosen.bound}-limited at selected ceilings`],
      [`${number(chosen.seconds * 1e6)} us`, "Ideal one-GEMM service time / not measured"],
    ]) {
      const box = document.createElement("div");
      const valueElement = document.createElement("strong");
      valueElement.textContent = value;
      const labelElement = document.createElement("span");
      labelElement.textContent = label;
      box.append(valueElement, labelElement);
      stats.appendChild(box);
    }
    inspector.append(heading, stats);
    text("roof-ridge", `BF16 ridge: ${number(ridge)} FLOP/B${result.config.precision === "mxfp8-experts" ? ` / MXFP8: ${number(expertRidge)}` : ""}`);
  }

  function renderBars(id, rows, format) {
    const container = get(id);
    container.replaceChildren();
    const maximum = Math.max(...rows.map((row) => row.value));
    for (const item of rows) {
      const row = document.createElement("div");
      row.className = "cost-row";
      const label = document.createElement("span");
      label.textContent = item.label;
      const track = document.createElement("div");
      track.className = "cost-track";
      const fill = document.createElement("div");
      fill.className = "cost-fill";
      fill.style.width = `${100 * (item.value / maximum)}%`;
      fill.style.background = `var(--${item.color})`;
      fill.dataset.value = item.value;
      track.appendChild(fill);
      const value = document.createElement("span");
      value.className = "cost-value";
      value.textContent = format(item.value);
      row.append(label, track, value);
      container.appendChild(row);
    }
  }

  function renderFlops(result) {
    const kda = 69 * R.attentionWork(false, result.config).model;
    const mla = 24 * R.attentionWork(true, result.config).model;
    const flash = 24 * R.attentionWork(true, result.config).flashReplay;
    const checkpoint = result.issuedFlops / result.globalTokens - 6 * A.linearParams - kda - mla - flash;
    renderBars(
      "flop-bars",
      [
        { label: "Learned matrices: forward + backward", value: 6 * A.linearParams, color: "kda" },
        { label: "KDA core: algorithmic contractions", value: kda, color: "roof-blue" },
        { label: "MLA core: causal contractions", value: mla, color: "mla" },
        {
          label: result.config.ac === "selective" ? "Recomputed-region replay" : "Full layer checkpoint replay",
          value: Math.max(0, checkpoint),
          color: "moe",
        },
        { label: "FlashAttention QK replay", value: flash, color: "gold" },
      ],
      (value) => `${number(value / 1e9)} GF/tok`
    );
    text(
      "flop-summary",
      `Causal algorithmic model work: ${number(result.causalModelFlops / result.globalTokens / 1e9, 3)} GFLOP/token. With modeled replay: ${number(
        result.issuedFlops / result.globalTokens / 1e9,
        3
      )} GFLOP/token. Conventional TorchTitan metric at this configured context: ${number(
        result.conventionPerToken / 1e9,
        3
      )} GFLOP/token (causal pairs within each document, no replay). Bars share a linear scale; small components are intentionally small.`
    );
  }

  function renderTraffic(result) {
    const stage = result.stages[selectedStage];
    const container = get("roof-stage-buttons");
    container.replaceChildren();
    for (const candidate of result.stages) {
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = `PP ${candidate.rank}`;
      button.setAttribute("aria-pressed", String(candidate.rank === selectedStage));
      const caption = document.createElement("span");
      caption.textContent =
        result.config.vp === 1
          ? `L${candidate.owned.layers[0].index + 1}-${candidate.owned.layers.at(-1).index + 1}`
          : candidate.chunks
              .map((chunk) => `C${chunk.index + 1}: L${chunk.owned.layers[0].index + 1}-${chunk.owned.layers.at(-1).index + 1}`)
              .join(" / ");
      button.appendChild(caption);
      button.addEventListener("click", () => {
        selectedStage = candidate.rank;
        renderTraffic(current);
      });
      container.appendChild(button);
    }
    text(
      "roof-stage-caption",
      `PP${stage.rank}${result.config.vp > 1 ? `, ${result.config.vp} loop chunks (estimated)` : ""}: ${stage.kda} KDA + ${stage.mla} MLA; ${
        stage.moeLayers
      } MoE layers. ${result.rounds.ag} weight AG rounds and ${result.rounds.rs} gradient RS rounds per layer/group. FP32 update-state tally: ${bytes(
        stage.stateBytes
      )}; not a peak memory estimate. Expert FSDP${result.expertFsdp}.`
    );
    const body = get("traffic-ledger").querySelector("tbody");
    body.replaceChildren();
    for (const item of stage.traffic) {
      const row = makeRow([
        item.label,
        bytes(item.nvl),
        seconds(item.nvl / (result.config.nvl * 1e9)),
        bytes(item.network),
        seconds(item.network / (result.config.network * 1e9)),
      ]);
      row.dataset.traffic = item.key;
      row.dataset.nvlBytes = item.nvl;
      row.dataset.networkBytes = item.network;
      body.appendChild(row);
    }
    text("muon-work", `${number(stage.nsFlops / 1e12)} TFLOP / update`);
    text(
      "muon-work-detail",
      `${stage.moeLayers} MoE layers x ${result.localExperts} experts x 3 logical matrices, with an ideal 1/${
        result.expertFsdp
      } expert-FSDP compute-ownership share. Expert Newton-Schulz contractions only; excludes dense matrices and redistribution. At the selected BF16 ceiling: ${seconds(
        stage.nsFlops / (result.config.gemm * 1e12)
      )}, not a measured timing.`
    );
  }

  function renderResources(result) {
    renderBars(
      "resource-bars",
      [
        { label: `Modeled compute / PP ${result.computeStage.rank}`, value: result.computeSeconds, color: "kda" },
        { label: `CP on the critical path / PP ${result.criticalStage.rank}`, value: result.criticalStage.cpSeconds, color: "kda" },
        { label: `Shared NVLink budget / PP ${result.nvlStage.rank}`, value: result.nvlSeconds, color: "moe" },
        { label: `Shared NIC budget / PP ${result.networkStage.rank}`, value: result.networkSeconds, color: "mla" },
        { label: `Host link (offload) / PP ${result.hostStage.rank}`, value: result.hostSeconds, color: "gold" },
      ],
      seconds
    );
    text(
      "resource-summary",
      `Resource-load envelope = max(compute + CP, shared NVLink, shared NIC, host link) = ${seconds(
        result.resourceSeconds
      )}. CP collectives and KDA state summaries wait on the kernels around them, so they add to compute instead of overlapping it. Adding the nominal ${
        result.pipeline.estimated ? "balanced-chunk VPP estimate" : "balanced-stage compute bubble"
      } (${seconds(result.bubbleSeconds)}) gives the ${seconds(
        result.sketchSeconds
      )} diagnostic sketch. This is not a simulated schedule or validated step-time prediction; different resources may bottleneck on different ranks, and real overlap is not free.`
    );
    get("bubble-useful").style.width = `${100 / (1 + result.bubbleRatio)}%`;
    get("bubble-idle").style.width = `${(100 * result.bubbleRatio) / (1 + result.bubbleRatio)}%`;
    text(
      "bubble-label",
      `${number(100 * result.bubbleRatio)}% overhead / ${number((100 * result.bubbleRatio) / (1 + result.bubbleRatio))}% interval share`
    );
    text(
      "bubble-caption",
      `${result.config.pp} stages x ${result.config.mbs} microbatches, ${
        result.config.vp === 1 ? "one stage per rank" : `${result.config.vp} estimated loop chunks per rank`
      }. Scheduled compute: ${seconds(result.computeSeconds)}; nominal fill/drain: ${seconds(result.bubbleSeconds)}${
        result.pipeline.estimated ? ` using ${result.pipeline.bubbleFormula}` : ""
      }. Stage imbalance, pointwise work, CPU stalls and exposed communication are additional.`
    );
    const packets = get("pp-packets");
    packets.replaceChildren();
    const title = document.createElement("h3");
    title.textContent = "Outgoing PP packets: hidden + residual blocks";
    packets.appendChild(title);
    if (result.config.pp === 1) {
      const note = document.createElement("p");
      note.textContent = "PP1 has no pipeline send/receive edges.";
      packets.appendChild(note);
    }
    for (const edge of result.ppEdges.filter((item) => item.remote)) {
      const row = document.createElement("div");
      row.className = "packet-row";
      const label = document.createElement("span");
      label.textContent = result.pipeline.estimated
        ? `C${edge.sourceChunk + 1}/PP${edge.sourceRank} -> C${edge.destinationChunk + 1}/PP${edge.destinationRank}`
        : `PP${edge.sourceRank} -> ${edge.destinationRank}`;
      const blocks = document.createElement("div");
      blocks.className = "packet-blocks";
      blocks.setAttribute("aria-label", `One hidden stream and ${edge.blocks} of ${edge.stackBlocks} residual blocks`);
      for (let i = 0; i <= edge.blocks; i++) blocks.appendChild(document.createElement("span"));
      const volume = document.createElement("span");
      volume.textContent = `${bytes(edge.forwardBytes)} / forward`;
      row.append(label, blocks, volume);
      packets.appendChild(row);
    }
    const legend = document.createElement("p");
    legend.className = "note";
    legend.textContent = `Green = one hidden stream; pink = residual blocks. Each block represents [T,7168] in BF16. Backward sends the corresponding gradient packet; the per-stage ledger includes ${
      result.pipeline.estimated
        ? result.pipeline.residualCacheReuse
          ? "all incident chunk edges, including wraparound. With the AttnRes cache, a hop carries only the blocks the receiving rank has not already seen"
          : "all incident chunk edges, including wraparound. The AttnRes cache is off, so every boundary carries the whole residual stack"
        : "both adjacent edges' outbound traffic"
    }.`;
    packets.appendChild(legend);
  }

  function render() {
    const changes = normalizeAxes();
    const warning = get("roof-warning");
    if (!get("roof-controls").checkValidity()) {
      warning.hidden = false;
      warning.textContent = "Use positive rates within the displayed input ranges. Charts retain the last valid configuration.";
      return;
    }
    current = R.calculate(readConfig());
    const c = current.config;
    const hardware = current.hardware;
    text(
      "roof-hardware-note",
      `${hardware.label}: ${hardware.note} ${
        hardware.overriddenRates.length
          ? `Custom input overrides: ${hardware.overriddenRates.join(", ")}; no calibration measurements attached. `
          : ""
      }The NIC budget is a separate system assumption. Hardware selection does not establish memory fit.`
    );
    get("roof-hardware-note").dataset.hardware = c.hardware;
    get("roof-hardware-note").dataset.computeBasis = hardware.computeBasis;
    text("hardware-bf16-ridge", `${number(c.gemm / c.hbm)} FLOP/B`);
    text(
      "roof-result-caption",
      `Roofline for the configured recipe: ${c.world} ${hardware.label} GPUs${current.pipeline.estimated ? ` / estimated VPP${c.vp}` : ""}`
    );
    text(
      "roof-pipeline-mode",
      current.pipeline.estimated ? `Estimated VPP${c.vp} / interleaved 1F1B / automatic loop split` : "VPP1 / existing ordinary 1F1B model"
    );
    get("roof-pipeline-mode").dataset.vp = c.vp;
    get("roof-pipeline-mode").dataset.estimated = current.pipeline.estimated;
    const notices = changes.map((change) => `Adjusted to fit the ${c.world}-GPU mesh: ${change}.`);
    if (current.pipeline.estimated)
      notices.push(
        "VPP estimate: balanced-chunk bubble formula and full hidden/residual packets at every inter-rank chunk edge. Residual-cache reuse, communication startup and schedule-specific waits are not modeled; VPP does not divide resident state or prove memory fit."
      );
    if (c.cp > 1) notices.push("CP attention communication is not priced. The long-context time sketch is incomplete.");
    if (c.policy === "retain")
      notices.push(
        "Retained compute views and unreduced gradients increase live memory. This is an illustrative lifecycle, not proof that the recipe fits."
      );
    if (c.policy === "reshard-deferred")
      notices.push(
        "Parameters reshard after forward and backward, but unreduced FP32 gradients stay live across microbatches until the final reduction. Nominal collective counts do not establish memory fit."
      );
    if (c.segments > 1)
      notices.push(`Each logical document is ${number(c.seq / c.segments, 0)} tokens, not a contiguous ${number(c.seq, 0)}-token context.`);
    warning.hidden = notices.length === 0;
    warning.textContent = notices.join(" ");
    text(
      "roof-shape",
      `${hardware.label}: ${c.world} = PP${c.pp} x CP${c.cp} x DP${current.dp}; dense FSDP${current.stageRanks}; EP${c.ep} x expert FSDP${
        current.expertFsdp
      }${current.pipeline.estimated ? `; estimated VPP${c.vp}` : ""}. T_local = ${c.rows} x ${number(c.seq, 0)} / ${c.cp} = ${number(
        current.tokens,
        0
      )}. FP32 state / ${c.precision === "mxfp8-experts" ? "MXFP8 routed GEMMs, BF16 elsewhere" : "BF16 GEMMs"}.`
    );
    text("roof-tokens", `${number(current.globalTokens / 1e6)}M`);
    get("roof-tokens").dataset.tokens = current.globalTokens;
    text("roof-batch", `${number(current.globalRows, 0)} rows x ${number(c.seq, 0)} tokens. ${c.mbs} microbatches in one schedule.`);
    text("roof-expert-rows", number(current.expertRows));
    get("roof-expert-rows").dataset.rows = current.expertRows;
    text(
      "roof-expert-detail",
      `${current.localExperts} local experts; ${number(
        current.tokens * A.topK,
        0
      )} balanced routed assignments per input-rank equivalent. Expected rows, no token dropping.`
    );
    text("roof-sketch", seconds(current.sketchSeconds));
    text("roof-recipe-throughput", `${number(current.resourceTokensPerSecondPerGPU, 0)} tokens/s/GPU`);
    get("roof-recipe-throughput").dataset.throughput = current.resourceTokensPerSecondPerGPU;
    text("roof-recipe-tflops", `${number(current.resourceModelTFLOPsPerGPU, 1)} model TFLOP/s/GPU`);
    get("roof-recipe-tflops").dataset.tflops = current.resourceModelTFLOPsPerGPU;
    text(
      "roof-sketch-detail",
      `For this configured recipe: max(compute/HBM, shared NVLink, shared NIC, host link) + ${
        current.pipeline.estimated ? "estimated interleaved VPP bubble" : "nominal ordinary-1F1B bubble"
      }. ${
        c.cp > 1 ? "CP communication omitted. " : ""
      }Optimizer and non-matmul service omitted; optimistic analytic model, not measured training throughput.`
    );
    renderRoofline(current);
    renderFlops(current);
    renderTraffic(current);
    renderResources(current);
  }

  function apply(config) {
    for (const key of keys) controls[key].value = config[key];
    render();
  }

  const presets = {
    baseline: {},
    mxfp8: { precision: "mxfp8-experts" },
    ep1: { ep: 1 },
    split: { domain: 8 },
    long: { seq: 65536, cp: 16 },
    retain: { policy: "retain" },
    vpp2: { vp: 2 },
    offload: { ac: "selective", attnProj: "offload", attnCore: "offload" },
  };
  document.querySelectorAll("[data-preset]").forEach((button) =>
    button.addEventListener("click", () => {
      selectedStage = 3;
      apply(button.dataset.preset === "baseline" ? R.defaults : { ...readConfig(), ...presets[button.dataset.preset] });
    })
  );
  get("show-critical").addEventListener("click", () => {
    selectedStage = current.computeStage.rank;
    renderTraffic(current);
  });
  for (const key of keys)
    controls[key].addEventListener("change", () => {
      if (key === "hardware") {
        const profile = R.hardwareProfiles[controls.hardware.value];
        for (const rateKey of R.rateKeys) controls[rateKey].value = profile.rates[rateKey];
      }
      render();
    });

  const references = [
    { label: "2K / forced-balanced", seq: 2048, rows: 2, throughput: 372 },
    { label: "4K / forced-balanced", seq: 4096, rows: 1, throughput: 370 },
    { label: "4K / learned + blocking", seq: 4096, rows: 1, throughput: 297 },
  ];
  for (const reference of references) {
    const result = R.calculate({ seq: reference.seq, rows: reference.rows });
    const tf = (reference.throughput * result.conventionPerToken) / 1e12;
    const row = makeRow([
      reference.label,
      `${reference.rows} x ${number(reference.seq, 0)}`,
      reference.throughput,
      seconds(result.globalTokens / (512 * reference.throughput)),
      number(tf, 1),
      `${number((100 * tf) / 2500)}%`,
    ]);
    row.dataset.reference = reference.seq === 2048 ? "v1" : reference.throughput === 370 ? "v1-5" : "v1-6";
    get("measured-runs").querySelector("tbody").appendChild(row);
  }
  text("metadata-sol", `${number((R.calculate({ routingMap: "hybridep" }).metadataCall.nvl / (900 * 1e9)) * 1e3, 3)} ms`);

  function download(name, type, content) {
    const url = URL.createObjectURL(new Blob([content], { type }));
    const link = document.createElement("a");
    link.href = url;
    link.download = name;
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  get("export-json").addEventListener("click", () =>
    download(
      "kimi-k3-roofline.json",
      "application/json",
      JSON.stringify(
        {
          description:
            "Theoretical hardware/configuration ceiling, not profiler data or a launch configuration. CP communication and non-matmul work omitted.",
          precision: `FP32 master, gradient and optimizer state; ${
            current.config.precision === "mxfp8-experts" ? "MXFP8 routed experts, BF16 other GEMMs" : "BF16 model GEMMs"
          }; BF16 Muon Newton-Schulz working copy`,
          config: current.config,
          hardware: current.hardware,
          pipeline: current.pipeline,
          pipelineChunks: current.chunks.map((chunk) => ({
            index: chunk.index,
            rank: chunk.rank,
            local: chunk.local,
            layers: chunk.owned.layers.map((layer) => layer.index),
          })),
          pipelineEdges: current.ppEdges,
          structural: { parameters: A.totalParams, activeParameterConvention: A.activeParams, learnedActiveMatrices: A.linearParams },
          derived: {
            dp: current.dp,
            stageRanks: current.stageRanks,
            expertFsdp: current.expertFsdp,
            localTokens: current.tokens,
            globalTokens: current.globalTokens,
            expertRows: current.expertRows,
            causalModelFlops: current.causalModelFlops,
            modeledIssuedFlops: current.issuedFlops,
            conventionalFlopsPerToken: current.conventionPerToken,
            tokensPerGPUUpdate: current.tokensPerGPUUpdate,
            computeOnlyTokensPerSecondPerGPU: current.computeTokensPerSecondPerGPU,
            computeOnlyModelTFLOPsPerGPU: current.computeModelTFLOPsPerGPU,
            resourceModelTokensPerSecondPerGPU: current.resourceTokensPerSecondPerGPU,
            resourceModelTFLOPsPerGPU: current.resourceModelTFLOPsPerGPU,
            computeSeconds: current.computeSeconds,
            criticalSeconds: current.criticalSeconds,
            nvlSeconds: current.nvlSeconds,
            networkSeconds: current.networkSeconds,
            hostSeconds: current.hostSeconds,
            nominalBubbleSeconds: current.bubbleSeconds,
            sketchSeconds: current.sketchSeconds,
          },
          stages: current.stages.map((stage) => ({
            rank: stage.rank,
            layers: stage.owned.layers.map((layer) => layer.index),
            logicalChunks: stage.chunks.map((chunk) => chunk.index),
            stateBytes: stage.stateBytes,
            computeSeconds: stage.computeSeconds,
            cpSeconds: stage.cpSeconds,
            cpParts: stage.cpParts,
            cpTraffic: stage.cpTraffic,
            nvlSeconds: stage.nvlSeconds,
            networkSeconds: stage.networkSeconds,
            offloadBytesPerMicrobatch: stage.offloadBytesPerMicrobatch,
            hostSeconds: stage.hostSeconds,
            traffic: stage.traffic,
            expertNSFlops: stage.nsFlops,
          })),
        },
        null,
        2
      )
    )
  );
  get("export-csv").addEventListener("click", () => {
    const header = [
      "pp_rank",
      "gpu_hardware",
      "compute_rate_basis",
      "overridden_rates",
      "gpu_count",
      "pp_degree",
      "virtual_chunks_per_rank",
      "pipeline_schedule",
      "vpp_estimated",
      "logical_chunk_indices",
      "cp_degree",
      "ep_degree",
      "context",
      "rows_per_microbatch",
      "microbatches",
      "documents_per_row",
      "layer_checkpoint",
      "expert_precision",
      "kda_chunk_size",
      "routing_map",
      "fsdp_policy",
      "stage_ranks_per_nvl",
      "payload_copy_policy",
      "pp_hop_resource",
      "attn_res_cache",
      "local_tokens",
      "global_tokens",
      "gemm_tflops",
      "fp8_gemm_tflops",
      "hbm_tb_s",
      "nvl_gb_s",
      "network_gb_s",
      "host_gb_s",
      "attn_proj",
      "attn_core",
      "ffn",
      "routed",
      "state_bytes",
      "compute_sketch_s",
      "nvl_service_s",
      "network_service_s",
      "host_offload_bytes",
      "host_service_s",
      "pp_outbound_bytes",
      "expert_ns_flops",
    ];
    const c = current.config;
    const rows = current.stages.map((stage) => [
      stage.rank,
      c.hardware,
      current.hardware.computeBasis,
      current.hardware.overriddenRates.join(";"),
      c.world,
      c.pp,
      c.vp,
      current.pipeline.schedule,
      current.pipeline.estimated,
      stage.chunks.map((chunk) => chunk.index).join(";"),
      c.cp,
      c.ep,
      c.seq,
      c.rows,
      c.mbs,
      c.segments,
      c.ac,
      c.precision,
      c.kdaChunk,
      c.routingMap,
      c.policy,
      c.domain,
      c.copies,
      c.ppLink,
      c.attnResCache,
      current.tokens,
      current.globalTokens,
      c.gemm,
      c.fp8Gemm,
      c.hbm,
      c.nvl,
      c.network,
      c.host,
      c.attnProj,
      c.attnCore,
      c.ffn,
      c.routed,
      stage.stateBytes,
      stage.computeSeconds,
      stage.nvlSeconds,
      stage.networkSeconds,
      stage.hostBytes,
      stage.hostSeconds,
      stage.ppBytes,
      stage.nsFlops,
    ]);
    download("kimi-k3-roofline-stages.csv", "text/csv", [header, ...rows].map((row) => row.join(",")).join("\n") + "\n");
  });
  get("print-page").addEventListener("click", () => window.print());
  const theme = get("theme-toggle");
  let saved;
  try {
    saved = localStorage.getItem("kimi-k3-study-theme");
  } catch {}
  document.documentElement.classList.toggle("dark", saved === "dark" || (!saved && matchMedia("(prefers-color-scheme: dark)").matches));
  const themeLabel = () => (theme.textContent = document.documentElement.classList.contains("dark") ? "Light" : "Dark");
  theme.addEventListener("click", () => {
    document.documentElement.classList.toggle("dark");
    try {
      localStorage.setItem("kimi-k3-study-theme", document.documentElement.classList.contains("dark") ? "dark" : "light");
    } catch {}
    themeLabel();
  });
  themeLabel();
  apply(R.defaults);
})();
