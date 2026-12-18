(() => {
  const training = window.DeepSeekV41Training;
  const shapes = window.DeepSeekV41Shapes;
  const $ = (id) => document.getElementById("flash-" + id);
  const isMemory = Boolean($("ranks"));
  const roof = window.DeepSeekV41Roofline;
  const form = $("config");
  const fields = form.elements;
  const number = (x, digits = 0) => x.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
  const gib = (x) => number(x / 2 ** 30, 1) + " GiB";
  const size = (x) => (x >= 2 ** 30 ? number(x / 2 ** 30, 2) + " GiB" : number(x / 2 ** 20, 2) + " MiB");
  const sec = (x) => (x < 0.01 ? number(x * 1000, 2) + " ms" : number(x, 2) + " s");
  const layout = (x) => (x.pp === 1 ? "FSDP" + x.dp : "PP" + x.pp + " · " + (x.vp === 1 ? "1F1B" : "V2"));
  const key = (x) => x.pp + "-" + x.vp;
  const policies = { replay: "Replay blocks", retain: "Keep EP data", offload: "Offload inputs" };
  const colors = ["encoder", "decoder", "moe", "vision", "gold", "residual", "muted", "line-strong", "line"];
  const memory = [
    "Expert state",
    "Dense state",
    "Engram state",
    "Views + extra gradients",
    "Saved activations",
    "Pending sends",
    "Engram metadata",
    "Active buffers",
    "Reserve",
  ];
  const time = [
    "Matrix multiplies",
    "Attention + search",
    "Expert exchanges",
    "Engram backward + I/O",
    "FSDP overhead",
    "Exposed host copies",
    "Other layer work",
    "Engram ID requests",
    "Pipeline idle",
    "Exposed hops",
    "Stage gather + reduce",
    "Optimizer update",
  ];
  const presets = {
    reference: { world: 64, context: 4096, docs: 1, batch: 262144, ep: 64, policy: "replay", domain: 64, overlap: "ideal" },
    small: { world: 32, context: 4096, docs: 1, batch: 2 ** 22 },
    packed: { world: 64, context: 4096, docs: 4, batch: 2 ** 22 },
    scale: { world: 512, context: 8192, docs: 1, batch: 2 ** 25 },
    long: { world: 512, context: 65536, docs: 1, batch: 2 ** 25 },
  };
  const mirrors = isMemory ? {} : { gpus: "world", overlap: "overlap" };
  let study, selected;

  function recipeControls() {
    const choices = (name, label, values) => {
      const items = Array.isArray(values) ? values.map((n) => [n, number(n)]) : Object.entries(values);
      return `<label>${label}<select name="${name}">${items
        .map(([v, text]) => `<option value="${v}"${v === training.defaults[name] ? " selected" : ""}>${text}</option>`)
        .join("")}</select></label>`;
    };
    const hardware = (name, label) =>
      `<label>${label}<input name="${name}" type="number" min="${name === "host" || name === "reserve" ? 0 : 1}"
        ${name === "capacity" ? 'max="288"' : ""} step="any" value="${training.defaults[name]}" required /></label>`;
    form.innerHTML = `<div class="flash-presets" role="group" aria-label="Training scenarios">
      <button type="button" data-flash-case="small">32 GPUs · 4K</button>
      <button type="button" data-flash-case="reference">64 GPUs · 4K per rank</button>
      <button type="button" data-flash-case="packed">Four packed 4K docs</button>
      <button type="button" data-flash-case="scale">512 GPUs · 8K</button>
      <button type="button" data-flash-case="long">512 GPUs · 64K</button>
    </div>
    <p class="note">Each preset restores the default assumptions. Change one field at a time to see what affects the ranking.</p>
    <div class="flash-fields">
      ${choices("world", "GB300 GPUs", [32, 64, 128, 256, 512])}
      ${choices("context", "Tokens / document", [4096, 8192, 16384, 32768, 65536])}
      ${choices("docs", "Docs / microbatch", [1, 2, 4])}
      ${choices("batch", "Tokens / update", [262144, 2097152, 4194304, 8388608, 16777216, 33554432])}
      ${choices("ep", "Maximum EP", [8, 16, 32, 64])}
      ${choices("policy", "Checkpoint policy", { auto: "Compare all", ...policies })}
      ${choices("overlap", "FSDP overlap", { ideal: "Ideal", stress: "With contention", serial: "Serialized" })}
      ${choices("domain", "GPUs / NVLink domain", [64, 8])}
      ${choices("optimizer", "Optimizer assignment", { adamw: "AdamW", mixed: "DeepSeek mix" })}
      ${choices("exchange", "Engram exchange", { fixed: "Fixed slots", balanced: "Balanced ideal" })}
      ${choices("gradient", "Engram gradient", { direct: "Add in place", dense: "Dense temporary" })}
      ${choices("candidates", "Decoder search", { positions: "Position IDs", blocks: "Block IDs", full: "Unrestricted" })}
    </div>
    <details id="flash-execution"><summary>Search work, pipeline buffers and host allocation</summary>
    <div class="flash-fields">
      ${choices("tiles", "Decoder search tiles", { rectangular: "Before masking", causal: "Visible only" })}
      ${choices("sends", "Backward packets", { stream: "Release on send", defer: "Hold until drain" })}
      ${choices("hostPool", "Host allocation", { exact: "Exact live bytes", rounded: "Rounded pools" })}
    </div>
    <p class="note">Position and block IDs encode the same hierarchical search. Unrestricted Reindex can choose different positions.
      Visible-only tiles assume perfect skipping of masked scores. Holding packets counts every pending backward tensor until the pipeline drains.
      Rounded pools keep each chunk's largest allocation and round individual buffers up to a power of two.</p></details>
    <details><summary>Hardware rates and memory allowances</summary>
    <div class="flash-fields">
      ${hardware("capacity", "Usable HBM · GiB")}
      ${hardware("reserve", "Reserve · GiB")}
      ${hardware("host", "Host / GPU · GiB")}
      ${hardware("c2c", "Host link · GB/s")}
      ${hardware("bf16", "BF16 · TFLOP/s")}
      ${hardware("fp32", "FP32 · TFLOP/s")}
      ${hardware("hbm", "HBM · TB/s")}
      ${hardware("nvlink", "NVLink · GB/s")}
      ${hardware("nic", "Network · GB/s")}
    </div>
    <p class="note">Bandwidths are decimal, per GPU and one way. Storage uses binary GiB. The 276.6 GiB usable capacity follows
      <a href="https://anijain2305.github.io/posts/kimi-k3-roofline/">Jain's GB300 example</a>. The reserve covers runtime allocations,
      communication buffers, fragmentation and missing temporaries. Adjust it against a trace. The FP32 rate is illustrative.</p>
    </details>`;
  }

  function linkRecipe() {
    const search = window.DeepSeekV41Series.linkRecipe(study.config, selected === study.candidates[0] ? null : key(selected));
    if (location.protocol === "https:" || location.protocol === "http:") {
      const url = new URL(location.href);
      url.search = search;
      if (url.href !== location.href) history.replaceState(history.state, "", url);
    }
  }

  function bars(values, labels, format) {
    const max = Math.max(...values);
    return values
      .map(
        (v, i) => `<div class="flash-bar">
      <span>${labels[i]}</span><span class="flash-track"><i style="width:${(100 * v) / max}%;background:var(--${
        colors[i % colors.length]
      })"></i></span>
      <b>${format(v)}</b></div>`
      )
      .join("");
  }
  function metrics(entries) {
    return entries.map(([value, label]) => `<div><strong>${value}</strong><span>${label}</span></div>`).join("");
  }
  function options(select, entries, value) {
    select.replaceChildren(...entries.map(([id, text]) => new Option(text, id)));
    select.value = value;
  }
  function status(x) {
    const c = study.config;
    if (x.peak.bytes > c.capacity * 2 ** 30) return gib(x.peak.bytes - c.capacity * 2 ** 30) + " over";
    if (x.hostPeak > c.host * 2 ** 30) return "Host over";
    return isMemory ? gib(c.capacity * 2 ** 30 - x.peak.bytes) + " free" : sec(x.seconds);
  }

  function renderRanking() {
    const { config: c } = study;
    const candidates = isMemory ? study.candidates : roof.ordered();
    const calibrating = !isMemory && roof.mode !== "analytical";
    const top = candidates[0];
    const eligible = candidates.filter((x) => x.fits);
    const state = shapes.stateBytes(c.optimizer) / c.world;
    $("sizing").textContent =
      `${number(c.batch)} tokens per update · ${number(top.tokens)} tokens per local microbatch · ${gib(state)} average FP32 state · ${
        c.capacity
      } GiB usable per GPU. Text only, TP1, CP1. Each GPU keeps a ${c.reserve} GiB reserve.` +
      (c.optimizer === "mixed"
        ? " Muon and Sinkhorn use one moment. Their modeled update is a traffic floor. Measure the iterative work and workspace separately."
        : "") +
      (c.exchange === "balanced" ? " Balanced exchange assumes even demand with no extra coordination cost." : "") +
      (c.candidates === "full" ? " Unrestricted Reindex searches the full visible history and can change the selected positions." : "");
    const margin = eligible.length > 1 ? (eligible[1].seconds / top.seconds - 1) * 100 : 0;
    const summary = calibrating
      ? roof.verdict()
      : isMemory
        ? `${layout(top)} leaves ${gib(
            c.capacity * 2 ** 30 - top.peak.bytes
          )} free on its fullest GPU after the reserve. Select a layout to see what each rank holds.`
        : `${layout(top)} has the shortest modeled update at ${sec(top.seconds)}. ${
            eligible.length > 1
              ? `${layout(eligible[1])} takes ${number(margin, 1)}% longer. Compare them on hardware before choosing.`
              : "Test its memory headroom with a real batch."
          }`;
    $("verdict").innerHTML = top.fits
      ? `<strong>${eligible.length} of ${candidates.length} layouts within budget.</strong> ${summary}`
      : `<strong>No layout clears both budgets.</strong> ${gib(top.peak.bytes)} is the smallest device estimate. ${
          state > c.capacity * 2 ** 30
            ? "Even the evenly divided FP32 state exceeds capacity. Try more GPUs."
            : "Try a smaller local microbatch, another policy or more GPUs."
        }`;
    const max = Math.max(c.capacity * 2 ** 30, ...candidates.map((x) => x.peak.bytes));
    $("ranking").innerHTML = candidates
      .map(
        (x) => `<tr class="${x.fits ? "" : "over"}">
      <td><button type="button" data-layout="${key(x)}">${layout(x)}</button></td>
      <td>${x.dp} / ${x.ep}</td><td>${x.mbs}</td><td>${policies[x.policy]}</td>
      <td><div class="flash-budget"><span class="flash-track"><i style="width:${(100 * x.peak.bytes) / max}%"></i>
      <em style="left:${(100 * c.capacity * 2 ** 30) / max}%"></em></span>${gib(x.peak.bytes)}</div></td>
      ${
        calibrating && x.fits
          ? roof.cells(x)
          : `<td>${status(x)}</td><td>${isMemory ? gib(x.hostPeak) : x.fits ? number(x.throughput) : "&mdash;"}</td>`
      }</tr>`
      )
      .join("");
    if (!isMemory)
      options(
        $("layout"),
        candidates.map((x) => [key(x), layout(x)]),
        key(top)
      );
  }

  function renderRank() {
    const rank = selected.ranks[Number($("rank").value)];
    for (const b of $("ranks").querySelectorAll("button")) b.setAttribute("aria-pressed", Number(b.dataset.rank) === rank.rank);
    const mem = Object.values(rank.memory);
    $("memory-bars").innerHTML = bars(mem, memory, gib);
    const ranges = rank.owned.map((ch, j) => `L${ch.first}–${ch.last} × ${rank.live[j]}`);
    $("rank-note").textContent = `Rank ${rank.rank} holds ${ranges.join(
      " and "
    )} unfinished forwards when checkpoints and pending sends peak together. Its budget is ${gib(rank.bytes)} on device and ${gib(
      rank.host
    )} on the host. Each bar uses the largest category as its scale.`;
    window.DeepSeekV41Memory.render(selected, study.config, rank);
  }

  function renderMemory(x, c) {
    const max = Math.max(x.peak.bytes, c.capacity * 2 ** 30);
    $("rank-title").textContent = `${layout(x)} · peak on rank ${x.peak.rank}`;
    options(
      $("rank"),
      x.ranks.map((r) => [r.rank, r.rank]),
      x.peak.rank
    );
    $("ranks").innerHTML = x.ranks
      .map((r) => {
        const ranges = r.owned.map((ch) => `L${ch.first}–${ch.last}`).join(" + ");
        const segments = Object.values(r.memory)
          .map((v, i) => `<i style="background:var(--${colors[i]});width:${(100 * v) / max}%" title="${memory[i]} · ${gib(v)}"></i>`)
          .join("");
        return `<button type="button" data-rank="${r.rank}"><b>Rank ${r.rank}</b><span>${ranges}</span>
        <span class="flash-track">${segments}<em style="left:${(100 * c.capacity * 2 ** 30) / max}%"></em></span>
        <strong>${gib(r.bytes)}</strong></button>`;
      })
      .join("");
    $("policies").innerHTML =
      x.options
        .map(
          (o) => `<div class="flash-policy"><strong>${policies[o.policy]}</strong><b>${status(o)}</b>
      <small>${gib(o.peak.bytes)} GPU · ${gib(o.hostPeak)} host · ${o.exchanges} EP exchanges</small></div>`
        )
        .join("") + (x.options.length === 1 ? '<a href="#recipes">Choose “Compare all” to see the alternatives.</a>' : "");
    const t = x.tables[0];
    const extra = c.gradient === "dense" && x.mbs > 1 ? 4 * t.rows * window.DeepSeekV41.spec.engramHeadDim : 0;
    $("lookup").innerHTML =
      `<h3>L2 · ${x.dp} row owners · ${c.exchange === "fixed" ? "fixed slots" : "balanced ideal"}</h3>` +
      '<div class="flash-metrics">' +
      metrics([
        [number(t.slots), "Reserved rows per owner"],
        [size(t.useful), "Useful BF16 features"],
        [size(t.response), "Remote response"],
        [number(t.buffer / t.useful, 2) + "×", "Allocated slots / useful rows"],
      ]) +
      `</div><p class="note">An owner keeps ${number(t.rows)} rows. One requester sends ${size(t.request)} of IDs and flags to its peers.
        The remote response counts ${x.dp - 1} peers. Including local slots, a BF16 buffer takes ${size(t.buffer)}.
        Backward budgets ${size(4 * t.buffer)} for the BF16 buffers and FP32 cast${extra ? `, plus ${size(extra)} for a fresh dense gradient` : ""}.
        L15 reserves ${number(x.tables[1].slots)} rows per owner.</p>`;
    renderRank();
  }

  function renderCost(baseline, c) {
    const calibrated = roof.row(baseline).calibrated;
    const x = roof.mode !== "analytical" && calibrated ? calibrated : baseline;
    const missing = roof.mode === "calibrated" && !calibrated;
    const label = x === baseline ? "Analytical" : "Calibrated";
    $("breakdown").hidden = missing;
    $("breakdown-title").textContent = label + " time by component";
    $("sensitivity").hidden = roof.mode === "calibrated";
    $("time-title").textContent = `${layout(x)} · ${c.world} GB300s`;
    $("shape").textContent = `${number(c.batch)} tokens per update · ${x.dp} DP × ${x.pp} PP · EP${x.ep} × expert FSDP${x.expertFsdp} · ${
      x.mbs
    } microbatch${x.mbs === 1 ? "" : "es"} of ${c.docs} × ${number(c.context)} tokens · ${policies[x.policy]}.`;
    const rate = x.throughput;
    $("metrics").innerHTML = metrics(
      roof.mode === "both" && x.fits
        ? [
            [sec(baseline.seconds), "Analytical update"],
            [calibrated ? sec(x.seconds) : "—", "Calibrated update"],
            [number(baseline.throughput), "Analytical tokens/s/GPU"],
            [calibrated ? number(rate) : "—", "Calibrated tokens/s/GPU"],
          ]
        : missing
          ? [
              ["—", "Calibrated update"],
              ["—", "Tokens/s/GPU"],
              [gib(x.peak.bytes), "Largest GPU budget"],
              [gib(x.hostPeak), "Largest host budget"],
            ]
          : [
              [status(x), x.fits ? label + " update" : "Outside budget"],
              [x.fits ? number(rate) : "—", "Tokens/s/GPU"],
              [x.fits ? number((rate * study.work.conventional) / 1e12, 1) : "—", "Model TFLOP/s/GPU"],
              [gib(x.peak.bytes), "Largest GPU budget"],
            ]
    );
    $("time-bars").innerHTML = bars(Object.values(x.times), time, sec);
    const s = x.slow;
    const wait = x.times.bubbles + x.times.hops;
    const order = Object.values(s.times);
    const biggest = order.indexOf(Math.max(...order));
    const fsdpNote =
      x.pp === 1
        ? `The FSDP collectives alone would take ${sec(s.fsdpSolo)}. Overlap leaves ${sec(s.times.fsdp)} on the critical path.`
        : `Retaining stage weights moves the gather and gradient reduction to the update boundary (${sec(
            x.times.sync
          )}). Waiting for other stages adds ${sec(wait)}, including ${sec(x.times.hops)} for exposed transfers.`;
    $("pace").innerHTML = `${x.fits ? "" : '<p class="flash-alert">This layout exceeds the budget. The bars show hypothetical costs only.</p>'}
      <p>Rank ${s.rank} has the most scheduled work. Its largest component is <strong>${time[biggest].toLowerCase()}</strong> at ${sec(
        order[biggest]
      )}.</p>
      <p>${fsdpNote}</p><p>Each GPU handles ${number(x.tokens * 6)} balanced assignments per layer. With ${384 / x.ep} experts, that gives ${number(
        x.expertRows,
        1
      )} rows per expert and ${size(x.epBytes)} sent per exchange.</p>`;
    $("flops").innerHTML = metrics([
      [number(study.work.linear / 1e9, 2), "Matrix training GFLOP/token"],
      [number(study.work.replay / 1e9, 2), "Extra matrix replay"],
      [number(study.work.conventional / 1e9, 2), "Conventional model GFLOP/token"],
      [number(study.work.issued / 1e9, 2), "Estimated contractions incl. replay"],
    ]);
  }

  function renderEngramComparison() {
    for (const [scenario, label] of [
      ["scale", "8k"],
      ["long", "64k"],
    ]) {
      const winners = {};
      for (const exchange of ["fixed", "balanced"]) {
        const { candidates } = training.compare({ ...presets[scenario], exchange });
        const cell = $(label + "-" + exchange);
        const best = candidates[0];
        if (!best.fits) {
          cell.textContent = "No fit";
          continue;
        }
        winners[exchange] = best;
        cell.innerHTML = `<a href="#recipes" data-flash-case="${scenario}" data-exchange="${exchange}">${layout(best)} <strong>${sec(
          best.seconds
        )}</strong></a>
          <span class="note">${policies[best.policy]} <span>${gib(best.peak.bytes)} GPU</span></span>`;
      }
      if (label !== "8k" || !winners.fixed || !winners.balanced) continue;
      const same = key(winners.fixed) === key(winners.balanced);
      const full = (strategy) => training.lookup(0, presets.scale.world, presets.scale.context, strategy).buffer;
      $("engram-takeaway").textContent =
        `At 8K the FSDP512 response buffer per table shrinks from ${size(full("fixed"))} to ${size(full("balanced"))}. ` +
        (same
          ? `${layout(winners.fixed)} leads under both assumptions.`
          : `The predicted lead moves from ${layout(winners.fixed)} to ${layout(
              winners.balanced
            )}. Measure the distribution of requests per owner before picking a layout.`);
    }
  }

  function renderScan() {
    const data = [4096, 8192, 16384, 65536, 262144, 1048576].map((n) => training.work(n, study.config.candidates, study.config.tiles));
    const max = Math.max(...data.map((d) => Math.max(d.main, d.search)));
    $("scan").innerHTML =
      '<div class="flash-scale"><b>Context</b><b>Main attention</b><b>Search only</b></div>' +
      data
        .map(
          (w, i) =>
            `<div class="flash-scale"><b>${["4K", "8K", "16K", "64K", "256K", "1M"][i]}</b>${[w.main, w.search]
              .map(
                (v, j) =>
                  `<span><i style="width:${(100 * v) / max}%;background:var(--${j ? "decoder" : "encoder"}-soft)"></i><b>${number(
                    v / 1e9,
                    3
                  )}</b></span>`
              )
              .join("")}</div>`
        )
        .join("");
  }

  function renderExperiment() {
    const [first, second] = study.candidates;
    const show = second.fits && roof.mode !== "calibrated";
    $("experiment").hidden = !show;
    if (!show) return;
    const delta = $("latency").valueAsNumber;
    $("latency-value").textContent = delta + " µs";
    const solo = first.epBytes / (study.config.nvlink * 1e3);
    const count = shapes.layers.length * first.mbs * first.exchanges;
    const threshold =
      first.pp === 1 && first.ep !== second.ep
        ? `Across ${number(count)} exchanges, an extra ${number((1e6 * (second.seconds - first.seconds)) / count, 1)} µs each would erase its lead.`
        : "";
    $("experiment-note").textContent = `The analytical leader uses EP${first.ep} at ${number(
      solo,
      1
    )} µs per exchange. ${threshold} The slider changes only EP${
      first.ep
    } exchanges in this comparison. The ranking and timing profile stay unchanged.`;
    const pair = [first, second].map((x) => {
      if (x.ep !== first.ep || !delta) return x;
      return training.evaluateRecipe({ ...study.config, pp: x.pp, vp: x.vp, policy: x.policy }, (family, name, cost) =>
        family === "communication" && name.startsWith("EP") ? cost + delta / 1e6 : cost
      );
    });
    $("race").innerHTML = bars(
      pair.map((x) => x.seconds),
      pair.map((x) => layout(x) + " · EP" + x.ep),
      sec
    );
    const gap = pair[1].seconds - pair[0].seconds;
    $("race-result").textContent = `${layout(gap >= 0 ? first : second)} leads this pair by ${sec(Math.abs(gap))}.`;
  }

  function renderPacket() {
    const n = Number($("cut").value);
    $("cut-value").value = n;
    const x = selected;
    const p = training.packet(shapes.layers[n - 1], x.tokens, study.config.context, study.config.candidates);
    const components = [p.stream, p.pool, p.selected, p.selected, p.candidates];
    const draw = (backward) => `<div class="flash-wire"><b>${backward ? "Backward" : "Forward"}</b>
      <span class="flash-track">${components
        .slice(0, backward ? 3 : 5)
        .map((v, i) => `<i style="width:${(100 * v) / p.forward}%;background:var(--${colors[i]})"></i>`)
        .join("")}</span>
      <strong>${size(backward ? p.backward : p.forward)}</strong></div>`;
    $("packet").innerHTML =
      draw(false) +
      draw(true) +
      '<div class="flash-legend">' +
      components
        .map(
          (v, i) =>
            `<span><i style="background:var(--${colors[i]})"></i>${
              [
                "Streams + mix",
                "KV + index keys",
                "Scores",
                "Selected IDs",
                study.config.candidates === "blocks" ? "Block IDs" : "Candidate positions",
              ][i]
            } · ${size(v)}</span>`
        )
        .join("") +
      "</div>";
    const cuts = x.ranks
      .flatMap((r) => r.owned)
      .filter((ch) => ch.cut)
      .sort((a, b) => a.last - b.last);
    $("hops").innerHTML = cuts.length
      ? "Inspect a cut in this schedule " +
        cuts
          .map(
            (ch) =>
              `<button type="button" data-cut="${ch.last}" aria-pressed="${ch.last === n}">L${ch.last} · ${ch.local ? "NVLink" : "NIC"}</button>`
          )
          .join(" ") +
        " Moving the slider inspects a packet without changing the schedule."
      : "The selected layout has no pipeline transfers. The slider previews a hypothetical split.";
  }

  const projections = shapes.layers[2].gemms.filter((g) => !g.fp32);
  function renderPlot() {
    const c = study.config;
    const points = projections.map((g) => training.gemm(g, selected.tokens, selected.ep, c));
    const index = Number($("gemm").value);
    const chosen = points[index];
    const measured = roof.forward(chosen);
    const achieved = measured ? (2 * chosen.m * chosen.k * chosen.n * chosen.groups) / (measured * 1e6) : 0;
    const ceiling = Math.max(c.bf16, achieved);
    const ridge = c.bf16 / c.hbm;
    const x = (intensity) => 56 + (Math.log2(intensity) - 4) * 48;
    const atRate = (rate) => 218 - (184 * rate) / ceiling;
    const y = (intensity) => atRate(Math.min(c.bf16, intensity * c.hbm));
    const ridgeX = Math.max(56, Math.min(488, x(ridge)));
    const pointsSvg = points.map(
      (p, i) =>
        `<circle cx="${x(p.intensity)}" cy="${y(p.intensity)}" r="${i === index ? 7 : 4.5}" fill="var(--${
          i === index ? "decoder" : "encoder"
        })" stroke="var(--card)" stroke-width="1.5"><title>${p.name} · ${number(p.intensity, 1)} FLOP/B</title></circle>`
    );
    pointsSvg.push(pointsSvg.splice(index, 1)[0]);
    $("plot").innerHTML = `<svg role="img" aria-label="BF16 roofline, ridge at ${number(ridge, 1)} FLOP per byte. ${chosen.name} is ${
      chosen.bandwidth ? "bandwidth" : "compute"
    } limited." viewBox="0 0 516 274">
      <text x="56" y="16">TFLOP/s</text>
      ${[0, 0.25, 0.5, 0.75, 1]
        .map(
          (f) =>
            `<path stroke="var(--line)" d="M56 ${218 - f * 184}H488"/><text text-anchor="end" x="48" y="${222 - f * 184}">${number(
              ceiling * f
            )}</text>`
        )
        .join("")}
      ${[16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192].map((v) => `<text text-anchor="middle" x="${x(v)}" y="238">${v}</text>`).join("")}
      <text x="272" y="264" text-anchor="middle">Arithmetic intensity · FLOP/byte (log₂)</text>
      <path d="M${ridgeX} 34V218" stroke="var(--line-strong)" stroke-dasharray="4 4"/>
      <path d="${Array.from({ length: 217 }, (_, i) => `${i ? "L" : "M"}${56 + 2 * i} ${y(2 ** (4 + i / 24))}`).join(
        " "
      )}" fill="none" stroke="var(--encoder)" stroke-width="2.5"/>
      ${pointsSvg.join("")}
      ${
        measured
          ? `<path d="M${x(chosen.intensity)} ${y(chosen.intensity)}V${atRate(achieved)}" stroke="var(--moe)" stroke-dasharray="3 3"/>
        <circle cx="${x(chosen.intensity)}" cy="${atRate(achieved)}" r="5" stroke="var(--card)" fill="var(--moe)"><title>Measured · ${number(
          achieved,
          1
        )} TFLOP/s</title></circle>`
          : ""
      }</svg>`;
    $("gemm-detail").innerHTML = `<span class="label">${chosen.name}</span>
      <strong>${chosen.bandwidth ? "HBM" : "Compute"} limited</strong>
      <p>${chosen.groups} × [${number(chosen.m)}, ${chosen.k}] × [${chosen.k}, ${chosen.n}]</p>
      <p>${number(chosen.intensity, 1)} FLOP/byte at a ridge of ${number(ridge, 1)}. The forward products together need at least ${number(
        chosen.forward * 1e6,
        1
      )} µs under these assumptions.</p>
      ${
        measured
          ? `<p class="flash-achieved">Measured · ${number(measured, 2)} µs · ${number(achieved, 1)} TFLOP/s.
        ${achieved > Math.min(c.bf16, chosen.intensity * c.hbm) ? "Above the modeled ceiling. Check rates, cache reuse and timing units." : ""}</p>`
          : roof.mode !== "analytical"
            ? "<p>No forward timing for this projection.</p>"
            : ""
      }
      <small>One point per BF16 projection in L3. Equal shapes can overlap.</small>`;
  }

  function inspect(x) {
    selected = x;
    linkRecipe();
    for (const b of $("ranking").querySelectorAll("button")) {
      const active = b.dataset.layout === key(x);
      b.setAttribute("aria-pressed", active);
      b.closest("tr").classList.toggle("inspected", active);
    }
    if (isMemory) return renderMemory(x, study.config);
    $("layout").value = key(x);
    roof.render(x);
    renderCost(x, study.config);
    renderExperiment();
    renderPlot();
    renderPacket();
  }

  function update(layoutKey) {
    if (!form.checkValidity()) {
      $("adjust").textContent = "Enter valid hardware values. Charts still show the last valid recipe.";
      return;
    }
    const notices = [];
    for (const [name, allowed] of [
      ["docs", (v) => v * Number(fields.context.value) <= 65536],
      ["batch", (v) => v % (Number(fields.context.value) * Number(fields.docs.value) * Number(fields.world.value)) === 0],
    ]) {
      const select = fields[name];
      for (const option of select.options) option.disabled = !allowed(Number(option.value));
      if (select.selectedOptions[0].disabled) {
        select.value = Array.from(select.options).find((o) => !o.disabled).value;
        notices.push(
          name === "docs"
            ? "Reduced packing to one document to stay within 65,536 local tokens."
            : `Adjusted the update to ${number(Number(select.value))} tokens so every layout has whole microbatches per DP rank.`
        );
      }
    }
    $("adjust").textContent = notices.join(" ");
    const c = Object.fromEntries(Array.from(new FormData(form), ([k, v]) => [k, typeof training.defaults[k] === "number" ? Number(v) : v]));
    for (const [id, name] of Object.entries(mirrors)) $(id).value = fields[name].value;
    study = training.compare(c);
    if (!isMemory) roof.load(study);
    renderRanking();
    const top = study.candidates[0];
    inspect(study.candidates.find((x) => key(x) === layoutKey) || (isMemory ? top : roof.ordered()[0]));
    if (isMemory) return;
    renderScan();
    const scenario = c.overlap === "ideal" ? "stress" : "ideal";
    const other = training.compare({ ...c, overlap: scenario }).candidates[0];
    const mode = { ideal: "ideal overlap", stress: "contention", serial: "serialized collectives" };
    $("sensitivity").textContent = top.fits
      ? `Analytical sensitivity. With ${mode[c.overlap]}, ${layout(top)} leads at ${sec(top.seconds)}. With ${mode[scenario]}, ${layout(
          other
        )} leads at ${sec(other.seconds)}. ${
          key(other) !== key(top)
            ? "Changing overlap alone reverses the order. Measure the collectives alongside the real kernels."
            : "The first choice stays the same in this comparison."
        }`
      : "Overlap changes time only. It cannot bring an over-budget layout into the ranking.";
  }

  recipeControls();
  if (!isMemory) renderEngramComparison();
  const initial = window.DeepSeekV41Series.recipe();
  $("execution").open = ["sends", "hostPool", "tiles"].some((k) => initial.config[k] !== training.defaults[k]);
  for (const [name, value] of Object.entries(initial.config)) {
    const field = fields[name];
    if (name === "batch" && !Array.from(field.options).some((o) => Number(o.value) === value)) field.add(new Option(number(value), value));
    field.value = value;
    if (!field.value || !field.validity.valid) field.value = training.defaults[name];
  }
  for (const [id, name] of Object.entries(mirrors)) {
    $(id).innerHTML = fields[name].innerHTML;
    $(id).addEventListener("change", () => {
      fields[name].value = $(id).value;
      update(id === "overlap" ? key(selected) : undefined);
    });
  }
  form.addEventListener("change", (e) => update(e.target.name === "overlap" ? key(selected) : undefined));
  form.addEventListener("submit", (e) => {
    e.preventDefault();
    update();
  });
  $("reset").addEventListener("click", () => {
    form.reset();
    if (!isMemory) $("latency").value = 0;
    update();
  });
  for (const b of document.querySelectorAll("[data-flash-case]")) {
    b.addEventListener("click", () => {
      form.reset();
      for (const [name, value] of Object.entries(presets[b.dataset.flashCase])) fields[name].value = value;
      if (b.dataset.exchange) fields.exchange.value = b.dataset.exchange;
      if (!isMemory) $("latency").value = 0;
      update(b.dataset.flashCase === "reference" ? "1-1" : undefined);
    });
  }
  $("ranking").addEventListener("click", (e) => {
    const b = e.target.closest("[data-layout]");
    if (b) inspect(study.candidates.find((x) => key(x) === b.dataset.layout));
  });
  if (isMemory) {
    update(initial.layout);
    $("ranks").addEventListener("click", (e) => {
      const b = e.target.closest("[data-rank]");
      if (b) {
        $("rank").value = b.dataset.rank;
        renderRank();
      }
    });
    $("rank").addEventListener("change", renderRank);
    return;
  }
  $("layout").addEventListener("change", () => inspect(study.candidates.find((x) => key(x) === $("layout").value)));
  $("best").addEventListener("click", () => inspect(roof.ordered()[0]));
  $("cut").addEventListener("input", renderPacket);
  $("latency").addEventListener("input", renderExperiment);
  $("hops").addEventListener("click", (e) => {
    if (e.target.dataset.cut) {
      $("cut").value = e.target.dataset.cut;
      renderPacket();
      $("cut").focus({ preventScroll: true });
    }
  });
  options(
    $("gemm"),
    projections.map((g, i) => [i, g.name]),
    projections.findIndex((g) => g.routed)
  );
  $("gemm").addEventListener("change", renderPlot);
  $("export").addEventListener("click", () => {
    const exportData = {
      scope:
        "Text training only. Analytical candidates and memory-filtered recipe ranks. Timings in seconds except profile entries, storage in bytes, work in FLOP/token.",
      source: "https://shuhuayu.github.io/studies/deepseek-v4-1-flash-roofline.html",
      assumptions:
        "FP32 state and gradients, BF16 lookups and residual streams, TP1 and CP1, balanced experts, independent pipeline links. Mixed optimizer timing is a single-pass HBM floor.",
      inspected: key(selected),
      ...study,
      ...roof.exportData(),
    };
    roof.download(exportData, "deepseek-v41-flash-" + study.config.world + "-gb300");
  });
  roof.init(() => {
    roof.load(study);
    renderRanking();
    inspect(selected);
  });
  update(initial.layout);
})();
