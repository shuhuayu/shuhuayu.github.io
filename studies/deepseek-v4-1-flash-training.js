((root) => {
  const node = typeof module === "object" && module.exports;
  const model = node ? require("./deepseek-v4-1-flash-model.js") : root.DeepSeekV41;
  const shapes = node ? require("./deepseek-v4-1-flash-shapes.js") : root.DeepSeekV41Shapes;
  const schedule = node ? require("./deepseek-v4-1-flash-schedule.js") : root.DeepSeekV41Schedule;
  const {
    dim,
    heads,
    headDim,
    indexHeads,
    indexDim,
    hcCopies,
    activeExperts,
    experts,
    expertDim,
    engramHeadDim,
    topK,
    candidateBlocks,
    candidateBlockSize,
  } = model.spec;
  const { layers, embedding, finalNorm } = shapes;
  const GiB = 2 ** 30;
  const sum = (items, fn) => items.reduce((s, x) => s + fn(x), 0);
  const defaults = {
    world: 64,
    context: 4096,
    docs: 1,
    batch: 4194304,
    ep: 64,
    policy: "auto",
    capacity: 276.6,
    reserve: 24,
    host: 160,
    domain: 64,
    bf16: 1800,
    fp32: 60,
    hbm: 8,
    nvlink: 900,
    nic: 100,
    c2c: 85,
    overlap: "ideal",
    optimizer: "adamw",
    exchange: "fixed",
    gradient: "direct",
    candidates: "positions",
    tiles: "rectangular",
    hostPool: "exact",
    sends: "stream",
  };
  const policies = ["replay", "retain", "offload"];

  // Average of min(floor(p / ratio), cap) for one-based positions p in one document.
  function meanKeys(length, ratio, cap) {
    const n = Math.min(length, ratio * cap - 1);
    const q = Math.floor(n / ratio);
    return ((ratio * q * (q - 1)) / 2 + q * ((n % ratio) + 1) + (length - n) * cap) / length;
  }

  function attention(layer, length, candidates = defaults.candidates, tiles = defaults.tiles) {
    const { ratio, mode } = layer;
    const local = meanKeys(length, 1, model.spec.window);
    const selected = ratio ? meanKeys(length, ratio, topK) : 0;
    const width = ratio ? Math.min(topK, Math.floor(length / ratio)) : 0;
    const indexer = mode === "Full" || mode === "Reindex";
    const limit = mode === "Reindex" && candidates !== "full" ? Math.min(candidateBlocks * candidateBlockSize, length) : length;
    let scanned = indexer ? meanKeys(length, ratio, limit) : 0;
    if (length > limit) {
      // The newest block is always selected. After the pool fills, the number
      // of masked slots cycles from blockSize - 1 to zero every block.
      const tail = length - limit;
      const partial = tail % candidateBlockSize;
      scanned -= (tail * (candidateBlockSize - 1) + partial * (candidateBlockSize - partial)) / (2 * length);
    }
    const dot = 2 * indexHeads * indexDim;
    const decoder = layer.index >= model.spec.encoderLayers && indexer;
    const main = 6 * heads * (2 * headDim) * (local + selected);
    const search = dot * scanned;
    const scoreGrad = indexer ? 2 * dot * selected : 0;
    const scan = decoder && tiles === "rectangular" ? dot * limit : search;
    const teacher = 2 * heads * headDim * width;
    const rescore = indexer ? dot * width : 0;
    // A second forward for block replay. The selected scores have two backward contractions.
    const bfForward = main / 3 + teacher + (decoder ? 0 : scan);
    const fpForward = rescore + (decoder ? scan : 0);
    // Gather attention reconstructs probabilities with one more QK contraction in backward.
    return { main, search, scoreGrad, bfForward, fpForward, bfBackward: bfForward + (2 * main) / 3 + main / 6, fpBackward: fpForward + 2 * rescore };
  }

  function work(length, candidates = defaults.candidates, tiles = defaults.tiles) {
    const totals = { main: 0, search: 0, scoreGrad: 0, linear: 0, replay: 0, attention: 0 };
    for (const layer of layers) {
      const a = attention(layer, length, candidates, tiles);
      for (const key of ["main", "search", "scoreGrad"]) totals[key] += a[key];
      totals.attention += a.bfForward + a.fpForward + a.bfBackward + a.fpBackward;
      for (const g of layer.gemms) {
        const f = 2 * g.m * g.n * g.k * g.groups;
        totals.linear += f * (g.detached ? 2 : 3);
        totals.replay += f;
      }
    }
    totals.linear += 6 * embedding;
    const active = embedding + sum(layers, (l) => l.dense + (l.routed * activeExperts) / experts) + finalNorm;
    totals.conventional = 6 * active + totals.main + totals.search + totals.scoreGrad;
    totals.issued = totals.linear + totals.replay + totals.attention;
    return totals;
  }

  // Boundary after the given layer. All bytes below are for a single microbatch at TP1.
  function packet(layer, tokens, length, format = defaults.candidates) {
    const { ratio } = layer;
    const width = ratio ? Math.min(topK, Math.floor(length / ratio)) : 0;
    const blocks =
      layer.index >= model.spec.encoderLayers && format !== "full" ? Math.min(candidateBlocks, Math.ceil(length / candidateBlockSize)) : 0;
    const stream = tokens * hcCopies * (dim * 2 + 4);
    const pool = ratio ? Math.floor(tokens / ratio) * (headDim + indexDim) * 2 : 0;
    const selected = tokens * width * 4;
    const candidates = tokens * blocks * (format === "blocks" ? 1 : candidateBlockSize) * 4;
    const backward = stream + pool + selected;
    return { stream, pool, selected, candidates, forward: backward + selected + candidates, backward };
  }

  // hash_primes assigns distinct consecutive primes to the 24 heads of each table.
  let bucket = 16000000;
  const boundaries = model.spec.engramRows.map(() => {
    const offsets = [0];
    for (let i = 0; i < model.engram().rowsPerModule; i++) {
      while (!isPrime(bucket)) bucket++;
      offsets.push(offsets[i] + bucket++);
    }
    return offsets;
  });
  function isPrime(n) {
    for (let i = 2; i * i <= n; i++) if (!(n % i)) return false;
    return true;
  }
  function lookup(index, owners, tokens, exchange = defaults.exchange) {
    const offsets = boundaries[index];
    const rows = (Math.ceil(offsets.at(-1) / 1024) * 1024) / owners;
    const logicalRows = tokens * (offsets.length - 1);
    let slots = exchange === "balanced" ? Math.ceil(logicalRows / owners) : 0;
    for (let p = 0; exchange === "fixed" && p < owners; p++) {
      let count = 0;
      for (let j = 1; j < offsets.length; j++) {
        const overlap = Math.min(offsets[j], (p + 1) * rows) - Math.max(offsets[j - 1], p * rows);
        count += Math.min(tokens, Math.max(0, overlap));
      }
      slots = Math.max(slots, count);
    }
    const request = (owners - 1) * (slots + 1) * 8;
    const response = (owners - 1) * slots * engramHeadDim * 2;
    const buffer = owners * slots * engramHeadDim * 2;
    // Local row IDs, plus the hashes and inverse permutation for every lookup.
    const metadata = 8 * (owners * slots + 2 * tokens * (offsets.length - 1));
    return { rows, slots, request, response, buffer, metadata, useful: logicalRows * engramHeadDim * 2 };
  }

  const analytical = (family, name, value) => value;

  function gemm(g, tokens, ep, c, price = analytical) {
    const m = tokens * g.m * (g.routed ? ep : 1);
    const groups = g.groups / (g.routed ? ep : 1);
    const { k, n } = g;
    const bytes = g.fp32 ? 4 : 2;
    const rate = (g.fp32 ? c.fp32 : c.bf16) * 1e12;
    const flops = 2 * m * n * k;
    const traffic = bytes * (m * k + k * n + m * n);
    const forward = Math.max(flops / rate, traffic / (c.hbm * 1e12));
    const wgrad = Math.max(flops / rate, (bytes * m * (k + n) + 4 * k * n) / (c.hbm * 1e12));
    const tag = `${g.name} · ${g.fp32 ? "FP32" : "BF16"} · ${groups} × ${m}×${k}×${n}`;
    const fwd = price("matrix", tag + " · forward", groups * forward);
    const backward =
      price("matrix", tag + " · weight gradient", groups * wgrad) +
      (g.detached ? 0 : price("matrix", tag + " · input gradient", groups * forward)) +
      (g.head ? 0 : fwd);
    return {
      tag,
      name: g.name,
      m,
      n,
      k,
      groups,
      intensity: flops / traffic,
      fp32: !!g.fp32,
      bandwidth: traffic / (c.hbm * 1e12) > flops / rate,
      forward: fwd,
      backward,
    };
  }

  // Bandwidth model for rings. Only the participating ranks in a domain supply NICs.
  function ring(bytes, ranks, local, c) {
    if (ranks === 1) return 0;
    const scaleUp = local > 1 ? c.nvlink : Infinity;
    const scaleOut = ranks > local ? local * c.nic : Infinity;
    return (bytes * (1 - 1 / ranks)) / (Math.min(scaleUp, scaleOut) * 1e9);
  }

  function overlap(compute, comm, computeFactor, commFactor) {
    const both = Math.min(compute * computeFactor, comm * commFactor);
    return both + Math.max(0, compute - both / computeFactor) + Math.max(0, comm - both / commFactor);
  }

  // Automatic split with one slot each for the embedding and final head.
  function partition(count) {
    let start = 0;
    const slots = layers.length + 2;
    return Array.from({ length: count }, (_, i) => {
      const size = Math.floor(slots / count) + Number(i < slots % count) - Number(i === 0) - Number(i === count - 1);
      start += size;
      return layers.slice(start - size, start);
    });
  }

  function evaluate(c, pp, vp, policy, price) {
    const tokens = c.context * c.docs;
    const dp = c.world / pp;
    const ep = Math.min(c.ep, dp, c.domain);
    const owners = Math.min(dp, c.domain);
    const expertFsdp = dp / ep;
    const mbs = c.batch / (dp * tokens);
    const parts = partition(pp * vp);
    const tables = boundaries.map((_, i) => lookup(i, dp, tokens, c.exchange));
    const rowTime = (bytes) => {
      const remote = (dp - owners) / (dp - 1);
      return Math.max((bytes * remote) / c.nic, (bytes * (1 - remote)) / c.nvlink) / 1e9;
    };
    // Assume IDs for both tables are prepared for the whole update before the pipeline.
    const rowExchange = (name, bytes) => price("communication", `Engram ${name} · DP${dp} · ${bytes} B`, rowTime(bytes));
    const requests = mbs * sum(tables, (t) => rowExchange("IDs", t.request));
    const metadata = mbs * sum(tables, (t) => t.metadata);
    const exchanges = policy === "retain" ? 4 : 6;
    const routing = tokens * activeExperts * dim * 2;
    const epBytes = routing * (1 - 1 / ep);
    const stream = tokens * hcCopies * dim * 2;
    const chunks = parts.map((part, i) => {
      const first = part[0];
      const last = part.at(-1);
      const front = i === 0 ? embedding : 0;
      const end = i === parts.length - 1 ? embedding + finalNorm : 0;
      const rank = i % pp;
      const dense = front + end + sum(part, (l) => l.dense);
      const routed = sum(part, (l) => l.routed) / ep;
      const table = sum(part, (l) => l.table);
      const keptFP32 = (l) => sum(l.gemms, (g) => (g.fp32 ? g.k * g.n * g.groups : 0));
      const view = 2 * (dense + routed + sum(part, keptFP32));
      const fullGrad = 4 * (dense + routed);
      const localTable = table / dp;

      const units = part.map((l) => {
        const local = l.dense + l.routed / ep;
        return 6 * local + 2 * keptFP32(l);
      });
      const inFlight = [...units, 6 * front, 6 * end].sort((a, b) => b - a);
      // Count all optimizer-visible shards once, then replace reduced gradients under PP.
      const small = sum(part, (l) => l.small) + (end ? finalNorm : 0);
      const matrixBytes = c.optimizer === "mixed" ? 12 : 16;
      const denseState = (matrixBytes * (dense - small) + 16 * small) / dp;
      const expertState = (matrixBytes * routed) / expertFsdp;
      const tableState = matrixBytes * localTable;
      const gathered = pp === 1 ? inFlight[0] + inFlight[1] : view + fullGrad - 4 * (dense / dp + routed / expertFsdp);

      const gemms = part.flatMap((l) => l.gemms.map((g) => gemm(g, tokens, ep, c, price)));
      if (end) gemms.push(gemm({ name: "LM head", k: dim, n: model.spec.vocab, m: 1, groups: 1, head: true }, tokens, ep, c, price));
      const matrixF = sum(gemms, (g) => g.forward);
      const matrixB = sum(gemms, (g) => g.backward);
      const attn = part.map((l) => ({
        ...attention(l, c.context, c.candidates, c.tiles),
        type: `${l.mode} · ratio ${l.ratio}`,
        ratio: l.ratio,
        table: l.hasEngram,
      }));
      function attentionTime(a, backward) {
        const pass = backward ? "backward + replay" : "forward";
        const main = backward ? (a.main * 7) / 6 : a.main / 3;
        // One full pass over BF16 Q, local KV and output. Backward budgets replay,
        // reads of Q, KV, output and output gradient, and writes of input gradients.
        const traffic = (backward ? 3 : 1) * 2 * (2 * heads + 1) * headDim;
        const other = ((backward ? a.bfBackward : a.bfForward) - main) / c.bf16 + (backward ? a.fpBackward : a.fpForward) / c.fp32;
        const name = a.type + " · " + pass;
        return (
          price("attention", "Gather · " + name, (tokens * Math.max(main / c.bf16, traffic / c.hbm)) / 1e12) +
          (a.ratio ? price("attention", "Search + teacher · " + name, (tokens * other) / 1e12) : 0)
        );
      }
      const attentionF = sum(attn, (a) => attentionTime(a, false));
      const attentionB = sum(attn, (a) => attentionTime(a, true));
      const extra = (pass) => sum(attn, (a) => price("other", `${a.type}${a.table ? " + Engram" : ""} · EP${ep} · ${policy} · ${pass}`, 0));
      const extraF = extra("forward");
      const extraB = extra("backward + replay");
      const computeF = matrixF + attentionF + extraF;
      const computeB = matrixB + attentionB + extraB;
      const epOne = part.length * price("communication", `EP${ep} all-to-all · ${epBytes} B`, epBytes / (c.nvlink * 1e9));
      const dispatch = part.length * price("communication", `Dispatch metadata · EP${ep} · ${tokens} tokens`, 0);
      const lookups = part.filter((l) => l.hasEngram).map((l) => tables[model.spec.engramLayers.indexOf(l.index)]);
      const rowF = sum(lookups, (t) => rowExchange("vectors", t.response));
      // With a fresh dense shard, zero it on every backward. After the first, add
      // it to the accumulated gradient (two reads and one write). Direct addition
      // clears a single shard per update. Amortize both costs over M microbatches.
      const gradientTraffic = c.gradient === "dense" ? 4 + (12 * (mbs - 1)) / mbs : 4 / mbs;
      const rowB = sum(lookups, (t) => {
        const params = t.rows * engramHeadDim;
        return (
          rowExchange("backward + replay", 2 * t.response) +
          price("other", `Engram gradient · DP${dp} · ${params} elements`, (gradientTraffic * params) / (c.hbm * 1e12))
        );
      });

      // Shared pools, selections and the decoder candidate tensor alias across local Reuse layers.
      let shared = 0;
      let scratch = 0;
      for (const l of part) {
        if (l.index) {
          const prev = layers[l.index - 1];
          const input = packet(prev, tokens, c.context, c.candidates);
          if (l === first || prev.mode === "Full") shared += input.pool;
          if (l === first || prev.mode === "Full" || prev.mode === "Reindex") shared += 2 * input.selected;
          if (l === first || prev.index === model.spec.encoderLayers) shared += input.candidates;
        }
        const attentionBuffers = tokens * (2 * (2 * heads * headDim + headDim) + 4 * heads);
        const indexed = l.mode === "Full" || l.mode === "Reindex";
        const keys = indexed ? tokens * Math.min(topK, c.context / l.ratio) * indexDim * 4 : 0;
        const expertsLive = routing * 2 + tokens * activeExperts * 3 * expertDim * 2;
        scratch = Math.max(scratch, attentionBuffers + keys, expertsLive);
      }
      for (const t of lookups) {
        const extra = c.gradient === "dense" && mbs > 1 ? 4 * t.rows * engramHeadDim : 0;
        scratch = Math.max(scratch, 4 * t.buffer + extra);
      }
      const checkpoint = part.length * (stream + tokens * (hcCopies * 4 + activeExperts * 8));
      const transfers = policy === "retain" ? part.length * (2 * routing + tokens * dim * 2) : 0;
      const offloaded = policy === "offload" ? (part.length - 1) * stream : 0;
      const saved = checkpoint + shared + transfers - offloaded;
      const copy = (direction) => (offloaded ? price("communication", `C2C ${direction} · ${offloaded} B`, offloaded / (c.c2c * 1e9)) : 0);

      // BF16 weight gather (except preserved FP32), FP32 gradient reduction.
      const collective = (name, bytes, ranks, local) =>
        ranks === 1 ? 0 : price("communication", `${name} · ${ranks} ranks · ${local} local · ${bytes} B`, ring(bytes, ranks, local, c));
      const denseGather = collective("Dense gather", view - 2 * routed, dp, owners);
      const expertGather = collective("Expert gather", 2 * routed, expertFsdp, owners / ep);
      const denseReduce = collective("Dense reduce-scatter", 4 * dense, dp, owners);
      const expertReduce = collective("Expert reduce-scatter", 4 * routed, expertFsdp, owners / ep);
      // Without PP the endpoint modules stay gathered through backward.
      const gather = denseGather + expertGather;
      const backGather = pp === 1 ? collective("Dense gather", view - 2 * (routed + front + end), dp, owners) + expertGather : 0;
      const reduce = denseReduce + expertReduce;
      const sync = pp > 1 ? gather + reduce : 0;
      function fsdpExtra(pass, compute, comm, expert) {
        if (pp > 1) return 0;
        if (c.overlap === "serial") return comm;
        const singleNicShare = owners === ep && comm ? expert / comm : 0;
        const stress = c.overlap === "stress";
        const a = price("overlap", pass + " · compute slowdown", stress ? 1.3 - 0.2 * singleNicShare : 1);
        const b = price("overlap", pass + " · collective slowdown", stress ? 1.6 - 0.4 * singleNicShare : 1);
        return Math.max(0, overlap(compute, comm, a, b) - compute);
      }
      const fsdpF = fsdpExtra("Forward", computeF, gather, expertGather);
      const fsdpB = fsdpExtra("Backward", computeB, backGather + reduce, expertGather + expertReduce);
      // Independent C2C transfers can span the compute and FSDP interval, including any exposed collective tail.
      const hostF = Math.max(0, copy("to host") - computeF - fsdpF);
      const hostB = Math.max(0, copy("to GPU") - computeB - fsdpB);
      const forward = computeF + hostF + 2 * epOne + dispatch + rowF + fsdpF;
      const backward = computeB + hostB + (exchanges - 2) * epOne + (policy === "retain" ? 0 : dispatch) + rowB + fsdpB;
      const cut = end ? null : packet(last, tokens, c.context, c.candidates);
      const domainOf = (r) => Math.floor((r * dp) / c.domain);
      const local = domainOf(rank) === domainOf((rank + 1) % pp);
      const link = (local ? c.nvlink : c.nic) * 1e9;
      const send = (pass) => (cut ? price("communication", `PP${pp} ${pass} · ${local ? "NVLink" : "NIC"} · ${cut[pass]} B`, cut[pass] / link) : 0);
      return {
        rank,
        first: first.number,
        last: last.number,
        denseState,
        expertState,
        tableState,
        params: dense / dp + routed / expertFsdp + localTable,
        small: small / dp,
        gathered,
        saved,
        checkpoint,
        transfers,
        offloaded,
        cached: c.hostPool === "rounded",
        hostBytes: c.hostPool === "rounded" ? (offloaded / stream) * 2 ** Math.ceil(Math.log2(stream)) : offloaded,
        deferred: c.sends === "defer" && i > 0 ? packet(layers[first.index - 1], tokens, c.context, c.candidates).backward : 0,
        shared,
        scratch,
        matrix: matrixF + matrixB,
        attention: attentionF + attentionB,
        expert: exchanges * epOne + (policy === "retain" ? 1 : 2) * dispatch,
        rows: rowF + rowB,
        other: extraF + extraB,
        fsdp: fsdpF + fsdpB,
        fsdpSolo: pp === 1 ? gather + backGather + reduce : 0,
        hostCopy: hostF + hostB,
        sync,
        forward,
        backward,
        cut,
        local,
        sendForward: send("forward"),
        sendBackward: send("backward"),
      };
    });
    const run = schedule.simulate(chunks, pp, mbs);
    const noHops = schedule.simulate(
      chunks.map((chunk) => ({ ...chunk, sendForward: 0, sendBackward: 0 })),
      pp,
      mbs
    );
    const ranks = Array.from({ length: pp }, (_, rank) => {
      const owned = chunks.filter((x) => x.rank === rank);
      const total = (key) => sum(owned, (x) => x[key]);
      const memory = {
        experts: total("expertState"),
        dense: total("denseState"),
        tables: total("tableState"),
        working: total("gathered"),
        saved: run.peaks[rank] - run.pendingAtPeak[rank],
        pending: run.pendingAtPeak[rank],
        metadata,
        transient: Math.max(...owned.map((x) => x.scratch)) + (run.hostPeaks[rank] ? 2 * stream : 0),
        reserve: c.reserve * GiB,
      };
      const times = {};
      for (const key of ["matrix", "attention", "expert", "rows", "fsdp", "hostCopy", "other"]) times[key] = mbs * total(key);
      const busy = mbs * (total("forward") + total("backward"));
      const params = total("params");
      // Optimistic single sweep. Each additional FP32 moment adds one read and one write.
      const updateBytes = c.optimizer === "mixed" ? 20 * params + 8 * total("small") : 28 * params;
      const update = price(
        "optimizer",
        `${c.optimizer === "mixed" ? "Mixed" : "AdamW"} · PP${pp} V${vp} rank ${rank} · ${params} parameters`,
        updateBytes / (c.hbm * 1e12)
      );
      return {
        rank,
        owned,
        live: run.live[rank],
        memory,
        bytes: sum(Object.values(memory), (x) => x),
        host: run.hostPeaks[rank],
        updateBytes,
        busy,
        times,
        sync: total("sync"),
        fsdpSolo: mbs * total("fsdpSolo"),
        update,
      };
    });
    const largest = (key) => ranks.reduce((a, b) => (a[key] >= b[key] ? a : b));
    const peak = largest("bytes");
    const slow = largest("busy");
    const hostPeak = largest("host").host;
    const fits = peak.bytes <= c.capacity * GiB && hostPeak <= c.host * GiB;
    const times = {
      ...slow.times,
      requests,
      bubbles: Math.max(0, noHops.seconds - slow.busy),
      hops: Math.max(0, run.seconds - noHops.seconds),
      sync: largest("sync").sync,
      update: largest("update").update,
    };
    const seconds = requests + run.seconds + times.sync + times.update;
    return {
      pp,
      vp,
      ep,
      dp,
      expertFsdp,
      mbs,
      tokens,
      policy,
      tables,
      exchanges,
      epBytes,
      ranks,
      peak,
      slow,
      hostPeak,
      fits,
      times,
      seconds,
      throughput: c.batch / (seconds * c.world),
      expertRows: (tokens * activeExperts * ep) / experts,
    };
  }

  function configure(input = {}) {
    for (const name of Object.keys(input)) if (!Object.hasOwn(defaults, name)) throw new RangeError("Unknown recipe field: " + name);
    const c = { ...defaults, ...input };
    const tokens = c.context * c.docs;
    if (
      ![32, 64, 128, 256, 512].includes(c.world) ||
      ![8, 16, 32, 64].includes(c.ep) ||
      ![8, 64].includes(c.domain) ||
      ![4096, 8192, 16384, 32768, 65536].includes(c.context) ||
      ![1, 2, 4].includes(c.docs) ||
      tokens > 65536 ||
      !Number.isSafeInteger(c.batch) ||
      c.batch < tokens * c.world ||
      c.batch % (tokens * c.world) ||
      c.batch > 2 ** 25
    )
      throw new RangeError("Use whole local microbatches and a supported topology.");
    if (![...policies, "auto"].includes(c.policy) || !["ideal", "stress", "serial"].includes(c.overlap))
      throw new RangeError("Unknown training policy.");
    for (const [name, values] of Object.entries({
      optimizer: ["adamw", "mixed"],
      exchange: ["fixed", "balanced"],
      gradient: ["direct", "dense"],
      candidates: ["positions", "blocks", "full"],
      tiles: ["rectangular", "causal"],
      hostPool: ["exact", "rounded"],
      sends: ["stream", "defer"],
    })) {
      if (!values.includes(c[name])) throw new RangeError("Unknown execution setting: " + name);
    }
    for (const key of ["capacity", "reserve", "host", "bf16", "fp32", "hbm", "nvlink", "nic", "c2c"])
      if (!Number.isFinite(c[key]) || c[key] < 0 || (!c[key] && key !== "reserve" && key !== "host"))
        throw new RangeError("Invalid hardware budget.");
    return c;
  }

  function evaluateRecipe({ pp, vp, ...input }, price = analytical) {
    const c = configure(input);
    if (![1, 2, 4, 8].includes(pp) || ![1, 2].includes(vp) || (pp === 1 && vp !== 1) || c.policy === "auto")
      throw new RangeError("Specify a supported PP, virtual chunk count and checkpoint policy.");
    return evaluate(c, pp, vp, c.policy, price);
  }

  function compare(input = {}, price = analytical) {
    const c = configure(input);
    const candidates = [];
    for (const pp of [1, 2, 4, 8]) {
      for (const vp of pp === 1 ? [1] : [1, 2]) {
        const options = (c.policy === "auto" ? policies : [c.policy]).map((policy) => evaluate(c, pp, vp, policy, price));
        options.sort((a, b) => Number(b.fits) - Number(a.fits) || (a.fits ? a.seconds - b.seconds : a.peak.bytes - b.peak.bytes));
        candidates.push({ ...options[0], options });
      }
    }
    candidates.sort((a, b) => Number(b.fits) - Number(a.fits) || (a.fits ? a.seconds - b.seconds : a.peak.bytes - b.peak.bytes));
    return { config: c, work: work(c.context, c.candidates, c.tiles), candidates };
  }

  const api = { defaults, configure, compare, evaluateRecipe, work, attention, gemm, lookup, packet, overlap, partition };
  if (node) module.exports = api;
  else root.DeepSeekV41Training = api;
})(typeof globalThis === "object" ? globalThis : this);
