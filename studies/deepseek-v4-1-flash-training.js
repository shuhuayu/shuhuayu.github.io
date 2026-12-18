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
  };
  const policies = ["replay", "retain", "offload"];

  // Average of min(floor(p / ratio), cap) for one-based positions p in one document.
  function meanKeys(length, ratio, cap) {
    const n = Math.min(length, ratio * cap - 1);
    const q = Math.floor(n / ratio);
    return ((ratio * q * (q - 1)) / 2 + q * ((n % ratio) + 1) + (length - n) * cap) / length;
  }

  function attention(layer, length) {
    const { ratio, mode } = layer;
    const local = meanKeys(length, 1, model.spec.window);
    const selected = ratio ? meanKeys(length, ratio, topK) : 0;
    const width = ratio ? Math.min(topK, Math.floor(length / ratio)) : 0;
    const indexer = mode === "Full" || mode === "Reindex";
    const candidates = Math.min(candidateBlocks, Math.ceil(length / candidateBlockSize)) * candidateBlockSize;
    const scanned = indexer ? meanKeys(length, ratio, mode === "Reindex" ? candidates : length) : 0;
    const dot = 2 * indexHeads * indexDim;
    // The decoder's eager hierarchy scores rectangular tiles before applying the causal mask.
    const rectangular = layer.index >= model.spec.encoderLayers && indexer;
    const main = 6 * heads * (2 * headDim) * (local + selected);
    const search = dot * scanned;
    const scoreGrad = indexer ? 2 * dot * selected : 0;
    const scan = rectangular ? dot * (mode === "Full" ? length : candidates) : search;
    const teacher = 2 * heads * headDim * width;
    const rescore = indexer ? dot * width : 0;
    // A second forward for block replay. The selected scores have two backward contractions.
    const bfForward = main / 3 + teacher + (rectangular ? 0 : scan);
    const fpForward = rescore + (rectangular ? scan : 0);
    // Gather attention reconstructs probabilities with one more QK contraction in backward.
    return { main, search, scoreGrad, bfForward, fpForward, bfBackward: bfForward + (2 * main) / 3 + main / 6, fpBackward: fpForward + 2 * rescore };
  }

  function work(length) {
    const totals = { main: 0, search: 0, scoreGrad: 0, linear: 0, replay: 0, attention: 0 };
    for (const layer of layers) {
      const a = attention(layer, length);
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
  function packet(layer, tokens, length) {
    const { ratio } = layer;
    const width = ratio ? Math.min(topK, Math.floor(length / ratio)) : 0;
    const c = layer.index >= model.spec.encoderLayers ? Math.min(candidateBlocks, Math.ceil(length / candidateBlockSize)) * candidateBlockSize : 0;
    const stream = tokens * hcCopies * (dim * 2 + 4);
    const pool = ratio ? Math.floor(tokens / ratio) * (headDim + indexDim) * 2 : 0;
    const selected = tokens * width * 4;
    const candidates = tokens * c * 4;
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
  function lookup(index, owners, tokens) {
    const offsets = boundaries[index];
    const rows = (Math.ceil(offsets.at(-1) / 1024) * 1024) / owners;
    let slots = 0;
    for (let p = 0; p < owners; p++) {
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
    return { rows, slots, request, response, buffer, metadata };
  }

  function gemm(g, tokens, ep, c) {
    const m = tokens * g.m * (g.routed ? ep : 1);
    const groups = g.groups / (g.routed ? ep : 1);
    const { k, n } = g;
    const bytes = g.fp32 ? 4 : 2;
    const rate = (g.fp32 ? c.fp32 : c.bf16) * 1e12;
    const flops = 2 * m * n * k;
    const traffic = bytes * (m * k + k * n + m * n);
    const forward = Math.max(flops / rate, traffic / (c.hbm * 1e12));
    const wgrad = Math.max(flops / rate, (bytes * m * (k + n) + 4 * k * n) / (c.hbm * 1e12));
    const backward = wgrad + (g.detached ? 0 : forward) + (g.head ? 0 : forward);
    return {
      name: g.name,
      m,
      n,
      k,
      groups,
      intensity: flops / traffic,
      fp32: !!g.fp32,
      bandwidth: traffic / (c.hbm * 1e12) > flops / rate,
      forward: groups * forward,
      backward: groups * backward,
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

  function evaluate(c, pp, vp, policy) {
    const tokens = c.context * c.docs;
    const dp = c.world / pp;
    const ep = Math.min(c.ep, dp, c.domain);
    const owners = Math.min(dp, c.domain);
    const expertFsdp = dp / ep;
    const mbs = c.batch / (dp * tokens);
    const parts = partition(pp * vp);
    const tables = boundaries.map((_, i) => lookup(i, dp, tokens));
    const rowTime = (bytes) => {
      const remote = (dp - owners) / (dp - 1);
      return Math.max((bytes * remote) / c.nic, (bytes * (1 - remote)) / c.nvlink) / 1e9;
    };
    // The engine prepares both tables for all microbatches before entering the schedule.
    const requests = mbs * sum(tables, (t) => rowTime(t.request));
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
      const denseState = (16 * dense) / dp;
      const expertState = (16 * routed) / expertFsdp;
      const tableState = 16 * localTable;
      const gathered = pp === 1 ? inFlight[0] + inFlight[1] : view + fullGrad - (denseState + expertState) / 4;

      const gemms = part.flatMap((l) => l.gemms.map((g) => gemm(g, tokens, ep, c)));
      if (end) gemms.push(gemm({ name: "LM head", k: dim, n: model.spec.vocab, m: 1, groups: 1, head: true }, tokens, ep, c));
      const matrixF = sum(gemms, (g) => g.forward);
      const matrixB = sum(gemms, (g) => g.backward);
      const attn = part.map((l) => attention(l, c.context));
      const attentionF = (tokens * sum(attn, (a) => a.bfForward / c.bf16 + a.fpForward / c.fp32)) / 1e12;
      const attentionB = (tokens * sum(attn, (a) => a.bfBackward / c.bf16 + a.fpBackward / c.fp32)) / 1e12;
      const computeF = matrixF + attentionF;
      const computeB = matrixB + attentionB;
      const epOne = (part.length * epBytes) / (c.nvlink * 1e9);
      const lookups = part.filter((l) => l.hasEngram).map((l) => tables[model.spec.engramLayers.indexOf(l.index)]);
      const rowBytes = sum(lookups, (t) => t.response);

      // Shared pools, selections and the decoder candidate tensor alias across local Reuse layers.
      let shared = 0;
      let scratch = 0;
      for (const l of part) {
        if (l.index) {
          const prev = layers[l.index - 1];
          const input = packet(prev, tokens, c.context);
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
      const slotBytes = Math.max(0, ...lookups.map((t) => t.buffer));
      // In backward, both sides of the BF16 exchange live through the FP32 cast.
      scratch = Math.max(scratch, 4 * slotBytes);
      const checkpoint = part.length * (stream + tokens * (hcCopies * 4 + activeExperts * 8));
      const transfers = policy === "retain" ? part.length * (2 * routing + tokens * dim * 2) : 0;
      const offloaded = policy === "offload" ? (part.length - 1) * stream : 0;
      const saved = checkpoint + shared + transfers - offloaded;
      const copy = offloaded / (c.c2c * 1e9);
      const hostF = Math.max(0, copy - computeF);
      const hostB = Math.max(0, copy - computeB);

      // BF16 weight gather (except preserved FP32), FP32 gradient reduction.
      const denseRing = (bytes) => ring(bytes, dp, owners, c);
      const expertRing = (bytes) => ring(bytes, expertFsdp, owners / ep, c);
      const denseGather = denseRing(view - 2 * routed);
      const expertGather = expertRing(2 * routed);
      const denseReduce = denseRing(4 * dense);
      const expertReduce = expertRing(4 * routed);
      // Without PP the endpoint modules stay gathered through backward.
      const gather = denseGather + expertGather;
      const backGather = gather - denseRing(2 * (front + end));
      const reduce = denseReduce + expertReduce;
      const sync = pp > 1 ? gather + reduce : 0;
      function fsdpExtra(compute, comm, expert) {
        if (pp > 1) return 0;
        if (c.overlap === "serial") return comm;
        if (c.overlap === "ideal") return Math.max(0, comm - compute);
        const singleNicShare = owners === ep && comm ? expert / comm : 0;
        return overlap(compute, comm, 1.3 - 0.2 * singleNicShare, 1.6 - 0.4 * singleNicShare) - compute;
      }
      const fsdpF = fsdpExtra(computeF, gather, expertGather);
      const fsdpB = fsdpExtra(computeB, backGather + reduce, expertGather + expertReduce);
      const forward = computeF + hostF + 2 * epOne + rowTime(rowBytes) + fsdpF;
      const backward = computeB + hostB + (exchanges - 2) * epOne + rowTime(2 * rowBytes) + fsdpB;
      const cut = end ? null : packet(last, tokens, c.context);
      const domainOf = (r) => Math.floor((r * dp) / c.domain);
      const local = domainOf(rank) === domainOf((rank + 1) % pp);
      const link = (local ? c.nvlink : c.nic) * 1e9;
      return {
        rank,
        first: first.number,
        last: last.number,
        denseState,
        expertState,
        tableState,
        gathered,
        saved,
        offloaded,
        shared,
        scratch,
        matrix: matrixF + matrixB,
        attention: attentionF + attentionB,
        expert: exchanges * epOne,
        rows: rowTime(3 * rowBytes),
        fsdp: fsdpF + fsdpB,
        fsdpSolo: pp === 1 ? gather + backGather + reduce : 0,
        hostCopy: hostF + hostB,
        sync,
        forward,
        backward,
        cut,
        local,
        sendForward: cut ? cut.forward / link : 0,
        sendBackward: cut ? cut.backward / link : 0,
      };
    });
    const run = schedule.simulate(chunks, pp, mbs);
    const noHops = schedule.simulate(
      chunks.map((chunk) => ({ ...chunk, sendForward: 0, sendBackward: 0 })),
      pp,
      mbs
    );
    const host =
      policy === "offload"
        ? schedule.simulate(
            chunks.map((chunk) => ({ ...chunk, saved: chunk.offloaded })),
            pp,
            mbs
          ).peaks
        : [];
    const ranks = Array.from({ length: pp }, (_, rank) => {
      const owned = chunks.filter((x) => x.rank === rank);
      const total = (key) => sum(owned, (x) => x[key]);
      const memory = {
        experts: total("expertState"),
        dense: total("denseState"),
        tables: total("tableState"),
        working: total("gathered"),
        saved: run.peaks[rank],
        metadata,
        transient: Math.max(...owned.map((x) => x.scratch)) + (host[rank] ? 2 * stream : 0),
        reserve: c.reserve * GiB,
      };
      const times = {};
      for (const key of ["matrix", "attention", "expert", "rows", "fsdp", "hostCopy"]) times[key] = mbs * total(key);
      const busy = mbs * (total("forward") + total("backward"));
      const params = (memory.experts + memory.dense + memory.tables) / 16;
      // AdamW reads master, gradient and both moments, then writes master and both moments.
      const update = (params * 28) / (c.hbm * 1e12);
      return {
        rank,
        owned,
        live: run.live[rank],
        memory,
        bytes: sum(Object.values(memory), (x) => x),
        host: host[rank] || 0,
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

  function compare(input = {}) {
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
    for (const key of ["capacity", "reserve", "host", "bf16", "fp32", "hbm", "nvlink", "nic", "c2c"])
      if (!Number.isFinite(c[key]) || c[key] < 0 || (!c[key] && key !== "reserve" && key !== "host"))
        throw new RangeError("Invalid hardware budget.");
    const candidates = [];
    for (const pp of [1, 2, 4, 8]) {
      for (const vp of pp === 1 ? [1] : [1, 2]) {
        const options = (c.policy === "auto" ? policies : [c.policy]).map((policy) => evaluate(c, pp, vp, policy));
        options.sort((a, b) => Number(b.fits) - Number(a.fits) || (a.fits ? a.seconds - b.seconds : a.peak.bytes - b.peak.bytes));
        candidates.push({ ...options[0], options });
      }
    }
    candidates.sort((a, b) => Number(b.fits) - Number(a.fits) || (a.fits ? a.seconds - b.seconds : a.peak.bytes - b.peak.bytes));
    return { config: c, work: work(c.context), candidates };
  }

  const api = { defaults, compare, work, attention, gemm, lookup, packet, overlap, partition };
  if (node) module.exports = api;
  else root.DeepSeekV41Training = api;
})(typeof globalThis === "object" ? globalThis : this);
