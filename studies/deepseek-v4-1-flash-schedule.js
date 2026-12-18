((root) => {
  // A microbatch visits chunks in order, then in reverse for backward. Each
  // action waits for both the previous visit and the previous local action.
  // Transfers start as soon as their producer finishes and can overlap freely.
  function simulate(chunks, pp, mbs, events = null) {
    const vp = chunks.length / pp;
    const perRound = mbs / Math.max(1, Math.floor(mbs / pp));
    if (!Number.isInteger(pp) || pp < 1 || ![1, 2].includes(vp) || !Number.isInteger(mbs) || mbs < 1 || (vp === 2 && !Number.isInteger(perRound)))
      throw new RangeError("Expected one or two chunks per rank and whole microbatches per round.");

    // Numbering by visit, then microbatch, makes the next visit id + mbs.
    const visits = 2 * chunks.length;
    const actions = visits * mbs;
    const saved = events && new Float64Array(actions);
    const host = events && new Float64Array(actions);
    const queued = events && new Float64Array(actions);
    const nextLocal = new Int32Array(actions).fill(-1);
    const pending = new Uint8Array(actions);
    const nextBatch = new Int32Array(visits);
    const peaks = Array(pp).fill(0);
    const hostPeaks = Array(pp).fill(0);
    const pendingAtPeak = Array(pp).fill(0);
    const live = Array.from({ length: pp }, () => Array(vp).fill(0));
    for (let rank = 0; rank < pp; rank++) {
      let previous = -1;
      const counts = Array(vp).fill(0);
      const highWater = Array(vp).fill(0);
      let deferred = 0;
      const append = (local, backward) => {
        const index = local * pp + rank;
        const visit = backward ? visits - 1 - index : index;
        const id = visit * mbs + nextBatch[visit]++;
        pending[id] = Number(visit > 0) + Number(previous >= 0);
        if (previous >= 0) nextLocal[previous] = id;
        previous = id;
        counts[local] += backward ? -1 : 1;
        highWater[local] = Math.max(highWater[local], counts[local]);
        if (backward) deferred += chunks[index].deferred || 0;
        let bytes = deferred;
        let pinned = 0;
        for (let i = 0; i < vp; i++) {
          const chunk = chunks[i * pp + rank];
          bytes += counts[i] * chunk.saved;
          pinned += (chunk.cached ? highWater[i] : counts[i]) * (chunk.hostBytes || 0);
        }
        hostPeaks[rank] = Math.max(hostPeaks[rank], pinned);
        if (events) {
          saved[id] = bytes;
          host[id] = pinned;
          queued[id] = deferred;
        }
        if (bytes > peaks[rank]) {
          peaks[rank] = bytes;
          pendingAtPeak[rank] = deferred;
          live[rank] = counts.slice();
        }
      };

      // The first alternating step does its forward before its backward.
      const remaining = pp - 1 - rank;
      const total = vp * mbs;
      const warmup = Math.min(total, vp === 1 ? remaining : perRound + 2 * remaining);
      for (let step = 0; step < total + warmup; step++) {
        if (step < total) append(Math.floor(step / perRound) % vp, false);
        if (step >= warmup) append(vp - 1 - (Math.floor((step - warmup) / perRound) % vp), true);
      }
    }

    // Visit each action once, as soon as both arrival times are known.
    const starts = new Float64Array(actions);
    const ready = [0];
    const arrive = (id, time) => {
      starts[id] = Math.max(starts[id], time);
      if (--pending[id] === 0) ready.push(id);
    };
    let seconds = 0;
    while (ready.length) {
      const id = ready.pop();
      const visit = Math.floor(id / mbs);
      const backward = visit >= chunks.length;
      const index = backward ? visits - 1 - visit : visit;
      const chunk = chunks[index];
      const end = starts[id] + (backward ? chunk.backward : chunk.forward);
      if (events)
        events.push({
          rank: index % pp,
          chunk: index,
          microbatch: id % mbs,
          backward,
          start: starts[id],
          end,
          saved: saved[id],
          host: host[id],
          queued: queued[id],
        });
      seconds = Math.max(seconds, end);
      if (nextLocal[id] >= 0) arrive(nextLocal[id], end);
      if (id + mbs < actions) {
        // Each cut is owned by the earlier chunk in model order.
        const transfer = backward ? chunks[index - 1].sendBackward : chunk.sendForward;
        arrive(id + mbs, end + transfer);
      }
    }
    return { seconds, peaks, live, hostPeaks, pendingAtPeak };
  }

  // Only the selected layout needs a full trace. Ranking skips event storage and sorting.
  function trace(chunks, pp, mbs) {
    const events = [];
    const result = simulate(chunks, pp, mbs, events);
    events.sort((a, b) => a.start - b.start || a.rank - b.rank);
    return { ...result, events };
  }

  const api = { simulate, trace };
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.DeepSeekV41Schedule = api;
})(typeof window === "undefined" ? globalThis : window);
