((root) => {
  const model = typeof module === "object" && module.exports ? require("./deepseek-v4-1-flash-model.js") : root.DeepSeekV41;
  const { dim, vocab, heads, headDim, queryRank, outputGroups, outputRank, indexHeads, indexDim, experts, activeExperts, expertDim, hcCopies } =
    model.spec;
  const engram = model.engram();
  const embedding = vocab * dim;
  const finalNorm = dim;
  const coefficients = hcCopies * (hcCopies + 2);

  function layerShapes(layer) {
    // m counts rows per input token per group before EP. Only k, n and groups determine stored weights.
    const gemms = [];
    const add = (name, k, n, options = {}) => gemms.push({ name, m: 1, k, n, groups: 1, detached: false, fp32: false, routed: false, ...options });
    // Attention and FFN norms, Q and KV norms, attention sinks, and two mHC bases and scales.
    let small = 2 * dim + queryRank + headDim + heads + 2 * (coefficients + 3);
    let table = 0;
    if (layer.hasEngram) {
      const rows = model.spec.engramRows[model.spec.engramLayers.indexOf(layer.index)];
      // Round to 1024 rows so all candidate owner counts give equal shards.
      table = Math.ceil(rows / 1024) * 1024 * model.spec.engramHeadDim;
      small += 2 * hcCopies * dim;
      add("Engram keys and value", engram.moduleInput, (hcCopies + 1) * dim);
    }
    add("Attention mHC", hcCopies * dim, coefficients, { fp32: true });
    add("Q compression", dim, queryRank);
    add("Q expansion", queryRank, heads * headDim);
    add("Local KV", dim, headDim);
    if (layer.mode === "Full") {
      add("Global KV", dim, headDim, { fp32: layer.ratio === 2 });
      if (layer.ratio === 2) add("Pooling gate", dim, headDim, { fp32: true });
      small += headDim + indexDim;
      add("Index key", headDim, indexDim, { m: 1 / layer.ratio, detached: true });
    }
    if (layer.mode === "Full" || layer.mode === "Reindex") {
      // The auxiliary objective trains these projections with their inputs detached.
      add("Index query", queryRank, indexHeads * indexDim, { detached: true });
      add("Index head weights", dim, indexHeads, { detached: true });
    }
    add("Grouped output", (heads * headDim) / outputGroups, outputRank, { groups: outputGroups });
    add("Output projection", outputGroups * outputRank, dim);
    add("FFN mHC", hcCopies * dim, coefficients, { fp32: true });
    add("Router", dim, experts, { fp32: true });
    add("Shared gate/up", dim, 2 * expertDim);
    add("Shared down", expertDim, dim);
    const bank = { m: activeExperts / experts, groups: experts, routed: true };
    add("Routed gate/up", dim, 2 * expertDim, bank);
    add("Routed down", expertDim, dim, bank);

    const weights = (routed) => gemms.reduce((sum, g) => sum + (g.routed === routed ? g.groups * g.k * g.n : 0), 0);
    return { ...layer, dense: weights(false) + small, small, routed: weights(true), table, gemms };
  }

  const layers = model.layers.map(layerShapes);
  const backbone = layers.reduce((sum, layer) => sum + layer.dense + layer.routed, 2 * embedding + finalNorm);
  const totalParams = layers.reduce((sum, layer) => sum + layer.table, backbone);
  const logicalParams = backbone + engram.tableParams;
  const smallParams = layers.reduce((sum, layer) => sum + layer.small, finalNorm);

  // FP32 parameter and gradient, plus one momentum for matrices under the mixed assignment.
  function stateBytes(optimizer, layer) {
    const params = layer ? layer.dense + layer.routed + layer.table : totalParams;
    const small = layer ? layer.small : smallParams;
    return optimizer === "mixed" ? 12 * params + 4 * small : 16 * params;
  }

  const api = { layers, embedding, finalNorm, totalParams, logicalParams, stateBytes };
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.DeepSeekV41Shapes = api;
})(typeof globalThis === "object" ? globalThis : this);
