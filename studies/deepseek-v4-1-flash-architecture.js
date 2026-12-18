(() => {
  const training = window.DeepSeekV41Training;
  const { layers } = window.DeepSeekV41Shapes;
  const { experts, activeExperts } = window.DeepSeekV41.spec;
  const { config, layout } = window.DeepSeekV41Series.recipe();
  const { candidates } = training.compare(config);
  const recipe = candidates.find((x) => x.pp + "-" + x.vp === layout) || candidates[0];
  const { tokens, ep, dp, pp, vp, policy } = recipe;
  const local = (id) => document.getElementById("local-" + id);
  const flow = document.getElementById("flow-layer");
  const projection = local("projection");
  const number = (x) => x.toLocaleString("en-US", { maximumFractionDigits: 2 });
  const size = (x) => (x >= 2 ** 30 ? number(x / 2 ** 30) + " GiB" : number(x / 2 ** 20) + " MiB");
  const flops = (x) => (x >= 1e12 ? number(x / 1e12) + " TFLOP" : number(x / 1e9) + " GFLOP");
  const forward = (g) => 2 * g.groups * g.m * g.k * g.n;

  const policies = { retain: "Keep EP data", replay: "Replay blocks", offload: "Offload inputs" };
  local("recipe").textContent =
    `${config.world} GB300s · PP${pp}${vp === 1 ? "" : " / V" + vp} · FSDP${dp} · EP${ep} · ${policies[policy]} · ` +
    `${config.docs} doc${config.docs === 1 ? "" : "s"} × ${number(config.context)} tokens per local microbatch` +
    (recipe.fits ? "" : " · Exceeds the memory budget");

  function renderProjection() {
    const layer = layers[flow.value];
    const op = layer.gemms.find((g) => g.name === projection.value);
    const g = training.gemm(op, tokens, ep, config);
    const { m, k, n, groups } = g;
    const bytes = groups * (g.fp32 ? 4 : 2) * (m * k + k * n + m * n);
    const grouping = op.routed ? `${groups} local experts · ` : groups > 1 ? `${groups} groups · ` : "";
    local("shape").textContent = `${g.fp32 ? "FP32" : "BF16"} · ${grouping}[${m}×${k}] × [${k}×${n}] → [${m}×${n}]`;
    local("intensity").textContent =
      (op.routed ? `With balanced routing each expert gets ${number(tokens)} × ${activeExperts} × ${ep} ÷ ${experts} = ${number(m)} rows. ` : "") +
      `The forward pass takes ${flops(forward(g))}. One read per input and weight and one write per output give ` +
      `${size(bytes)} of HBM traffic, or ${number(g.intensity)} FLOP/byte. The model predicts a ${g.bandwidth ? "bandwidth" : "compute"} limit.`;
  }

  function renderLayer() {
    local("layer").value = flow.value;
    const layer = layers[flow.value];
    const previous = projection.value;
    projection.replaceChildren(...layer.gemms.map((g) => new Option(g.name, g.name)));
    projection.value = layer.gemms.some((g) => g.name === previous) ? previous : "Routed gate/up";
    renderProjection();

    const chunk = recipe.ranks.flatMap((r) => r.owned).find((x) => layer.number >= x.first && layer.number <= x.last);
    const packet = training.packet(layer, tokens, config.context);
    const a = training.attention(layer, config.context);
    // One forward, one replay, a weight gradient and (except for detached inputs) an input gradient.
    const matrix = layer.gemms.reduce((total, op) => total + forward(training.gemm(op, tokens, ep, config)) * (op.detached ? 3 : 4), 0);
    local("title").textContent = `L${layer.number} · PP rank ${chunk.rank} · one training microbatch`;
    local("state").textContent = size((16 * (layer.dense + layer.routed + layer.table)) / dp);
    local("matrix").textContent = flops(matrix);
    local("attention").textContent = flops(tokens * (a.bfForward + a.fpForward + a.bfBackward + a.fpBackward));
    local("expert").textContent = size(recipe.epBytes * recipe.exchanges);

    const transfer = `${size(packet.forward)} forward and ${size(packet.backward)} backward`;
    const boundary =
      layer.number === layers.length
        ? "The final layer feeds the output head on this rank."
        : layer.number === chunk.last
          ? `The pipeline sends ${transfer} after L${layer.number}.`
          : `L${layer.number + 1} runs on the same rank. A pipeline split here would transfer ${transfer}.`;
    local("traffic").textContent =
      `At 16 bytes per parameter with AdamW, each GPU holds 1/${dp} of this layer's state. Work includes backward and replay. ` +
      `Expert traffic covers ${recipe.exchanges} exchanges of ${size(recipe.epBytes)} each. ` +
      boundary;
  }

  // The map, block selector and example buttons all update the same layer readout.
  local("layer").innerHTML = flow.innerHTML;
  local("layer").addEventListener("change", (event) => {
    flow.value = event.target.value;
    flow.dispatchEvent(new Event("change"));
  });
  new MutationObserver(renderLayer).observe(document.getElementById("layer-readout"), { childList: true });
  projection.addEventListener("change", renderProjection);
  renderLayer();
  local("inspector").hidden = false;
})();
