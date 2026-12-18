(() => {
  const element = (id) => document.getElementById("life-" + id);
  const size = (bytes) => {
    if (!bytes) return "0";
    return bytes >= 2 ** 30 ? `${(bytes / 2 ** 30).toFixed(2)} GiB` : `${(bytes / 2 ** 20).toFixed(2)} MiB`;
  };
  const layers = (chunk) => `L${chunk.first}–${chunk.last}`;

  function render(x, config, rank) {
    const chunks = x.ranks.flatMap((r) => r.owned).sort((a, b) => a.first - b.first);
    const { events } = window.DeepSeekV41Schedule.trace(chunks, x.pp, x.mbs);
    const actions = events.filter((event) => event.rank === rank.rank);
    const slider = element("action");
    const rankControl = document.getElementById("flash-rank");
    element("rank").innerHTML = rankControl.innerHTML;
    element("rank").value = rank.rank;
    element("rank").onchange = () => {
      rankControl.value = element("rank").value;
      rankControl.dispatchEvent(new Event("change"));
    };
    const layout = x.pp === 1 ? `FSDP${x.dp}` : `PP${x.pp} · ${x.vp === 1 ? "1F1B" : "V2"}`;
    element("layout").textContent = `${layout} · EP${x.ep} · ${x.mbs} microbatch${x.mbs === 1 ? "" : "es"} · ${x.policy}`;

    // The schedule supplies the order and GPU total. Count outstanding forwards to attribute that total to tensors.
    const counts = rank.owned.map(() => 0);
    const live = actions.map((action) => {
      counts[Math.floor(action.chunk / x.pp)] += action.backward ? -1 : 1;
      return counts.slice();
    });
    const sumLive = (index, bytes) => rank.owned.reduce((sum, ch, i) => sum + bytes(ch) * live[index][i], 0);
    const host = actions.map((a) => a.host);
    const livePeak = rank.memory.saved + rank.memory.pending;
    const peak = Math.max(livePeak, rank.host);
    const line = (values, color) => {
      const path = values.map((bytes, i) => `${i ? "V" : "M0 "}${(100 - (bytes / peak) * 100).toFixed(2)}H${i + 1}`).join("");
      return `<path d="${path}" stroke="var(--${color})" vector-effect="non-scaling-stroke" />`;
    };
    const gpu = actions.map((a) => a.saved);
    element("host-key").hidden = element("host-peak").hidden = !rank.host;
    element("budget").textContent = `Rank ${rank.rank} needs ${size(rank.bytes - livePeak)} for all other allocations including reserve,
      plus ${size(livePeak)} at the peak of live checkpoints and pending sends. Total HBM is ${size(rank.bytes)} against ${config.capacity} GiB.
      Peak host offload is ${size(rank.host)} against ${config.host} GiB per GPU.`;

    const { dim, hcCopies } = window.DeepSeekV41.spec;
    const streams = (ch) => (ch.last - ch.first + 1) * x.tokens * hcCopies * dim * 2;
    const rows = [
      ["BF16 streams", (ch) => streams(ch) - ch.offloaded],
      ["Mix + routing IDs", (ch) => ch.checkpoint - streams(ch)],
      ["KV + indices", (ch) => ch.shared],
      ["EP transfers", (ch) => ch.transfers],
      ["GPU checkpoints", (ch) => ch.saved],
      ["Host payload", (ch) => ch.offloaded],
    ];

    function draw(index, forward, backward) {
      // A long update can have thousands of actions. Keep the selected lifetime in view at phone widths.
      const width = Math.min(actions.length, Math.max(64, backward - forward + 1));
      const start = Math.max(0, Math.min(actions.length - width, Math.floor((forward + backward + 1 - width) / 2)));
      const plot = element("plot");
      plot.setAttribute("viewBox", `0 -4 ${width} 108`);
      plot.innerHTML = line(gpu.slice(start, start + width), "encoder") + (rank.host ? line(host.slice(start, start + width), "decoder") : "");
      element("scale").textContent = `Actions ${start + 1}–${start + width} · 0 to ${size(peak)}`;
      const percent = (steps) => `${(100 * steps) / width}%`;
      element("span").style.left = percent(forward - start);
      element("span").style.width = percent(backward - forward);
      element("marker").style.left = percent(index - start + 0.5);
    }

    function inspect(index) {
      const action = actions[index];
      const chunk = chunks[action.chunk];
      const match = actions.findIndex((a) => a.chunk === action.chunk && a.microbatch === action.microbatch && a.backward !== action.backward);
      const forward = action.backward ? match : index;
      const backward = action.backward ? index : match;
      const duration = actions[backward].end - actions[forward].end;
      draw(index, forward, backward);
      const position = `Action ${index + 1} of ${actions.length} · microbatch ${action.microbatch + 1}`;
      const label = `${action.backward ? "Backward" : "Forward"} · ${layers(chunk)}`;
      slider.value = index + 1;
      slider.setAttribute("aria-valuetext", `${position} · ${label} · ${size(action.saved)} on GPU · ${size(host[index])} on host`);
      element("position").textContent = position;
      element("event").textContent = label;
      element("explanation").textContent = `Action ${forward + 1} saves ${size(chunk.saved)} on the GPU${
        chunk.offloaded ? ` and ${size(chunk.offloaded)} on the host` : ""
      }. Action ${backward + 1} frees the checkpoint ${(duration * 1000).toFixed(1)} ms later in the modeled schedule.`;
      element("match").textContent = `Jump to matching ${action.backward ? "forward" : "backward"}`;
      element("match").onclick = () => inspect(match);
      const outstanding = rank.owned.map((ch, i) => `${layers(ch)} × ${live[index][i]}`);
      element("live").textContent =
        `Unfinished forwards after this action · ${outstanding.join(" and ")}.` +
        (config.sends === "defer" && x.pp > 1 ? ` Backward packets held until the update drains add ${size(action.queued)}.` : "") +
        (rank.host && config.hostPool === "rounded" ? ` The host pools have reserved ${size(action.host)}, including reusable buffers.` : "");
      element("delta").textContent = action.backward ? "Released" : "Added";
      element("tensors").innerHTML = rows
        .map(
          ([name, bytes]) => `<tr><th scope="row">${name}</th>
        <td>${size(bytes(chunk))}</td><td>${size(sumLive(index, bytes))}</td></tr>`
        )
        .join("");
    }

    slider.max = actions.length;
    slider.style.setProperty("--inset", `max(0px, ${50 / actions.length}% - 8px)`);
    slider.oninput = () => inspect(slider.valueAsNumber - 1);
    element("host-peak").onclick = () => inspect(host.indexOf(rank.host));
    element("peak").onclick = () => inspect(actions.findIndex((a) => a.saved === livePeak));
    element("peak").onclick();
  }

  window.DeepSeekV41Memory = { render };
})();
