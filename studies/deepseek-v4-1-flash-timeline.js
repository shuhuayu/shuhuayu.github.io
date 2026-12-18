(() => {
  const seconds = (s) => s.toFixed(2) + " s";
  const duration = (s) => (s >= 1 ? seconds(s) : (s * 1000).toFixed(2) + " ms");

  function run(layout, title) {
    const chunks = layout.ranks.flatMap((r) => r.owned).sort((a, b) => a.first - b.first);
    const { events, seconds } = window.DeepSeekV41Schedule.trace(chunks, layout.pp, layout.mbs);
    const rows = layout.ranks.map(() => []);
    for (const event of events) rows[event.rank].push(event);
    return { title, chunks, rows, seconds };
  }

  // Two paths per rank. Merge subpixel gaps on dense schedules while keeping
  // the individual actions and their exact durations available for inspection.
  function band(events, backward, scale) {
    const y = backward ? 15 : 5;
    const resolution = events.length > 1200 ? 1 : 100;
    let path = "";
    let end = -1;
    for (const event of events) {
      if (event.backward !== backward) continue;
      const x = Math.floor(event.start * scale * resolution) / resolution;
      if (x > end) {
        if (end >= 0) path += `H${end}`;
        path += `M${x} ${y}`;
      }
      end = Math.ceil(event.end * scale * resolution) / resolution;
    }
    return `<path stroke="var(--${backward ? "decoder" : "encoder"})" d="${path}H${end}" />`;
  }

  function diagram(run, span) {
    const scale = 1200 / span;
    const lanes = run.rows
      .map((events, rank) => {
        const busy = events.reduce((sum, e) => sum + (e.end - e.start), 0);
        const idle = duration(Math.max(0, run.seconds - busy));
        return `<button type="button" class="ft-row" data-rank="${rank}" aria-label="Inspect ${run.title} rank ${rank}, idle for ${idle}">
        <b>Rank ${rank}</b>
        <span class="ft-track">
          <svg viewBox="0 0 1200 20" preserveAspectRatio="none" stroke-width="9" aria-hidden="true">
            <rect width="${run.seconds * scale}" height="20" fill="var(--paper-deep)"/>
            ${band(events, false, scale)}${band(events, true, scale)}
          </svg>
          <i></i>
        </span>
        <span>${idle}</span>
      </button>`;
      })
      .join("");
    return `<div class="ft-chart">
      <div class="ft-title"><strong>${run.title} · ${seconds(run.seconds)}</strong><span>Idle</span></div>
      ${lanes}
      <div class="ft-axis"><span>0</span><span>${seconds(span / 2)}</span><span>${seconds(span)}</span></div>
      <div class="ft-detail" role="status" aria-label="${run.title} action"></div>
    </div>`;
  }

  function render(analytical, calibrated, mode) {
    const host = document.getElementById("flash-timeline");
    const runs = [];
    if (mode !== "calibrated") runs.push(run(analytical, "Analytical"));
    if (mode !== "analytical" && calibrated) runs.push(run(calibrated, "Calibrated"));
    const missing =
      !calibrated && mode !== "analytical"
        ? '<p class="note">A calibrated timeline needs timings for this layout. Import a matching profile to see it here.</p>'
        : "";
    if (!runs.length) {
      host.innerHTML = missing;
      return;
    }
    const span = Math.max(...runs.map((r) => r.seconds));
    const actions = runs[0].rows[0].length;
    host.innerHTML = `<div class="ft-key">
       <span><i></i>Forward · upper</span><span><i></i>Backward · lower</span><span><i></i>Idle · both empty</span>
    </div>
    ${runs.map((r) => diagram(r, span)).join("")}
    <label class="ft-control"><span></span><input type="range" min="1" max="${actions}" value="1" /></label>
    <p class="note">Choose a rank or click a pass. Use the slider to inspect each action${runs.length === 2 ? " in both views" : ""}.
      ${actions > 1200 ? "At this scale adjacent passes merge in the chart." : ""}
      Time runs from the first forward through the last backward. Idle time includes waiting for data and for other ranks to finish.
      ID requests, stage synchronization and the optimizer update sit outside this interval.
      ${analytical.pp === 1 ? "Choose a pipeline layout to see the stages fill and drain." : ""}</p>${missing}`;

    const slider = host.querySelector("input");
    const charts = host.querySelectorAll(".ft-chart");
    let rank = 0;
    function inspect() {
      const step = Number(slider.value) - 1;
      host.querySelector(".ft-control span").textContent = `Rank ${rank} · Action ${step + 1} of ${actions}`;
      charts.forEach((chart, index) => {
        const events = runs[index].rows[rank];
        const e = events[step];
        const chunk = runs[index].chunks[e.chunk];
        const wait = e.start - (step ? events[step - 1].end : 0);
        chart.querySelectorAll("button").forEach((b, r) => b.setAttribute("aria-pressed", r === rank));
        const marker = chart.querySelector('[aria-pressed="true"] i');
        marker.style.left = `${(100 * e.start) / span}%`;
        marker.style.width = `${(100 * (e.end - e.start)) / span}%`;
        chart.querySelector(".ft-detail").textContent =
          `${e.backward ? "Backward" : "Forward"} · L${chunk.first}–${chunk.last} · Microbatch ${e.microbatch + 1} of ${analytical.mbs} · ` +
          `Starts at ${duration(e.start)} · ${duration(e.end - e.start)} work · ${duration(wait)} prior wait`;
      });
    }
    slider.addEventListener("input", inspect);
    charts.forEach((chart, index) => {
      chart.addEventListener("click", (e) => {
        const button = e.target.closest("button");
        if (!button) return;
        rank = Number(button.dataset.rank);
        const track = button.querySelector(".ft-track").getBoundingClientRect();
        if (e.detail && e.clientX >= track.left && e.clientX <= track.right) {
          const t = (span * (e.clientX - track.left)) / track.width;
          const step = runs[index].rows[rank].findIndex((event) => t <= event.end);
          slider.value = step < 0 ? actions : step + 1;
        }
        inspect();
      });
    });
    inspect();
  }

  window.DeepSeekV41Timeline = { render };
})();
