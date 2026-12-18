(() => {
  const lab = window.DeepSeekV41Calibration;
  const $ = (name) => document.getElementById("flash-" + name);
  const fmt = (n) => n.toLocaleString("en-US", { maximumFractionDigits: 3 });
  const sec = (s) => (s == null ? "—" : fmt(s) + " s");
  const labels = { ...lab.families, step: "Observed update" };
  const entryKey = (entry) => lab.key(entry.family, entry.name);
  let mode = "analytical";
  let study, catalog, rows, refresh, selected;
  let profile = null;
  let values = new Map();
  const current = () => (profile && lab.matches(study.config, profile) ? profile : null);

  function download(data, filename) {
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }));
    link.download = filename + ".json";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  }

  function load(nextStudy) {
    if (study !== nextStudy) {
      study = nextStudy;
      catalog = lab.template(study.config);
      $("error").textContent = "";
    }
    values = current() ? lab.validate(catalog, profile) : new Map();
    rows = lab.compareRows(study, values, study.candidates);
    for (const b of document.querySelectorAll("[data-level]")) b.setAttribute("aria-pressed", b.dataset.level === mode);
    $("save").disabled = $("clear").disabled = !profile;
    $("profile-controls").hidden = mode === "analytical" && !profile;
    $("profile-status").textContent =
      profile && !current()
        ? "Profile paused. Restore its workload or load a matching file. The previous profile is still available to save."
        : profile
          ? `${profile.source} · ${values.size} ${
              values.size === 1 ? "entry" : "entries"
            } loaded. Each calibrated row shows matched inputs / required inputs. The remaining costs use the analytical model.`
          : mode === "analytical"
            ? "Uses the hardware rates above. Select Compare both to add measured times and see their effect on the schedule."
            : "No timings loaded. Enter a measurement below or load a JSON profile to generate calibrated predictions. No data leaves this page.";
    $("time-column").textContent = mode === "analytical" ? "Update" : mode === "both" ? "Analytical / calibrated" : "Calibrated";
    $("rate-column").textContent = mode === "analytical" ? "Tokens/s/GPU" : "Inputs used";
    $("best").disabled = mode === "calibrated" && !rows.some((r) => r.calibrated);
  }

  const row = (x) => rows.find((r) => r.analytical === x);
  function ordered() {
    if (mode === "analytical") return study.candidates;
    return [...rows].sort((a, b) => (a.calibratedRank ?? Infinity) - (b.calibratedRank ?? Infinity)).map((r) => r.analytical);
  }

  function verdict() {
    const available = rows.filter((r) => r.calibrated);
    const count = rows.filter((r) => r.analytical.fits).length;
    const leader = available.find((r) => r.calibratedRank === 1);
    if (!leader) return "No component timings match a feasible layout yet. Dashes indicate unavailable predictions.";
    if (available.length === 1 && count > 1)
      return `Only ${lab.id(leader.analytical)} has matching inputs. Measure another feasible layout to compare calibrated times.`;
    const text = `${available.length} of ${count} feasible layouts have matching inputs. ${lab.id(
      leader.analytical
    )} has the shortest calibrated estimate among these at ${sec(leader.calibrated.seconds)}.`;
    return (
      text +
      (available.some((r) => r.used.length < r.required.length) || available.length < count
        ? " Coverage is partial. Check which costs still use assumptions before choosing a recipe."
        : "")
    );
  }

  function cells(x) {
    const r = row(x);
    const prediction = r.calibrated ? `#${r.calibratedRank} · ${sec(r.calibrated.seconds)}` : "—";
    const baseline = mode === "both" ? `<span>#${r.analyticalRank} · ${sec(x.seconds)}</span>` : "";
    return `<td>${baseline}<b class="flash-estimate">${prediction}</b></td><td>${r.used.length} / ${r.required.length}</td>`;
  }

  function entries() {
    const matching = new Set(selected.required);
    matching.add(lab.key("step", lab.id(selected.analytical)));
    return catalog.entries.filter((e) => matching.has(entryKey(e)));
  }
  function options(name, choices) {
    const element = $(name);
    const previous = element.value;
    element.replaceChildren(...choices.map(([k, v]) => new Option(v, k)));
    if (choices.some(([k]) => k === previous)) element.value = previous;
  }
  function showTiming() {
    const e = catalog.entries.find((item) => entryKey(item) === $("event").value);
    if (!e) return;
    const k = entryKey(e);
    const unit = { us: "µs", x: "×", s: "s" }[e.unit];
    $("event-detail").textContent = `${e.name} · Analytical ${fmt(e.analytical)} ${unit}. ${
      e.family === "step" ? "Used only to check the prediction." : ""
    }`;
    $("unit").textContent = e.unit === "x" ? "Slowdown factor" : "Duration in " + unit;
    $("measurement").min = e.unit === "x" ? "1" : "0";
    $("measurement").value = values.get(k) ?? "";
    $("remove").disabled = !values.has(k);
  }
  function showFamily() {
    options(
      "event",
      entries()
        .filter((e) => e.family === $("family").value)
        .map((e) => [entryKey(e), (values.has(entryKey(e)) ? "✓ " : "") + e.name])
    );
    showTiming();
  }
  function edit() {
    const x = selected.analytical;
    $("editor").hidden = !x.fits || Boolean(profile && !current());
    if ($("editor").hidden) return;
    $("edit-recipe").textContent = `${lab.id(x)} · EP${x.ep}. Choose a different row in the table to inspect its inputs.`;
    const available = new Set(entries().map((e) => e.family));
    options(
      "family",
      Object.entries(labels).filter(([k]) => available.has(k))
    );
    $("source").value = profile?.source || "";
    showFamily();
  }

  function contributionChart(x, y) {
    const changes = lab.explain(study.config, x, values);
    const max = Math.max(0.000001, ...changes.map((e) => Math.abs(e.delta)));
    return (
      `<h3>What moved the prediction?</h3>` +
      changes
        .map(({ family, label, delta, seconds }) => {
          const covered = selected.used.filter((k) => k.startsWith(family + " / ")).length;
          const width = (Math.abs(delta) / max) * 50;
          const offset = delta < 0 ? 50 - width : 50;
          const sign = delta > 0 ? "+" : delta < 0 ? "−" : "";
          return `<div class="flash-impact"><span>${label}</span>
        <span class="flash-delta"><i style="left:${offset}%;width:${width}%;background:var(--${delta < 0 ? "encoder" : "decoder"})"></i></span>
        <b>${covered ? sign + fmt(Math.abs(delta * 1000)) + " ms" : "—"}</b><span>${sec(seconds)}</span></div>`;
        })
        .join("") +
      `<p class="note">The last column tracks the update after each substitution, from ${sec(x.seconds)} to ${sec(y.seconds)}.
      Each row reruns the schedule, so a change can move a pipeline wait or expose a collective. Contributions depend on this order.
      A dash means no input changed in that family.</p>`
    );
  }

  function render(x) {
    selected = row(x);
    const { calibrated: y, observed, used, required } = selected;
    edit();
    window.DeepSeekV41Timeline.render(x, y, mode);
    const comparison = $("comparison");
    comparison.replaceChildren();
    if (mode === "analytical") return;
    if (!x.fits) {
      comparison.textContent = "Outside the memory budget. Calibration skips this recipe.";
      return;
    }
    const observedNote =
      observed == null
        ? "No observed step supplied."
        : `Observed update ${sec(observed)}. ${y ? "Observed minus calibrated time is " + sec(observed - y.seconds) + "." : ""}`;
    comparison.innerHTML = `<div class="flash-verdict"><strong>${used.length} of ${required.length} distinct input timings supplied.</strong>
      ${y ? "Unmeasured inputs retain their modeled costs." : 'Use the <a href="#calibration">timing editor</a> to add a component.'}
      ${observedNote}</div>`;
    if (mode === "both" && y) comparison.innerHTML += contributionChart(x, y);
  }

  function apply(next) {
    const data = lab.validate(catalog, next);
    profile = data.size
      ? {
          ...catalog,
          source: next.source.trim(),
          entries: catalog.entries.map((e) => ({ ...e, value: data.get(entryKey(e)) ?? null })),
        }
      : null;
    $("error").textContent = "";
    if (profile && mode === "analytical") mode = "both";
    refresh();
  }

  function changeTiming(value) {
    const source = $("source").value;
    try {
      const next = catalog.entries.map((e) => ({ ...e, value: entryKey(e) === $("event").value ? value : values.get(entryKey(e)) ?? null }));
      apply({ ...catalog, source, entries: next });
    } catch (e) {
      $("error").textContent = e.message;
    }
  }

  function init(redraw) {
    refresh = redraw;
    for (const b of document.querySelectorAll("[data-level]")) {
      b.addEventListener("click", () => {
        mode = b.dataset.level;
        refresh();
      });
    }
    $("template").addEventListener("click", () => download(catalog, "flash-timing-template"));
    $("save").addEventListener("click", () => download(profile, "flash-timings"));
    $("clear").addEventListener("click", () => {
      profile = null;
      $("error").textContent = "";
      refresh();
    });
    $("import").addEventListener("click", () => $("file").click());
    $("file").addEventListener("change", async () => {
      const file = $("file").files[0];
      if (!file) return;
      try {
        const next = JSON.parse(await file.text());
        if (!lab.validate(catalog, next).size) throw new Error("This template has no values. Fill at least one measurement.");
        apply(next);
      } catch (e) {
        $("error").textContent = e instanceof SyntaxError ? "The file is not valid JSON." : e.message;
      }
      $("file").value = "";
    });
    $("family").addEventListener("change", showFamily);
    $("event").addEventListener("change", showTiming);
    $("edit-form").addEventListener("submit", (e) => {
      e.preventDefault();
      changeTiming($("measurement").valueAsNumber);
    });
    $("remove").addEventListener("click", () => changeTiming(null));
  }
  window.DeepSeekV41Roofline = {
    init,
    load,
    render,
    row,
    cells,
    ordered,
    verdict,
    download,
    get mode() {
      return mode;
    },
    forward: (g) => (mode === "analytical" ? undefined : values.get(lab.key("matrix", g.tag + " · forward"))),
    exportData: () => ({ mode, profile: current(), recipes: lab.rank(study.config, current()) }),
  };
})();
