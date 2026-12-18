(() => {
  const byId = (id) => document.getElementById(id);
  const links = document.querySelectorAll('a[href^="./deepseek-v4-1-flash"][href*=".html"]');
  function linkRecipe(config, layout) {
    const params = new URLSearchParams();
    for (const [key, value] of Object.entries(config)) {
      if (value !== window.DeepSeekV41Training.defaults[key]) params.set(key, value);
    }
    if (layout) params.set("layout", layout);
    for (const link of links) link.search = params.toString();
    return params.toString();
  }

  function recipe() {
    const { defaults, configure } = window.DeepSeekV41Training;
    const params = new URLSearchParams(location.search);
    const values = {};
    for (const [name, fallback] of Object.entries(defaults)) {
      const value = params.get(name);
      if (value) values[name] = typeof fallback === "number" ? Number(value) : value;
    }
    if (values.capacity > 288) delete values.capacity;
    for (const name of ["capacity", "c2c", "bf16", "fp32", "hbm", "nvlink", "nic"]) {
      if (values[name] < 1) delete values[name];
    }
    let config;
    try {
      config = configure(values);
    } catch {
      config = { ...defaults };
    }
    const layout = /^(1-1|[248]-[12])$/.test(params.get("layout")) ? params.get("layout") : null;
    linkRecipe(config, layout);
    return { config, layout };
  }
  window.DeepSeekV41Series = { recipe, linkRecipe };
  // Keep the section URLs from the original single-page study working.
  if (byId("anatomy")) {
    function followOldSection() {
      const section = location.hash.slice(1);
      const page = ["memory", "recipes", "engram-traffic"].includes(section)
        ? "memory"
        : ["roofline", "attention-cost"].includes(section)
          ? "roofline"
          : null;
      if (page) location.replace(`./deepseek-v4-1-flash-${page}.html${location.search}${section === page ? "" : location.hash}`);
    }
    followOldSection();
    window.addEventListener("hashchange", followOldSection);
  }

  function initTheme() {
    let saved;
    try {
      saved = localStorage.getItem("architecture-study-theme") || localStorage.getItem("kimi-k3-study-theme");
    } catch {}
    const root = document.documentElement;
    if (saved === "dark" || (!saved && window.matchMedia("(prefers-color-scheme: dark)").matches)) root.classList.add("dark");
    const label = () => {
      const dark = root.classList.contains("dark");
      byId("theme-toggle").textContent = dark ? "Light" : "Dark";
      byId("theme-toggle").setAttribute("aria-label", dark ? "Switch to light theme" : "Switch to dark theme");
    };
    label();
    byId("theme-toggle").addEventListener("click", () => {
      root.classList.toggle("dark");
      try {
        localStorage.setItem("architecture-study-theme", root.classList.contains("dark") ? "dark" : "light");
      } catch {}
      label();
    });
    byId("print-button").addEventListener("click", () => window.print());
  }

  initTheme();
})();
