(() => {
  const byId = (id) => document.getElementById(id);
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
