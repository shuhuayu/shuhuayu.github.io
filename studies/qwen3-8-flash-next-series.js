(() => {
  const root = document.documentElement;
  const themeButton = document.getElementById("theme-toggle");
  let savedTheme;
  try {
    savedTheme = localStorage.getItem("qwen-flash-next-study-theme");
  } catch {}
  if (savedTheme === "dark" || (!savedTheme && window.matchMedia("(prefers-color-scheme: dark)").matches)) root.classList.add("dark");
  const updateTheme = () => {
    const dark = root.classList.contains("dark");
    themeButton.textContent = dark ? "Light" : "Dark";
    themeButton.setAttribute("aria-label", dark ? "Switch to light theme" : "Switch to dark theme");
  };
  updateTheme();
  themeButton.addEventListener("click", () => {
    root.classList.toggle("dark");
    try {
      localStorage.setItem("qwen-flash-next-study-theme", root.classList.contains("dark") ? "dark" : "light");
    } catch {}
    updateTheme();
  });
  document.getElementById("print-page").addEventListener("click", () => window.print());
})();
