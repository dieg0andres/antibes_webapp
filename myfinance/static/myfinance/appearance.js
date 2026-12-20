// This script runs before the stylesheets so switching pages keeps the same palette.
(() => {
  const financeKey = "myfinance.appearance";
  const root = document.documentElement;
  const key = root.dataset.appearanceKey || financeKey;
  const colors = {
    Mint:"#59ead1", Sky:"#69c5ff", Blue:"#87a7ff", Violet:"#be9aff",
    Rose:"#ff95bf", Coral:"#ff9879", Gold:"#ffcb64",
  };
  const lightColors = {
    Mint:"#006959", Sky:"#066393", Blue:"#244ec2", Violet:"#693ab7",
    Rose:"#ab276b", Coral:"#af3b20", Gold:"#885000",
  };
  let mode = "dark", accent = colors.Mint;

  // Shade the chosen color for readable text against glass in either mode.
  function readable(hex, light) {
    const rgb = hex.slice(1).match(/../g).map(pair => parseInt(pair,16));
    const linear = n => n <= 10 ? n / 3294.6 : ((n / 255 + .055) / 1.055) ** 2.4;
    const [r,g,b] = rgb;
    const luminance = .2126 * linear(r) + .7152 * linear(g) + .0722 * linear(b);
    if (light && luminance > .095) {
      const factor = (.095 / luminance) ** (1 / 2.2);
      return rgb.map(n => Math.floor(n * factor));
    }
    if (!light && luminance < .49) {
      const factor = .7 * (1 - Math.sqrt(luminance / .49));
      return rgb.map(n => Math.round(n + (255 - n) * factor));
    }
    return rgb;
  }

  function apply() {
    const light = mode === "light";
    const name = Object.keys(colors).find(name => colors[name] === accent);
    const [r,g,b] = readable(light && name ? lightColors[name] : accent,light);
    root.dataset.theme = mode;
    root.style.setProperty("--accent", "rgb(" + [r,g,b].join(",") + ")");
    // Keep the dashed budget line distinct from a blue or purple spending line.
    if (key === financeKey) {
      root.style.setProperty("--budget-color", b > g && b > r ? "var(--gold)" : "var(--purple)");
    }
    document.querySelector('meta[name="theme-color"]').content = light ? "#edf4fb" : "#0b1020";
    const panel = document.getElementById("appearance");
    if (!panel) return;
    for (const button of panel.querySelectorAll("[data-mode]")) {
      button.setAttribute("aria-pressed",String(button.dataset.mode === mode));
    }
    for (const button of panel.querySelectorAll("[data-color]")) {
      button.setAttribute("aria-pressed",String(button.dataset.color === accent));
    }
    document.getElementById("accent-name").textContent = name || accent.toUpperCase();
    const picker = document.getElementById("accent-picker");
    picker.value = accent;
    picker.parentElement.classList.toggle("chosen", !name);
  }

  function load() {
    try {
      // The directory follows MyFinance until it has a preference of its own.
      const saved = JSON.parse(localStorage.getItem(key) ?? localStorage.getItem(financeKey));
      mode = saved?.mode === "light" ? "light" : "dark";
      accent = typeof saved?.accent === "string" && /^#[0-9a-f]{6}$/i.test(saved.accent)
        ? saved.accent.toLowerCase() : colors.Mint;
    } catch {} // Storage can be unavailable in private browser sessions.
    apply();
  }

  function change(nextMode, nextAccent) {
    mode = nextMode;
    accent = nextAccent;
    apply();
    try { localStorage.setItem(key, JSON.stringify({mode,accent})); } catch {}
  }

  load();
  window.addEventListener("storage", event => {
    if (!event.key || event.key === key || event.key === financeKey) load();
  });
  window.addEventListener("pageshow", event => { if (event.persisted) load(); });
  document.addEventListener("DOMContentLoaded", () => {
    const panel = document.getElementById("appearance");
    const picker = document.getElementById("accent-picker");
    for (const [name,color] of Object.entries(colors)) {
      const swatch = document.createElement("button");
      swatch.type = "button";
      swatch.title = name;
      swatch.setAttribute("aria-label",name);
      swatch.dataset.color = color;
      swatch.style.backgroundColor = color;
      swatch.onclick = () => change(mode,color);
      picker.parentElement.before(swatch);
    }
    for (const button of panel.querySelectorAll("[data-mode]")) {
      button.onclick = () => change(button.dataset.mode,accent);
    }
    picker.addEventListener("input", () => change(mode,picker.value));
    apply();
  });
})();
