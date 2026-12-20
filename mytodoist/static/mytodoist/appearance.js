// Apply the preference before the first paint, including on the dashboard.
(() => {
    const key = "mytodoist.theme";
    const device = matchMedia("(prefers-color-scheme: dark)");
    const root = document.documentElement;

    // A Safari Dock app can draw the Mac window buttons over the page.
    // iPads can also report a Mac platform when using desktop sites.
    if (navigator.vendor?.startsWith("Apple") && navigator.platform?.startsWith("Mac") &&
        !navigator.maxTouchPoints && matchMedia("(display-mode: standalone)").matches) {
        root.dataset.macWindow = "";
    }

    function apply(value) {
        const mode = value === "light" || value === "dark" ? value : "system";
        const dark = mode === "system" ? device.matches : mode === "dark";
        root.dataset.appearance = mode;
        root.dataset.theme = dark ? "dark" : "light";
        document.querySelector('meta[name="theme-color"]').content = dark ? "#1c1d20" : "#ffffff";
        const picker = document.querySelector("#appearance");
        if (picker) picker.value = mode;
    }

    let saved;
    try { saved = localStorage.getItem(key); } catch { /* Session only. */ }
    apply(saved);
    document.addEventListener("change", ({target}) => {
        if (target.id !== "appearance") return;
        apply(target.value);
        try { localStorage.setItem(key, root.dataset.appearance); } catch { /* Keep this tab's choice. */ }
    });
    window.addEventListener("storage", event => {
        if (event.key === key || event.key === null) apply(event.newValue);
    });
    device.addEventListener("change", () => apply(root.dataset.appearance));
})();
