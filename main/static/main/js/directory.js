const search = document.querySelector("input[type=search]");
const statusText = document.querySelector("[role=status]");
const groups = document.querySelectorAll("[data-group]");
const pages = document.querySelector(".pages");
const empty = document.querySelector(".empty");
const appearance = document.getElementById("appearance");
search.parentElement.hidden = false;

// Wrap long routes between path segments without changing the copied text.
for (const path of document.querySelectorAll("code")) {
    const segments = path.textContent.split(/(?<=\/)/);
    path.replaceChildren(...segments.flatMap(part => [part, document.createElement("wbr")]));
}

function filterDirectory() {
    const words = search.value.toLowerCase().trim().split(/\s+/);
    let total = 0;
    for (const group of groups) {
        let count = 0;
        for (const row of group.querySelectorAll("[data-name]")) {
            const labels = [group.dataset.group, row.dataset.name, row.textContent, row.getAttribute("href")];
            const text = labels.join(" ").toLowerCase();
            row.hidden = !words.every(word => text.includes(word));
            if (!row.hidden) count++;
        }
        group.hidden = !count;
        total += count;
        if (group.matches("details")) {
            group.querySelector(".count").textContent = count;
            if (words[0]) {
                group.dataset.previous ??= String(group.open);
                group.open = Boolean(count);
            } else if (group.dataset.previous !== undefined) {
                group.open = group.dataset.previous === "true";
                delete group.dataset.previous;
            }
        }
    }
    pages.hidden = !pages.querySelector("[data-group]:not([hidden])");
    empty.hidden = total > 0;
    statusText.textContent = words[0] ? total + (total === 1 ? " match" : " matches") : "";
}

search.addEventListener("input", filterDirectory);
window.addEventListener("pageshow", filterDirectory);
document.addEventListener("keydown", event => {
    if (event.altKey || event.ctrlKey || event.metaKey) return;
    if ("popover" in appearance && appearance.matches(":popover-open")) return;
    if (event.key === "/" && event.target !== search) {
        event.preventDefault();
        search.focus();
    }
    if (event.key === "Escape" && search.value) {
        search.value = "";
        filterDirectory();
        search.focus();
    }
});

if (navigator.clipboard) {
    for (const button of document.querySelectorAll(".endpoint button")) {
        button.hidden = false;
        button.addEventListener("click", async () => {
            const path = button.parentElement.querySelector("code");
            try {
                await navigator.clipboard.writeText(path.textContent);
                statusText.textContent = "Path copied";
                const icon = button.querySelector("use");
                icon.setAttribute("href", "#check");
                setTimeout(() => icon.setAttribute("href", "#copy"), 1400);
            } catch {
                window.getSelection().selectAllChildren(path);
                statusText.textContent = "Path selected. Use your keyboard to copy it.";
            }
        });
    }
}
