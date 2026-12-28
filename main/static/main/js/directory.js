import {preferencesKey, readPreferences, savePreferences} from "./directory_preferences.js?v=2";

const search = document.querySelector("input[type=search]");
const clearSearch = document.getElementById("clear-search");
const statusText = document.querySelector("[role=status]");
const groups = document.querySelectorAll(".pages [data-group], .reference [data-group]");
const pages = document.querySelector(".pages");
const shortcuts = document.querySelector(".shortcuts");
const reference = document.querySelector(".reference");
const referenceCount = reference.querySelector(".reference-count");
const empty = document.querySelector(".empty");
const appearance = document.getElementById("appearance");
const showPaths = document.getElementById("show-paths");
const favorites = document.querySelector(".favorites");
const favoriteLinks = favorites.querySelector(".favorite-links");
const entries = new Map();
search.parentElement.hidden = false;
showPaths.parentElement.hidden = false;

for (const row of pages.querySelectorAll(".page-row")) {
    const name = row.dataset.name;
    const link = row.querySelector("a");
    const title = link.querySelector("span").textContent;
    const label = link.hash ? title + " screen" : title;
    const pin = document.getElementById("pin-button").content.firstElementChild.cloneNode(true);
    pin.setAttribute("aria-label", "Favorite " + label);
    pin.addEventListener("click", () => toggleFavorite(name));
    row.append(pin);
    entries.set(name, {link, title, label, pin});
}

let preferences;

function favoriteItem(name) {
    const {link, title, label} = entries.get(name);
    const item = document.getElementById("favorite").content.firstElementChild.cloneNode(true);
    item.dataset.name = name;
    item.dataset.group = link.closest("[data-group]").dataset.group;
    const shortcut = item.querySelector("a");
    shortcut.href = link.href;
    shortcut.setAttribute("aria-label", label);
    shortcut.append(link.querySelector(".icon").cloneNode(true), title);
    const remove = item.querySelector("button");
    remove.title = "Unpin " + label;
    remove.setAttribute("aria-label", remove.title);
    remove.addEventListener("click", event => {
        const index = [...favoriteLinks.children].indexOf(item);
        toggleFavorite(name);
        if (event.detail === 0) {
            // Keep keyboard focus in the list without opening a phone keyboard on tap.
            const next = favoriteLinks.children[index] || favoriteLinks.lastElementChild;
            (next?.querySelector("button") || search).focus();
        }
    });
    return item;
}

function updateFavoriteVisibility() {
    // Only show original links in search results so each match appears once.
    favorites.hidden = !preferences.favorites.size || Boolean(search.value.trim());
}

function renderPaths() {
    showPaths.checked = preferences.showPaths;
    document.querySelector("main").classList.toggle("hide-paths", !preferences.showPaths);
}

function renderFavorites() {
    for (const [name, {pin, label}] of entries) {
        const pinned = preferences.favorites.has(name);
        pin.setAttribute("aria-pressed", String(pinned));
        pin.title = pinned ? "Unpin " + label : "Pin " + label + " to favorites";
    }
    favoriteLinks.replaceChildren(...Array.from(preferences.favorites, favoriteItem));
    updateFavoriteVisibility();
}

function toggleFavorite(name) {
    const pinned = preferences.favorites;
    if (pinned.has(name)) pinned.delete(name);
    else pinned.add(name);
    savePreferences(preferences);
    renderFavorites();
    statusText.textContent = entries.get(name).label + (pinned.has(name) ? " pinned" : " unpinned");
}

showPaths.addEventListener("change", () => {
    preferences.showPaths = showPaths.checked;
    savePreferences(preferences);
    renderPaths();
});

function restorePreferences() {
    preferences = readPreferences(entries);
    renderPaths();
    renderFavorites();
}

restorePreferences();
window.addEventListener("storage", event => {
    if (!event.key || event.key === preferencesKey) restorePreferences();
});

// Wrap long routes between path segments without changing the copied text.
for (const path of document.querySelectorAll("code")) {
    const segments = path.textContent.split(/(?<=\/)/);
    path.replaceChildren(...segments.flatMap(part => [part, document.createElement("wbr")]));
}

// Read once, including hidden paths and search aliases. Pins never enter this index.
const index = Array.from(groups, group => ({
    group,
    rows: Array.from(group.querySelectorAll("[data-name]"), row => ({
        row,
        text: [group.dataset.group, row.dataset.name, row.textContent, row.dataset.keywords].join(" ").toLowerCase(),
    })),
}));

function reveal(details, searching, open) {
    if (searching) {
        details.dataset.previous ??= String(details.open);
        details.open = open;
    } else if (details.dataset.previous !== undefined) {
        details.open = details.dataset.previous === "true";
        delete details.dataset.previous;
    }
}

function filterDirectory() {
    const query = search.value.trim().toLowerCase();
    if (clearSearch) clearSearch.hidden = !search.value;
    const words = query.split(/\s+/);
    let apps = 0, links = 0, technical = 0;
    for (const {group, rows} of index) {
        let count = 0;
        for (const {row, text} of rows) {
            row.hidden = !words.every(word => text.includes(word));
            if (!row.hidden) count++;
        }
        group.hidden = !count;
        if (group.matches("details")) {
            technical += count;
            group.querySelector(".count").textContent = count;
            reveal(group, query, count > 0);
        } else if (group.matches(".apps")) {
            apps = count;
        } else {
            links += count;
        }
    }
    shortcuts.hidden = !links;
    reveal(shortcuts, query, links > 0);
    // An ordinary app search shouldn't open dozens of matching admin routes.
    reference.hidden = !technical;
    referenceCount.hidden = !query;
    referenceCount.textContent = technical;
    reveal(reference, query, technical > 0 && !apps && !links);
    updateFavoriteVisibility();
    const total = apps + links + technical;
    empty.hidden = total > 0;
    statusText.textContent = query ? (apps + links) + " app or shortcut results, " + technical + " advanced results" : "";
}

search.addEventListener("input", filterDirectory);
clearSearch?.addEventListener("click", () => {
    search.value = "";
    filterDirectory();
    search.focus();
});
window.addEventListener("pageshow", event => {
    if (event.persisted) restorePreferences();
    filterDirectory();
});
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
                const row = button.parentElement;
                button.focus({preventScroll: true});
                row.classList.add("copy-fallback");
                button.addEventListener("blur", () => row.classList.remove("copy-fallback"), {once: true});
                window.getSelection().selectAllChildren(path);
                statusText.textContent = "Path selected. Use your keyboard to copy it.";
            }
        });
    }
}
