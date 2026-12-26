import {projectIcons} from "./project-icons.js";

// Small, locally drawn line icons. All interactive icons have a text label.
const paths = {
    attach: "m20.5 11.5-9.3 9.2a6 6 0 0 1-8.5-8.5L12.5 2.5a4 4 0 0 1 5.7 5.7l-9.8 9.7a2 2 0 0 1-2.8-2.8l9.2-9.2",
    document: "M6 2h8l5 5v13q0 2-2 2H6q-2 0-2-2V4q0-2 2-2ZM14 2v6h5M8 12h7M8 16h5",
    download: "M12 3v12m-5-5 5 5 5-5M4 16v3q0 2 2 2h12q2 0 2-2v-3",
    sparkle: "M10 4Q11 13 19 14Q11 15 10 23Q9 15 1 14Q9 13 10 4ZM19 1V9M15 5H23",
    picture: "M6 3h12q3 0 3 3v12q0 3-3 3H6q-3 0-3-3V6q0-3 3-3ZM3 17l5-5 4 4 4-5 5 5M15 8a1.5 1.5 0 1 1-3 0 1.5 1.5 0 0 1 3 0Z",
    device: "M5 4h14q2 0 2 2v9q0 2-2 2H5q-2 0-2-2V6q0-2 2-2ZM12 17v3m-4 0h8",
    bell: "M5 10a7 7 0 0 1 14 0c0 5 2 5 2 7H3c0-2 2-2 2-7ZM10 20a2.3 2.3 0 0 0 4 0M12 2v1",
    dashboard: "M3 3h7v10H3zM14 3h7v6h-7zM3 17h7v4H3zM14 13h7v8h-7z",
    repeat: "m16 2 4 4-4 4M20 6H8a5 5 0 0 0-5 5m5 11-4-4 4-4m-4 4h12a5 5 0 0 0 5-5",
    moon: "M21 13A9.5 9.5 0 0 1 11 3a9.1 9.1 0 1 0 10 10Z",
    sun: "M17 12a5 5 0 1 1-10 0 5 5 0 0 1 10 0ZM12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5",
    search: "M17 17l5 5 M19 10.5a8.5 8.5 0 1 1-17 0 8.5 8.5 0 0 1 17 0",
    sidebar: "M6 3h12q3 0 3 3v12q0 3-3 3H6q-3 0-3-3V6q0-3 3-3ZM10 3v18",
    plus: "M12 5v14M5 12h14",
    down: "M6 9l6 6 6-6",
    left: "M15 6l-6 6 6 6",
    right: "M9 6l6 6-6 6",
    close: "M5 5l14 14M19 5 5 19",
    inbox: "M6 3h12a3 3 0 0 1 3 3v12a3 3 0 0 1-3 3H6a3 3 0 0 1-3-3V6a3 3 0 0 1 3-3ZM3 15h4l2.5 3h5l2.5-3h4",
    upcoming: "M6 3.5h12q3 0 3 3v11q0 3-3 3H6q-3 0-3-3v-11q0-3 3-3ZM7.5 10h.5m4 0h.5m4 0h.5m-9.5 5h.5m4 0h.5",
    calendar: "M6 4h12q2 0 2 2v12q0 2-2 2H6q-2 0-2-2V6q0-2 2-2ZM8 2v4m8-4v4M4 9h16M8 13h1",
    grid: "M5 3h3q2 0 2 2v3q0 2-2 2H5q-2 0-2-2V5q0-2 2-2Zm11 0h3q2 0 2 2v3q0 2-2 2h-3q-2 0-2-2V5q0-2 2-2ZM5 14h3q2 0 2 2v3q0 2-2 2H5q-2 0-2-2v-3q0-2 2-2Zm11 0h3q2 0 2 2v3q0 2-2 2h-3q-2 0-2-2v-3q0-2 2-2Z",
    list: "M6 3h12q3 0 3 3v12q0 3-3 3H6q-3 0-3-3V6q0-3 3-3ZM7.5 8h9m-9 4h5m-5 4h7",
    filter: "M12 2c3 4 8 9.4 8 13a8 8 0 0 1-16 0C4 11.4 9 6 12 2Z",
    label: "M21 5v6.5a3 3 0 0 1-1 2l-7 7q-1.8 1.7-3.5 0l-6-6Q2 13 3.5 11l7-7q1-1 2.5-1h6q2 0 2 2ZM17.5 7.5a1 1 0 1 0-2 0 1 1 0 1 0 2 0",
    work: "M5 6.5h14q3 0 3 3v8q0 3-3 3H5q-3 0-3-3v-8q0-3 3-3ZM8 6V5a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v1M2 13h20M8 12v2m8-2v2",
    home: "M3 10L10 3.5q2-1.5 4 0L21 10v9q0 2-2 2h-4v-5a3 3 0 0 0-6 0v5H5q-2 0-2-2Z",
    hash: "M10 3 6 21M18 3l-4 18M4 9h17M3 15h17",
    book: "M12 6Q7 3 2 5v14q5-2 10 1 5-3 10-1V5q-5-2-10 1v14",
    star: "m12 2 3 6 7 1-5 5 1 7-6-3-6 3 1-7-5-5 7-1Z",
    heart: "M12 21C-8 8 7-2 12 7c5-9 20 1 0 14Z",
    leaf: "M4 18C1 8 12 7 20 3c2 13-6 21-16 15Zm-2 4 12-11",
    plane: "m2 10 20-8-8 20-3-9ZM11 13 22 2",
    check: "m5 12 4 4 10-10",
    done: "M21.5 12a9.5 9.5 0 1 1-19 0 9.5 9.5 0 0 1 19 0ZM7.5 12l3 3 6-6",
    add: "M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0ZM12 7v10m-5-5h10",
    edit: "M4 15 16 3q1-1 2 0l3 3q1 1 0 2L9 20l-6 1ZM14 5l5 5",
    trash: "M3 6h18M9 6V3h6v3M5 6l1 14q0 1 2 1h8q2 0 2-1l1-14M10 10v7m4-7v7",
    flag: "M5 22V4c5-5 9 3 15 0v10c-6 3-10-5-15 0",
    clock: "M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0ZM12 6v6l4 3",
    more: "M5 12h.1m6.9 0h.1m6.9 0h.1",
    dots: "M6 12a2 2 0 1 1-4 0 2 2 0 0 1 4 0Zm8 0a2 2 0 1 1-4 0 2 2 0 0 1 4 0Zm8 0a2 2 0 1 1-4 0 2 2 0 0 1 4 0Z",
    link: "M10 14l4-4M8 10l-3 3a4.25 4.25 0 1 0 6 6l3-3m2-2 3-3a4.25 4.25 0 1 0-6-6l-3 3",
    select: "M3 8l2 2 4-5m-6 12 2 2 4-5m4-6h8m-8 9h8",
    move: "M12 20H5a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2h7M8 12h13m-5-5 5 5-5 5",
};

const entities = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
export const esc = value => String(value ?? "").replace(/[&<>"']/g, char => entities[char]);
export const titleCase = text => text.charAt(0).toUpperCase() + text.slice(1);

const labelOrder = new Intl.Collator(undefined, {sensitivity: "base"});
export const alphabeticalLabels = labels => [...labels].sort((a, b) => labelOrder.compare(a.name, b.name));

export function icon(name, size = 18, day = "") {
    const shape = name === "today"
        ? `<rect x="3" y="3" width="18" height="18" rx="4"/><text x="12" y="16" text-anchor="middle"
            stroke="none" fill="currentColor" font-size="10.5" font-weight="700">${Number(day)}</text>`
        : projectIcons.get(name) || `<path d="${paths[name] || paths.hash}"/>`;
    return `<svg aria-hidden="true" class="icon i-${esc(name)}" width="${size}" height="${size}"
        viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="${name === "more" ? 3 : 1.7}"
        stroke-linecap="round" stroke-linejoin="round">${shape}</svg>`;
}

export function tool(action, name, label, attrs = "") {
    return `<button type="button" class="tool" data-action="${action}" aria-label="${esc(label)}"
        title="${esc(label)}" ${attrs}>${icon(name)}</button>`;
}

export function appearancePicker() {
    return `<label class="theme-switch" title="Appearance">
        <select id="appearance" aria-label="Appearance">
            <option value="light">Light</option>
            <option value="dark">Dark</option>
            <option value="system" selected>Follow Device</option>
        </select>
        ${icon("sun", 16)}${icon("moon", 16)}${icon("device", 16)}${icon("down", 14)}
    </label>`;
}

export function options(items, current) {
    return items.map(([key, label]) =>
        `<option value="${esc(key)}" ${String(key) === String(current ?? "") ? "selected" : ""}>${esc(label)}</option>`
    ).join("");
}

export function symbol(item, size = 19) {
    return `<span class="tone ${esc(item.color)}">${icon(item.icon || item.kind, size)}</span>`;
}
