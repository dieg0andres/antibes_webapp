// Include familiar search terms that aren't the names of the drawings.
const topics = {
    "tag": "label",
    "drop": "filter",
    "work office business briefcase": "work team person handshake presentation chart office laptop mail",
    "planning goals tasks": "folder clipboard calendar clock target flag idea rocket",
    "technology computer software": "phone video laptop globe link code database server",
    "finance budget money banking investment": "wallet money coins credit-card bank receipt savings stocks",
    "shopping groceries": "cart shopping basket receipt",
    "logistics shipping delivery supply chain": "package truck warehouse factory ship",
    "travel transport trip vacation": "plane car bike bus train airplane luggage compass map location hotel sailboat palm",
    "outdoors nature camping": "leaf mountain tent sunset forest flower palm",
    "family personal house home": "home family baby dog cat pets key sofa bed",
    "chores repairs maintenance": "tools hammer paint plug laundry bath trash",
    "food kitchen meals": "coffee pizza cooking apple dining cake wine carrot",
    "health medical fitness exercise sports": "gym activity medicine doctor hospital first-aid water brain",
    "education study reading": "book graduation school notebook pencil bookmark library backpack languages",
    "hobbies creative entertainment": "camera music headphones film art games microphone guitar",
    "celebration birthday": "gift cake party trophy medal",
    "weather": "sun moon cloud umbrella lightning",
};

export function matchingIcons(keys, query) {
    const term = query.toLowerCase().trim().replaceAll("-", " ");
    const related = new Set();
    for (const [topic, names] of Object.entries(topics)) {
        if (term.length >= 3 && (" " + topic).includes(" " + term)) {
            for (const name of names.split(" ")) related.add(name);
        }
    }
    return keys.filter(key => key.replaceAll("-", " ").includes(term) || related.has(key));
}

export function bindIconSearch(form) {
    const search = form.querySelector(".icon-filter input");
    const grid = form.querySelector(".icons");
    const choices = [...grid.querySelectorAll("input")];
    const keys = choices.map(choice => choice.value);
    // Scroll only the grid, leaving the dialog and the page in place.
    function showSelected() {
        const row = grid.querySelector(":checked").parentElement;
        const step = row.offsetHeight + parseFloat(getComputedStyle(grid).rowGap);
        const center = row.offsetTop - (grid.clientHeight - row.offsetHeight) / 2;
        grid.scrollTop = Math.round(center / step) * step;
    }
    showSelected();

    function filter() {
        const matches = new Set(matchingIcons(keys, search.value));
        for (const choice of choices) choice.parentElement.hidden = !matches.has(choice.value);
        grid.querySelector('[role="status"]').hidden = matches.size > 0;
        if (search.value.trim()) grid.scrollTop = 0;
        else showSelected();
    }
    search.addEventListener("input", filter);
    if (form.closest("dialog")) {
        search.addEventListener("focus", () => search.closest(".icon-picker").scrollIntoView({block: "nearest"}));
    }
    search.addEventListener("keydown", event => {
        if (event.isComposing) return;
        if (event.key === "Escape" && search.value) {
            event.preventDefault();
            event.stopPropagation();
            search.value = "";
            filter();
        } else if (event.key === "Enter" || event.key === "ArrowDown") {
            event.preventDefault();
            const exact = search.value.trim().toLowerCase().replaceAll(" ", "-");
            const match = choices.find(choice => choice.value === exact) || grid.querySelector("label:not([hidden]) input");
            match?.focus();
            if (event.key === "Enter" && exact) match?.click();
        }
    });
}

// A save replaces the whole collection form. Carry every filter condition
// through a name, icon or color change using the original revision.
export function collectionValues(item) {
    const form = new FormData();
    form.set("name", item.name);
    form.set("icon", item.icon);
    form.set("color", item.color);
    if (item.favorite) form.set("favorite", "on");
    if (item.kind === "filter") {
        if (item.inbox) form.set("inbox", "on");
        if (item.project_id) form.set("project", item.project_id);
        if (item.label_id) form.set("label", item.label_id);
        for (const field of ["priority", "date", "keyword"]) {
            if (item[field]) form.set(field, item[field]);
        }
    }
    return form;
}

export function bindAppearance(form, item, save) {
    const {icon, color} = form.elements;
    let saving = false;
    form.onchange = async () => {
        if (saving) return;
        saving = true;
        // A second pick can arrive before the first save returns. Keep the
        // latest pair and submit it against the revision we just wrote.
        while (item.color !== color.value || item.icon !== icon.value) {
            const next = {...item, color: color.value, icon: icon.value};
            if (!await save(next)) {
                form.closest("[popover]")?.hidePopover();
                return;
            }
            item = {...next, revision: next.revision + 1};
        }
        saving = false;
    };
    form.querySelector("input:checked").focus({preventScroll: true});
}

export function renameCollection(button, item, save, resume) {
    const input = button.nextElementSibling;
    button.hidden = true;
    input.hidden = false;
    input.value = item.name;
    input.focus();
    input.select();

    function finish(focus) {
        input.onblur = null;
        input.hidden = true;
        button.hidden = false;
        if (focus) button.focus({preventScroll: true});
        resume();
    }

    async function commit(focus) {
        if (input.readOnly || !input.isConnected) return;
        const name = input.value.trim();
        if (!name || name === item.name) return finish(focus);
        input.readOnly = true;
        const saved = await save({...item, name});
        input.readOnly = false;
        if (saved) {
            // A successful save redraws the page, including this heading.
            if (focus) button.ownerDocument.getElementById(button.id)?.focus({preventScroll: true});
        } else if (input.isConnected) {
            input.focus();
            input.select();
        }
    }

    input.onblur = () => {
        if (button.ownerDocument.hasFocus()) return commit(false);
    };
    input.onkeydown = event => {
        if (event.isComposing || !["Enter", "Escape"].includes(event.key)) return;
        event.preventDefault();
        if (input.readOnly) return;
        if (event.key === "Escape") return finish(true);
        return commit(true);
    };
}
