// Both shortcuts use the same complete project form and revision as Edit project.
export function projectValues({name, icon, color, favorite}) {
    const form = new FormData();
    form.set("name", name);
    form.set("icon", icon);
    form.set("color", color);
    if (favorite) form.set("favorite", "on");
    return form;
}

export function bindAppearance(form, project, save) {
    const {icon, color} = form.elements;
    const icons = form.querySelector(".icons");
    icons.className = "icons " + color.value;
    let saving = false;
    form.onchange = async () => {
        icons.className = "icons " + color.value;
        if (saving) return;
        saving = true;
        // A second pick can arrive before the first save returns. Keep the
        // latest pair and submit it against the revision we just wrote.
        while (project.icon !== icon.value || project.color !== color.value) {
            const next = {...project, icon: icon.value, color: color.value};
            if (!await save(next)) {
                form.closest("[popover]")?.hidePopover();
                return;
            }
            project = {...next, revision: next.revision + 1};
        }
        saving = false;
    };
    form.querySelector(".icons :checked").focus({preventScroll: true});
}

export function renameProject(button, project, save, resume) {
    const input = button.nextElementSibling;
    button.hidden = true;
    input.hidden = false;
    input.value = project.name;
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
        if (!name || name === project.name) return finish(focus);
        input.readOnly = true;
        const saved = await save({...project, name});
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
