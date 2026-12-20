import {esc, icon} from "./ui.js";

const formats = ["image/png", "image/jpeg", "image/webp"];
const MB = 1024 * 1024;

export function pictureFields(task) {
    const expires = task.completed && task.completed_at && !task.recurrence;
    return `<div class="task-pictures">
        <div class="picture-strip"></div>
        <div class="picture-actions">
            <input type="file" hidden accept="${formats.join(",")}" multiple aria-label="Choose pictures">
            <button type="button" class="picture-add">${icon("picture", 17)}Add pictures</button>
            <input type="file" hidden accept="image/jpeg" capture="environment" aria-label="Camera">
            <button type="button" class="picture-add take-photo">${icon("camera", 17)}Take photo</button>
            <span class="picture-hint">or paste into the description</span>
        </div>
        ${expires ? `<p class="picture-retention">Pictures expire 30 days after completion. Reopen this task to keep them.</p>` : ""}
        <p role="alert" class="picture-warning" hidden></p>
        <dialog class="picture-viewer" aria-label="Task pictures">
            <div class="picture-controls">
                <button type="button" data-prev aria-label="Previous picture">${icon("left")}</button>
                <span aria-live="polite"></span>
                <button type="button" data-next aria-label="Next picture">${icon("right")}</button>
                <button type="button" data-close aria-label="Close picture">${icon("close", 21)}</button>
            </div>
            <button type="button" class="picture-canvas" aria-label="Zoom picture" aria-pressed="false"></button>
        </dialog>
    </div>`;
}

// Only explicit removals are sent, so older clients and ordinary saves keep existing pictures.
export function pictureDraft(ids, limits) {
    const items = (ids || []).map(id => ({id}));
    const removed = [];
    return {
        items,
        add(files) {
            if (items.length + files.length > limits.count) return `Keep up to ${limits.count} pictures per task.`;
            if (files.some(file => !formats.includes(file.type))) return "Choose PNG, JPEG or WebP pictures.";
            if (files.some(file => file.size > limits.fileMB * MB)) return `Each picture can be up to ${limits.fileMB} MB.`;
            const size = items.reduce((sum, item) => sum + (item.file?.size || 0), 0);
            if (files.reduce((sum, file) => sum + file.size, size) > limits.batchMB * MB) {
                return `Save up to ${limits.batchMB} MB of new pictures at a time.`;
            }
            for (const file of files) items.push({file, url: URL.createObjectURL(file)});
        },
        remove(index) {
            const [item] = items.splice(index, 1);
            if (item.file) URL.revokeObjectURL(item.url);
            else removed.push(item.id);
        },
        appendTo(formData) {
            for (const id of removed) formData.append("remove_picture", id);
            for (const {file} of items) if (file) formData.append("pictures", file);
        },
        dispose() {
            for (const item of items) if (item.url) URL.revokeObjectURL(item.url);
            items.length = 0;
        },
    };
}

export function pastedPictures(clipboard) {
    const files = Array.from(clipboard?.files || []);
    if (!files.length) {
        for (const item of clipboard?.items || []) {
            if (item.kind === "file") files.push(item.getAsFile());
        }
    }
    return files.filter(file => file?.type.startsWith("image/"));
}

export function bindPictures(form, ids, base, limits) {
    const draft = pictureDraft(ids, limits);
    const {items} = draft;
    const strip = form.querySelector(".picture-strip");
    const buttons = form.querySelectorAll(".picture-add");
    const warning = form.querySelector(".picture-warning");
    const viewer = form.querySelector(".picture-viewer");
    const canvas = viewer.querySelector(".picture-canvas");
    const image = new Image();
    const previous = viewer.querySelector("[data-prev]");
    const next = viewer.querySelector("[data-next]");
    const close = viewer.querySelector("[data-close]");
    const src = (item, preview) => item.url || new URL(`pictures/${item.id}/${preview ? "?preview=1" : ""}`, base).href;
    let current = 0;

    function show(index) {
        if (!items[index]) return;
        current = index;
        previous.disabled = index === 0;
        next.disabled = index === items.length - 1;
        viewer.querySelector("span").textContent = `${index + 1} of ${items.length}`;
        canvas.setAttribute("aria-pressed", "false");
        image.alt = `Picture ${index + 1}`;
        image.src = src(items[index], false);
        if (!viewer.open) {
            canvas.replaceChildren(image);
            viewer.showModal();
            close.focus();
        }
    }
    close.onclick = () => viewer.close();
    viewer.onclick = event => { if (event.target === viewer) viewer.close(); };
    viewer.onclose = () => image.removeAttribute("src");
    viewer.onkeydown = event => {
        if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
            event.preventDefault();
            show(current + (event.key === "ArrowLeft" ? -1 : 1));
        }
    };
    previous.onclick = () => show(current - 1);
    next.onclick = () => show(current + 1);
    image.onerror = () => { image.alt = "Couldn’t load this picture."; };
    canvas.onclick = () => canvas.setAttribute("aria-pressed", String(canvas.getAttribute("aria-pressed") !== "true"));

    function render() {
        strip.innerHTML = items.map((item, i) => `<div class="picture-tile">
            <button type="button" class="picture-preview" aria-label="Enlarge picture ${i + 1}">
                <img alt="Picture ${i + 1}" src="${esc(src(item, true))}">
            </button>
            <button type="button" class="picture-remove" aria-label="Remove picture ${i + 1}">${icon("close", 15)}</button>
        </div>`).join("");
        for (const button of buttons) button.disabled = items.length >= limits.count;
        warning.hidden = true;
    }
    strip.onclick = event => {
        const tile = event.target.closest(".picture-tile");
        if (!tile) return;
        const index = Array.from(strip.children).indexOf(tile);
        if (event.target.closest(".picture-remove")) {
            draft.remove(index);
            render();
            (strip.children[index]?.querySelector(".picture-remove") || buttons[0]).focus();
        } else show(index);
    };
    function attach(files) {
        const error = draft.add(files);
        if (error) {
            warning.hidden = false;
            warning.textContent = error;
        } else {
            render();
            strip.scrollLeft = strip.scrollWidth;
        }
    }
    form.elements.description.addEventListener("paste", event => {
        const files = pastedPictures(event.clipboardData);
        if (!files.length) return;
        event.preventDefault();
        attach(files);
    });
    for (const button of buttons) {
        const picker = button.previousElementSibling;
        button.onclick = () => picker.click();
        picker.onchange = () => {
            attach(Array.from(picker.files));
            picker.value = "";
        };
    }
    render();
    return draft;
}
