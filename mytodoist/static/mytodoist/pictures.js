import {esc, icon} from "./ui.js";

const formats = ["image/png", "image/jpeg", "image/webp"];
const MB = 1024 * 1024;

export function pictureFields(task, limits = {}, compact = false) {
    const expires = task.completed && task.completed_at && !task.recurrence;
    return `<div class="task-pictures">
        <div class="picture-strip"></div>
        ${compact ? `<button type="button" class="attach-toggle" popovertarget="attach-options"
            aria-label="Attach pictures or files" title="Attach pictures or files">${icon("attach", 22)}</button>` : ""}
        <div class="picture-actions" ${compact ? 'id="attach-options" popover="auto"' : ""}>
            <input type="file" hidden accept="${formats.join(",")}" multiple aria-label="Choose pictures">
            <button type="button" class="picture-add">${icon("picture", 17)}${compact ? "Choose pictures" : "Add pictures"}</button>
            <input type="file" hidden accept="image/jpeg" capture="environment" aria-label="Camera">
            <button type="button" class="picture-add take-photo">${icon("camera", 17)}Take photo</button>
            <input type="file" hidden accept="${limits.extensions?.join(",") || ""}" multiple aria-label="Choose files">
            <button type="button" class="picture-add">${icon("document", 17)}${compact ? "Choose files" : "Add files"}</button>
            <span class="picture-hint">or paste into the description</span>
        </div>
        ${expires ? `<p class="picture-retention">Attachments expire 30 days after completion. Reopen this task to keep them.</p>` : ""}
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
export function pictureDraft(ids, limits, documents = []) {
    const items = (ids || []).map(id => ({id}));
    items.push(...documents);
    const removed = [];
    const isPicture = file => formats.includes(file.type) || (!file.type && /\.(png|jpe?g|webp)$/i.test(file.name));
    const isDocument = file => limits.extensions?.some(ext => file.name.toLowerCase().endsWith(ext));
    return {
        items,
        add(files) {
            if (items.length + files.length > limits.count) return `Keep up to ${limits.count} pictures or files in total.`;
            if (files.some(file => !isPicture(file) && !isDocument(file))) {
                return "Choose PNG, JPEG, WebP, PDF, Word, Excel, PowerPoint, CSV or TXT files.";
            }
            if (files.some(file => !file.size)) return "Choose a nonempty file.";
            if (files.some(file => file.size > limits.fileMB * MB)) return `Each attachment can be up to ${limits.fileMB} MB.`;
            const size = items.reduce((sum, item) => sum + (item.file?.size || 0), 0);
            if (files.reduce((sum, file) => sum + file.size, size) > limits.batchMB * MB) {
                return `Save up to ${limits.batchMB} MB of new attachments at a time.`;
            }
            for (const file of files) {
                items.push(isPicture(file) ? {file, url: URL.createObjectURL(file)} : {file, name: file.name});
            }
        },
        remove(index) {
            const [item] = items.splice(index, 1);
            if (item.url) URL.revokeObjectURL(item.url);
            if (item.id) removed.push(item);
        },
        appendTo(formData) {
            for (const {id, name} of removed) formData.append(name ? "remove_document" : "remove_picture", id);
            for (const {file, name} of items) if (file) formData.append(name ? "documents" : "pictures", file);
        },
        dispose() {
            for (const item of items) if (item.url) URL.revokeObjectURL(item.url);
            items.length = 0;
            removed.length = 0;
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

function documentTile(item, base) {
    const name = esc(item.name);
    const label = `${icon("document", 20)}<span dir="auto">${name}</span>`;
    // Local documents are never rendered or opened as a blob URL.
    const contents = item.id
        ? `<a class="document-file" href="${esc(new URL(`files/${item.id}/`, base).href)}"
              download="${name}" title="Download ${name}">${label}${icon("download", 17)}</a>`
        : `<span class="document-file" title="${name}">${label}</span>`;
    return `<div class="picture-tile">${contents}
        <button type="button" class="picture-remove" aria-label="Remove ${name}">${icon("close", 15)}</button></div>`;
}

export function bindPictures(form, task, base, limits, files = []) {
    const draft = pictureDraft(task.pictures, limits, task.documents);
    const {items} = draft;
    const strip = form.querySelector(".picture-strip");
    const buttons = form.querySelectorAll(".picture-add");
    const toggle = form.querySelector(".attach-toggle");
    const options = form.querySelector("#attach-options");
    const warning = form.querySelector(".picture-warning");
    const viewer = form.querySelector(".picture-viewer");
    const canvas = viewer.querySelector(".picture-canvas");
    const image = new Image();
    const previous = viewer.querySelector("[data-prev]");
    const next = viewer.querySelector("[data-next]");
    const close = viewer.querySelector("[data-close]");
    const src = (item, preview) => item.url || new URL(`pictures/${item.id}/${preview ? "?preview=1" : ""}`, base).href;
    let current = 0, pictures = [];

    function show(index) {
        if (!pictures[index]) return;
        current = index;
        previous.disabled = index === 0;
        next.disabled = index === pictures.length - 1;
        viewer.querySelector("span").textContent = `${index + 1} of ${pictures.length}`;
        canvas.setAttribute("aria-pressed", "false");
        image.alt = `Picture ${index + 1}`;
        image.src = src(pictures[index], false);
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
        pictures = items.filter(item => !item.name);
        let number = 0;
        strip.innerHTML = items.map(item => {
            if (item.name) return documentTile(item, base);
            number++;
            return `<div class="picture-tile">
                <button type="button" class="picture-preview" aria-label="Enlarge picture ${number}">
                    <img alt="Picture ${number}" src="${esc(src(item, true))}">
                </button>
                <button type="button" class="picture-remove" aria-label="Remove picture ${number}">${icon("close", 15)}</button>
            </div>`;
        }).join("");
        for (const button of buttons) button.disabled = items.length >= limits.count;
        if (toggle) toggle.disabled = items.length >= limits.count;
        warning.hidden = true;
    }
    strip.onclick = event => {
        const tile = event.target.closest(".picture-tile");
        if (!tile) return;
        const index = Array.from(strip.children).indexOf(tile);
        if (event.target.closest(".picture-remove")) {
            draft.remove(index);
            render();
            (strip.children[index]?.querySelector(".picture-remove") || toggle || buttons[0]).focus();
        } else if (!items[index].name) show(pictures.indexOf(items[index]));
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
    (form.elements.description || form.elements.message).addEventListener("paste", event => {
        const files = pastedPictures(event.clipboardData);
        if (!files.length) return;
        event.preventDefault();
        attach(files);
    });
    if (options) options.onbeforetoggle = event => {
        if (event.newState !== "open") return;
        const rect = toggle.getBoundingClientRect();
        options.style.setProperty("--attach-left", rect.left + "px");
        const y = innerHeight - rect.bottom > 180 ? rect.bottom + 4 : rect.top - 162;
        options.style.top = `clamp(var(--panel-top), ${y}px, var(--panel-top) + var(--panel-height) - 162px)`;
    };
    for (const button of buttons) {
        const picker = button.previousElementSibling;
        button.onclick = () => {
            options?.hidePopover();
            picker.click();
        };
        picker.onchange = () => {
            attach(Array.from(picker.files));
            picker.value = "";
        };
    }
    attach(files);
    return {...draft, reset() {
        draft.dispose();
        render();
    }};
}
