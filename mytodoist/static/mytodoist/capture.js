import {requestDraft} from "./astra.js";
import {bindPictures, pictureFields} from "./pictures.js";
import {icon} from "./ui.js";

// The capture owns the original text and File objects until a successful save.
// Review uses its own draft, so Cancel restores the input without any server staging.
export function bindCapture(form, api, config, review) {
    const input = form.elements.message;
    const button = form.querySelector("button[type=submit]");
    const caption = button.querySelector("span");
    const label = caption.textContent;
    const failure = form.querySelector(".capture-error");
    const hint = form.querySelector("#capture-hint");
    const manual = failure.querySelector("button");
    const limits = config.pictureLimits;
    const controls = form.querySelector(".capture-attachments");
    controls.innerHTML = pictureFields({}, limits, true);
    const attachments = bindPictures(form, {}, api.action, limits);
    button.insertAdjacentHTML("afterbegin", icon(config.aiDraft ? "sparkle" : "right", 20));
    let busy = false;

    function update() {
        const empty = !input.value.trim();
        button.disabled = busy || empty;
        caption.textContent = busy ? "Filling…" : label;
        input.readOnly = busy;
        controls.inert = busy;
        hint.hidden = empty || !config.aiDraft || !failure.hidden;
    }

    function showEditor(message, draft) {
        failure.hidden = true;
        update();
        const files = attachments.items.map(item => item.file);
        review(message.replace(/[\r\n]+/g, " "), {files, initialDraft: draft});
    }

    input.addEventListener("input", () => {
        failure.hidden = true;
        update();
    });
    input.addEventListener("keydown", event => {
        if (event.key !== "Enter" || event.shiftKey || event.isComposing) return;
        event.preventDefault();
        if (!button.disabled) form.requestSubmit();
    });
    manual.onclick = () => {
        if (!busy && input.value.trim()) showEditor(input.value.trim());
    };
    form.addEventListener("submit", async event => {
        event.preventDefault();
        const message = input.value.trim();
        if (!message || busy) return;
        if (!config.aiDraft) return showEditor(message);
        failure.hidden = true;
        busy = true;
        update();
        const {draft, error} = await requestDraft(config.aiDraft, api.elements.csrfmiddlewaretoken.value, message);
        busy = false;
        if (error || message !== input.value.trim()) {
            failure.hidden = false;
            failure.querySelector("p").textContent = error || "Task text changed. Try again.";
            update();
            return;
        }
        showEditor(message, draft);
    });
    window.addEventListener("beforeunload", event => {
        if (!input.value.trim() && !attachments.items.length) return;
        event.preventDefault();
        event.returnValue = true;
    });
    update();
    input.focus();
    return {
        reset() {
            input.value = "";
            attachments.reset();
            update();
        },
        focus() { input.focus(); },
    };
}
