// Do not capture a tap. Wait for horizontal intent so vertical scrolling and
// the browser's edge navigation take precedence.
export function taskGestures(page, enabled, act) {
    let drag, hold, suppressUntil = 0;

    function reset() {
        clearTimeout(hold);
        if (!drag) return;
        drag.row.classList.remove("swiping", "ready");
        drag.row.style.removeProperty("--slide");
        delete drag.row.dataset.swipe;
        drag = null;
    }
    function commit(action) {
        const key = drag.row.dataset.key;
        reset();
        suppressUntil = Date.now() + 600;
        if (enabled()) act(action, key);
    }
    page.addEventListener("pointerdown", event => {
        if (drag || !event.isPrimary) return reset();
        suppressUntil = 0;
        const row = event.target.closest("li.task");
        if (!enabled() || !row || event.button !== 0 || event.target.closest("a, button:not(.task-title)")) return;
        if (event.clientX < 20 || event.clientX > window.innerWidth - 20) return;
        drag = {row, start: event.clientX, y: event.clientY, id: event.pointerId, horizontal: false};
        hold = setTimeout(() => {
            if (row.isConnected) commit("select");
            else reset();
        }, 520);
    });
    page.addEventListener("pointermove", event => {
        if (!drag || event.pointerId !== drag.id) return;
        const dx = event.clientX - drag.start, dy = event.clientY - drag.y;
        if (!drag.horizontal) {
            if (Math.max(Math.abs(dx), Math.abs(dy)) < 9) return;
            clearTimeout(hold);
            if (Math.abs(dx) < Math.abs(dy) * 1.35 || drag.row.classList.contains("complete")) return reset();
            drag.horizontal = true;
            drag.row.setPointerCapture(event.pointerId);
            drag.row.classList.add("swiping");
        }
        drag.row.dataset.swipe = dx > 0 ? "Complete" : "Schedule";
        drag.row.classList.toggle("ready", Math.abs(dx) >= 72);
        drag.row.style.setProperty("--slide", Math.max(-100, Math.min(100, dx)) + "px");
    });
    page.addEventListener("pointerup", event => {
        if (!drag || event.pointerId !== drag.id) return;
        if (drag.horizontal) {
            const dx = event.clientX - drag.start;
            if (Math.abs(dx) >= 72) return commit(dx > 0 ? "check" : "schedule");
            suppressUntil = Date.now() + 600;
        }
        reset();
    });
    page.addEventListener("pointercancel", reset);
    page.addEventListener("lostpointercapture", event => {
        if (event.target === drag?.row) reset();
    });
    window.addEventListener("blur", reset);
    page.addEventListener("contextmenu", event => {
        if (enabled() && event.target.closest(".task-title")) event.preventDefault();
    });
    page.addEventListener("click", event => {
        if (event.detail && Date.now() < suppressUntil) {
            event.preventDefault();
            event.stopPropagation();
        }
    }, true);
}
