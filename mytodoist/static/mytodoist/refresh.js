// A return can fire pageshow, visibilitychange and focus in quick succession.
// Never replace an editor or a selection, or apply a read older than a write.
export function refresher({read, apply, blocked, failed}) {
    let generation = 0;
    let deferred = false;
    async function refresh() {
        deferred = blocked();
        if (deferred) return;
        const request = ++generation;
        try {
            const result = await read();
            if (request !== generation) return;
            if (blocked()) deferred = true;
            else apply(result);
        } catch (error) {
            if (request === generation) failed(error);
        }
    }
    return {
        refresh,
        invalidate() { generation++; },
        resume() { if (deferred) return refresh(); },
    };
}

export function onReturn(callback) {
    let timer;
    function schedule() {
        clearTimeout(timer);
        if (!document.hidden) timer = setTimeout(callback, 120);
    }
    document.addEventListener("visibilitychange", schedule);
    window.addEventListener("focus", schedule);
    window.addEventListener("pageshow", event => { if (event.persisted) schedule(); });
}
