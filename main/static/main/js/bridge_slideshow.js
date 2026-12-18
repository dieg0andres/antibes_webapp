// Persist only the regular shuffle and its next unread position. The server
// remains the authority for which opaque URLs are available on this display.
export const photoInterval = 60_000;
const memoryInterval = 60 * 60_000;
const storageKey = "bridge:photo-shuffle:v1";

function restore() {
    try {
        return JSON.parse(localStorage.getItem(storageKey));
    } catch {
        return null;
    }
}

export function saveShuffle({order, next}) {
    try {
        localStorage.setItem(storageKey, JSON.stringify({order, next}));
    } catch {
        // Private browsing or a full store should leave the in-memory shuffle running.
    }
}

function shuffle(items, last) {
    const order = [...items];
    for (let i = order.length - 1; i > 0; i--) {
        const j = Math.floor(Math.random() * (i + 1));
        [order[i], order[j]] = [order[j], order[i]];
    }
    if (order.length > 1 && order[0] === last) {
        const j = 1 + Math.floor(Math.random() * (order.length - 1));
        [order[0], order[j]] = [order[j], order[0]];
    }
    return order;
}

export function createRotation({photos, memories = []}, saved = restore()) {
    const available = new Set(photos);
    const priority = new Map();
    for (const memory of memories) {
        if (available.delete(memory.url)) priority.set(memory.url, memory);
    }

    // Preserve both sides of the cursor on reload. A photo that is featured
    // today leaves the regular queue and can rejoin on the next daily scan.
    let played = [], remaining = [];
    if (Array.isArray(saved?.order) && Number.isInteger(saved.next) &&
        saved.next >= 0 && saved.next <= saved.order.length) {
        played = saved.order.slice(0, saved.next).filter(url => available.delete(url));
        remaining = saved.order.slice(saved.next).filter(url => available.delete(url));
    }
    if (!remaining.length) remaining = shuffle(available);
    else {
        // Mix additions into the unplayed portion without disturbing its order.
        for (const url of available) {
            remaining.splice(Math.floor(Math.random() * (remaining.length + 1)), 0, url);
        }
    }
    return {
        order: [...played, ...remaining], next: played.length,
        priority, nextMemories: 0, current: null, back: played, ahead: [],
    };
}

export function album({priority, order}) {
    return [...priority.keys(), ...order];
}

// Propose a step without changing the current shuffle. Only commit it when
// the image has decoded and the user is still looking at this slide.
export function stepPhoto(rotation, direction, now) {
    const state = {...rotation};
    const {priority, order, current, back} = state;
    const size = priority.size + order.length;
    if (!size) return state;
    if (priority.size && order.length && now >= state.nextMemories) {
        state.ahead = [...priority.keys()];
        state.nextMemories = now + Math.max(memoryInterval, (priority.size + 1) * photoInterval);
    } else if (!direction && current) {
        return state; // Returning from another feature.
    } else if (direction < 0 && current) {
        // Retracing slides, even across a reshuffle, never rewinds the cursor.
        state.ahead = [current, ...state.ahead].slice(0, size);
        state.back = back.slice(0, -1);
        state.current = back.at(-1);
        if (!state.current) {
            const urls = album(state);
            state.current = urls[(urls.indexOf(current) + size - 1) % size];
        }
        return state;
    }

    if (current) state.back = [...back, current].slice(-size);
    // An album consisting only of memories loops in age order, even at the hour.
    if (!order.length && !state.ahead.length) state.ahead = [...priority.keys()];
    if (state.ahead.length) {
        [state.current, ...state.ahead] = state.ahead;
    } else {
        if (state.next === order.length) {
            state.order = shuffle(order, order.at(-1));
            state.next = 0;
        }
        state.current = state.order[state.next++];
    }
    return state;
}

export function skipPhoto(rotation, url) {
    const keep = item => item !== url;
    const priority = new Map(rotation.priority);
    priority.delete(url);
    const index = rotation.order.indexOf(url);
    return {
        ...rotation, priority, order: rotation.order.filter(keep),
        next: rotation.next - Number(index >= 0 && index < rotation.next),
        current: rotation.current === url ? null : rotation.current,
        back: rotation.back.filter(keep), ahead: rotation.ahead.filter(keep),
    };
}
