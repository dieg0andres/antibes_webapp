export const preferencesKey = "antibes.directory.preferences";

// Only store names. The current directory supplies every title and destination.
export function readPreferences(pages) {
    let saved;
    try {
        saved = JSON.parse(localStorage.getItem(preferencesKey));
    } catch {} // Invalid or unavailable storage should leave the directory usable.
    const names = Array.isArray(saved?.favorites) ? saved.favorites : [];
    // Old pins can name the embedded page or redirect, as well as the screen.
    const screen = name => name === "bridge_balance" ? "bridge" : name === "bridge_glance" ? "glance" : name;
    return {
        favorites: new Set(names.map(screen).filter(name => pages.has(name))),
        showPaths: saved?.showPaths === true,
    };
}

export function savePreferences({favorites, showPaths}) {
    try {
        localStorage.setItem(preferencesKey, JSON.stringify({favorites: [...favorites], showPaths}));
    } catch {} // Keep the current choices in memory in private browsing.
}
