export const preferencesKey = "antibes.directory.preferences";

// Only store names. The current directory supplies every title and destination.
export function readPreferences(pages) {
    let saved;
    try {
        saved = JSON.parse(localStorage.getItem(preferencesKey));
    } catch {} // Invalid or unavailable storage should leave the directory usable.
    const names = Array.isArray(saved?.favorites) ? saved.favorites : [];
    return {
        favorites: new Set(names.filter(name => pages.has(name))),
        showPaths: saved?.showPaths !== false,
    };
}

export function savePreferences({favorites, showPaths}) {
    try {
        localStorage.setItem(preferencesKey, JSON.stringify({favorites: [...favorites], showPaths}));
    } catch {} // Keep the current choices in memory in private browsing.
}
