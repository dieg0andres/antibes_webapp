import assert from "node:assert/strict";
import test from "node:test";

import {preferencesKey, readPreferences, savePreferences} from "../main/static/main/js/directory_preferences.js";

const pages = new Set(["myfinance", "photos", "mytodoist"]);

function useStorage(t, descriptor) {
    const previous = Object.getOwnPropertyDescriptor(globalThis, "localStorage");
    Object.defineProperty(globalThis, "localStorage", {configurable: true, ...descriptor});
    t.after(() => {
        if (previous) Object.defineProperty(globalThis, "localStorage", previous);
        else delete globalThis.localStorage;
    });
}

test("favorites retain pin order and the compact view without modifying theme preferences", t => {
    const store = new Map([["antibes.directory.appearance", "theme"]]);
    useStorage(t, {value: {getItem: key => store.get(key) ?? null, setItem: (key, value) => store.set(key, value)}});
    const preferences = readPreferences(pages);
    assert.equal(preferences.showPaths, true);
    assert.equal(preferences.favorites.size, 0);
    preferences.showPaths = false;
    preferences.favorites.add("photos").add("myfinance");
    savePreferences(preferences);
    assert.deepEqual([...readPreferences(pages).favorites], ["photos", "myfinance"]);
    assert.equal(readPreferences(pages).showPaths, false);
    assert.equal(store.get("antibes.directory.appearance"), "theme");
    preferences.favorites.delete("photos");
    savePreferences(preferences);
    assert.deepEqual(JSON.parse(store.get(preferencesKey)), {favorites: ["myfinance"], showPaths: false});
});

test("retired pages, arbitrary URLs, duplicate pins and non-page endpoints are ignored", t => {
    const favorites = ["mytodoist", "personal_finance_dashboard_ui", "/admin/", "mytodoist",
        "fleet_report", "https://example.org/", null, "photos"];
    useStorage(t, {value: {getItem: () => JSON.stringify({favorites})}});
    assert.deepEqual([...readPreferences(pages).favorites], ["mytodoist", "photos"]);
});

test("invalid preferences and storage restrictions leave the directory usable", t => {
    let raw;
    useStorage(t, {get() {
        if (!raw) throw new Error("Storage blocked");
        return {getItem: () => raw};
    }});
    for (raw of ["bad JSON", "null", '{"showPaths":0,"favorites":"myfinance"}', ""]) {
        const preferences = readPreferences(pages);
        assert.equal(preferences.showPaths, true);
        assert.equal(preferences.favorites.size, 0);
    }
    const preferences = readPreferences(pages);
    preferences.favorites.add("myfinance");
    assert.doesNotThrow(() => savePreferences(preferences));
    assert.ok(preferences.favorites.has("myfinance"));
});
