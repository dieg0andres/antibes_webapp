import {clockFaces, renderClock} from "./bridge_clocks.js";
import {worldViews, renderWorld} from "./bridge_world.js";
import {calendarViews, houstonDate, renderCalendar} from "./bridge_calendar.js";
import {renderWeather} from "./bridge_weather.js";
import {renderStock} from "./bridge_stocks.js";
import {setupReceiver} from "./bridge_remote.js";

const screen = document.querySelector("#screen");
const balance = document.querySelector("#balance");
const nav = document.querySelector("nav");
const status = document.querySelector("#announcement");
const pairing = document.querySelector("#pairing");
const urls = screen.dataset;
const features = ["bridge", "photos", "clock", "world", "calendar", "weather", "stocks"];
const resumeKey = "bridge:midnight";
const resume = takeSelections();
const positions = Object.fromEntries(features.map(name => [name, 0]));
positions.clock = Math.max(0, clockFaces.indexOf(resume.clock));
positions.world = Math.max(0, worldViews.indexOf(resume.world));
positions.calendar = Math.max(0, calendarViews.indexOf(resume.calendar));
positions.weather = resume.weather ?? 0;
const minute = 60_000;
const slideInterval = 3 * minute;
const quotes = new Map();
const openedDay = +houstonDate(new Date());
let nextReloadAttempt = 0;
let active, watchlist, weather, photos, calendarDay;
let memoryYears = new Map(), nextMemories = 0;
let nextPhotoScan = 0, nextWatchlist = 0, nextForecast = 0, nextSlide = 0;
let hintTimer, revision = 0;

function takeSelections() {
    try {
        const saved = sessionStorage.getItem(resumeKey);
        sessionStorage.removeItem(resumeKey);
        return JSON.parse(saved) || {};
    } catch {
        return {};
    }
}

async function reloadDashboard() {
    nextReloadAttempt = Infinity;
    // Keep the running display if the server is restarting or the network is down.
    try {
        const response = await fetch(location.href, {
            cache: "no-store", redirect: "error", signal: AbortSignal.timeout(10_000),
        });
        if (!response.ok) throw new Error("Dashboard unavailable");
        const page = new DOMParser().parseFromString(await response.text(), "text/html");
        if (!page.querySelector("#screen[data-photos][data-stocks]") ||
            !page.querySelector('script[type="module"][src]')) throw new Error("Unexpected page");
    } catch {
        nextReloadAttempt = Date.now() + minute;
        return;
    }

    // The URL fragment keeps the active feature. Match selections by identity
    // when the new day's photos and symbols arrive in a different order.
    try {
        sessionStorage.setItem(resumeKey, JSON.stringify({
            clock: clockFaces[positions.clock], world: worldViews[positions.world],
            calendar: calendarViews[positions.calendar],
            weather: positions.weather, photos: photos?.[positions.photos],
            stocks: watchlist?.symbols[positions.stocks],
        }));
    } catch {
        // Storage may be disabled. The URL still restores the feature.
    }
    location.reload();
}

async function read(url, missing) {
    const response = await fetch(url, {cache: "no-store", signal: AbortSignal.timeout(30_000)});
    if (response.status === 404 && missing) return missing;
    if (!response.ok || response.redirected) throw new Error("Display data unavailable");
    return response.json();
}

function message(title, detail = "") {
    screen.innerHTML = '<div class="message"><h1></h1><p></p></div>';
    screen.querySelector("h1").textContent = title;
    screen.querySelector("p").textContent = detail;
}

function choices() {
    switch (active) {
        case "clock": return clockFaces;
        case "world": return worldViews;
        case "calendar": return calendarViews;
        case "photos": return photos || [];
        case "stocks": return watchlist?.symbols || [];
        case "weather":
            if (!weather?.current) return [];
            return weather.weekend.length ? ["Now", "Outlook", "Weekend"] : ["Now", "Outlook"];
        default: return [];
    }
}

function announce(pendingQuote = false) {
    const options = choices();
    nav.querySelector("#up").hidden = nav.querySelector("#down").hidden = options.length < 2;
    // Screen readers should skip unrecognized symbols just like the visual rotation.
    if (pendingQuote && options.length) return;
    const n = positions[active];
    const label = active === "photos" ? "Photo" : options[n];
    const feature = active === "world" ? "World clocks" : active;
    status.textContent = options.length ? `${feature}, ${label}, ${n + 1} of ${options.length}` : feature;
}

function preserveSelection(name, before, after) {
    const selected = before?.[positions[name]] ?? resume[name];
    delete resume[name];
    positions[name] = Math.max(0, after.indexOf(selected));
}

async function refreshWatchlist() {
    nextWatchlist = Infinity;
    try {
        const data = await read(urls.stocks);
        preserveSelection("stocks", watchlist?.symbols, data.symbols);
        watchlist = data;
        quotes.clear();
        nextWatchlist = data.refresh_at * 1000;
    } catch {
        watchlist = watchlist ? {...watchlist, stale: true} : {symbols: [], error: true};
        nextWatchlist = Date.now() + minute;
    }
    if (active === "stocks") draw();
}

async function quoteFor(symbol) {
    const cached = quotes.get(symbol);
    if (cached && cached.expires > Date.now()) return cached.stock;
    try {
        const url = urls.stocks + "?symbol=" + encodeURIComponent(symbol);
        const stock = await read(url, {invalid: true});
        if (stock.invalid) return stock;
        if (!stock.error) {
            quotes.set(symbol, {stock, expires: Date.now() + 5 * minute});
            return stock;
        }
    } catch {
        // A network failure is temporary. Keep the ticker in the rotation.
    }
    return cached ? {...cached.stock, stale: true} : null;
}

async function showStock(version, direction) {
    if (!watchlist) return message("Loading watchlist…");
    const {symbols} = watchlist;
    if (!symbols.length) {
        return watchlist.error ? message("Watchlist unavailable", "Retrying automatically.")
            : message("No valid tickers", "Add tickers in Bridge column G, starting at G2.");
    }
    // Keep the previous slide visible until a usable quote is ready. Try at most
    // one circuit even if the whole watchlist is invalid or the feed is offline.
    if (!screen.querySelector(".stock")) message("Loading stocks…");
    for (let remaining = symbols.length; remaining > 0; remaining--) {
        const index = positions.stocks;
        const stock = await quoteFor(symbols[index]);
        if (version !== revision) return;
        if (stock && !stock.invalid) {
            renderStock(screen, stock, index, watchlist);
            announce();
            nextSlide = Date.now() + slideInterval;
            return;
        }
        if (stock?.invalid) symbols.splice(index, 1);
        // Removing a symbol shifts its successor into the current slot.
        const step = stock?.invalid && direction > 0 ? 0 : direction;
        positions.stocks = symbols.length ? (index + step + symbols.length) % symbols.length : 0;
    }
    announce();
    if (symbols.length) message("Prices unavailable", "Retrying automatically.");
    else message("No valid tickers", "Check Bridge column G.");
}

function startMemories() {
    const count = memoryYears.size;
    if (!count || count === photos.length || Date.now() < nextMemories) return;
    // Rotate the ordinary part, keeping the next slide immediately after the
    // memories. Both tap directions can still traverse the entire album.
    const start = Math.max(positions.photos, count);
    photos = [...memoryYears.keys(), ...photos.slice(start), ...photos.slice(count, start)];
    positions.photos = 0;
    // Finish even an unusually large set and allow a regular slide in between.
    nextMemories = Date.now() + Math.max(60 * minute, (count + 1) * slideInterval);
}

async function scanPhotos() {
    nextPhotoScan = Infinity;
    try {
        const {photos: updated, memories = [], refresh_at} = await read(urls.photos);
        nextPhotoScan = refresh_at * 1000;
        const previous = photos?.[positions.photos];
        memoryYears = new Map(memories.map(({url, years}) => [url, years]));
        nextMemories = 0;
        const ordered = [...memoryYears.keys(), ...updated.filter(url => !memoryYears.has(url))];
        preserveSelection("photos", photos, ordered);
        photos = ordered;
        if (memoryYears.size === photos.length) positions.photos = 0;
        if (active === "photos") {
            if (memoryYears.size || previous !== photos[positions.photos] || !screen.querySelector("img")) draw();
            else announce();
        }
    } catch {
        if (active === "photos" && !photos) message("Photos unavailable", "Retrying automatically.");
        nextPhotoScan = Date.now() + minute;
    }
}

async function showPhoto(version, direction, automatic) {
    if (!photos) return message("Loading photos…");
    if (!photos.length) return message("No photos yet", "Add photos to the bridge_photos folder.");
    startMemories();
    // On automatic advances, exhaust the ordinary slides before falling back
    // to memories. Taps can always move through the whole album.
    const first = automatic && positions.photos >= memoryYears.size ? memoryYears.size : 0;
    const count = photos.length - first;
    // Decode off-screen so a slow image never blanks a good frame.
    for (let i = 0; i < photos.length; i++) {
        const index = i < count
            ? first + (positions.photos - first + i * direction + count) % count
            : i - count;
        const url = photos[index];
        const img = new Image();
        img.alt = `Photo ${index + 1} of ${photos.length}`;
        img.src = url;
        try {
            await img.decode();
        } catch {
            if (version !== revision) return;
            continue;
        }
        if (version !== revision) return;
        positions.photos = index;
        const years = memoryYears.get(url);
        if (years) {
            const frame = document.createElement("figure");
            frame.style.setProperty("--ratio", img.naturalWidth / img.naturalHeight);
            const caption = document.createElement("figcaption");
            caption.className = "photo-memory";
            caption.textContent = `${years} ${years === 1 ? "year" : "years"} ago today`;
            frame.append(img, caption);
            screen.replaceChildren(frame);
        } else screen.replaceChildren(img);
        announce();
        return;
    }
    message("No readable photos", "Use JPG, PNG, WebP or GIF files up to 50 megapixels.");
}

async function refreshWeather() {
    nextForecast = Infinity;
    try {
        weather = await read(urls.weather);
    } catch {
        weather = weather?.current ? {...weather, stale: true} : {current: null};
    }
    nextForecast = Date.now() + (weather.current && !weather.stale ? 15 : 2) * minute;
    if (active === "weather") draw();
}

function checkWeather(now) {
    if (weather?.current && weather.current.date !== houstonDate(now).toISOString().slice(0, 10)) {
        // Never present yesterday's forecast after a connection loss or sleep.
        weather = null;
        if (nextForecast !== Infinity) nextForecast = 0;
        draw();
    }
    if (now >= nextForecast) refreshWeather();
}

function draw(direction = 1, automatic = false) {
    revision++;
    const count = choices().length;
    if (count && positions[active] >= count) positions[active] = 0;
    const index = positions[active];
    announce(active === "stocks");
    nextSlide = Date.now() + slideInterval;
    switch (active) {
        case "photos":
            showPhoto(revision, direction, automatic);
            break;
        case "clock":
            renderClock(screen, index, new Date());
            break;
        case "world":
            renderWorld(screen, index, new Date());
            break;
        case "calendar":
            calendarDay = houstonDate(new Date());
            renderCalendar(screen, index, calendarDay);
            break;
        case "weather":
            if (weather?.current) renderWeather(screen, weather, index);
            else if (!weather) message("Loading Houston weather…");
            else message("Weather unavailable", "Retrying automatically.");
            break;
        case "stocks":
            showStock(revision, direction);
            break;
    }
}

function showHints() {
    clearTimeout(hintTimer);
    nav.classList.add("hints");
    hintTimer = setTimeout(() => nav.classList.remove("hints"), 2700);
}

function select(name) {
    active = features.includes(name) ? name : "bridge";
    balance.hidden = active !== "bridge";
    screen.hidden = !balance.hidden;
    screen.replaceChildren();
    screen.dataset.feature = active;
    if (active === "weather") checkWeather(new Date());
    draw();
    showHints();
}

function move(key) {
    const direction = key === "left" || key === "up" ? -1 : 1;
    if (key === "left" || key === "right") {
        const n = (features.indexOf(active) + direction + features.length) % features.length;
        select(features[n]);
        history.replaceState(null, "", location.pathname + (n ? "#" + active : ""));
    } else {
        const count = choices().length;
        if (count < 2) return;
        positions[active] = (positions[active] + direction + count) % count;
        if (active === "clock") screen.replaceChildren();
        draw(direction);
        showHints();
    }
}

const updatePairing = setupReceiver(move);
nav.addEventListener("click", event => {
    if (event.target.matches("button")) move(event.target.id);
});
document.addEventListener("keydown", event => {
    if (pairing.open || event.altKey || event.ctrlKey || event.metaKey || !event.key.startsWith("Arrow")) return;
    event.preventDefault();
    if (!event.repeat) move(event.key.slice(5).toLowerCase());
});
window.addEventListener("hashchange", () => select(location.hash.slice(1)));
window.addEventListener("resize", () => {
    if (active === "stocks" && screen.querySelector(".stock")) draw();
});

// A single heartbeat drives the visible face. Compare wall times to catch up after sleep.
function tick() {
    const now = new Date();
    if (pairing.open) updatePairing();
    if (active === "clock") renderClock(screen, positions.clock, now);
    if (active === "world") renderWorld(screen, positions.world, now);
    const today = +houstonDate(now);
    if (memoryYears.size && now >= nextPhotoScan) {
        // Even if the network is down at midnight, yesterday's label expires.
        if (positions.photos < memoryYears.size && memoryYears.size < photos.length) {
            positions.photos = memoryYears.size;
        }
        memoryYears.clear();
        screen.querySelector(".photo-memory")?.remove();
    }
    if (today > openedDay && now >= nextReloadAttempt) reloadDashboard();
    if (nextReloadAttempt === Infinity) return;
    if (active === "calendar" && +calendarDay !== today) draw();
    // The server supplies Houston midnight timestamps even on 23/25-hour days.
    if (now >= nextPhotoScan) scanPhotos();
    if (now >= nextWatchlist) refreshWatchlist();
    if (active === "weather") checkWeather(now);
    if ((active === "photos" || active === "stocks") && now >= nextSlide) {
        if (choices().length > 1) {
            positions[active] = (positions[active] + 1) % choices().length;
            if (active === "photos" && positions.photos === 0 && memoryYears.size < photos.length) {
                positions.photos = memoryYears.size;
            }
        }
        draw(1, true);
    }
}
select(location.hash.slice(1));
tick();
setInterval(tick, 1000);
document.addEventListener("visibilitychange", () => {
    if (!document.hidden) tick();
});
