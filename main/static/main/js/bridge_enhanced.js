import {clockFaces, renderClock} from "./bridge_clocks.js";
import {worldViews, renderWorld} from "./bridge_world.js";
import {calendarViews, houstonDate, renderCalendar} from "./bridge_calendar.js";
import {renderWeather} from "./bridge_weather.js";
import {glanceViews, renderGlance} from "./bridge_glance.js";
import {renderStock} from "./bridge_stocks.js";
import {setupReceiver} from "./bridge_remote.js";
import {album, createRotation, photoInterval, saveShuffle, skipPhoto, stepPhoto} from "./bridge_slideshow.js";

const screen = document.querySelector("#screen");
const balance = document.querySelector("#balance");
const nav = document.querySelector("nav");
const status = document.querySelector("#announcement");
const pairing = document.querySelector("#pairing");
const urls = screen.dataset;
const features = ["bridge", "photos", "clock", "world", "calendar", "weather", "stocks", "glance"];
const resumeKey = "bridge:midnight";
const resume = takeSelections();
const positions = Object.fromEntries(features.map(name => [name, 0]));
positions.clock = Math.max(0, clockFaces.indexOf(resume.clock));
positions.world = Math.max(0, worldViews.indexOf(resume.world));
positions.calendar = Math.max(0, calendarViews.indexOf(resume.calendar));
positions.glance = Math.max(0, glanceViews.indexOf(resume.glance));
positions.weather = resume.weather ?? 0;
const minute = 60_000;
const stockInterval = 3 * minute;
const quotes = new Map();
const openedDay = +houstonDate(new Date());
let nextReloadAttempt = 0;
let nextBalanceRetry = Date.now() + minute;
let active, watchlist, weather, rotation, calendarDay, glanceMinute;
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

    // The URL fragment keeps the active feature. The photo shuffle persists
    // independently, including across browser restarts.
    try {
        sessionStorage.setItem(resumeKey, JSON.stringify({
            clock: clockFaces[positions.clock], world: worldViews[positions.world],
            calendar: calendarViews[positions.calendar],
            glance: glanceViews[positions.glance],
            weather: positions.weather,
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
        case "glance": return glanceViews;
        case "photos": return rotation ? album(rotation) : [];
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
    const feature = {world: "World clocks", glance: "At a Glance"}[active] || active;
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
            nextSlide = Date.now() + stockInterval;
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

async function scanPhotos() {
    nextPhotoScan = Infinity;
    try {
        const data = await read(urls.photos);
        rotation = createRotation(data, rotation);
        nextPhotoScan = data.refresh_at * 1000;
        positions.photos = 0;
        if (active === "photos") draw();
    } catch {
        if (active === "photos" && !rotation) message("Photos unavailable", "Retrying automatically.");
        nextPhotoScan = Date.now() + minute;
    }
}

async function showPhoto(version, direction) {
    if (!rotation) return message("Loading photos…");
    if (!album(rotation).length) return message("No photos yet", "Add photos to the bridge_photos folder.");
    let available = rotation;
    // Decode off-screen so a slow image never blanks a good frame.
    while (available.order.length || available.priority.size) {
        const candidate = stepPhoto(available, direction, Date.now());
        const url = candidate.current;
        const img = new Image();
        img.src = url;
        try {
            await img.decode();
        } catch {
            if (version !== revision) return;
            available = skipPhoto(available, url);
            continue;
        }
        if (version !== revision) return;
        rotation = candidate;
        saveShuffle(rotation);
        const photos = album(rotation);
        positions.photos = photos.indexOf(url);
        img.alt = `Photo ${positions.photos + 1} of ${photos.length}`;
        const {years, place} = rotation.priority.get(url) || {};
        if (years) {
            const frame = document.createElement("figure");
            if (img.naturalWidth >= img.naturalHeight) frame.className = "photo-wide";
            frame.style.setProperty("--ratio", img.naturalWidth / img.naturalHeight);
            const caption = document.createElement("figcaption");
            caption.className = "photo-memory";
            caption.textContent = `${years} ${years === 1 ? "year" : "years"} ago today`;
            if (place) {
                const label = document.createElement("span");
                label.textContent = place;
                caption.append(label);
            }
            frame.append(img, caption);
            screen.replaceChildren(frame);
        } else screen.replaceChildren(img);
        announce();
        return;
    }
    message("No readable photos", "Use JPG, PNG, WebP or GIF files up to 50 megapixels.");
}

function usesWeather() {
    return active === "weather" || active === "glance";
}

async function refreshWeather() {
    nextForecast = Infinity;
    try {
        weather = await read(urls.weather);
    } catch {
        weather = weather?.current ? {...weather, stale: true} : {current: null};
    }
    // A second display can receive a cached reading near the end of its 15 minutes.
    const remaining = Date.parse(weather.updated_at) + 15 * minute - Date.now();
    nextForecast = Date.now() + (weather.current && !weather.stale && remaining > 0
        ? Math.min(remaining, 15 * minute) : 2 * minute);
    if (usesWeather()) draw();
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

function drawGlance(now) {
    // The same-origin balance frame owns the spreadsheet refresh and rounding.
    const reading = balance.contentDocument?.querySelector("[data-amount]")?.dataset;
    if (!reading && now >= nextBalanceRetry) {
        // An initial HTTP failure leaves the frame without its own retry timer.
        nextBalanceRetry = now.getTime() + minute;
        balance.src = balance.src;
    }
    renderGlance(screen, positions.glance, now, reading, weather);
    glanceMinute = Math.floor(now.getTime() / minute);
}

function draw(direction = 0) {
    revision++;
    const count = choices().length;
    if (count && positions[active] >= count) positions[active] = 0;
    const index = positions[active];
    announce(active === "stocks");
    nextSlide = Date.now() + (active === "photos" ? photoInterval : stockInterval);
    switch (active) {
        case "photos":
            showPhoto(revision, direction);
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
        case "glance":
            drawGlance(new Date());
            break;
        case "weather":
            if (weather?.current) renderWeather(screen, weather, index);
            else if (!weather) message("Loading Houston weather…");
            else message("Weather unavailable", "Retrying automatically.");
            break;
        case "stocks":
            showStock(revision, direction || 1);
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
    if (usesWeather()) checkWeather(new Date());
    draw();
    showHints();
}

function selectFromHash() {
    const [name, layout] = location.hash.slice(1).split("/");
    if (name === "glance" && layout) {
        positions.glance = Math.max(0, glanceViews.findIndex(view => view.toLowerCase() === layout));
    }
    select(name);
}

function move(key) {
    const direction = key === "left" || key === "up" ? -1 : 1;
    if (key === "left" || key === "right") {
        const n = (features.indexOf(active) + direction + features.length) % features.length;
        select(features[n]);
    } else {
        const count = choices().length;
        if (count < 2) return;
        if (active !== "photos") positions[active] = (positions[active] + direction + count) % count;
        if (active === "clock") screen.replaceChildren();
        draw(direction);
        showHints();
        if (active !== "glance") return;
    }
    const layout = active === "glance" ? "/" + glanceViews[positions.glance].toLowerCase() : "";
    const hash = active === "bridge" ? "" : "#" + active + layout;
    history.replaceState(null, "", location.pathname + hash);
}

const updatePairing = setupReceiver(move);
// A short center tap reveals the faded arrows without changing the feature.
document.querySelector("#remote-hold").addEventListener("click", () => {
    if (!pairing.open) showHints();
});
nav.addEventListener("click", event => {
    if (event.target.matches("button")) move(event.target.id);
});
document.addEventListener("keydown", event => {
    if (pairing.open || event.altKey || event.ctrlKey || event.metaKey || !event.key.startsWith("Arrow")) return;
    event.preventDefault();
    if (!event.repeat) move(event.key.slice(5).toLowerCase());
});
function balanceChanged() {
    if (active === "glance") drawGlance(new Date());
}
balance.addEventListener("load", balanceChanged);
balance.addEventListener("balancechange", balanceChanged);
window.addEventListener("hashchange", selectFromHash);
window.addEventListener("resize", () => {
    if (active === "stocks" && screen.querySelector(".stock")) draw();
});

// A single heartbeat drives the visible face. Compare wall times to catch up after sleep.
function tick() {
    const now = new Date();
    if (pairing.open) updatePairing();
    if (active === "clock") renderClock(screen, positions.clock, now);
    if (active === "world") renderWorld(screen, positions.world, now);
    if (active === "glance" && glanceMinute !== Math.floor(now.getTime() / minute)) drawGlance(now);
    const today = +houstonDate(now);
    if (rotation?.priority.size && now >= nextPhotoScan) {
        // Even if the network is down at midnight, yesterday's label expires.
        if (active === "photos") revision++;
        rotation = createRotation({photos: album(rotation)}, rotation);
        screen.querySelector(".photo-memory")?.remove();
    }
    if (today > openedDay && now >= nextReloadAttempt) reloadDashboard();
    if (nextReloadAttempt === Infinity) return;
    if (active === "calendar" && +calendarDay !== today) draw();
    // The server supplies Houston midnight timestamps even on 23/25-hour days.
    if (now >= nextPhotoScan) scanPhotos();
    if (now >= nextWatchlist) refreshWatchlist();
    if (usesWeather()) checkWeather(now);
    if ((active === "photos" || active === "stocks") && now >= nextSlide) {
        if (active === "stocks" && choices().length > 1) {
            positions.stocks = (positions.stocks + 1) % choices().length;
        }
        draw(1);
    }
}
selectFromHash();
tick();
setInterval(tick, 1000);
document.addEventListener("visibilitychange", () => {
    if (!document.hidden) tick();
});
