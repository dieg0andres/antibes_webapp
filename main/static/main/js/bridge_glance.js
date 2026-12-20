import {houstonDate} from "./bridge_calendar.js";
import {houstonTime} from "./bridge_clocks.js";
import {arcadeClock, orbitDial} from "./bridge_glance_clocks.js";
import {value as degrees, weatherIcon} from "./bridge_weather.js";

export const glanceViews = [
    "Nightstand", "Paper", "Skyline", "Statement",
    "Bare", "Volt", "Tide", "Orbit", "Cobalt", "Blocks", "Arcade", "Bloom",
];

function balanceLine(reading, today) {
    const {amount, asOf} = reading || {};
    // The frame may still have last month's reading if the display slept or lost its connection.
    const valid = amount && asOf && asOf <= today && asOf.slice(0, 7) === today.slice(0, 7);
    const stale = valid && asOf !== today;
    const label = stale ? "Balance · " + new Date(asOf).toLocaleDateString("en-US", {
        timeZone: "UTC", month: "short", day: "numeric",
    }) : "Balance";
    const money = valid ? `<small>$</small>${amount}<small>K</small>` : "—";
    return `<div class="glance-balance">
        <p class="glance-label${valid && !stale ? " glance-current" : ""}">${label}</p>
        <div class="glance-amount" style="--length:${amount?.length || 1}">${money}</div>
    </div>`;
}

function conditions(weather, today, now) {
    const current = weather?.current;
    const updated = new Date(weather?.updated_at);
    const age = now - updated;
    if (!current || current.date !== today || !Number.isFinite(age) || age >= 120 * 60_000) {
        return `<div class="glance-weather">${weather ? "Weather unavailable" : "Loading weather…"}</div>`;
    }
    const {hour, minute} = houstonTime(updated);
    const stale = weather.stale || age >= 15 * 60_000;
    return `<div class="glance-weather">
        <div class="glance-reading">
            ${weatherIcon(current)}
            <span>${degrees(current.temp)}<small>F</small></span>
        </div>
        <div class="glance-details">
            <p>${current.condition}</p>
            <p class="glance-range">High <b>${degrees(current.high)}</b> <span>Low <b>${degrees(current.low)}</b></span></p>
            ${stale ? `<p class="glance-stale">As of ${hour}:${minute}</p>` : ""}
        </div>
    </div>`;
}

export function renderGlance(screen, index, now, reading, weather) {
    const today = houstonDate(now).toISOString().slice(0, 10);
    const {hour, minute, weekday, month, day, year} = houstonTime(now);
    const view = glanceViews[index];
    const dial = view === "Orbit" ? orbitDial(hour, minute) : "";
    const clock = view === "Arcade" ? arcadeClock(hour, minute) : `${hour}<span>:</span>${minute}`;
    screen.innerHTML = `
        <div class="glance glance-${view.toLowerCase()}">
            <p class="glance-city glance-label">Houston</p>
            <time class="glance-time" datetime="${hour}:${minute}">${dial}${clock}</time>
            <time class="glance-date" datetime="${today}">
                <span>${weekday}</span> <span>${month} ${day}, ${year}</span>
            </time>
            ${balanceLine(reading, today)}
            ${conditions(weather, today, now)}
        </div>`;
}
