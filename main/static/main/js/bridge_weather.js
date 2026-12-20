// One set of SVG paints per screen, shared by all the forecast illustrations.
const paints = `
    <svg width="0" height="0" aria-hidden="true" style="position:absolute">
        <defs>
            <radialGradient id="weather-sun" cx="36%" cy="22%" r="80%">
                <stop stop-color="#fff7ad"/><stop offset="1" stop-color="#ffab41"/>
            </radialGradient>
            <linearGradient id="weather-moon" x2=".7" y2="1">
                <stop stop-color="#ffffeb"/><stop offset="1" stop-color="#95b7ff"/>
            </linearGradient>
            <linearGradient id="weather-cloud" x2=".18" y2="1">
                <stop stop-color="#fcfeff"/><stop offset=".55" stop-color="#dceafa"/>
                <stop offset="1" stop-color="#92b1d4"/>
            </linearGradient>
        </defs>
    </svg>`;

const sun = `
    <circle cx="90" cy="72" r="42" fill="url(#weather-sun)"/>
    <path d="M90 6v12m0 108v12M24 72h12m108 0h12M43 25l9 9m76 76l9 9M43 119l9-9m76-76l9-9"
          fill="none" stroke="#ffca63" stroke-width="8" stroke-linecap="round"/>`;
const moon = `
    <path d="M81 14A58 58 0 1 0 148 86A52 52 0 0 1 81 14Z" fill="url(#weather-moon)"/>
    <path d="M120 15q2 18 17 19q-15 2-17 19q-2-17-17-19q15-1 17-19M147 49l3 7 7 3-7 3-3 7-3-7-7-3 7-3Z"
          fill="#e4edff"/>`;
const cloud = '<path d="M44 99C6 99 3 42 42 39C55 -5 118 -3 129 46C173 40 177 99 137 99Z" fill="url(#weather-cloud)"/>';
const drop = '<svg class="weather-drop" aria-hidden="true" viewBox="0 0 16 20"><path fill="currentColor" d="M8 0Q1 9 1 12a7 7 0 0 0 14 0Q15 9 8 0Z"/></svg>';

function illustration({icon, is_day = true}) {
    const sky = is_day ? sun : moon;
    const shapes = {
        clear: sky,
        "partly-cloudy": `<g transform="translate(-5 1) scale(.77)">${sky}</g>
            <g transform="translate(28 43) scale(.87)">${cloud}</g>`,
        cloudy: `<g opacity=".52" transform="translate(44 5) scale(.78)">${cloud}</g>
            <g transform="translate(0 32) scale(.95)">${cloud}</g>`,
        fog: `${cloud}<path d="M31 116h88m-59 18h88" stroke="#b3c4da" stroke-width="8"/>`,
        rain: `${cloud}<path d="M54 114l-7 14m33-14-12 24m38-24-7 14m33-14-12 24"
            stroke="#6cbfff" stroke-width="8"/>`,
        snow: `${cloud}<path d="M56 113v24m-10-18 20 12m0-12-20 12m78-18v24m-10-18 20 12m0-12-20 12"
            stroke="#dcf6ff" stroke-width="5"/><circle cx="90" cy="124" r="5" fill="#dcf6ff"/>`,
        storm: `${cloud}<path d="M91 68h26l-20 31h16l-42 44 12-33H66Z" fill="#ffd065"/>`,
        unknown: '<path d="M65 72h50" stroke="#aab6c2" stroke-width="8"/>',
    };
    return `<svg aria-hidden="true" class="weather-art" viewBox="0 0 180 144" stroke-linecap="round">
        ${shapes[icon] || shapes.unknown}</svg>`;
}

export function weatherIcon(current) {
    return paints + illustration(current);
}

export function value(number, unit = "°") {
    return Number.isFinite(number) ? number + unit : "—";
}

function conditions(now) {
    const metrics = [
        ["Feels like", value(now.feels_like)], ["Wind", value(now.wind, " mph")],
        ["Humidity", value(now.humidity, "%")], ["Precip. today", value(now.precip, "%")],
    ];
    return `
        <div class="weather-now">
            ${illustration(now)}
            <div class="weather-temp">${value(now.temp)}<span>F</span></div>
            <p class="weather-condition">${now.condition}</p>
            <p class="weather-range">High <b>${value(now.high)}</b> &nbsp; Low <b>${value(now.low)}</b></p>
        </div>
        <dl class="weather-metrics">
            ${metrics.map(([label, reading]) => `<div><dt>${label}</dt><dd>${reading}</dd></div>`).join("")}
        </dl>`;
}

function forecastDay(day) {
    // The provider's date is already a Houston calendar date, independent of browser timezone.
    const date = new Date(day.date + "T12:00:00");
    const weekday = date.toLocaleDateString("en-US", {weekday: "long"});
    const monthDay = date.toLocaleDateString("en-US", {month: "short", day: "numeric"});
    return `
        <article class="weather-day">
            <h3>${weekday} <span>${monthDay}</span></h3>
            ${illustration(day)}
            <p class="weather-condition">${day.condition}</p>
            <p class="weather-extremes">
                <b aria-label="High ${value(day.high)}">${value(day.high)}</b>
                <span aria-label="Low ${value(day.low)}">${value(day.low)}</span>
            </p>
            <p class="weather-precip" aria-label="Precipitation ${value(day.precip, "%")}">
                ${drop}${value(day.precip, "%")}
            </p>
        </article>`;
}

export function renderWeather(container, data, index) {
    const days = index === 2 ? data.weekend : data.days;
    const title = ["Now", `Next ${days.length} days`, "Weekend"][index];
    const time = new Date(data.updated_at).toLocaleTimeString("en-US", {
        timeZone: "America/Chicago", hourCycle: "h23", hour: "2-digit", minute: "2-digit",
    });
    container.innerHTML = `
        <div class="weather-view">
            ${paints}
            <h2 class="weather-title">Houston <span>${title}</span></h2>
            ${index === 0 ? conditions(data.current) :
                `<div class="weather-outlook">${days.map(forecastDay).join("")}</div>`}
            ${data.stale ? `<p class="weather-stale">Last updated at ${time}</p>` : ""}
        </div>`;
}
