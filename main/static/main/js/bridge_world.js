// A single instant drives all four clocks, including the weeks when the US
// and Europe change their clocks on different Sundays.
const cities = [
    ["Houston", "America/Chicago"],
    ["Brussels", "Europe/Brussels"],
    ["Bengaluru", "Asia/Kolkata"],
    ["Singapore", "Asia/Singapore"],
].map(([name, timeZone]) => ({
    name,
    format: new Intl.DateTimeFormat("en-US", {
        timeZone, hourCycle: "h23", hour: "2-digit", minute: "2-digit",
        weekday: "short", day: "2-digit", month: "2-digit", year: "numeric",
    }),
}));
const months = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(" ");
const pad = n => String(n).padStart(2, "0");

function localTime({name, format}, now) {
    const parts = Object.fromEntries(format.formatToParts(now).map(({type, value}) => [type, value]));
    const {year, month, day, weekday, hour, minute} = parts;
    // Compare wall-clock minutes on the same scale, keeping the local date
    // so differences stay correct across midnight, month and year boundaries.
    const local = Date.UTC(year, month - 1, day, hour, minute) / 60000;
    const offset = local - Math.floor(now.getTime() / 60000);
    const zone = (offset < 0 ? "-" : "+") + pad(Math.floor(Math.abs(offset) / 60)) + ":" + pad(Math.abs(offset) % 60);
    return {
        name, offset, weekday, hour: Number(hour), minute: Number(minute),
        night: hour < 6 || hour >= 18,
        date: `${weekday}, ${months[month - 1]} ${Number(day)}`,
        stamp: `${year}-${month}-${day}T${hour}:${minute}${zone}`,
        time: `${hour}:${minute}`,
        twelve: `${hour % 12 || 12}:${minute} <small>${hour < 12 ? "AM" : "PM"}</small>`,
    };
}

// Simplified silhouettes of downtown Houston, the Atomium, Vidhana Soudha
// and Marina Bay. All four share the same baseline, sky and stroke weight.
const landmarks = {
    Houston: `
        <path d="M8 132V92h16v40m-11-33h6m-6 7h6m-6 7h6M24 132V61l20-8v79M29 64v59m5-61v61m5-63v63"/>
        <path d="M44 132V84h8V40l6-6h15v98M58 40h15M58 34v48m5-36v76m5-76v76M44 84h14v48m-9-41h4m-4 7h4m-4 7h4m-4 7h4"/>
        <path d="M73 132V73h8V56l17 13v63M81 73l17 12M81 80l17 12M81 87l17 12M81 94l17 12M81 101l17 12M81 108l17 12M81 115l17 12M81 115V73M98 132V95h12v37m0-24h10v24"/>`,
    Brussels: `
        <path d="M64 31L19 62 28 80 73 49ZM100 74L55 105 64 123 109 92ZM64 31L100 74M19 62L55 105M28 80L64 123M73 49L109 92M64 31V123M19 62L109 92M28 80L100 74M73 49L55 105M28 80l-7 52h6l5-50M109 92l5 40h-6l-3-38M60 132l4-9 4 9"/>
        <g class="world-orbs">
            <circle cx="64" cy="31" r="8"/><circle cx="64" cy="77" r="9"/>
            <circle cx="19" cy="62" r="8"/><circle cx="73" cy="49" r="7"/>
            <circle cx="28" cy="80" r="7"/><circle cx="100" cy="74" r="8"/>
            <circle cx="55" cy="105" r="8"/><circle cx="109" cy="92" r="7"/>
            <circle cx="64" cy="123" r="8"/>
        </g>`,
    Bengaluru: `
        <path d="M43 86v-8h4v-8h34v8h4v8M49 70c0-13 13-12 15-24 2 12 15 11 15 24M55 70q0-7 9-19 9 12 9 19M64 46l-3-5 3-5 3 5Z M47 78h34m-27-8v8m7-8v8m6-8v8m7-8v8"/>
        <path d="M3 132v-27h34M9 105V94h22v11m-20-11c0-9 7-8 9-16 2 8 9 7 9 16M20 78v-5M3 110h34m-28 0v16m6-16v16m10-16v16m6-16v16M3 126h34"/>
        <path d="M125 132v-27H91m6 0V94h22v11M99 94c0-9 7-8 9-16 2 8 9 7 9 16M108 78v-5M91 110h34m-28 0v16m6-16v16m10-16v16m6-16v16M91 126h34"/>
        <path d="M37 124V94h54v30M33 94l31-15 31 15M37 99h54m-48 0v25m6-25v25m6-25v25m6-25v25m6-25v25m6-25v25m6-25v25m6-25v25M34 124h60m-63 4h66"/>`,
    Singapore: `
        <path d="M5 60Q50 52 99 58L91 66H16Q9 66 5 60ZM21 55v-4h14v3m4-1v-4h10v4m18 1v-4h10v5"/>
        ${[18, 43, 68].map(x => `<path transform="translate(${x} 66)" d="M0 66Q7 30 3 0h13q7 31 3 66M7 0q6 31 0 66M11 0q6 31 0 66M16 0l7 66"/>`).join("")}
        <path d="M92 132q13-11 14-23-9-8-13-20h32q-4 12-13 20 1 12 13 23M96 94h26m-23 6h20m-17-11 6 20m8-20-6 20m-1 0v23M5 137h73m8 0h30m-92 5h19m6 0h47"/>`,
};

const crescent = '<path d="M19 2a16 16 0 1 0 12 22A17 17 0 0 1 19 2Z"/>';
function skyline({name, night}) {
    const sky = night ? `
        <g transform="translate(84 8) scale(.85)">${crescent}</g>
        <path d="M24 30v10m-5-5h10m16-21v6m-3-3h6m63 27v6m-3-3h6" fill="none" stroke="currentColor"/>
        <circle cx="13" cy="54" r="1.2"/><circle cx="73" cy="21" r="1.2"/>`
        : '<circle cx="98" cy="28" r="18"/>';
    return `<svg class="world-scene" aria-hidden="true" viewBox="0 0 128 148">
        <g fill="currentColor">${sky}</g>
        <g class="world-lines" fill="none" stroke="currentColor" stroke-width="1.65"
           stroke-linecap="round" stroke-linejoin="round">
            ${landmarks[name]}<path d="M2 132h124"/>
        </g>
    </svg>`;
}

const ticks = Array.from({length: 60}, (_, i) =>
    `<path transform="rotate(${i * 6})" d="M0 -92v${i % 5 ? 4 : 11}" stroke-width="${i % 5 ? 1.4 : 3.8}"/>`
).join("");

function dial({hour, minute}) {
    return `<svg class="world-dial" aria-hidden="true" viewBox="-100 -100 200 200">
        <circle r="98" class="world-face"/>
        <g stroke="currentColor">${ticks}</g>
        <g fill="currentColor" text-anchor="middle" font-size="20" font-weight="600">
            <text y="-55">12</text><text x="64" y="7">3</text>
            <text y="70">6</text><text x="-64" y="7">9</text>
        </g>
        <g stroke="currentColor" stroke-linecap="round">
            <path transform="rotate(${hour % 12 * 30 + minute / 2})" d="M0 8V-47" stroke-width="9"/>
            <path transform="rotate(${minute * 6})" d="M0 10V-73" stroke-width="5"/>
        </g>
        <circle r="6.5" fill="#ee7849"/><circle r="2.5" fill="currentColor"/>
    </svg>`;
}

function digital(city) {
    return `<h2>${city.name}</h2>
        <time datetime="${city.stamp}">${city.time}</time>
        <p>${city.date}</p>${skyline(city)}`;
}

function analog(city) {
    return `<h2>${city.name}</h2>${dial(city)}
        <time datetime="${city.stamp}">${city.twelve}</time>
        <p>${city.date}</p>`;
}

function hours(city, home) {
    const difference = city.offset - home.offset;
    const ahead = difference ? `+${Math.floor(difference / 60)}h${difference % 60 ? ` ${difference % 60}m` : ""}` : "Home";
    return `<h2>${city.name}</h2><span>${ahead}</span><p>${city.weekday}</p>
        <time datetime="${city.stamp}">${city.twelve}</time>`;
}

const views = {Digital: digital, Analog: analog, Hours: hours};
export const worldViews = Object.keys(views);

export function renderWorld(screen, index, now) {
    const view = worldViews[index];
    const minute = Math.floor(now.getTime() / 60000);
    // Reuse the dashboard heartbeat. No seconds or animation on this screen.
    if (screen.firstElementChild?.dataset.rendered === `${view}-${minute}`) return;
    const readings = cities.map(city => localTime(city, now));
    const clocks = readings.map(city => `
        <article class="${city.night ? "world-night" : "world-day"}">
            ${views[view](city, readings[0])}
        </article>`);
    screen.innerHTML = `<div class="world-clocks world-${view.toLowerCase()}" data-rendered="${view}-${minute}">
        ${clocks.join("")}
    </div>`;
}
