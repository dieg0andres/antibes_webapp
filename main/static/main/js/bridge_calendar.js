const houston = new Intl.DateTimeFormat("en-US", {
    timeZone: "America/Chicago", year: "numeric", month: "numeric", day: "numeric",
});
const months = Array.from({length: 12}, (_, i) =>
    new Date(2000, i, 1).toLocaleString("en-US", {month: "long"}));
const days = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];

export const calendarViews = ["Month", "Today", "Three months", "Two weeks", "Year in dots"];

export function houstonDate(now) {
    // Do calendar arithmetic on the Houston date, independent of the browser's time zone.
    const [month, day, year] = houston.format(now).split("/").map(Number);
    return new Date(Date.UTC(year, month - 1, day));
}

function monthGrid(today, offset) {
    const start = new Date(Date.UTC(today.getUTCFullYear(), today.getUTCMonth() + offset, 1));
    const month = start.getUTCMonth();
    const year = start.getUTCFullYear();
    const length = new Date(Date.UTC(year, month + 1, 0)).getUTCDate();
    const startDay = start.getUTCDay();
    const weeks = Math.ceil((startDay + length) / 7);
    const dates = Array.from({length}, (_, i) => {
        const active = !offset && today.getUTCDate() === i + 1;
        const pos = i === 0 ? `style="grid-column: ${startDay + 1}"` : "";
        return `<span ${pos}><b ${active ? 'aria-current="date"' : ""}>${i + 1}</b></span>`;
    });
    return `<article>
        <header><h1>${months[month]}</h1><span>${year}</span></header>
        <div class="cal-grid" style="--weeks:${weeks}">
            ${days.map(d => `<small>${d.slice(0, 3)}</small>`).join("")}
            ${dates.join("")}
        </div>
    </article>`;
}

function daily(today) {
    const week = days.map((name, i) => {
        const date = new Date(today);
        date.setUTCDate(today.getUTCDate() + i - today.getUTCDay());
        return `<div ${i === today.getUTCDay() ? 'aria-current="date"' : ""}>
            <small>${name.slice(0, 3)}</small><b>${date.getUTCDate()}</b>
        </div>`;
    });
    return `<div class="cal-today">
        <header>
            <b>${today.getUTCDate()}</b>
            <div><h1>${days[today.getUTCDay()]}</h1>
            <p>${months[today.getUTCMonth()]} ${today.getUTCFullYear()}</p></div>
        </header>
        <div class="cal-week">${week.join("")}</div>
    </div>`;
}

function fortnight(today) {
    const dates = Array.from({length: 14}, (_, i) => {
        const date = new Date(today);
        date.setUTCDate(today.getUTCDate() - today.getUTCDay() + i);
        return date;
    });
    const first = dates[0], last = dates[13];
    const month = d => months[d.getUTCMonth()].slice(0, 3);
    const second = month(last) === month(first) ? "" : month(last) + " ";
    const years = [...new Set([first.getUTCFullYear(), last.getUTCFullYear()])].join("–");
    return `<div class="cal-fortnight">
        <header><h1>${month(first)} ${first.getUTCDate()} – ${second}${last.getUTCDate()}</h1>
            <span>${years}</span></header>
        <div class="cal-pairs">
            ${days.map((name, i) => `<div>
                <small>${name.slice(0, 3)}</small>
                ${[dates[i], dates[i + 7]].map(d => `<b ${+d === +today ? 'aria-current="date"' : ""}>
                    ${d.getUTCDate()}${d.getUTCDate() === 1 ? `<em>${month(d)}</em>` : ""}
                </b>`).join("")}
            </div>`).join("")}
        </div>
    </div>`;
}

function yearInDots(today) {
    const year = today.getUTCFullYear();
    const remaining = (Date.UTC(year, 11, 31) - today) / 86400000;
    const current = today.getUTCMonth();
    const labels = [1, 5, 10, 15, 20, 25, 31].map(d =>
        `<small style="--day:${d + 1};--month:1">${d}</small>`);
    const rows = months.map((name, m) => {
        const length = new Date(Date.UTC(year, m + 1, 0)).getUTCDate();
        const points = Array.from({length}, (_, i) => {
            const state = m < current || (m === current && i + 1 < today.getUTCDate()) ? 'class="past"'
                : m === current && i + 1 === today.getUTCDate() ? 'aria-current="date"' : "";
            return `<i style="--month:${m + 2};--day:${i + 2}" ${state}></i>`;
        });
        return `<b style="--month:${m + 2};--day:1">${name.slice(0, 3)}</b>${points.join("")}`;
    });
    return `<div class="cal-year">
        <header><h1>${year}</h1><span>${months[current]} ${today.getUTCDate()}
            <strong>${remaining} ${remaining === 1 ? "day" : "days"} left</strong></span></header>
        <div class="cal-dots" aria-hidden="true">${labels.join("")}${rows.join("")}</div>
    </div>`;
}

export function renderCalendar(container, index, date) {
    switch (index) {
        case 1: container.innerHTML = daily(date); break;
        case 3: container.innerHTML = fortnight(date); break;
        case 4: container.innerHTML = yearInDots(date); break;
        default: {
            const offsets = index === 0 ? [0] : [0, 1, 2];
            container.innerHTML = `<div class="cal-months ${index === 2 ? "quarter" : ""}">
                ${offsets.map(offset => monthGrid(date, offset)).join("")}
            </div>`;
        }
    }
}
