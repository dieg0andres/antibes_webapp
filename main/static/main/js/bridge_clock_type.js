// The bedside display and wristwatch share the same seven-segment hardware.
const bars = [
    "M3 1H67L56 12H14Z", "M69 3V56L63 62L57 56V15Z",
    "M63 64L69 70V123L57 111V70Z", "M3 125L14 114H56L67 125Z",
    "M1 70L7 64L13 70V111L1 123Z", "M1 3L13 15V56L7 62L1 56Z",
    "M9 63L15 57H55L61 63L55 69H15Z",
];
const digits = ["012345", "12", "01643", "01236", "5612", "05623", "054326", "012", "0123456", "012356"]
    .map(parts => [...parts].map(i => bars[i]).join(""));
const pair = [0, 82].map(x => `<g transform="translate(${x})">
    <path class="clock-ghost" d="${bars.join("")}"/><path data-digit/></g>`).join("");
const readout = `${pair}<circle cx="174" cy="41" r="7"/><circle cx="174" cy="85" r="7"/>
    <g transform="translate(196)">${pair}</g>`;

function bedside(root) {
    root.innerHTML = `<svg viewBox="0 0 370 148" fill="currentColor">
        <g transform="translate(16 11) skewX(-5)">${readout}</g></svg>`;
    const cells = root.querySelectorAll("[data-digit]");
    return ({hour, minute}, changed) => {
        if (changed) cells.forEach((cell, i) => cell.setAttribute("d", digits[(hour + minute)[i]]));
    };
}

function quartz(root) {
    const week = ["Mo", "Tu", "We", "Th", "Fr", "Sa", "Su"];
    const labels = week.map((name, i) => `<g data-day transform="translate(${i * 41} 0)">
        <rect width="38" height="27" rx="2"/><text x="19" y="20">${name.toUpperCase()}</text>
    </g>`).join("");
    root.innerHTML = `<svg viewBox="0 0 460 206" fill="currentColor" text-anchor="middle">
        <g transform="translate(5 4)" font-size="20">${labels}</g>
        <text class="watch-date" x="455" y="26" text-anchor="end" font-size="27" letter-spacing="2"></text>
        <path d="M5 44H455v3H5Z"/>
        <g transform="translate(6 68)">${readout}</g>
        <text x="412" y="95" font-size="26" letter-spacing="3">24H</text>
        <g transform="translate(370 124) scale(.55)">${pair}</g>
    </svg>`;
    const cells = root.querySelectorAll("[data-digit]");
    const days = root.querySelectorAll("[data-day]");
    const date = root.querySelector(".watch-date");
    return ({hour, minute, second, weekday, month, day}, changed) => {
        if (changed) {
            days.forEach((label, i) => label.classList.toggle("selected", weekday.startsWith(week[i])));
            date.textContent = month.slice(0, 3).toUpperCase() + " " + day.padStart(2, "0");
        }
        const time = hour + minute + second;
        cells.forEach((cell, i) => {
            if (changed || i >= 4) cell.setAttribute("d", digits[time[i]]);
        });
    };
}

function offset(root) {
    root.innerHTML = `<svg viewBox="0 0 710 452" fill="currentColor" font-weight="900">
        <g font-size="252" letter-spacing="2">
            <text x="0" y="217" textLength="316" lengthAdjust="spacingAndGlyphs"></text>
            <text x="379" y="425" textLength="316" lengthAdjust="spacingAndGlyphs" fill="#2333bf"></text>
        </g>
        <circle cx="351" cy="191" r="21"/><circle cx="351" cy="259" r="21"/>
        <g text-anchor="end" font-size="42" letter-spacing="-1">
            <text x="694" y="45"></text><text x="694" y="90"></text>
        </g>
        <path d="M12 412H181M12 375H181M12 338H181" stroke="#2333bf" stroke-width="21"/>
    </svg>`;
    const [hours, minutes, dayName, date] = root.querySelectorAll("text");
    return ({hour, minute, weekday, month, day}, changed) => {
        if (!changed) return;
        hours.textContent = hour;
        minutes.textContent = minute;
        dayName.textContent = weekday.toUpperCase();
        date.textContent = month.slice(0, 3).toUpperCase() + " " + day;
    };
}

// Five columns of pixels per digit. Each number is a five-bit row, top to bottom.
const pixels = [
    [14,17,19,21,25,17,14], [4,12,4,4,4,4,14], [14,17,1,2,4,8,31],
    [30,1,1,14,1,1,30], [2,6,10,18,31,2,2], [31,16,16,30,1,1,30],
    [14,16,16,30,17,17,14], [31,1,2,4,8,8,8], [14,17,17,14,17,17,14],
    [14,17,17,15,1,1,14],
].map(rows => rows.map((row, y) => {
    let path = "";
    for (let x = 0; x < 5; x++) {
        if (row & (16 >> x)) path += `M${x} ${y}h1v1h-1Z`;
    }
    return path;
}).join(""));

function matrix(root) {
    root.innerHTML = `<svg viewBox="0 0 27 11">
        <defs><pattern id="pixel" width="1" height="1" patternUnits="userSpaceOnUse">
            <circle cx=".5" cy=".5" r=".411" fill="currentColor"/>
        </pattern></defs>
        <rect width="27" height="11" fill="url(#pixel)" opacity=".085"/>
        <g fill="url(#pixel)">
            <path d="M13 4h1v1h-1ZM13 6h1v1h-1Z"/>
            ${[1, 7, 15, 21].map(x => `<path data-digit transform="translate(${x} 2)"/>`).join("")}
        </g>
    </svg>`;
    const cells = root.querySelectorAll("[data-digit]");
    return ({hour, minute}, changed) => {
        if (changed) cells.forEach((cell, i) => cell.setAttribute("d", pixels[(hour + minute)[i]]));
    };
}

function express(root) {
    root.innerHTML = `<svg viewBox="0 0 730 363" fill="currentColor" font-weight="600">
        <g transform="translate(5 3)">
            <rect x="4" width="53" height="54" rx="11"/>
            <rect x="10" y="12" width="41" height="21" rx="3" fill="#123880"/>
            <path d="M20 6h21" stroke="#123880" stroke-width="3"/>
            <circle cx="15" cy="43" r="4" fill="#123880"/><circle cx="46" cy="43" r="4" fill="#123880"/>
            <path d="M14 53L1 66H12L24 53M47 53L60 66H49L37 53"/>
        </g>
        <text x="87" y="57" font-size="57" letter-spacing="-2">Houston</text>
        <text x="721" y="53" font-size="33" text-anchor="end"></text>
        <path d="M5 98H725" stroke="currentColor" stroke-width="4"/>
        <text x="0" y="325" font-size="258" textLength="590" lengthAdjust="spacingAndGlyphs"
              fill="#ffdb41" letter-spacing="-8"></text>
        <text x="722" y="325" font-size="99" text-anchor="end"></text>
    </svg>`;
    const [, date, time, seconds] = root.querySelectorAll("text");
    return ({hour, minute, second, weekday, month, day}, changed) => {
        if (changed) {
            date.textContent = `${weekday}, ${month.slice(0, 3)} ${day}`;
            time.textContent = `${hour}:${minute}`;
        }
        seconds.textContent = second;
    };
}

const stencilPaths = [
    "M12 42a30 30 0 1 1 60 0v52a30 30 0 1 1-60 0Z",
    "M9 37L43 12H48V124M11 124H81",
    "M12 43C12 1 72 2 72 41C72 63 12 91 12 124H84",
    "M11 37C18 1 72 5 72 39Q72 67 34 67Q72 67 72 96C72 130 19 136 11 98",
    "M59 136V12H53L12 81V87H84",
    "M80 12H15V63Q72 47 72 94C72 130 18 136 12 98",
    "M69 31C57 0 12 5 12 48V95A30 30 0 1 0 12 94",
    "M2 12H72V17L28 133",
    "M15 39a27 27 0 1 1 54 0a27 27 0 1 1-54 0M12 95a30 29 0 1 1 60 0a30 29 0 1 1-60 0",
    "M15 105C27 136 72 131 72 88V41A30 30 0 1 0 72 42",
];

function stencil(root) {
    root.innerHTML = `<svg viewBox="0 0 454 158">
        <defs>
            <g id="cut-numbers">
                <g stroke="currentColor" fill="none" stroke-width="23">
                    ${[1, 96, 249, 344].map(x => `<path transform="translate(${x} 1)"/>`).join("")}
                </g>
                <path fill="currentColor" d="M200 32h29v29h-29ZM200 81h29v29h-29Z"/>
            </g>
        </defs>
        <use href="#cut-numbers" x="13" y="14" color="#ffe5c3"/>
        <use href="#cut-numbers" color="#251834"/>
        <path d="M0 48h454M0 92h454" stroke="var(--paper)" stroke-width="4"/>
    </svg>`;
    const cells = root.querySelectorAll("defs g g path");
    return ({hour, minute}, changed) => {
        if (changed) cells.forEach((cell, i) => cell.setAttribute("d", stencilPaths[(hour + minute)[i]]));
    };
}

function dusk(root) {
    root.innerHTML = `
        <svg viewBox="0 0 800 480" preserveAspectRatio="none">
            <defs>
                <path id="pine" d="M0 0l-7 20 4-2-8 17 6-3-10 20 12-3v10h6V49l12 3-10-20 6 3-8-17 4 2Z"/>
            </defs>
            <g fill="#ffdfc4">
                <circle cx="105" cy="74" r="1.8"/><circle cx="245" cy="44" r="1.1"/>
                <circle cx="609" cy="63" r="1.4"/><circle cx="688" cy="119" r="1"/>
            </g>
            <path fill="#a65476" d="M0 273L121 299 195 274 262 312 309 293 387 327 489 302 522 311 620 249 800 293V480H0Z"/>
            <path fill="#623969" d="M0 221L64 252 90 249 152 297 173 296 211 318 296 325 420 369 598 329 652 274 701 283 800 203V480H0Z"/>
            <path fill="#342256" d="M0 293L57 278 203 347 238 342 358 384 458 395 549 365 583 370 726 290 800 271V480H0Z"/>
            <path fill="#160f32" d="M0 338Q100 362 209 394T459 440Q655 414 800 332V480H0Z"/>
            <g fill="#160f32">
                ${Array.from({length: 47}, (_, i) => {
                    const x = i * 18;
                    const height = (0.55 + (i * 7 % 11) / 10) * (0.56 + Math.abs(x - 400) / 330);
                    const base = 465 - Math.abs(x - 418) * .272;
                    return `<use href="#pine" transform="translate(${x} ${base - 57 * height}) scale(${height})"/>`;
                }).join("")}
            </g>
        </svg>
        <div></div>`;
    const time = root.querySelector("div");
    return ({hour, minute}, changed) => {
        if (changed) time.textContent = `${hour}:${minute}`;
    };
}

// Read only the illuminated words in order. The hour and minute have separate
// vocabularies so phrases like "eight oh eight" can light both occurrences.
function cipher(root) {
    const rows = [
        "ITxISgTWELVEaxONEq", "TWOozTHREEkFOURibq", "FIVEkcSIXrnSEVENnu",
        "aEIGHTuzNINEfmTENl", "ELEVENaOCLOCKgtpOH", "TENxELEVENupTWELVE",
        "THIRTEENfyFOURTEEN", "aFIFTEENbnSIXTEENs", "SEVENTEENyEIGHTEEN",
        "NINETEENkuTWENTYga", "THIRTYhFORTYkFIFTY", "ONEtTWOwTHREEyFOUR",
        "FIVEuSIXoSEVENprkt", "EIGHTyNINExnAMvzPM",
    ];
    root.innerHTML = `<div>${rows.map(row => `<div>${row.replace(/[A-Z]+/g, "<b>$&</b>")}</div>`).join("")}</div>`;
    const words = [...root.querySelectorAll("b")];
    const [it, is] = words;
    const hours = words.slice(2, 14); // Twelve is first, matching hour % 12.
    const [oclock, oh] = words.slice(14, 16);
    const teens = words.slice(16, 26);
    const tens = words.slice(26, 30);
    const ones = words.slice(30, 39);
    const [am, pm] = words.slice(-2);
    return ({hour, minute}, changed) => {
        if (!changed) return;
        const selected = [it, is, hours[hour % 12], hour < 12 ? am : pm];
        const m = Number(minute);
        if (m === 0) selected.push(oclock);
        else if (m < 10) selected.push(oh, ones[m - 1]);
        else if (m < 20) selected.push(teens[m - 10]);
        else {
            selected.push(tens[Math.floor(m / 10) - 2]);
            if (m % 10) selected.push(ones[m % 10 - 1]);
        }
        words.forEach(word => word.classList.toggle("lit", selected.includes(word)));
    };
}

export const typeFaces = [
    ["Bedside", bedside], ["Quartz", quartz], ["Offset", offset], ["Matrix", matrix],
    ["Express", express], ["Stencil", stencil], ["Dusk", dusk], ["Cipher", cipher],
];
