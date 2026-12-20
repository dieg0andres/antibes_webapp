import {dials} from "./bridge_clock_dials.js";
import {typeFaces} from "./bridge_clock_type.js";

const houston = new Intl.DateTimeFormat("en-US", {
    timeZone: "America/Chicago", hourCycle: "h23",
    hour: "2-digit", minute: "2-digit", second: "2-digit",
    weekday: "long", month: "long", day: "numeric", year: "numeric",
});

function digital(root) {
    root.innerHTML = `
        <div>
            <div class="clock-time"><span></span><i></i><span></span></div>
            <div class="clock-seconds"></div>
            <div class="clock-date"></div>
        </div>`;
    const [hours, minutes] = root.querySelectorAll("span");
    const date = root.querySelector(".clock-date");
    const ticks = root.querySelector(".clock-seconds");
    return ({hour, minute, second, weekday, month, day}, changed) => {
        if (changed) {
            hours.textContent = hour;
            minutes.textContent = minute;
            date.textContent = `${weekday}, ${month} ${day}`;
        }
        ticks.style.setProperty("--elapsed", `${(Number(second) + 1) * 100 / 60}%`);
    };
}

function swiss(root) {
    const ticks = Array.from({length: 60}, (_, i) => {
        const major = i % 5 === 0;
        return `<path transform="rotate(${i * 6})" d="M0 -222v${major ? 25 : 11}" stroke-width="${major ? 9 : 3}"/>`;
    });
    const numbers = Array.from({length: 12}, (_, i) => {
        const angle = i * Math.PI / 6;
        return `<text x="${165 * Math.sin(angle)}" y="${-165 * Math.cos(angle)}">${i || 12}</text>`;
    });
    root.innerHTML = `
        <svg viewBox="-250 -250 500 500" fill="#19212a">
            <circle r="246" fill="#303b46"/>
            <circle r="236" fill="#faf9f4"/>
            <g stroke="#19212a">${ticks.join("")}</g>
            <g font-size="36" font-weight="600" text-anchor="middle" dominant-baseline="central">${numbers.join("")}</g>
            <g class="clock-hands">
                <path d="M-11 33v-163h22V33Z"/>
                <path d="M-7 39v-229H7V39Z"/>
                <g fill="#e63728">
                    <path d="M-2.5 56v-272h5V56Z"/>
                    <circle cy="-181" r="15"/>
                    <circle r="12"/>
                </g>
            </g>
            <circle r="4"/>
        </svg>`;
    const hands = root.querySelector(".clock-hands").children;
    return ({hour, minute, second}) => {
        const mins = Number(minute) + second / 60;
        hands[0].setAttribute("transform", `rotate(${hour % 12 * 30 + mins / 2})`);
        hands[1].setAttribute("transform", `rotate(${mins * 6})`);
        hands[2].setAttribute("transform", `rotate(${second * 6})`);
    };
}

function sunny(root) {
    // A scalloped sun with a cheeky wink and a twelve-hour readout.
    const rays = Array.from({length: 16}, (_, i) =>
        `<ellipse rx="52" ry="73" cy="-161" transform="rotate(${i * 22.5})"/>`
    ).join("");
    root.innerHTML = `
        <svg viewBox="-250 -250 500 500" fill="#28213d" text-anchor="middle" font-weight="900">
            <defs>
                <g id="clock-rays">${rays}<circle r="195"/></g>
                <path id="clock-star" d="M0 -26Q3 -3 22 0Q3 3 0 26Q-3 3 -22 0Q-3 -3 0 -26Z"/>
            </defs>
            <use href="#clock-star" x="-193" y="-185" fill="#ffdc85"/>
            <use href="#clock-star" x="194" y="179" fill="#ffd792"/>
            <use href="#clock-star" transform="translate(217 131) scale(.48)" fill="#fff4c9"/>
            <use href="#clock-rays" y="10" fill="#e88743"/>
            <use href="#clock-rays" fill="#ffcf57"/>
            <g class="clock-eyes">
                <ellipse cx="-62" cy="-96" rx="14" ry="24"/>
                <ellipse cx="62" cy="-96" rx="14" ry="24"/>
                <circle cx="-65" cy="-106" r="5" fill="white"/>
                <circle cx="59" cy="-106" r="5" fill="white"/>
            </g>
            <ellipse cx="-114" cy="-64" rx="23" ry="12" fill="#fb8670"/>
            <ellipse cx="114" cy="-64" rx="23" ry="12" fill="#fb8670"/>
            <text y="47" font-size="116" letter-spacing="-5"></text>
            <path d="M-43 85Q0 132 43 85" stroke="#28213d" stroke-width="12" stroke-linecap="round" fill="none"/>
            <text y="163" font-size="25" letter-spacing="3"></text>
        </svg>`;
    const [time, period] = root.querySelectorAll("text");
    return ({hour, minute}, changed) => {
        if (changed) {
            time.textContent = `${hour % 12 || 12}:${minute}`;
            period.textContent = hour < 12 ? "AM" : "PM";
        }
    };
}

function flip(root) {
    const tile = '<div class="clock-tile"><span><b></b></span><span><b></b></span></div>';
    root.innerHTML = `<div class="clock-pair">${tile}${tile}</div>`.repeat(2);
    const tiles = root.querySelectorAll(".clock-tile");
    return ({hour, minute}, changed) => {
        if (!changed) return;
        tiles.forEach((tile, i) => {
            const digit = (hour + minute)[i];
            const [top, bottom] = tile.querySelectorAll("b");
            if (top.textContent === digit) return;
            if (top.textContent && !matchMedia("(prefers-reduced-motion: reduce)").matches) {
                tile.lastElementChild.animate(
                    [{transform: "rotateX(90deg)"}, {transform: "rotateX(0deg)"}],
                    {duration: 250, easing: "ease-out"},
                );
            }
            top.textContent = bottom.textContent = digit;
        });
    };
}

const names = [
    "twelve", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "quarter", "sixteen", "seventeen",
    "eighteen", "nineteen", "twenty",
];

function words(root) {
    root.innerHTML = "<div><div></div><em></em><small></small></div>";
    const [first, last, period] = root.firstElementChild.children;
    return ({hour, minute}, changed) => {
        if (!changed) return;
        const minutes = Math.min(minute, 60 - minute);
        const count = minutes === 30 ? "half" : names[minutes] || `twenty-${names[minutes - 20]}`;
        const target = names[(Number(hour) + (minute > 30 ? 1 : 0)) % 12];
        first.textContent = minutes ? `${count} ${minute > 30 ? "to" : "past"}` : target;
        last.textContent = minutes ? target : "o’clock";
        period.textContent = hour < 5 || hour >= 21 ? "At night" : hour < 12 ? "In the morning"
            : hour < 18 ? "In the afternoon" : "In the evening";
    };
}

const faces = [
    ["Digital", digital], ["Swiss", swiss], ["Sunny", sunny], ["Flip", flip], ["Words", words],
];
// Alternate illustrated dials with typographic faces when stepping through.
for (let i = 0; i < Math.max(dials.length, typeFaces.length); i++) {
    if (dials[i]) faces.push(dials[i]);
    if (typeFaces[i]) faces.push(typeFaces[i]);
}
export const clockFaces = faces.map(([name]) => name);
const mounted = new WeakMap();

export function houstonTime(now) {
    return Object.fromEntries(houston.formatToParts(now).map(({type, value}) => [type, value]));
}

export function renderClock(container, index, now) {
    let face = mounted.get(container);
    if (!face || face.index !== index || face.root.parentNode !== container) {
        const root = document.createElement("div");
        const [name, build] = faces[index];
        root.className = `clock-face clock-${name.toLowerCase()}`;
        root.setAttribute("role", "img");
        face = {index, root, update: build(root)};
        container.replaceChildren(root);
        mounted.set(container, face);
    }
    const time = houstonTime(now);
    const minute = Math.floor(now.getTime() / 60000);
    const changed = minute !== face.minute;
    if (changed) {
        face.root.setAttribute("aria-label", `Houston time ${time.hour}:${time.minute}`);
        face.minute = minute;
    }
    face.update(time, changed);
}
