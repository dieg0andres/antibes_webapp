// Both faces keep a digital time for screen readers. The two planets track the
// Houston hour (inside) and minute (outside), starting at twelve o'clock.
const markers = Array.from({length: 60}, (_, i) =>
    `<circle transform="rotate(${i * 6})" cy="-184" r="${i % 5 ? 1.6 : 3.6}"/>`
).join("");

export function orbitDial(hour, minute) {
    const hourAngle = (hour % 12) * 30 + minute / 2;
    return `<svg aria-hidden="true" viewBox="-220 -220 440 440">
        <defs>
            <radialGradient id="orbit-peach" cx=".28" cy=".2" r=".85">
                <stop stop-color="#fff3a6"/><stop offset=".56" stop-color="#ff976f"/>
                <stop offset="1" stop-color="#c73e76"/>
            </radialGradient>
            <radialGradient id="orbit-ice" cx=".3" cy=".25" r=".75">
                <stop stop-color="#fff"/><stop offset=".55" stop-color="#80f1ff"/>
                <stop offset="1" stop-color="#5688f9"/>
            </radialGradient>
        </defs>
        <g fill="none" stroke="#b996f7">
            <circle r="184" opacity=".32"/><circle r="133" opacity=".65"/>
            <circle r="209" opacity=".16" stroke-dasharray="3 7"/>
        </g>
        <g fill="#bcb7ed">${markers}</g>
        <g transform="rotate(${hourAngle})">
            <circle cy="-133" r="30" fill="#ff8061" opacity=".09"/>
            <circle cy="-133" r="23" fill="url(#orbit-peach)"/>
        </g>
        <g transform="rotate(${minute * 6})">
            <circle cy="-184" r="20" fill="#51dfee" opacity=".14"/>
            <circle cy="-184" r="13" fill="url(#orbit-ice)"/>
        </g>
    </svg>`;
}

// Seven segments, clockwise from the top, then the middle bar.
const bars = [
    "M5 3H43", "M45 6V43", "M45 49V86", "M43 89H5",
    "M3 86V49", "M3 43V6", "M5 46H43",
];
const digits = ["abcdef", "bc", "abdeg", "abcdg", "bcfg", "acdfg", "acdefg", "abc", "abcdefg", "abcdfg"];

export function arcadeClock(hour, minute) {
    const display = Array.from(hour + minute, (digit, i) => {
        const lit = digits[digit];
        const segments = bars.map((path, j) => `<path d="${path}" opacity="${lit.includes("abcdefg"[j]) ? 1 : .08}"/>`);
        return `<g transform="translate(${[0, 62, 150, 212][i]} 0)">${segments.join("")}</g>`;
    });
    return `<span>${hour}:${minute}</span>
        <svg aria-hidden="true" viewBox="-4 -4 268 100">
            <g stroke="currentColor" stroke-width="7">${display.join("")}</g>
            <path fill="currentColor" d="M125 24h10v10h-10zM125 58h10v10h-10z"/>
        </svg>`;
}
