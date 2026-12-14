// All faces share the caller's Houston clock and only move existing SVG elements.
function around(count, draw) {
    return Array.from({length: count}, (_, i) => draw(360 * i / count, i)).join("");
}

function scale(count, radius, length, width) {
    const step = 2 * Math.PI * radius / count;
    return `<circle r="${radius}" fill="none" stroke="currentColor" stroke-width="${length}"
        stroke-dasharray="${width} ${step - width}" stroke-dashoffset="${width / 2}"/>`;
}

function labels(values, radius) {
    return around(values.length, (angle, i) => {
        const rad = angle * Math.PI / 180;
        return `<text x="${radius * Math.sin(rad)}" y="${-radius * Math.cos(rad)}">${values[i]}</text>`;
    });
}

function mount(root, contents) {
    root.innerHTML = `<svg viewBox="-250 -250 500 500" fill="currentColor"
        text-anchor="middle" dominant-baseline="central">${contents}</svg>`;
    const hours = root.querySelector("[data-hour]");
    const minutes = root.querySelector("[data-minute]");
    const seconds = root.querySelector("[data-second]");
    const dayHand = root.querySelector("[data-day]");
    const digital = root.querySelector("[data-time]");
    return ({hour, minute, second}, changed) => {
        const mins = Number(minute) + second / 60;
        const hrs = Number(hour) + mins / 60;
        hours?.setAttribute("transform", `rotate(${hrs * 30})`);
        minutes?.setAttribute("transform", `rotate(${mins * 6})`);
        seconds?.setAttribute("transform", `rotate(${second * 6})`);
        dayHand?.setAttribute("transform", `rotate(${hrs * 15 + 180})`);
        if (changed && digital) digital.textContent = `${hour}:${minute}`;
    };
}

function regent(root) {
    return mount(root, `
        <defs>
            <linearGradient id="regent-gilt" x2=".85" y2=".5">
                <stop stop-color="#815329"/><stop offset=".28" stop-color="#ffedb2"/>
                <stop offset=".56" stop-color="#be8850"/><stop offset=".9" stop-color="#ffdf97"/>
                <stop offset="1" stop-color="#996535"/>
            </linearGradient>
            <radialGradient id="regent-enamel">
                <stop stop-color="#206057"/><stop offset="1" stop-color="#062324"/>
            </radialGradient>
        </defs>
        <circle r="244" fill="url(#regent-gilt)"/>
        <circle r="234" fill="url(#regent-enamel)" stroke="#422d1b" stroke-width="4"/>
        <g opacity=".08">${scale(120, 134, 156, 1.5)}</g>
        <circle r="227" fill="none" stroke="#ac875a" stroke-width="2"/>
        ${scale(60, 218, 9, 2)}
        <g font-family="Georgia,serif" font-size="43">
            ${labels(["XII", "III", "VI", "IX"], 176)}
        </g>
        ${around(12, (a, i) => i % 3 ? `<path transform="rotate(${a})"
            d="M0 -203 8 -191 0 -158 -8 -191Z" fill="url(#regent-gilt)"/>` : "")}
        <path d="M0 -114 5 -99 17 -94 5 -89 0 -74 -5 -89 -17 -94 -5 -99Z"/>
        <g data-hour>
            <path d="M0 -129 15 -26 0 14 -15 -26Z"/>
            <path d="M0 -129 15 -26 0 14Z" fill="#b88952"/>
        </g>
        <g data-minute>
            <path d="M0 -199 9 -28 0 22 -9 -28Z" fill="#fff2c3"/>
            <path d="M0 -199 9 -28 0 22Z" fill="#cb9c61"/>
        </g>
        <g data-second stroke="#ffda93" stroke-width="2">
            <path d="M0 -217V41"/><circle cy="50" r="9" fill="none"/>
        </g>
        <circle r="11" fill="url(#regent-gilt)"/><circle r="5" fill="#08201f"/>`);
}

function orbit(root) {
    return mount(root, `
        <defs>
            <radialGradient id="orbit-blue" cx=".28" cy=".2" r=".8">
                <stop stop-color="#c7fcff"/><stop offset=".64" stop-color="#5bbef7"/>
                <stop offset="1" stop-color="#3860c1"/>
            </radialGradient>
            <path id="orbit-star" d="M0 -9Q1 -1 8 0Q1 1 0 9Q-1 1 -8 0Q-1 -1 0 -9Z"/>
        </defs>
        <g fill="#afbcff">
            <use href="#orbit-star" x="182" y="-188"/><use href="#orbit-star" x="-199" y="174"/>
            <use href="#orbit-star" x="-150" y="-213"/><use href="#orbit-star" x="210" y="130"/>
            <circle cx="-225" cy="-122" r="2"/><circle cx="131" cy="218" r="3"/>
            <circle cx="209" cy="-176" r="2"/><circle cx="-155" cy="216" r="3"/>
        </g>
        <g fill="none" stroke="#4a487c" stroke-width="1.6">
            <circle r="158"/><circle r="197"/><circle r="232"/>
        </g>
        <g color="#9699db">${scale(12, 139, 5, 5)}</g>
        <g data-hour>
            <g transform="translate(0 -158) rotate(-28)">
                <ellipse rx="39" ry="11" fill="none" stroke="#ef9673" stroke-width="5"/>
                <circle r="24" fill="#ffba75"/>
                <path d="M-20 -13Q0 -7 20 -13" stroke="#ffdd94" stroke-width="5" fill="none"/>
                <path d="M-39 0A39 11 0 0 0 39 0" fill="none" stroke="#f89176" stroke-width="5"/>
            </g>
        </g>
        <circle data-minute cy="-197" r="15" fill="url(#orbit-blue)"/>
        <g data-second>
            <circle cy="-232" r="15" fill="#f6efef" opacity=".12"/>
            <circle cy="-232" r="7"/>
        </g>
        <text data-time font-size="84" letter-spacing="-3" font-weight="500"></text>`);
}

function panda(root) {
    const update = mount(root, `
        <defs>
            <g id="panda-ear"><circle r="61"/><circle r="36" fill="#514354"/></g>
            <g id="panda-paw"><ellipse rx="35" ry="42"/>
                <path d="M-15 10v10M0 13v11M15 10v10" stroke="#766576" stroke-width="5" stroke-linecap="round"/>
            </g>
        </defs>
        <use href="#panda-ear" x="-133" y="-153"/><use href="#panda-ear" x="133" y="-153"/>
        <path d="M-187 -23C-187 -134 -95 -183 0 -183S187 -134 187 -23
            Q187 100 0 100T-187 -23Z" fill="#fffcf0" stroke="currentColor" stroke-width="9"/>
        <path d="M0 -180Q-3 -235 69 -237Q58 -184 0 -180Z" fill="#32805f"/>
        <path d="M0 -180Q-11 -221 -60 -216Q-43 -176 0 -180Z" fill="#66ad6a"/>
        <ellipse rx="42" ry="55" transform="translate(-79 -59) rotate(33)"/>
        <ellipse rx="42" ry="55" transform="translate(79 -59) rotate(-33)"/>
        <g fill="white"><circle cx="-70" cy="-63" r="19"/><circle cx="70" cy="-63" r="19"/></g>
        <g class="panda-gaze">
            <circle cx="-70" cy="-63" r="13"/><circle cx="70" cy="-63" r="13"/>
            <circle cx="-74" cy="-68" r="4" fill="white"/><circle cx="66" cy="-68" r="4" fill="white"/>
        </g>
        <g fill="#ff9b96"><ellipse cx="-124" cy="5" rx="21" ry="12"/><ellipse cx="124" cy="5" rx="21" ry="12"/></g>
        <path d="M-18 -20Q0 -30 18 -20Q16 -8 0 -4Q-16 -8 -18 -20"/>
        <path d="M0 -5V4M-25 6Q-14 19 0 4Q14 19 25 6" fill="none" stroke="currentColor" stroke-width="6" stroke-linecap="round"/>
        <ellipse cx="-110" cy="199" rx="57" ry="39"/><ellipse cx="110" cy="199" rx="57" ry="39"/>
        <rect x="-190" y="43" width="380" height="160" rx="42" fill="#15564d" stroke="currentColor" stroke-width="8"/>
        <use href="#panda-paw" x="-182" y="82"/><use href="#panda-paw" x="182" y="82"/>
        <text data-time y="122" font-size="96" font-weight="800" fill="#fffbee" letter-spacing="-3"></text>`);
    const eyes = root.querySelector(".panda-gaze");
    return (time, changed) => {
        update(time, changed);
        eyes.setAttribute("transform", `translate(${5 * Math.sin(time.second * Math.PI / 15)} 0)`);
    };
}

function bauhaus(root) {
    return mount(root, `
        ${around(12, (angle, i) => i % 3
            ? `<path d="M-6 -227H6V-194H-6Z" transform="rotate(${angle})"/>` : "")}
        <circle cy="-205" r="37" fill="#df3223"/>
        <path d="M171 -35H241V35H171Z" fill="#224dba"/>
        <path d="M0 165 45 239H-45Z" fill="#f4b61f"/>
        <path d="M-223 -45A45 45 0 0 1 -223 45Z"/>
        <path data-hour d="M-15 20V-113H15V20Z"/>
        <path data-minute d="M-6 30V-163H6V30Z"/>
        <g data-second fill="#df3223">
            <path d="M-2 44V-155H2V44Z"/>
            <circle cy="50" r="11"/>
        </g>
        <circle r="18"/><circle r="8" fill="#f6f0dd"/>`);
}

function meridian(root) {
    // A full day takes one turn, with noon at the top and midnight at the bottom.
    return mount(root, `
        <defs>
            <clipPath id="meridian-window"><circle r="158"/></clipPath>
            <linearGradient id="meridian-sky" x2="0" y2="1">
                <stop stop-color="#6a80ad"/><stop offset=".6" stop-color="#f2a37e"/>
                <stop offset="1" stop-color="#ffd389"/>
            </linearGradient>
            <linearGradient id="meridian-night" x2="0" y2="1">
                <stop stop-color="#343458"/><stop offset="1" stop-color="#191830"/>
            </linearGradient>
        </defs>
        <circle r="225" fill="none" stroke="#6b6780" stroke-width="2"/>
        <g color="#817891">${scale(24, 210, 8, 3)}</g>
        <g font-size="23" font-weight="500">
            ${labels(["12", "15", "18", "21", "00", "03", "06", "09"], 185)}
        </g>
        <g clip-path="url(#meridian-window)">
            <path d="M-160 -160H160V0H-160Z" fill="url(#meridian-sky)"/>
            <circle cy="-39" r="34" fill="#fff3b7"/>
            <path d="M-160 -48 -126 -63 -100 -51 -56 -82 -8 -37 30 -54 54 -38 106 -75 160 -39V0H-160Z" fill="#b66970"/>
            <path d="M-160 -50 -115 -31 -88 -40 -30 -12 10 -32 39 -21 93 -47 128 -36 160 -58V0H-160Z" fill="#704767"/>
            <path d="M-160 -25 -87 -16 -44 -23 20 -4 54 -15 95 -10 160 -34V160H-160Z" fill="url(#meridian-night)"/>
            <path d="M-10 97A17 17 0 1 0 12 119A20 20 0 0 1 -10 97Z" fill="#ffd694"/>
            <circle cx="-62" cy="100" r="2"/><circle cx="49" cy="116" r="3"/>
            <circle cx="-90" cy="78" r="2"/><circle cx="78" cy="92" r="2"/>
        </g>
        <g data-day fill="#ffd28a">
            <circle cy="-225" r="23" opacity=".19"/><circle cy="-225" r="12"/>
        </g>
        <text data-time y="39" font-size="79" letter-spacing="-3" font-weight="500"></text>`);
}

function mono(root) {
    return mount(root, `
        <g color="#93928f">${scale(300, 237, 9, 1.1)}</g>
        ${scale(60, 233, 17, 2)}
        ${scale(12, 227, 30, 5)}
        <g font-size="23" font-weight="550">
            ${labels(["60", "05", "10", "15", "20", "25", "30", "35", "40", "45", "50", "55"], 184)}
        </g>
        <g data-minute><path d="M-4 -120 0 -166 4 -120Z"/><path d="M0 -194V-244" stroke="currentColor" stroke-width="3"/></g>
        <g data-second><circle cy="-145" r="7" fill="#fff" stroke="currentColor" stroke-width="4"/></g>
        <text data-time font-size="82" font-weight="650" letter-spacing="-4"></text>`);
}

function marine(root) {
    const waves = around(7, (_, i) => {
        const x = (i % 2) * 40;
        return `<path d="M${x - 110} ${167 + 20 * i}${"q20 12 40 0t40 0".repeat(12)}" />`;
    });
    root.innerHTML = `
        <div></div>
        <svg viewBox="0 0 720 280" stroke="#163b53" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round" fill="none">
            <circle cx="275" cy="117" r="56" fill="#ffad7c" stroke="none"/>
            <path d="M-3000 148H3700V3000H-3000" fill="#83cdd0"/>
            <g stroke="#edf7e7" stroke-width="2" opacity=".75">${waves}</g>
            <path d="M94 56Q103 48 112 59Q116 47 129 49 M137 85Q148 79 155 89Q159 79 172 80
                M355 29Q367 23 375 33Q380 18 394 21 M326 50Q334 44 344 54Q349 45 358 45"/>
            <path d="M491 146Q510 124 547 130Q571 116 607 136Q628 134 646 153L491 154Z" fill="#65888b"/>
            <path d="M534 134 545 47H571L582 134Z" fill="#fff9ed"/>
            <path d="M543 64H573L576 85H540Z M538 102H578L581 121H535Z" fill="#e8583e" stroke="none"/>
            <path d="M546 42V25H570V42Z" fill="#ffdb7c"/>
            <path d="M540 25 558 10 576 25Z" fill="#e8583e"/>
            <path d="M537 43H579L574 50H542Z M558 10V3 M558 55V59 M558 91V96" fill="#163b53"/>
            <path d="M466 158 484 143 506 146 534 131 576 138 606 154 624 159Z" fill="#245567"/>
            <g class="marine-boat">
                <path d="M201 159H346L323 181H225Z" fill="#e66548"/>
                <path d="M261 158V47 M255 63 212 150H255Z" fill="#fdf5df"/>
                <path d="M269 54Q319 102 325 150H269Z" fill="#fff9e9"/>
                <path d="M261 48V30L299 38Z" fill="#e66548"/>
            </g>
            <path d="M180 182q26 -7 48 0t48 0t48 0t48 0 M395 215q26 -7 48 0t48 0t48 0
                M62 210q26 -7 48 0t48 0 M558 187q26 -7 48 0t48 0" stroke="#2f8699"/>
        </svg>`;
    const time = root.querySelector("div");
    const boat = root.querySelector(".marine-boat");
    return ({hour, minute, second}, changed) => {
        if (changed) time.textContent = `${hour}:${minute}`;
        boat.setAttribute("transform", `rotate(${2.5 * Math.sin(second * Math.PI / 5)} 270 180)`);
    };
}

function iris(root) {
    const petals = around(16, angle => `<use href="#iris-petal" transform="rotate(${angle})"/>`);
    return mount(root, `
        <defs>
            <linearGradient id="iris-vein" x2=".76" y2="1">
                <stop stop-color="#ffb575"/><stop offset=".36" stop-color="#ef538f"/>
                <stop offset="1" stop-color="#7324a8"/>
            </linearGradient>
            <g id="iris-petal">
                <path d="M0 -246Q85 -195 0 -120Q-85 -195 0 -246Z" fill="url(#iris-vein)"/>
                <path d="M0 -246Q85 -195 0 -120Z" fill="#60107a" opacity=".26"/>
            </g>
        </defs>
        <g>${petals}</g>
        <g data-minute><g transform="scale(.8)" opacity=".82">${petals}</g></g>
        <circle r="133" fill="#251235"/>
        <g color="#d580ad">${scale(60, 120, 5, 2.5)}</g>
        <circle data-second cy="-120" r="6"/>
        <text data-time font-size="76" font-weight="550" letter-spacing="-3"></text>`);
}

export const dials = [
    ["Regent", regent], ["Orbit", orbit], ["Panda", panda], ["Bauhaus", bauhaus],
    ["Meridian", meridian], ["Mono", mono], ["Marine", marine], ["Iris", iris],
];
