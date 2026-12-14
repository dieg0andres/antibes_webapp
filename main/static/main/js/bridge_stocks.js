const whole = new Intl.NumberFormat("en-US", {maximumFractionDigits: 0, signDisplay: "exceptZero"});
const small = new Intl.NumberFormat("en-US", {maximumFractionDigits: 1, signDisplay: "exceptZero"});

function change(value) {
    const percent = (Math.abs(value) < 1 ? small : whole).format(value);
    const direction = percent === "0" ? "" : value > 0 ? "gain" : "loss";
    return `<dd class="${direction}">${percent}%</dd>`;
}

function metrics(returns, fields) {
    return fields.filter(([key]) => Number.isFinite(returns[key])).map(([key, label]) =>
        `<div><dt>${label}</dt>${change(returns[key])}</div>`).join("");
}

function sparkline(prices, fullYear) {
    if (prices.length < 2) return "";
    const min = Math.min(...prices);
    const max = Math.max(...prices);
    const y = p => max === min ? 30 : 57 - (p - min) / (max - min) * 54;
    const points = prices.map((p, i) =>
        `${(i * 240 / (prices.length - 1)).toFixed(1)},${y(p).toFixed(1)}`).join(" ");
    const direction = prices.at(-1) >= prices[0] ? "gain" : "loss";
    return `<figure class="${direction}">
        <svg viewBox="0 0 240 60" preserveAspectRatio="none" aria-hidden="true">
            <defs>
                <linearGradient id="tint" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0" stop-color="currentColor" stop-opacity=".28"/>
                    <stop offset="1" stop-color="currentColor" stop-opacity="0"/>
                </linearGradient>
            </defs>
            <polygon points="0,60 ${points} 240,60" fill="url(#tint)"/>
            <polyline points="${points}" stroke="currentColor" fill="none" stroke-width="2" stroke-linejoin="round"/>
        </svg>
        <figcaption>${fullYear ? "1 year" : "Since listing"}</figcaption>
    </figure>`;
}

export function renderStock(container, stock, index, watchlist) {
    const {returns: r, as_of, adjusted, close, currency} = stock;
    const date = new Date(as_of + "T00:00:00Z");
    const lastYear = date.getUTCFullYear() - 1;
    const asOf = date.toLocaleDateString("en-US", {
        month: "short", day: "numeric", year: "numeric", timeZone: "UTC",
    });
    const near = metrics(r, [
        ["day", "Last session"], ["five_days", "5 sessions"], ["twenty_sessions", "20 sessions"],
        ["ytd", "YTD"], ["annual", String(lastYear)],
    ]);
    const annual = metrics(r, [1, 3, 5, 10].map(y => [`cagr_${y}`, `${y} yr`]));
    const total = metrics(r, [["total_5", "5 yr"], ["total_10", "10 yr"]]);
    const status = stock.stale || watchlist.stale ? "Cached" : "";
    container.innerHTML = `<article class="stock">
        <header>
            <div class="stock-id"><h1></h1><p></p></div>
            ${sparkline(stock.series, "cagr_1" in r)}
            <div class="stock-close"><b></b><p>${asOf} close</p></div>
        </header>
        ${near ? `<dl class="recent">${near}</dl>` : ""}
        ${annual ? `<div class="long-term">
            <section>
                <h2>Annualized return</h2>
                <dl>${annual}</dl>
            </section>
            ${total ? `<section>
                <h2>${adjusted ? "Total return" : "Price change"}</h2>
                <dl>${total}</dl>
            </section>` : ""}
        </div>` : ""}
        <footer><span>${status}</span>
            <span>${index + 1} / ${watchlist.symbols.length}</span></footer>
    </article>`;
    // Provider names and symbols are text, never markup.
    container.querySelector("h1").textContent = stock.symbol;
    container.querySelector(".stock-id p").textContent = stock.name === stock.symbol ? "" : stock.name;
    const price = close.toLocaleString("en-US", {maximumFractionDigits: 0});
    container.querySelector(".stock-close b").textContent =
        currency === "USD" ? "$" + price : `${price} ${currency}`.trim();
    // Keep unusually large changes and long tickers inside their own columns.
    for (const el of container.querySelectorAll("h1, .stock-close b, dd")) {
        if (el.scrollWidth > el.clientWidth) {
            const font = parseFloat(getComputedStyle(el).fontSize);
            el.style.fontSize = `${font * el.clientWidth / el.scrollWidth * .98}px`;
        }
    }
}
