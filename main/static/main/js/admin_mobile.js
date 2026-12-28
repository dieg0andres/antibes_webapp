// Start the scrollable breadcrumb at the current page. Keep ancestor links
// available by swiping or tabbing back without scrolling the form itself.
window.addEventListener("load", () => {
    const trail = document.querySelector("#header-inner h1");
    if (!trail?.lastElementChild || getComputedStyle(trail).overflowX !== "auto") return;
    const title = trail.lastElementChild.getBoundingClientRect();
    const area = trail.getBoundingClientRect();
    if (title.right > area.right) {
        trail.scrollLeft += Math.min(title.left - area.left, title.right - area.right);
    }
}, {once: true});
