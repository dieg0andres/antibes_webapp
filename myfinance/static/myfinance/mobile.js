// On iOS, opening the keyboard can shrink and pan only the visual viewport.
// Constrain open sheets to that area while leaving pinch zoom alone.
(() => {
  const viewport = window.visualViewport;
  if (!viewport) return;
  const touch = matchMedia("(max-width:845px), (pointer:coarse)");
  function showMatches() {
    const first = document.querySelector("#suggestions:not([hidden]) [role=option]");
    first?.scrollIntoView({block:"nearest"});
  }
  function fit(event) {
    const style = document.documentElement.style;
    if (touch.matches && viewport.scale === 1 && viewport.height < innerHeight) {
      style.setProperty("--visible-height", viewport.height + "px");
      style.setProperty("--visible-top", viewport.offsetTop + "px");
      if (event?.type === "resize") {
        document.querySelector("dialog[open] :is(input, select, textarea):focus")?.scrollIntoView({block:"nearest"});
        showMatches();
      }
    } else {
      style.removeProperty("--visible-height");
      style.removeProperty("--visible-top");
    }
  }
  viewport.addEventListener("resize", fit);
  viewport.addEventListener("scroll", fit);
  // The result list opens below the merchant. Don't leave the first match
  // clipped by the action bar when the keyboard is already on screen.
  document.addEventListener("input", event => {
    if (touch.matches && event.target.id === "id_merchant") showMatches();
  });
  fit();
})();
