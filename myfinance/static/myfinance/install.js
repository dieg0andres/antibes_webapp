const worker = document.currentScript.dataset.worker;
if ("serviceWorker" in navigator) {
  navigator.serviceWorker.register(worker).catch(error => console.warn("MyFinance worker unavailable", error));
}

const install = document.getElementById("install-finance");
if (install && !matchMedia("(display-mode: standalone)").matches && !navigator.standalone) {
  const help = document.getElementById("install-help");
  let invitation;
  install.hidden = false;
  window.addEventListener("beforeinstallprompt", event => {
    event.preventDefault();
    invitation = event;
    help.hidden = true;
    install.setAttribute("aria-expanded","false");
  });
  install.onclick = async () => {
    if (invitation) {
      const prompt = invitation;
      invitation = null;
      try {
        await prompt.prompt();
      } catch {
        help.hidden = false;
        install.setAttribute("aria-expanded","true");
      }
    } else {
      help.hidden = !help.hidden;
      install.setAttribute("aria-expanded", String(!help.hidden));
    }
  };
  window.addEventListener("appinstalled", () => {
    install.hidden = help.hidden = true;
  });
}
