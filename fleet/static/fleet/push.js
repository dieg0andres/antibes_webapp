// Only an explicit click can create a subscription. Browser permission alone
// does not imply the user wants notifications from this app on this device.
export function pushClient(config, request) {
  let manager, subscription, key;

  async function post(action) {
    const body = ["subscribe", "status"].includes(action) ?
      {action, subscription: subscription.toJSON()} : {action, endpoint: subscription.endpoint};
    const reply = await request(config.push, body);
    return reply.subscribed;
  }

  async function check() {
    if (!window.isSecureContext) return "insecure";
    const mobile = /iPhone|iPod|iPad/.test(navigator.userAgent) ||
      (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);
    if (mobile && !navigator.standalone && !matchMedia("(display-mode: standalone)").matches) return "install";
    if (!navigator.serviceWorker) return "unsupported";
    const scope = new URL(config.scope, location.href).href;
    const registration = await navigator.serviceWorker.register(config.worker,
      {scope: config.scope, updateViaCache: "none"});
    const ready = registration.active?.state === "activated" ? registration : await navigator.serviceWorker.ready;
    if (ready.scope !== scope) throw new Error("Fleet couldn't verify its registration.");
    manager = ready.pushManager;
    if (!manager || !window.Notification) return "unsupported";
    if (Notification.permission === "denied") return "denied";
    if (!config.key) return "unconfigured";
    key = Uint8Array.from(atob(config.key.replaceAll("-", "+").replaceAll("_", "/")), c => c.charCodeAt(0));
    subscription = await manager.getSubscription();
    if (!subscription || Notification.permission !== "granted") return "off";
    const bound = subscription.options?.applicationServerKey;
    if (bound && (bound.byteLength !== key.length || new Uint8Array(bound).some((v, i) => v !== key[i]))) {
      return "outdated";
    }
    return await post("status") ? "on" : "off";
  }

  return {
    check,
    async enable() {
      // Safari needs subscribe on the original user gesture, before any other await.
      subscription = await manager.subscribe({userVisibleOnly: true, applicationServerKey: key});
      return await post("subscribe") ? "on" : "off";
    },
    async disable() {
      await post("unsubscribe");
      await subscription.unsubscribe();
      return "off";
    },
    async test() {
      return await post("test") ? "on" : "off";
    },
  };
}

const descriptions = {
  checking: ["Checking this device…", ""],
  install: ["Add Fleet to your Home Screen", "In Safari choose Share → Add to Home Screen. Open Fleet from its icon to enable alerts."],
  insecure: ["Secure connection required", "Open Fleet over HTTPS to receive alerts."],
  unsupported: ["Push unavailable", "Use a browser with Web Push support, such as Safari or Chrome."],
  denied: ["Notifications blocked", "Allow notifications for Fleet in browser or system settings, then try again."],
  unconfigured: ["Push isn’t configured", "This server needs a Fleet signing key to deliver notifications."],
  outdated: ["Update this device", "Remove the previous registration, then enable notifications again."],
  off: ["Alerts are off on this device", "Get alerts even when Fleet is closed. Machine names and readings can appear on the Lock Screen."],
  on: ["Alerts are on for this device", "You can receive notifications while Fleet is closed."],
  error: ["Couldn’t check this device", "Check your connection and try again."],
};

export function setupDevice(element, config, request) {
  const client = pushClient(config, request);
  const buttons = element.querySelectorAll("[data-push]");
  let state = "checking", busy = false;

  function render(result = "") {
    const [title, detail] = descriptions[state];
    element.querySelector("strong").textContent = title;
    element.querySelector("p").textContent = detail;
    element.querySelector("output").textContent = result;
    for (const button of buttons) {
      const action = button.dataset.push;
      button.hidden = !{
        enable: state === "off", disable: ["on", "outdated"].includes(state),
        test: state === "on", check: ["error", "denied"].includes(state),
      }[action];
      if (action === "disable") button.textContent = state === "outdated" ? "Remove registration" : "Turn off";
      button.disabled = busy;
    }
  }

  async function run(action) {
    if (busy) return;
    busy = true;
    render();
    let result = "";
    try {
      state = await client[action]();
      if (action === "test" && state === "on") result = "Test sent. Check this device’s notifications.";
    } catch (error) {
      if (window.Notification?.permission === "denied") state = "denied";
      else if (error.status === 410 || error.status === 409) state = "outdated";
      else if (action === "check") state = "error";
      result = error.message || "Please try again.";
    } finally {
      busy = false;
      render(result);
    }
  }

  for (const button of buttons) button.onclick = () => run(button.dataset.push);
  run("check");
  return () => run("check");
}

export async function updateBadge(count) {
  try {
    if (count === 0) await navigator.clearAppBadge?.();
    else if (Number.isSafeInteger(count) && count > 0) await navigator.setAppBadge?.(count);
  } catch { /* Badging depends on installation and system permissions. */ }
}
