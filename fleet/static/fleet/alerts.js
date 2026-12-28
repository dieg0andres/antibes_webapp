import {icon, hardware} from "./icons.js?v=3";
import {age, html, hours} from "./metrics.js";
import {setupDevice, updateBadge} from "./push.js";

const groups = {offline: "Offline", services: "Services", resources: "Resources"};
const delays = {offline: "Machine offline", service: "Gunicorn, Nginx or tunnel stopped",
  collector: "Collector stopped reporting", chromium: "Bridge Chromium stopped"};
const resources = {cpu: "CPU", mem: "Memory", disk: "Disk"};
const dateTime = value => new Date(value * 1000).toLocaleString("en-US",
  {month: "short", day: "numeric", hour: "numeric", minute: "2-digit"});

export function alertButton(alerts) {
  if (!alerts) return "";
  const count = alerts.count;
  return `<button type="button" class="af-alerts" data-alerts aria-haspopup="dialog"
    aria-label="Notifications, ${count} open incident${count === 1 ? "" : "s"}">${icon("bell")}<span>Notifications</span>
    ${count ? `<b>${count}</b>` : ""}</button>`;
}

export function incidentList(data) {
  const {incidents, count} = data.alerts;
  const machines = new Map(data.machines.map(m => [m.key, m.name]));
  const row = item => {
    const metric = Object.hasOwn(resources, item.rule) ? item.rule : "cpu";
    const status = {recovered: "Recovered", paused: "Paused", changed: "Rule changed"}[item.outcome] ||
      (item.critical ? "Critical" : "Warning");
    const duration = Math.floor((item.end - item.start) / 60);
    const when = item.end ? dateTime(item.end) + " · " + (duration ? hours(duration) : "under 1m") :
      "Since " + dateTime(item.start);
    const type = item.end ? (item.outcome === "recovered" ? "good" : "past") : (item.critical ? "critical" : "warning");
    return `<a class="fa-event fa-${type}" href="#now/${html(item.key)}/${metric}">
      ${icon(item.end ? type === "good" ? "check" : "clock" : "warning")}
      <span><strong>${html(machines.get(item.key))}</strong>${html(item.detail)}
      <small>${when}</small></span><b>${status}</b>${icon("next")}</a>`;
  };
  const empty = text => `<p class="fa-empty">${text}</p>`;
  return `<h3>Open incidents <small>${count}</small></h3>
    <div class="fa-box">${incidents.slice(0, count).map(row).join("") || empty("No open incidents")}</div>
    <h3>History <small>Latest 50 · Last 90 days</small></h3>
    <div class="fa-box">${incidents.slice(count).map(row).join("") || empty("No closed incidents yet")}</div>`;
}

function toggle(name, label, value) {
  return `<label class="fa-toggle"><input type="checkbox" name="${name}" ${value ? "checked" : ""}>${label}</label>`;
}

export function machineControls(data, settings) {
  const controls = data.machines.map(machine => {
    const values = settings.machines[machine.key];
    if (!values) return "";
    const paused = values.until > data.as_of;
    const categories = Object.entries(groups).map(([field, text]) =>
      field in values ? toggle(machine.key + "." + field, text, values[field]) : "").join("");
    return `<div class="fa-machine">
      <svg aria-hidden="true" viewBox="0 0 48 48">${hardware[machine.kind]}</svg>
      <strong>${html(machine.name)}</strong>
      <label>${icon("clock")}<select name="${machine.key}.pause" aria-label="Maintenance for ${html(machine.name)}">
        ${paused ? `<option value="">Until ${dateTime(values.until)}</option>` : ""}
        <option value="0">${paused ? "Resume now" : "Maintenance off"}</option>
        <option value="30">Pause 30 min</option><option value="60">Pause 1 hour</option>
        <option value="240">Pause 4 hours</option><option value="1440">Pause 24 hours</option>
      </select></label>
      <div>${categories || "No checks configured"}</div>
    </div>`;
  }).join("");
  return `<p>Choose what to monitor for each machine. These settings apply to all devices.</p>
    <div class="fa-box">${controls || '<p class="fa-empty">No machines configured yet</p>'}</div>
    <p>Maintenance pauses all checks for that machine and closes its open incidents without a recovery alert.
    Fleet resumes monitoring automatically when the timer ends.</p>`;
}

export function ruleControls(rules) {
  const number = (key, label, percent = false) =>
    `<label class="fa-number"><input aria-label="${label}" name="${key}" required type="number" inputmode="numeric"
      min="${key === "disk_minutes" ? 0 : 1}" max="${percent ? 99 : 120}" value="${rules[key]}">
      ${percent ? "%" : "min"}</label>`;
  const outages = Object.entries(delays).map(([field, name]) =>
    `<div class="fa-rule"><span>${name}</span>${number(field, name + " minutes")}</div>`).join("");
  const usage = Object.entries(resources).map(([field, name]) =>
    `<div class="fa-rule"><span>${name} above</span>${number(field, name + " percent", true)}
      for ${number(field + "_minutes", name + " minutes")}</div>`).join("");
  return `<p>Rules apply to all monitored machines. Changing a threshold resets that check’s timer and closes its current incidents.</p>
    <h3>Availability</h3><div class="fa-box">${outages}</div>
    <h3>Resource warnings</h3><div class="fa-box">${usage}</div>
    <p>Zero minutes for disk means the first high reading triggers an alert.</p>
    <h3>Delivery</h3><div class="fa-box">
      <div class="fa-rule">${toggle("recovery", "Send recovery notifications", rules.recovery)}</div>
      <div class="fa-rule">${toggle("quiet", "Quiet hours", rules.quiet)}
      <span class="fa-times"><input type="time" name="start" required value="${rules.start}" aria-label="Start quiet hours">
      to <input type="time" name="end" required value="${rules.end}" aria-label="End quiet hours"></span></div></div>
    <p>Quiet hours use Houston time. Critical outages still come through. Resource warnings, Chromium alerts and recoveries stay silent.</p>`;
}

function changes(form, saved) {
  const rules = {}, machines = {};
  const field = name => form.elements.namedItem(name);
  for (const [key, old] of Object.entries(saved.rules)) {
    const input = field(key);
    rules[key] = typeof old === "boolean" ? input.checked : typeof old === "number" ? input.valueAsNumber : input.value;
  }
  for (const [key, device] of Object.entries(saved.machines)) {
    const pause = field(key + ".pause").value;
    const values = {pause: pause === "" ? null : Number(pause)};
    for (const name of Object.keys(groups)) {
      if (name in device) values[name] = field(key + "." + name).checked;
    }
    machines[key] = values;
  }
  return {revision: saved.revision, rules, machines};
}

export async function alertRequest(url, csrf, body) {
  // WebKit sends Origin: null on same-origin POSTs under no-referrer.
  const response = await fetch(url, {
    mode: "same-origin", referrerPolicy: "same-origin", cache: "no-store", redirect: "error",
    signal: AbortSignal.timeout(15000),
    ...(body ? {method: "POST", headers: {"Content-Type": "application/json", "X-CSRFToken": csrf},
      body: JSON.stringify(body)} : {}),
  });
  // An installed app checks its subscription at startup. Reloading here would
  // repeat a rejected check forever. The dashboard handles expired access.
  if (response.status === 403) {
    throw new Error("Fleet couldn’t verify this request. Reopen Fleet and try again.");
  }
  const json = await response.json();
  if (!response.ok) throw Object.assign(new Error(json.error || "Please try again."), {status: response.status});
  return json;
}

export function setupAlerts(root, refresh) {
  const dialog = root.querySelector("#fleet-alerts");
  const config = JSON.parse(root.querySelector("#fleet-options").textContent);
  const csrf = root.querySelector("[name=csrfmiddlewaretoken]").value;
  const get = selector => dialog.querySelector(selector);
  let data, saved, dirty = false, saving = false, loadId = 0, stale = false;

  const request = (url, body) => alertRequest(url, csrf, body);

  dialog.innerHTML = `<header><img src="/static/fleet/icons/icon-192.png" width="42" height="42" alt="">
    <div><h2 id="fleet-alert-title">Notifications</h2><small id="fa-health"></small></div>
    <button type="button" aria-label="Close notifications" data-close>${icon("close")}</button></header>
    <nav aria-label="Fleet notifications">
      <button data-tab="incidents">Incidents</button><button data-tab="machines">Machines</button>
      <button data-tab="rules">Rules</button>
    </nav>
    <section data-page="incidents">
      <div class="fa-device">
        <div><strong></strong><p></p></div>
        <div class="fa-actions">
          <button class="fa-primary" data-push="enable">Enable notifications</button>
          <button data-push="disable">Turn off</button>
          <button class="fa-primary" data-push="test">Send test notification</button>
          <button data-push="check">Try again</button>
        </div><output></output>
      </div>
      <div id="fa-history"></div>
    </section>
    <form id="fa-settings" novalidate>
      <section data-page="machines"></section><section data-page="rules"></section>
    </form>
    <footer><output></output><button type="button" data-revert>Reset</button>
      <button class="fa-primary" form="fa-settings">Save changes</button></footer>`;
  const form = get("form"), feedback = get("footer output");
  const checkDevice = setupDevice(get(".fa-device"), config, request);

  function showFeedback(text = "", error = false) {
    feedback.classList.toggle("fa-error", error);
    feedback.textContent = text;
  }

  // The iOS keyboard can pan and resize only the visual viewport. Leave
  // pinch zoom and ordinary manual scrolling under the user's control.
  const viewport = window.visualViewport;
  function fitDialog(event) {
    if (!dialog.open) return;
    const reduced = viewport?.scale === 1 && viewport.height < innerHeight;
    if (reduced) {
      dialog.style.setProperty("--fa-height", viewport.height + "px");
      dialog.style.setProperty("--fa-top", viewport.offsetTop + "px");
    } else {
      dialog.style.removeProperty("--fa-height");
      dialog.style.removeProperty("--fa-top");
    }
    if (event?.type === "resize") {
      get("form :focus")?.scrollIntoView({block:"nearest"});
    }
  }
  viewport?.addEventListener("resize", fitDialog);
  viewport?.addEventListener("scroll", fitDialog);

  function tab(name) {
    for (const button of dialog.querySelectorAll("[data-tab]")) {
      button.setAttribute("aria-pressed", String(name === button.dataset.tab));
    }
    for (const section of dialog.querySelectorAll("[data-page]")) section.hidden = section.dataset.page !== name;
    form.hidden = name === "incidents";
    get("footer").hidden = form.hidden && !dirty;
  }

  function buttons() {
    get("[data-revert]").disabled = get("footer .fa-primary").disabled = !dirty || saving;
    get("[data-close]").disabled = saving;
    form.inert = saving;
    get("footer").hidden = form.hidden && !dirty;
  }

  function fill(settings) {
    saved = settings;
    dirty = false;
    get('[data-page="machines"]').innerHTML = machineControls(data, saved);
    get('[data-page="rules"]').innerHTML = ruleControls(saved.rules);
    showFeedback();
    buttons();
  }

  function update(current) {
    stale = !current;
    if (current) {
      data = current;
      updateBadge(data.alerts.count);
    }
    if (dialog.open) showActivity();
  }

  function showActivity() {
    get("#fa-history").innerHTML = incidentList(data);
    if (stale) {
      get("#fa-health").textContent = "Refresh failed · Showing earlier readings";
      get("#fa-health").classList.add("fa-idle");
      return;
    }
    const checked = data.alerts.checked;
    const active = checked && data.as_of - checked < 90;
    get("#fa-health").textContent = checked ? (active ? "Monitoring · " : "Monitor last ran ") +
      age(data.as_of - checked) : "Waiting for the first monitor check";
    get("#fa-health").classList.toggle("fa-idle", !active);
  }

  async function open() {
    const id = ++loadId;
    dirty = false;
    saved = null;
    buttons();
    tab("incidents");
    for (const section of form.querySelectorAll("section")) section.textContent = "Loading settings…";
    showFeedback();
    dialog.showModal();
    fitDialog();
    showActivity();
    checkDevice();
    try {
      const settings = await request(config.settings);
      if (id === loadId) fill(settings);
    } catch {
      for (const section of form.querySelectorAll("section")) section.textContent = "Reopen Notifications to retry.";
    }
  }

  function close() {
    if (saving || (dirty && !window.confirm("Discard unsaved changes?"))) return false;
    dialog.close();
    return true;
  }

  dialog.oncancel = event => { event.preventDefault(); close(); };
  dialog.onclose = () => root.querySelector("[data-alerts]")?.focus({preventScroll: true});
  get("[data-close]").onclick = close;
  get("[data-revert]").onclick = () => fill(saved);
  for (const button of dialog.querySelectorAll("[data-tab]")) button.onclick = () => tab(button.dataset.tab);
  get("#fa-history").onclick = event => {
    if (event.target.closest("a") && !close()) event.preventDefault();
  };
  form.oninput = () => {
    dirty = true;
    showFeedback("Unsaved changes");
    buttons();
    get("form :focus")?.scrollIntoView({block:"nearest"});
  };
  form.onsubmit = async event => {
    event.preventDefault();
    if (saving || !dirty || !saved) return;
    if (!form.checkValidity()) {
      tab(form.querySelector(":invalid").closest("section").dataset.page);
      form.reportValidity();
      return;
    }
    saving = true;
    buttons();
    showFeedback("Saving…");
    try {
      fill(await request(config.settings, changes(form, saved)));
      showFeedback("Changes saved");
      refresh();
    } catch (error) {
      showFeedback(error.message || "Couldn’t save. Try again.", true);
    } finally {
      saving = false;
      buttons();
    }
  };
  navigator.serviceWorker?.addEventListener("message", event => {
    if (event.source?.scriptURL !== new URL(config.worker, location.href).href ||
        event.data?.type !== "fleet-open") return;
    if (dialog.open && !dirty) close();
    location.hash = event.data.hash;
    refresh();
  });
  document.addEventListener("visibilitychange", () => { if (!document.hidden) checkDevice(); });
  return {open, update};
}
