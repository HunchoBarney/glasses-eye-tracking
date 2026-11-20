const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];
const roles = ["right_eye", "left_eye"];
const savedToken = sessionStorage.getItem("eyetrack-session");
const fragmentToken = new URLSearchParams(location.hash.slice(1)).get("session");
let token = fragmentToken || savedToken || "";
if (fragmentToken) {
  sessionStorage.setItem("eyetrack-session", token);
  history.replaceState(null, "", location.pathname);
}
let state = null;
let view = "setup";
let pending = false;
let closed = false;
let correcting = null;
let dialogRole = null;
let toastTimer = null;
let connectionLost = false;
const previews = Object.fromEntries([...roles, "world"].map((role) => [role, {
  bitmap: null, meta: null, arrived: 0, transit: 0, cursor: null,
}]));
const label = (role) => role === "right_eye" ? "Right eye" : "Left eye";
const number = (value, digits = 1) => Number.isFinite(value) ? value.toFixed(digits) : "—";
const active = () => state && ["calibrate", "validate"].includes(state.calibration.stage);
const text = (selector, value) => { const node = $(selector); if (node.textContent !== value) node.textContent = value; };
const disabled = (selector, value) => { $(selector).disabled = Boolean(value); };
const requestHeaders = () => ({Authorization: `Bearer ${token}`, "Content-Type": "application/json"});

function notify(message) {
  text("#toast", message);
  $("#toast").hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { $("#toast").hidden = true; }, 4200);
}

function clearPreviews() {
  for (const preview of Object.values(previews)) {
    preview.bitmap?.close();
    preview.bitmap = preview.meta = preview.cursor = null;
  }
  correcting = null;
}

async function command(action, options = {}) {
  if (pending || !state || closed) return false;
  pending = true;
  render();
  try {
    const response = await fetch("/api/control", {
      method: "POST", headers: requestHeaders(),
      body: JSON.stringify({action, runtime_id: state.runtime_id, ...options}),
      signal: AbortSignal.timeout(15000),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "That action could not be completed.");
    if (result.token) {
      token = result.token;
      sessionStorage.setItem("eyetrack-session", token);
    }
    if (["start", "stop", "reconnect", "select_pupil", "swap_eyes", "assign_cameras", "camera_mode"].includes(action)) clearPreviews();
    if (action === "quit") {
      closed = true;
      clearPreviews();
      text("#notice", "EyeTrack is closing. The eye cameras are being released.");
      $("#notice").hidden = false;
    } else {
      await pollState(false);
    }
    return true;
  } catch (error) {
    notify(error.name === "TimeoutError" ? "The controls are still busy. Please wait." : error.message);
    return false;
  } finally {
    pending = false;
    render();
  }
}

async function pollState(schedule = true) {
  if (closed) return;
  try {
    const response = await fetch("/api/state", {headers: requestHeaders(), signal: AbortSignal.timeout(2500)});
    if (!response.ok) throw new Error("Open EyeTrack from its desktop launcher to connect these controls.");
    const next = await response.json();
    if (next.version !== 1 || typeof next.runtime_id !== "string") throw new Error("Incompatible control interface.");
    if (state?.runtime_id !== next.runtime_id) clearPreviews();
    state = next;
    connectionLost = false;
    render();
  } catch (error) {
    if (!pending) {
      connectionLost = true;
      clearPreviews();
      text("#notice", state ? "The connection to EyeTrack was lost. Reopen the app to reconnect." : error.message);
      $("#notice").hidden = false;
      $("#connection-badge").className = "status-pill error";
      text("#connection-badge > span:last-child", "Disconnected");
      for (const button of $$("main button, main select, main input")) button.disabled = true;
    }
  } finally {
    if (schedule && !closed) setTimeout(pollState, document.hidden ? 1000 : 160);
  }
}

function chooseView(next) {
  view = next;
  for (const name of ["setup", "live", "diagnostics"]) $(`#${name}-view`).hidden = name !== next;
  for (const button of $$(".nav-item")) {
    button.classList.toggle("selected", button.dataset.view === next);
    if (button.dataset.view === next) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  }
  text("#view-title", {setup: "Glasses setup", live: "Live eye views", diagnostics: "Diagnostics"}[next]);
  $("#main").scrollTo({top: 0});
}

function renderCameraSettings() {
  const setup = state.camera_setup;
  $("#camera-settings").hidden = !setup?.available;
  if (!setup?.available) return;
  const busy = pending || active() || ["starting", "stopping"].includes(state.connection.state);
  text("#assignment-title", setup.confirmed ? "Eye sides confirmed" : "Check the eye sides");
  text("#assignment-hint", setup.confirmed ?
    "Left and right mean your eyes while wearing the glasses. A USB reconnect asks you to check again." :
    "Close your right eye briefly: the Right eye view should close. Swap the views if needed, then confirm.");
  $("#confirm-cameras").hidden = setup.confirmed;
  disabled("#confirm-cameras", busy || !setup.can_confirm);
  disabled("#swap-eyes", busy || !roles.every((role) => {
    const binding = setup.bindings[role];
    return binding?.options.some((option) => option.value === binding.selected && option.connected);
  }));
  $("#eye-mode").value = setup.eye_mode;
  disabled("#eye-mode", busy);
  text("#eye-mode-hint", setup.eye_mode === "fast" ?
    "Requests a sample every 8.3 ms. This mode crops the eye view: check that your whole pupil stays visible as you look around. See Diagnostics for actual rates." :
    "Wide eye coverage, with a sample every 33 ms. Useful for setup and slower gaze changes; limited for detailed saccade timing. Changing modes clears screen calibration.");
  const fields = $("#binding-fields");
  const signature = JSON.stringify([state.runtime_id, setup.bindings]);
  if (fields.dataset.signature !== signature) {
    fields.replaceChildren(...Object.entries(setup.bindings).map(([role, binding]) => {
      const field = document.createElement("label");
      field.append(document.createTextNode(role === "world" ? "World camera" : label(role)));
      const select = document.createElement("select");
      select.dataset.cameraRole = role;
      select.replaceChildren(...binding.options.map((item) => {
        const option = new Option(item.label, item.value);
        option.disabled = !item.connected;
        return option;
      }));
      select.value = binding.selected;
      field.append(select);
      return field;
    }));
    fields.dataset.signature = signature;
  }
  for (const select of fields.querySelectorAll("select")) select.disabled = busy;
  disabled("#refresh-cameras", busy);
  disabled("#assign-cameras", busy);
}

function render() {
  if (!state || connectionLost) return;
  const connection = state.connection.state;
  const connected = connection === "connected";
  const status = {starting: "Connecting", connected: "Connected", stopping: "Stopping", stopped: "Cameras off", error: "Needs attention"}[connection] || "Disconnected";
  text("#connection-badge > span:last-child", status);
  $("#connection-badge").className = `status-pill ${connected ? "connected" : connection === "error" ? "error" : ""}`;
  text("#sidebar-status", status);
  text("#connection-button", connection === "error" ? "Reconnect" : connection === "stopped" ? "Start cameras" : connection === "stopping" ? "Stopping…" : "Stop cameras");
  disabled("#connection-button", pending || connection === "stopping");
  disabled("#quit-button", pending || closed);
  const notice = state.overlay_error ? "The desktop marker is unavailable. Check your displays and reconnect." :
    state.connection.error || state.notice;
  $("#notice").hidden = !notice;
  if (notice) text("#notice", notice);
  $("#test-notice").hidden = !state.test_mode;
  renderCameraSettings();
  for (const role of roles) {
    const row = state.cameras[role] || {};
    const card = $(`.eye-card[data-role="${role}"]`);
    const names = {tracking: "Pupil found", acquiring: "Finding pupil", unselected: "Finding pupil", lost: "Pupil lost", stale: "Image delayed", opening: "Connecting"};
    const statusNode = card.querySelector(".eye-status");
    const shown = row.status_state || row.tracking_state;
    statusNode.textContent = connected ? names[shown] || "Waiting" : connection === "starting" ? "Connecting" : "Camera off";
    statusNode.className = `eye-status ${connected && shown === "tracking" ? "good" : connected && ["lost", "stale"].includes(shown) ? "warning" : ""}`;
    const rate = card.querySelector(".eye-rate");
    rate.textContent = connected && Number.isFinite(row.processing_hz) ?
      `${number(row.processing_hz, 0)} fps${Number.isFinite(row.recent_pupil_support) ? ` · detected ${number(row.recent_pupil_support * 100, 0)}%` : ""}` : "No fresh frames";
    rate.title = "Processed frames per second and the fraction with a detected pupil in the last two seconds. This is detection availability, not gaze accuracy.";
    for (const button of $$(`[data-correct="${role}"]`)) {
      button.disabled = pending || !connected || active() || !previews[role].meta;
      button.setAttribute("aria-pressed", String(correcting === role));
    }
  }
  const worldCam = state.diagnostics.cameras?.world;
  const worldCard = $("#world-card");
  worldCard.hidden = !worldCam?.configured;
  if (worldCam?.configured) {
    const statusNode = worldCard.querySelector("#world-status");
    const fiducialsNeeded = active() || state.output.enabled;
    const seen = worldCam.fiducials || 0;
    statusNode.textContent = !connected ? "Camera off" :
      worldCam.open_error ? "Failed to open" :
      worldCam.quad ? "Screen anchored" :
      !worldCam.opened ? "Waiting" :
      !fiducialsNeeded ? "Standby" :
      seen >= 4 ? `${seen} markers seen — verifying` :
      seen > 0 ? `${seen} marker${seen === 1 ? "" : "s"} seen — need 4` :
      "No markers seen — aim at the screen";
    statusNode.className = `eye-status ${connected && worldCam.quad ? "good" :
      connected && fiducialsNeeded && !worldCam.quad ? "warning" : ""}`;
    const footer = worldCard.querySelector(".eye-rate");
    const dark = Number.isFinite(previews.world.meta?.scene_luma) && previews.world.meta.scene_luma < 25;
    footer.textContent = !fiducialsNeeded ? "Scene reference — anchors the screen during gaze setup" :
      worldCam.quad ? "Screen locked. Gaze survives head movement." :
      dark ? "Scene looks dark — check the camera aim and room lighting" :
      "Amber marks are what the detector sees — make the four screen markers visible";
  }
  const sidesConfirmed = state.camera_setup?.confirmed !== false;
  const pupils = connected && sidesConfirmed && roles.every((role) => (state.cameras[role]?.status_state || state.cameras[role]?.tracking_state) === "tracking");
  const intermittent = connected && roles.some((role) => {
    const row = state.cameras[role];
    return row?.recent_processed_frames >= 20 && Number.isFinite(row.recent_pupil_support) &&
      row.recent_pupil_support < 0.85;
  });
  const mapped = state.calibration.stage === "live";
  $("#step-connect").className = connected ? "complete" : "active";
  $("#step-eyes").className = mapped || pupils ? "complete" : connected ? "active" : "";
  $("#step-map").className = mapped ? "complete" : pupils || active() ? "active" : "";
  if (correcting) {
    text("#alignment-title", `Correct the ${label(correcting).toLowerCase()} pupil lock.`);
    text("#alignment-copy", "Click the centre of the pupil, or use the arrow keys and press Enter. This clears any existing screen mapping.");
  } else if (intermittent) {
    text("#alignment-title", "Pupil detection is intermittent.");
    text("#alignment-copy", "Keep the whole pupil visible and move reflections away from its edge. If Fast mode clips the eye, try Wide view. With prescription glasses, give the eye cameras a view from behind the lenses.");
  } else {
    text("#alignment-title", pupils ? "Check that both outlines follow your pupils." : "Make room for both pupils.");
    text("#alignment-copy", pupils ? "Look around in your normal viewing range. Correct a lock if an outline follows something else." : "Each pupil should stay fully in view as you look around. The outline should follow its edge.");
  }
  const choices = state.displays.map((display, i) => ({
    value: display.identity,
    label: `Display ${i + 1} · ${display.width} × ${display.height}${display.primary ? " · Main" : ""}`,
  }));
  const select = $("#display-select");
  if (JSON.stringify([...select.options].map((o) => [o.value, o.text])) !== JSON.stringify(choices.map((o) => [o.value, o.label]))) {
    select.replaceChildren(...choices.map((item) => new Option(item.label, item.value)));
  }
  select.value = state.selected_display || "";
  select.disabled = pending || active() || choices.length === 0;
  for (const button of $$("[data-pace]")) {
    button.disabled = pending || active();
    button.setAttribute("aria-pressed", String(button.dataset.pace === state.calibration.pace));
  }
  text("#pace-hint", state.calibration.pace === "manual" ? "Each point waits until you press Space or choose Capture point." : "A relaxed sequence with time to settle at every point.");
  $("#detailed-calibration").checked = state.calibration.mode === "full";
  disabled("#detailed-calibration", pending || active());
  $("#headfree-row").hidden = !worldCam?.configured;
  const headAnchored = Boolean(worldCam?.configured) && $("#headfree-calibration").checked;
  const fullMode = headAnchored || state.calibration.mode === "full";
  $(".duration-mark").replaceChildren(document.createTextNode(fullMode ? "~50" : "~35"), Object.assign(document.createElement("span"), {textContent: "s"}));
  $(".setup-duration strong").textContent = fullMode ? "9 points, then 5 checks" : "5 points, then 4 checks";
  $(".setup-duration p").textContent = headAnchored ?
    "Follow the marker — head movement is fine while the markers stay in view." :
    "Keep your head still while you follow the marker.";
  $("#calibration-idle").hidden = Boolean(active());
  $("#calibration-active").hidden = !active();
  disabled("#calibrate-button", pending || !state.readiness.can_calibrate);
  text("#calibrate-button > span", mapped ? "Recalibrate screen gaze" : "Set up screen gaze");
  text("#readiness-message", state.readiness.reason);
  if (active()) renderCalibration();
  $("#mapping-result").hidden = !["live", "failed"].includes(state.calibration.stage);
  $("#mapping-result").classList.toggle("failed", state.calibration.stage === "failed");
  $("#mapping-result use").setAttribute("href", mapped ? "#i-check" : "#i-close");
  text("#result-title", mapped ? "Mapping checked" : "Mapping needs attention");
  const headFree = Boolean(state.calibration.world_mode);
  text("#result-copy", mapped ? (headFree ? "Head-free gaze is active. Recalibrate if the glasses move on your face."
      : "Keep your head in the calibrated position. Recalibrate after moving the glasses.") : state.calibration.message);
  $("#output-mode").value = state.output.mode;
  disabled("#output-mode", pending || active() || state.capabilities.model_only);
  disabled("#output-toggle", pending || !connected || !sidesConfirmed || !state.capabilities.overlay || active() || state.capabilities.model_only);
  $("#output-toggle").setAttribute("aria-checked", String(state.output.enabled));
  const dotMessage = state.output.enabled && state.output.mode === "gaze" && state.output.dot ? state.output.dot.message : "";
  const outputCopy = state.output.mode !== "gaze" ? "Pupil-image movement only. This does not show where you look on screen." :
    dotMessage ? dotMessage :
    !mapped ? "Available after the screen mapping passes its checks." :
    state.output.visible ? (state.output.head_free ? "Screen gaze is visible and survives head movement. Keep the corner markers in view." :
      "Screen gaze is visible. Keep your head in the calibrated position.") :
    state.output.enabled ? "The dot waits for fresh tracking from either eye." : "Show the checked screen-gaze dot on your display.";
  text("#output-description", outputCopy);
  renderDiagnostics();
}

function renderCalibration() {
  const collection = state.calibration.collection;
  const phase = collection.phase;
  const [index, total] = collection.target || [1, 9];
  const names = {presenting: "Follow the marker", countdown: "Get ready", validation_intro: "Independent checks", settle: "Look at the centre", hold: "Ready when you are", capture: "Hold your gaze", captured: "Point captured", waiting: "Waiting for both pupils", paused: "Paused"};
  text("#calibration-phase", names[phase] || "Follow the marker");
  text("#calibration-count", `${index} of ${total}`);
  const fraction = ["capture", "captured", "paused"].includes(phase) ? collection.progress || 0 : 0;
  $("#calibration-progress").value = Math.max(0, Math.min(1, (index - 1 + fraction) / total));
  const seconds = Math.max(1, Math.ceil((collection.remaining_ms || 0) / 1000));
  const instructions = {
    presenting: "Follow the marker to its next position. Collection starts after it settles.",
    countdown: state.calibration.world_mode ?
      `Starting in ${seconds}. Look at the centre of the marker. Head movement is allowed.` :
      `Starting in ${seconds}. Look at the centre of the marker and keep your head still.`,
    validation_intro: `Your independent checks start in ${seconds}. Keep following the marker.`,
    settle: "Look at the centre while the ring shrinks. The marker stays still during capture.",
    hold: "Look at the marker, then press Space or choose Capture point. It will wait for you.",
    capture: "Keep looking at the centre until the ring fills.",
    captured: "This point is complete. Keep looking here until the marker moves.",
    waiting: "The marker stays here while both pupils regain fresh tracking.",
    paused: state.calibration.message,
  };
  text("#calibration-instruction", collection.retry_reason && phase !== "capture" ? `${collection.retry_reason} This point will be retried.` : instructions[phase] || state.calibration.message);
  text("#calibration-action", phase === "paused" ? "Resume" : collection.guided ? "Pause" : "Capture point");
  disabled("#calibration-action", pending || (!collection.guided && !["paused", "hold"].includes(phase)));
  disabled("#cancel-calibration", pending);
}

function detailList(selector, entries) {
  const target = $(selector);
  const key = JSON.stringify(entries);
  if (target.dataset.values === key) return;
  target.dataset.values = key;
  target.replaceChildren(...entries.flatMap(([name, value]) => [
    Object.assign(document.createElement("dt"), {textContent: name}),
    Object.assign(document.createElement("dd"), {textContent: value}),
  ]));
}

function renderDiagnostics() {
  const worldCam = state.diagnostics.cameras?.world;
  $("#world-diagnostic").hidden = !worldCam?.configured;
  if (worldCam?.configured) {
    detailList("#world-metrics", [
      ["State", worldCam.open_error ? `Open failed: ${worldCam.open_error}` : worldCam.opened ? "Streaming" : "Waiting to open"],
      ["Screen quad", worldCam.quad ? "Anchored" : "Not located"],
      ["Fiducial candidates", String(worldCam.fiducials ?? 0)],
      ["Scene brightness", Number.isFinite(previews.world.meta?.scene_luma) ? `${previews.world.meta.scene_luma} / 255${previews.world.meta.scene_luma < 25 ? " — too dark" : ""}` : "—"],
      ["Role", "Head-fixed screen reference"],
    ]);
    text("#world-footer", "The world camera sees the room so gaze survives head movement. Frames stay in this session.");
  } else {
    text("#world-footer", "World camera is not configured.");
  }
  const table = $("#camera-metrics");
  table.replaceChildren(...roles.map((role) => {
    const row = state.cameras[role] || {};
    const tr = document.createElement("tr");
    for (const value of [label(role), row.tracking_state || state.connection.state,
      row.width ? `${row.width} × ${row.height} · ${number(row.negotiated_hz, 0)} fps` : "—",
      `${number(row.capture_hz)} Hz`, `${number(row.processing_hz)} Hz`,
      Number.isFinite(row.recent_pupil_support) ? `${number(row.recent_pupil_support * 100, 0)}%` : "—",
      `${number(row.current_input_age_ms)} ms`, String(row.sdk_skipped_frames ?? "—")]) {
      tr.append(Object.assign(document.createElement("td"), {textContent: value}));
    }
    return tr;
  }));
  const metrics = state.calibration.metrics;
  detailList("#mapping-metrics", [
    ["State", state.calibration.stage === "live" ? "Independent checks passed" : state.calibration.stage],
    ["Check offset (RMS)", metrics ? `${number(metrics.logical_pixel_rms)} pixels` : "Not measured"],
    ["Within-target scatter", metrics ? `${number(metrics.logical_pixel_scatter_rms)} pixels` : "Not measured"],
    ["Worst checked target", metrics ? `${number(metrics.logical_pixel_max)} pixels` : "Not measured"],
    ["Research accuracy", "Not established"],
    ...(state.diagnostics.cameras?.world?.configured ? [[
      "World fiducials",
      state.diagnostics.cameras.world.quad ? "Screen anchored"
        : state.diagnostics.cameras.world.open_error ? "World camera failed to open"
        : state.diagnostics.cameras.world.opened ? `${state.diagnostics.cameras.world.fiducials || 0} of 4 markers visible`
        : "Waiting for world camera",
    ]] : []),
    ...(state.connection.error ? [["Runtime error", state.connection.error]] : []),
  ]);
  detailList("#model-metrics", roles.flatMap((role) => {
    const row = state.cameras[role] || {};
    return [[`${label(role)} model`, row.model_state || "Waiting"],
      [`${label(role)} observations`, String(row.model_observations ?? 0)]];
  }));
}

function previewFresh(preview, now) {
  return preview.meta && Number.isFinite(preview.meta.age_ms) &&
    preview.meta.age_ms + preview.transit + now - preview.arrived <= 100;
}

async function fetchPreview(role) {
  const started = performance.now();
  if (closed) return;
  try {
    if (document.hidden || !state || connectionLost || state.connection.state !== "connected" || (view === "diagnostics" && !dialogRole && role !== "world")) return;
    const runtimeId = state.runtime_id;
    const previous = previews[role].meta;
    const query = new URLSearchParams({runtime_id: runtimeId});
    if (previous?.runtime_id === runtimeId) {
      query.set("after", previous.sequence);
      query.set("generation", previous.generation);
    }
    const response = await fetch(`/api/frame/${role}?${query}`, {headers: requestHeaders(), signal: AbortSignal.timeout(1500)});
    if (response.status === 204 || !response.ok) return;
    const meta = JSON.parse(response.headers.get("X-EyeTrack-Frame") || "null");
    if (!meta || meta.runtime_id !== runtimeId || meta.role !== role ||
      !Number.isInteger(meta.width) || !Number.isInteger(meta.height) ||
      meta.width < 1 || meta.width > 640 || meta.height < 1 || meta.height > 640 ||
      !Number.isInteger(meta.factor) || meta.factor < 1 || meta.factor > 16) return;
    const bitmap = await createImageBitmap(await response.blob());
    if (closed || state?.runtime_id !== runtimeId || state.connection.state !== "connected") { bitmap.close(); return; }
    const preview = previews[role];
    preview.bitmap?.close();
    preview.bitmap = bitmap;
    preview.meta = meta;
    preview.arrived = performance.now();
    preview.transit = preview.arrived - started;
    if (bitmap.width !== meta.width || bitmap.height !== meta.height) { bitmap.close(); preview.bitmap = null; }
  } catch {
    // The previous frame expires visibly; network failure never preserves an outline.
  } finally {
    const delay = state?.connection.state === "connected" && !document.hidden ? Math.max(8, 1000 / 30 - (performance.now() - started)) : 150;
    if (!closed) setTimeout(() => fetchPreview(role), delay);
  }
}

function drawPreview(canvas, preview, now) {
  if (!preview.bitmap || !preview.meta) {
    const context = canvas.getContext("2d");
    context.clearRect(0, 0, canvas.width, canvas.height);
    return;
  }
  const meta = preview.meta;
  if (canvas.width !== meta.width) canvas.width = meta.width;
  if (canvas.height !== meta.height) canvas.height = meta.height;
  const context = canvas.getContext("2d");
  context.drawImage(preview.bitmap, 0, 0);
  if (previewFresh(preview, now) && meta.quad) {
    context.strokeStyle = "#7dd3fc";
    context.lineWidth = 1.6;
    context.beginPath();
    meta.quad.forEach(([x, y], index) => {
      const px = x * (meta.width - 1), py = y * (meta.height - 1);
      index ? context.lineTo(px, py) : context.moveTo(px, py);
    });
    context.closePath();
    context.stroke();
  }
  if (previewFresh(preview, now) && meta.candidates && !meta.quad) {
    // Every dark-core feature the detector sees — so the user can tell
    // whether their markers register at all, and which ones anchor.
    context.strokeStyle = "#f3c36f";
    context.lineWidth = 1;
    for (const [x, y] of meta.candidates) {
      const px = x * (meta.width - 1), py = y * (meta.height - 1);
      context.beginPath();
      context.moveTo(px - 5, py); context.lineTo(px + 5, py);
      context.moveTo(px, py - 5); context.lineTo(px, py + 5);
      context.stroke();
    }
  }
  if (previewFresh(preview, now) && meta.pupil) {
    const pupil = meta.pupil;
    if ([pupil.x, pupil.y, pupil.radius_x, pupil.radius_y, pupil.angle].every(Number.isFinite) &&
      pupil.radius_x > 0 && pupil.radius_y > 0) {
      context.strokeStyle = "#a5f3cf";
      context.lineWidth = 1.3;
      context.beginPath();
      context.ellipse(pupil.x / meta.factor + 0.5, pupil.y / meta.factor + 0.5,
        pupil.radius_x / meta.factor, pupil.radius_y / meta.factor, pupil.angle, 0, 2 * Math.PI);
      context.stroke();
    }
  }
  if (correcting === meta.role && preview.cursor) {
    const x = preview.cursor.x / meta.factor + 0.5, y = preview.cursor.y / meta.factor + 0.5;
    context.strokeStyle = "#f3c36f";
    context.lineWidth = 1;
    context.beginPath();
    context.moveTo(x - 7, y); context.lineTo(x + 7, y);
    context.moveTo(x, y - 7); context.lineTo(x, y + 7);
    context.stroke();
  }
}

function draw(now) {
  for (const role of roles) {
    const preview = previews[role];
    const card = $(`.eye-card[data-role="${role}"]`);
    const old = !preview.meta || !preview.bitmap || preview.meta.age_ms === null ||
      preview.meta.age_ms + preview.transit + now - preview.arrived > 500;
    const placeholder = card.querySelector(".preview-placeholder");
    placeholder.hidden = !old;
    placeholder.querySelector("span").textContent = state?.connection.state === "connected" ? "Waiting for a fresh image" : "Waiting for camera";
    card.classList.toggle("correcting", correcting === role);
    if (view === "setup") drawPreview(card.querySelector("canvas"), preview, now);
    const large = $(`[data-large-role="${role}"]`);
    large.closest("article").classList.toggle("correcting", correcting === role);
    large.parentElement.querySelector(".large-placeholder").hidden = !old;
    if (view === "live") drawPreview(large, preview, now);
    if (dialogRole === role) drawPreview($("#dialog-canvas"), preview, now);
  }
  const world = previews.world;
  const worldOld = !world.meta || !world.bitmap || world.meta.age_ms === null ||
    world.meta.age_ms + world.transit + now - world.arrived > 500;
  for (const sel of ["#world-card", "#world-diagnostic"]) {
    const section = $(sel);
    if (section && !section.hidden) {
      section.querySelector(".preview-placeholder").hidden = !worldOld;
      drawPreview(section.querySelector("canvas"), world, now);
    }
  }
  if (!closed) requestAnimationFrame(draw);
}

function beginCorrection(role) {
  if (!state || active() || state.connection.state !== "connected" || !previews[role].meta) return;
  correcting = correcting === role ? null : role;
  const preview = previews[role];
  preview.cursor = preview.meta.pupil ? {x: preview.meta.pupil.x, y: preview.meta.pupil.y} :
    {x: (preview.meta.view_width - 1) / 2, y: (preview.meta.view_height - 1) / 2};
  if (correcting) {
    const canvas = view === "live" ? $(`[data-large-role="${role}"]`) : $(`.eye-card[data-role="${role}"] canvas`);
    canvas.focus();
  }
  render();
}

async function selectPupil(role, x, y) {
  const meta = previews[role].meta;
  if (!meta || !previewFresh(previews[role], performance.now())) {
    notify("Wait for a fresh camera image, then select the pupil.");
    return;
  }
  if (await command("select_pupil", {role, x, y, sequence: meta.sequence, generation: meta.generation})) {
    correcting = null;
    notify("Pupil region updated. Check that the new outline follows the pupil.");
  }
}

function bindCanvas(canvas, getRole) {
  canvas.tabIndex = 0;
  canvas.addEventListener("click", (event) => {
    const role = getRole(), meta = previews[role]?.meta;
    if (correcting !== role || !meta) return;
    const rect = canvas.getBoundingClientRect();
    const scale = Math.min(rect.width / meta.width, rect.height / meta.height);
    const left = rect.left + (rect.width - meta.width * scale) / 2;
    const top = rect.top + (rect.height - meta.height * scale) / 2;
    const x = (event.clientX - left) / scale, y = (event.clientY - top) / scale;
    if (x < 0 || y < 0 || x > meta.width || y > meta.height) return;
    selectPupil(role, Math.max(0, Math.min(meta.view_width - 1, (x - 0.5) * meta.factor)),
      Math.max(0, Math.min(meta.view_height - 1, (y - 0.5) * meta.factor)));
  });
  canvas.addEventListener("keydown", (event) => {
    const role = getRole(), preview = previews[role];
    if (correcting !== role || !preview?.meta) return;
    const moves = {ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1]};
    if (moves[event.key]) {
      event.preventDefault();
      const [dx, dy] = moves[event.key], step = event.shiftKey ? 10 : 2;
      preview.cursor.x = Math.max(0, Math.min(preview.meta.view_width - 1, preview.cursor.x + dx * step));
      preview.cursor.y = Math.max(0, Math.min(preview.meta.view_height - 1, preview.cursor.y + dy * step));
    } else if (event.key === "Enter") {
      event.preventDefault();
      selectPupil(role, preview.cursor.x, preview.cursor.y);
    }
  });
}

for (const button of $$(".nav-item")) button.addEventListener("click", () => chooseView(button.dataset.view));
$("#connection-button").addEventListener("click", () => command(
  state.connection.state === "error" ? "reconnect" : state.connection.state === "stopped" ? "start" : "stop"));
$("#quit-button").addEventListener("click", () => command("quit"));
$("#swap-eyes").addEventListener("click", () => command("swap_eyes"));
$("#confirm-cameras").addEventListener("click", () => command("confirm_cameras"));
$("#refresh-cameras").addEventListener("click", () => command("refresh_cameras"));
$("#eye-mode").addEventListener("change", (event) => command("camera_mode", {mode: event.target.value}));
$("#assign-cameras").addEventListener("click", () => command("assign_cameras", {
  bindings: Object.fromEntries($$("#binding-fields select").map((select) => [select.dataset.cameraRole, select.value])),
}));
$("#display-select").addEventListener("change", (event) => command("configure", {display: event.target.value}));
for (const button of $$("[data-pace]")) button.addEventListener("click", () => command("configure", {pace: button.dataset.pace}));
$("#detailed-calibration").addEventListener("change", (event) => command("configure", {mode: event.target.checked ? "full" : "quick"}));
$("#calibrate-button").addEventListener("click", () => command("calibrate", {world: $("#headfree-calibration").checked}));
$("#cancel-calibration").addEventListener("click", () => command("cancel"));
$("#calibration-action").addEventListener("click", () => command(
  state.calibration.collection.phase === "paused" ? "resume" : state.calibration.collection.guided ? "pause" : "collect"));
$("#output-mode").addEventListener("change", (event) => command("output", {mode: event.target.value, enabled: state.output.enabled}));
$("#output-toggle").addEventListener("click", () => command("output", {mode: state.output.mode, enabled: !state.output.enabled}));
for (const button of $$("[data-correct]")) button.addEventListener("click", () => beginCorrection(button.dataset.correct));
for (const button of $$("[data-expand]")) button.addEventListener("click", () => {
  dialogRole = button.dataset.expand;
  text("#dialog-title", label(dialogRole));
  $("#eye-dialog").showModal();
});
$("#close-dialog").addEventListener("click", () => $("#eye-dialog").close());
$("#eye-dialog").addEventListener("close", () => { dialogRole = null; });
for (const role of roles) {
  bindCanvas($(`.eye-card[data-role="${role}"] canvas`), () => role);
  bindCanvas($(`[data-large-role="${role}"]`), () => role);
}
bindCanvas($("#dialog-canvas"), () => dialogRole);
$("#copy-report").addEventListener("click", async () => {
  if (!state) return;
  try { await navigator.clipboard.writeText(JSON.stringify(state, null, 2)); notify("Diagnostic report copied. It contains no images."); }
  catch { notify("Clipboard access was unavailable. The diagnostics remain visible here."); }
});
document.addEventListener("keydown", (event) => {
  if ($("#eye-dialog").open || event.defaultPrevented || event.repeat) return;
  if (event.key === "Escape") {
    if (correcting) { correcting = null; render(); }
    else if (active()) { event.preventDefault(); command("cancel"); }
  } else if (event.code === "Space" && active() &&
    !event.target.closest("button, input, select, summary, a, textarea")) {
    event.preventDefault();
    if (state.calibration.collection.phase === "hold") command("collect");
  }
});
window.addEventListener("pagehide", () => {
  fetch("/api/client", {method: "POST", headers: requestHeaders(),
    body: JSON.stringify({closing: true}), keepalive: true}).catch(() => {});
});
window.addEventListener("pageshow", () => {
  fetch("/api/client", {method: "POST", headers: requestHeaders(),
    body: JSON.stringify({closing: false})}).catch(() => {});
});
pollState();
for (const role of roles) fetchPreview(role);
fetchPreview("world");
requestAnimationFrame(draw);
