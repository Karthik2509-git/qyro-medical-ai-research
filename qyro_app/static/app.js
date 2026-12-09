"use strict";

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => document.querySelectorAll(sel);

const state = {
  file: null,
  image: null,
  result: null,
  answers: {},
  stream: null,
  facingMode: "user",
  viewMode: "patient",
  minBoxConf: 0.25,
};

const RECOMMENDATIONS = {
  routine_dermatologist_review: {
    cls: "rec-routine",
    title: "Routine Care & Dermatologist Review",
    text: "No urgent red flags found. Start a gentle, targeted routine and consult a dermatologist for clinical confirmation or if there is no improvement.",
  },
  priority_dermatologist_review: {
    cls: "rec-priority",
    title: "Priority Dermatologist Consultation Advised",
    text: "Clinical flags, predicted severity, or AI uncertainty indicate this should be reviewed by a doctor or dermatologist soon.",
  },
  seek_prompt_medical_care: {
    cls: "rec-urgent",
    title: "Urgent: Seek Same-Day Medical Care",
    text: "Reported systemic or rapidly worsening symptoms need prompt in-person medical assessment today. Do not wait for skincare trials.",
  },
  retake_photo: {
    cls: "rec-retake",
    title: "Please Retake Photo",
    text: "The photo did not pass the clinical quality gate. Use even lighting, hold steady, and frame the affected skin clearly.",
  },
};

const pretty = (s) => (s || "").replace(/_/g, " ");
const pct = (p) => `${Math.round(p * 100)}%`;
const el = (tag, attrs = {}, ...children) => {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else node.setAttribute(k, v);
  }
  for (const c of children) node.append(c instanceof Node ? c : document.createTextNode(c ?? ""));
  return node;
};

/* --- HEALTH & SAMPLES --- */
async function loadHealthAndSamples() {
  try {
    const res = await fetch("/api/health");
    const h = await res.json();
    const readyCount = Object.entries(h.models || {})
      .filter(([k, v]) => ["detector", "subtype", "severity"].includes(k) && v).length;
    const visionPill = $("#health-vision");
    if (h.vision_mode === "mock") {
      visionPill.className = "pill pill-warn";
      visionPill.textContent = "Mock Vision Mode";
    } else if (readyCount === 3) {
      visionPill.className = "pill pill-ok";
      visionPill.textContent = `3/3 Models Ready (${h.models?.onnx_ready ? "ONNX" : "PyTorch"})`;
    } else {
      visionPill.className = "pill pill-warn";
      visionPill.textContent = `${readyCount}/3 Models Loaded`;
    }

    const llmPill = $("#health-llm");
    if (h.llm?.enabled) {
      llmPill.className = "pill pill-ok";
      llmPill.textContent = `LLM: ${h.llm.provider}${h.llm.vision_enabled ? " + Vision" : ""}`;
    } else {
      llmPill.className = "pill pill-muted";
      llmPill.textContent = "Clinical Template Mode (No LLM key)";
    }
  } catch {
    $("#health-vision").textContent = "Health check failed";
  }

  try {
    const res = await fetch("/api/samples");
    const data = await res.json();
    const list = $("#samples-list");
    if (!data.samples?.length) {
      list.replaceChildren(el("p", { class: "muted small" }, "No sample images found in demo_samples/."));
      return;
    }
    list.replaceChildren(...data.samples.map((s) => {
      const btn = el("button", { type: "button", class: "sample-btn" },
        el("img", { src: s.url, alt: s.label }),
        el("div", {}, el("strong", {}, s.label), el("span", {}, s.description)));
      btn.addEventListener("click", () => selectSample(s));
      return btn;
    }));
  } catch {
    $("#samples-list").replaceChildren(el("p", { class: "muted small" }, "Could not load sample cases."));
  }
}

async function selectSample(sample) {
  const res = await fetch(sample.url);
  const blob = await res.blob();
  const file = new File([blob], sample.id, { type: "image/jpeg" });
  setFile(file);
}

/* --- VIEW MODE TOGGLE (PATIENT vs DOCTOR REVIEW) --- */
function setViewMode(mode) {
  state.viewMode = mode;
  $("#view-patient").classList.toggle("active", mode === "patient");
  $("#view-doctor").classList.toggle("active", mode === "doctor");
  if ($("#meta-details")) {
    $("#meta-details").open = mode === "doctor";
  }
  if ($(".sources")) {
    $(".sources").open = mode === "doctor";
  }
}
$("#view-patient").addEventListener("click", () => setViewMode("patient"));
$("#view-doctor").addEventListener("click", () => setViewMode("doctor"));

/* --- TABS --- */
for (const tab of $$(".tab")) {
  tab.addEventListener("click", () => {
    const target = tab.dataset.tab;
    $$(".tab").forEach((t) => {
      const active = t === tab;
      t.classList.toggle("active", active);
      t.setAttribute("aria-selected", String(active));
    });
    $$(".tab-pane").forEach((p) => { p.hidden = p.id !== `tab-${target}`; });
    if (target !== "camera") stopCamera();
  });
}

/* --- TRI-STATE QUESTIONNAIRE BUTTONS --- */
for (const row of $$(".tri")) {
  const field = row.dataset.field;
  const seg = el("span", { class: "seg", role: "group", "aria-label": row.textContent.trim() });
  for (const [label, value] of [["Yes", true], ["No", false], ["Not sure", null]]) {
    const b = el("button", { type: "button", "aria-pressed": String(value === null) }, label);
    b.addEventListener("click", () => {
      state.answers[field] = value;
      seg.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
    });
    seg.append(b);
  }
  row.append(seg);
}

/* --- FILE / IMAGE SELECTION --- */
function setFile(file) {
  if (!file) return;
  state.file = file;
  const size = file.size < 1024 * 1024 ? `${Math.max(1, Math.round(file.size / 1024))} KB` : `${(file.size / 1024 / 1024).toFixed(1)} MB`;
  const url = URL.createObjectURL(file);
  $("#preview-thumb").src = url;
  $("#file-name").textContent = file.name || "Captured skin photo";
  $("#file-dims").textContent = `${size} · loading dimensions…`;
  $("#preview-bar").hidden = false;
  $("#analyze").disabled = false;

  const img = new Image();
  img.onload = () => {
    state.image = img;
    $("#file-dims").textContent = `${img.naturalWidth} × ${img.naturalHeight} px · ${size}`;
  };
  img.src = url;
}

$("#clear-photo").addEventListener("click", () => {
  state.file = null;
  state.image = null;
  $("#preview-bar").hidden = true;
  $("#analyze").disabled = true;
  $("#photo").value = "";
});

$("#photo").addEventListener("change", (e) => setFile(e.target.files[0]));
$("#mobile-camera-input").addEventListener("change", (e) => setFile(e.target.files[0]));

const dz = $("#dropzone");
["dragenter", "dragover"].forEach((t) => dz.addEventListener(t, (e) => { e.preventDefault(); dz.classList.add("drag"); }));
["dragleave", "drop"].forEach((t) => dz.addEventListener(t, (e) => { e.preventDefault(); dz.classList.remove("drag"); }));
dz.addEventListener("drop", (e) => setFile(e.dataTransfer.files[0]));

/* --- LIVE BROWSER CAMERA --- */
async function startCamera() {
  if (!navigator.mediaDevices?.getUserMedia) {
    $("#cam-status").textContent = "Browser camera API unavailable here (requires HTTPS or localhost). Use Upload or Device Camera App.";
    return;
  }
  stopCamera();
  try {
    $("#cam-status").textContent = "Starting high-resolution camera…";
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: state.facingMode, width: { ideal: 1920 }, height: { ideal: 1080 } },
      audio: false,
    });
    state.stream = stream;
    const video = $("#cam-video");
    video.srcObject = stream;
    await video.play();
    $("#cam-placeholder").hidden = true;
    $("#cam-capture").disabled = false;
    $("#cam-flip").hidden = false;
    $("#cam-stop").hidden = false;
    const track = stream.getVideoTracks()[0];
    const settings = track.getSettings ? track.getSettings() : {};
    $("#cam-status").textContent = `Camera active (${settings.width || "?"} × ${settings.height || "?"}). Hold steady in even light.`;
  } catch (err) {
    $("#cam-status").textContent = `Camera error: ${err.message}. Try Upload Photo or Open Device Camera App.`;
  }
}

function stopCamera() {
  if (state.stream) {
    state.stream.getTracks().forEach((t) => t.stop());
    state.stream = null;
  }
  $("#cam-video").srcObject = null;
  $("#cam-placeholder").hidden = false;
  $("#cam-capture").disabled = true;
  $("#cam-stop").hidden = true;
}

$("#cam-start").addEventListener("click", startCamera);
$("#cam-stop").addEventListener("click", stopCamera);
$("#cam-flip").addEventListener("click", () => {
  state.facingMode = state.facingMode === "user" ? "environment" : "user";
  startCamera();
});

$("#cam-capture").addEventListener("click", () => {
  const video = $("#cam-video");
  if (!video.videoWidth) return;
  const off = document.createElement("canvas");
  off.width = video.videoWidth;
  off.height = video.videoHeight;
  off.getContext("2d").drawImage(video, 0, 0);
  off.toBlob((blob) => {
    if (!blob) return;
    const file = new File([blob], `qyro-capture-${Date.now()}.jpg`, { type: "image/jpeg" });
    setFile(file);
    $("#cam-status").textContent = `Captured ${off.width} × ${off.height} px photo! Ready to analyze.`;
    stopCamera();
  }, "image/jpeg", 0.95);
});

/* --- FORM SUBMIT --- */
function questionnaire() {
  const form = new FormData($("#questionnaire"));
  const q = {
    duration: form.get("duration") || "unknown",
    skin_type: form.get("skin_type") || "unknown",
  };
  const age = form.get("age_years");
  if (age !== "" && age !== null) q.age_years = Number(age);
  const treatment = (form.get("current_treatment") || "").trim();
  if (treatment) q.current_treatment = treatment;
  for (const [k, v] of Object.entries(state.answers)) if (v !== null) q[k] = v;
  return q;
}

function show(which) {
  for (const id of ["empty", "loading", "output"]) $("#" + id).hidden = id !== which;
}

$("#questionnaire").addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!state.file) return;
  $("#form-error").hidden = true;
  $("#analyze").disabled = true;
  show("loading");
  const body = new FormData();
  body.append("image", state.file);
  body.append("questionnaire", JSON.stringify(questionnaire()));
  try {
    const res = await fetch("/api/v1/analyze", { method: "POST", body });
    const data = await res.json();
    if (!res.ok) throw new Error(data?.detail?.message || data?.detail?.code || `Request failed (${res.status})`);
    state.result = data;
    render(data);
  } catch (err) {
    show("empty");
    $("#form-error").hidden = false;
    $("#form-error").textContent = err.message;
  } finally {
    $("#analyze").disabled = false;
  }
});

/* --- CANVAS OVERLAY --- */
function drawImage() {
  const canvas = $("#canvas");
  const img = state.image;
  if (!img) return;
  canvas.width = img.naturalWidth;
  canvas.height = img.naturalHeight;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(img, 0, 0);
  const boxes = state.result?.vision_findings?.detection?.boxes || [];
  if (!$("#show-boxes").checked) return;
  const lw = Math.max(2, Math.round(Math.min(img.naturalWidth, img.naturalHeight) / 280));
  ctx.lineWidth = lw;
  ctx.font = `600 ${Math.max(12, lw * 5)}px sans-serif`;
  for (const b of boxes) {
    if (b.confidence < state.minBoxConf) continue;
    ctx.strokeStyle = b.confidence >= 0.5 ? "#ff3b6b" : "#ffb020";
    ctx.strokeRect(b.x1, b.y1, b.x2 - b.x1, b.y2 - b.y1);
    ctx.fillStyle = ctx.strokeStyle;
    ctx.fillText(pct(b.confidence), b.x1, Math.max(14, b.y1 - lw));
  }
}
$("#show-boxes").addEventListener("change", drawImage);
$("#conf-slider").addEventListener("input", (e) => {
  state.minBoxConf = Number(e.target.value);
  $("#conf-val").textContent = pct(state.minBoxConf);
  drawImage();
});

$("#print-report").addEventListener("click", () => window.print());

/* --- RENDER RESULTS --- */
function classificationCard(label, c, isSeverity = false) {
  if (!c.model.available) {
    return el("div", { class: "card unavailable" },
      el("div", { class: "label" }, label),
      el("div", { class: "value" }, "Not available"),
      el("div", { class: "sub" }, c.model.note || "Model not loaded."));
  }
  const bars = el("ul", { class: "bars" });
  for (const p of c.probabilities.slice(0, 4)) {
    bars.append(el("li", {},
      el("span", { class: "name", title: pretty(p.label) }, pretty(p.label)),
      el("span", { class: "track" }, el("span", { class: "fill", style: `width:${(p.probability * 100).toFixed(1)}%` })),
      el("span", { class: "pct" }, pct(p.probability))));
  }
  const children = [
    el("div", { class: "label" }, label),
    el("div", { class: "value" }, pretty(c.top_label)),
    el("div", { class: "sub" }, `Model confidence ${pct(c.top_probability)}`),
  ];
  if (isSeverity) {
    const meter = el("div", { class: "stage-meter" },
      ...["stage_1", "stage_2", "stage_3", "stage_4"].map((s, idx) =>
        el("span", { class: `stage-seg${c.top_label === s ? " active" : ""}` }, `Stage ${idx + 1}`)));
    children.push(meter);
  }
  children.push(bars);
  return el("div", { class: "card" }, ...children);
}

function renderExplanation(r) {
  const x = r.explanation;
  $("#explanation-section").hidden = !x;
  if (!x) {
    $("#timeline-card").hidden = true;
    return;
  }

  const badge = $("#explain-badge");
  if (x.source === "llm") {
    badge.className = "tag";
    badge.textContent = `AI Clinical Synthesis · ${x.provider} (${x.model})${x.used_vision ? " · Vision+Models" : ""}`;
  } else {
    badge.className = "tag template";
    badge.textContent = "Clinical Guidance Engine · NICE / AAD / NHS";
    badge.title = x.fallback_reason || "";
  }

  $("#explain-text").textContent = x.explanation;
  $("#obs-text").textContent = x.visual_observation || "Observation based on structured lesion detection.";
  $("#type-text").textContent = x.acne_type_explanation || "See acne type card above.";
  $("#sev-text").textContent = x.severity_assessment || "See severity stage card above.";

  if (x.action_timeline) {
    $("#timeline-card").hidden = false;
    $("#timeline-text").textContent = x.action_timeline;
  } else {
    $("#timeline-card").hidden = true;
  }

  const citeNodes = (ids) => (ids || []).map((id) => el("a", { class: "cite", href: `#src-${id}` }, id));

  $("#skincare-grid").replaceChildren(...(x.skincare_routine || []).map((s) => {
    const card = el("div", { class: "routine-card" },
      el("div", { class: "routine-top" },
        el("span", { class: "timing-badge" }, s.timing),
        el("span", { class: "conc-badge" }, s.concentration || ""),
        ...citeNodes(s.source_ids)),
      el("h4", {}, s.ingredient),
      el("p", {}, s.usage),
      el("p", { class: "muted" }, s.purpose));
    if (s.caution) card.append(el("div", { class: "routine-caution" }, s.caution));
    return card;
  }));

  if (x.avoid_list?.length) {
    $("#avoid-box").hidden = false;
    $("#avoid-list").replaceChildren(...x.avoid_list.map((item) => el("li", {}, item)));
  } else {
    $("#avoid-box").hidden = true;
  }

  $("#diet-grid").replaceChildren(...(x.diet_recommendations || []).map((d) =>
    el("div", { class: "diet-card" },
      el("h4", {}, d.recommendation, ...citeNodes(d.source_ids)),
      el("p", {}, d.rationale))));

  $("#explain-steps").replaceChildren(...x.next_steps.map((s) =>
    el("li", {}, s.text, ...citeNodes(s.source_ids))));
  $("#explain-uncertainty").textContent = x.uncertainty_note;
  $("#source-count").textContent = String(r.retrieved_evidence.length);
  $("#sources").replaceChildren(...r.retrieved_evidence.map((e) =>
    el("li", { id: `src-${e.id}` }, el("b", {}, `${e.id} · ${e.title}`), " — ",
      el("a", { href: e.url, target: "_blank", rel: "noopener noreferrer" }, e.source))));

  $("#explanation-section").querySelectorAll(".cite").forEach((a) =>
    a.addEventListener("click", () => { $(".sources").open = true; }));
}

function render(r) {
  show("output");
  $("#print-report").hidden = false;
  const rec = RECOMMENDATIONS[r.recommendation];
  $("#recommendation").className = `recommendation ${rec.cls}`;
  $("#recommendation").replaceChildren(el("b", {}, rec.title), el("p", {}, rec.text), el("p", {}, r.summary));

  const mock = r.safety_flags.some((f) => f.code === "mock_mode");
  $("#mode-badge").hidden = !mock;
  $("#mode-badge").textContent = "MOCK MODE · fake model outputs";

  $("#quality").replaceChildren(...r.image_quality.checks.map((c) =>
    el("li", { class: `chip ${c.status}`, title: c.message }, `${pretty(c.name)}: ${c.status}`)));

  const cards = [];
  const v = r.vision_findings;
  if (v) {
    const d = v.detection;
    cards.push(d.model.available
      ? el("div", { class: "card" },
          el("div", { class: "label" }, "Lesions detected"),
          el("div", { class: "value" }, String(d.lesion_count)),
          el("div", { class: "sub" }, d.mean_confidence != null ? `Average confidence ${pct(d.mean_confidence)}` : "No lesions found"))
      : el("div", { class: "card unavailable" }, el("div", { class: "label" }, "Lesions detected"), el("div", { class: "value" }, "Not available")));
    cards.push(classificationCard("Acne type", v.subtype, false));
    cards.push(classificationCard("Estimated severity", v.severity, true));
  }
  $("#findings").replaceChildren(...cards);
  $(".image-wrap").hidden = !v;

  renderExplanation(r);

  const order = { urgent: 0, caution: 1, info: 2 };
  $("#flags").replaceChildren(...[...r.safety_flags].sort((a, b) => order[a.level] - order[b.level])
    .map((f) => el("li", { class: f.level }, f.message)));

  const meta = [["Request ID", r.request_id], ["Schema", r.schema_version]];
  if (v) for (const [k, m] of [["Detector", v.detection.model], ["Subtype", v.subtype.model], ["Severity", v.severity.model]])
    meta.push([k, `${m.name} · ${m.version}${m.available ? "" : " (not available)"}`]);
  if (r.explanation) {
    const x = r.explanation;
    meta.push(["Explanation", x.source === "llm" ? `${x.provider} · ${x.model}` : `template (${x.fallback_reason || "LLM off"})`]);
    if (x.input_tokens != null) meta.push(["LLM tokens", `${x.input_tokens} in / ${x.output_tokens} out`]);
    if (x.validation_issues.length) meta.push(["Safety check", `rejected LLM output: ${x.validation_issues.join("; ")}`]);
  }
  for (const [k, ms] of Object.entries(r.latency_ms)) meta.push([pretty(k), `${ms} ms`]);
  $("#meta").replaceChildren(...meta.flatMap(([k, val]) => [el("dt", {}, k), el("dd", {}, val)]));
  $("#raw").textContent = JSON.stringify(r, null, 2);
  $("#disclaimer").textContent = r.disclaimer;

  if (state.image?.complete) drawImage(); else if (state.image) state.image.onload = drawImage;
}

loadHealthAndSamples();
