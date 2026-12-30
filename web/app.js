"use strict";

const BOX_COLORS = [
  "#e63946", "#2a9d8f", "#e9c46a", "#38bdf8",
  "#a78bfa", "#f472b6", "#22d3ee", "#fb923c",
];

const state = {
  inputMode: "upload",
  uploadedFile: null,
  cmpUploadedFile: null,
  precision: "fp16",
  lastResult: null,
  activeRegionId: null,
  explorerOffset: 0,
  explorerLimit: 12,
  explorerTotal: 0,
  benchmarksLoaded: false,
  explorerLoaded: false,
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

function showLoading(msg) {
  $("#loading-text").textContent = msg || "Analyzing scene…";
  $("#loading-overlay").classList.remove("hidden");
}

function hideLoading() {
  $("#loading-overlay").classList.add("hidden");
}

function escHtml(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function downloadDataUrl(dataUrl, filename) {
  const a = document.createElement("a");
  a.href = dataUrl;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
}

// Theme toggle
$("#theme-toggle").addEventListener("click", () => {
  const html = document.documentElement;
  const next = html.getAttribute("data-theme") === "dark" ? "light" : "dark";
  html.setAttribute("data-theme", next);
  $("#theme-toggle").innerHTML = next === "dark" ? "&#9790;" : "&#9728;";
});

// Top-level tabs
function switchTab(name) {
  $$(".tab").forEach((t) => t.classList.toggle("active", t.dataset.tab === name));
  $$(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${name}`));
  if (name === "explorer" && !state.explorerLoaded) loadExplorer(0);
  if (name === "benchmarks" && !state.benchmarksLoaded) loadBenchmarks();
}

$$(".tab").forEach((btn) => btn.addEventListener("click", () => switchTab(btn.dataset.tab)));

// Input mode tabs
function setInputMode(mode) {
  state.inputMode = mode;
  $$(".mini-tab").forEach((b) => b.classList.toggle("active", b.dataset.inputMode === mode));
  $$(".input-pane").forEach((p) => p.classList.toggle("active", p.id === `input-${mode}`));
}

$$(".mini-tab").forEach((b) => b.addEventListener("click", () => setInputMode(b.dataset.inputMode)));

// Precision segmented toggle
$$("#precision-group .seg-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.precision = btn.dataset.value;
    $$("#precision-group .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
  });
});

// Sliders live labels
const sliderBindings = [
  ["#ctrl-beams", "#val-beams", (v) => v],
  ["#ctrl-rep", "#val-rep", (v) => Number(v).toFixed(2)],
  ["#ctrl-thresh", "#val-thresh", (v) => Number(v).toFixed(2)],
  ["#ctrl-maxk", "#val-maxk", (v) => v],
  ["#ctrl-pad", "#val-pad", (v) => Number(v).toFixed(2)],
  ["#ctrl-nms", "#val-nms", (v) => Number(v).toFixed(2)],
  ["#ctrl-area", "#val-area", (v) => `${Number(v).toFixed(1)}%`],
];
sliderBindings.forEach(([inputSel, valSel, fmt]) => {
  $(inputSel).addEventListener("input", (e) => {
    $(valSel).textContent = fmt(e.target.value);
  });
});

// Upload & Drag-Drop
const dropZone = $("#drop-zone");
const fileInput = $("#file-input");

function handleChosenFile(file) {
  if (!file) return;
  state.uploadedFile = file;
  const el = $("#selected-file-name");
  el.textContent = `${file.name} (${(file.size / 1024).toFixed(0)} KB)`;
  el.classList.remove("hidden");
  setInputMode("upload");
}

fileInput.addEventListener("change", (e) => handleChosenFile(e.target.files[0]));
["dragenter", "dragover"].forEach((ev) =>
  dropZone.addEventListener(ev, (e) => {
    e.preventDefault();
    dropZone.classList.add("dragover");
  })
);
["dragleave", "drop"].forEach((ev) =>
  dropZone.addEventListener(ev, (e) => {
    e.preventDefault();
    dropZone.classList.remove("dragover");
  })
);
dropZone.addEventListener("drop", (e) => {
  if (e.dataTransfer.files.length) handleChosenFile(e.dataTransfer.files[0]);
});

// Quick sample chips
$$(".chip").forEach((c) => {
  c.addEventListener("click", () => {
    $("#sample-idx-input").value = c.dataset.sample;
    setInputMode("sample");
  });
});
$("#random-sample-btn").addEventListener("click", () => {
  $("#sample-idx-input").value = Math.floor(Math.random() * 1000);
});

$("#quick-demo-btn").addEventListener("click", () => {
  $("#sample-idx-input").value = 78;
  setInputMode("sample");
  runAnalyze();
});
$("#quick-dogs-btn").addEventListener("click", () => {
  $("#sample-idx-input").value = 0;
  setInputMode("sample");
  runAnalyze();
});

// Health & model list boot
async function bootHealth() {
  try {
    const resp = await fetch("/api/health");
    const data = await resp.json();
    const badge = $("#gpu-badge");
    if (data.cuda_available) {
      badge.textContent = `${data.gpu_name} · ${(data.vram_total_mb / 1024).toFixed(1)} GiB`;
    } else {
      badge.textContent = "CPU Mode";
    }
    const sel = $("#model-select");
    sel.innerHTML = data.models
      .map(
        (m) =>
          `<option value="${escHtml(m.key)}">${escHtml(m.label)}${
            m.badge ? ` [${escHtml(m.badge)}]` : ""
          }</option>`
      )
      .join("");
  } catch (err) {
    $("#gpu-badge").textContent = "API Offline";
  }
}

// Run Analyze
async function runAnalyze() {
  const errBox = $("#analyze-error");
  const stageErr = $("#stage-error");
  errBox.classList.add("hidden");
  if (stageErr) stageErr.classList.add("hidden");

  const showAnalyzeErr = (msg) => {
    errBox.textContent = msg;
    errBox.classList.remove("hidden");
    if (stageErr) {
      stageErr.textContent = msg;
      stageErr.classList.remove("hidden");
      stageErr.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  };

  const fd = new FormData();
  if (state.inputMode === "upload") {
    if (!state.uploadedFile) {
      showAnalyzeErr("Please select or drop an image file first (or switch to Flickr8k # / Web URL).");
      return;
    }
    fd.append("file", state.uploadedFile);
  } else if (state.inputMode === "url") {
    const url = $("#url-input").value.trim();
    if (!url) {
      showAnalyzeErr("Please enter a valid HTTP(S) image URL.");
      return;
    }
    fd.append("image_url", url);
  } else {
    fd.append("sample_index", $("#sample-idx-input").value || "0");
  }

  fd.append("model", $("#model-select").value);
  fd.append("precision", state.precision);
  fd.append("num_beams", $("#ctrl-beams").value);
  fd.append("repetition_penalty", $("#ctrl-rep").value);
  fd.append("score_threshold", $("#ctrl-thresh").value);
  fd.append("max_regions", $("#ctrl-maxk").value);
  fd.append("padding_ratio", $("#ctrl-pad").value);
  fd.append("cross_class_nms_iou", $("#ctrl-nms").value);
  fd.append("min_box_area_ratio", (Number($("#ctrl-area").value) / 100.0).toFixed(4));
  fd.append("clip_relabel", $("#ctrl-relabel").checked ? "true" : "false");
  fd.append("batched_regions", $("#ctrl-batched").checked ? "true" : "false");
  fd.append("score_with_clip", $("#ctrl-clip").checked ? "true" : "false");

  showLoading("Running ViT captioner & Faster R-CNN…");
  try {
    const resp = await fetch("/api/analyze", { method: "POST", body: fd });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "Analysis failed.");
    state.lastResult = data;
    state.activeRegionId = null;
    renderResult(data);
  } catch (err) {
    showAnalyzeErr(err.message);
  } finally {
    hideLoading();
  }
}

$("#analyze-btn").addEventListener("click", runAnalyze);
$("#url-input").addEventListener("keydown", (e) => {
  if (e.key === "Enter") runAnalyze();
});

// Render interactive bounding boxes SVG
function renderBboxesSvg() {
  const data = state.lastResult;
  const svg = $("#bbox-svg");
  if (!data) return;

  const w = data.image_size.width;
  const h = data.image_size.height;
  svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
  svg.setAttribute("preserveAspectRatio", "xMidYMid meet");

  if (!$("#toggle-boxes").checked) {
    svg.innerHTML = "";
    return;
  }

  const showPadded = $("#toggle-padded").checked;
  const fontSize = Math.max(11, Math.round(Math.min(w, h) * 0.036));
  const padX = Math.round(fontSize * 0.45);
  const tagH = Math.round(fontSize * 1.45);

  const parts = data.regions.map((r, idx) => {
    const color = BOX_COLORS[idx % BOX_COLORS.length];
    const [x1, y1, x2, y2] = r.box;
    const [px1, py1, px2, py2] = r.padded_box;
    const isActive = state.activeRegionId === r.region_id;
    const isDimmed = state.activeRegionId !== null && !isActive;

    const refinedMark = r.label_refined ? " *" : "";
    const label = `[${r.region_id}] ${r.label}${refinedMark} ${r.score.toFixed(2)}`;
    const tagW = Math.round(label.length * fontSize * 0.62 + padX * 2);
    const ty = y1 - tagH - 2 >= 0 ? y1 - tagH - 2 : y1 + 2;
    const tx = Math.max(0, Math.min(x1, w - tagW));

    const paddedRect = showPadded
      ? `<rect class="bbox-padded" x="${px1}" y="${py1}" width="${px2 - px1}" height="${py2 - py1}" stroke="${color}" rx="4" />`
      : "";

    return `
      <g class="bbox-group ${isActive ? "active" : ""} ${isDimmed ? "dimmed" : ""}"
         data-region-id="${r.region_id}">
        ${paddedRect}
        <rect class="bbox-rect" x="${x1}" y="${y1}" width="${x2 - x1}" height="${y2 - y1}"
              stroke="${color}" fill="${color}" rx="3" />
        <rect x="${tx}" y="${ty}" width="${tagW}" height="${tagH}" fill="${color}" rx="3" />
        <text x="${tx + padX}" y="${ty + tagH - Math.round(fontSize * 0.34)}"
              fill="#ffffff" font-size="${fontSize}" font-weight="700"
              font-family="Inter, Segoe UI, sans-serif">${escHtml(label)}</text>
      </g>`;
  });

  svg.innerHTML = parts.join("");

  svg.querySelectorAll(".bbox-group").forEach((g) => {
    const rid = Number(g.dataset.regionId);
    g.addEventListener("mouseenter", () => highlightRegion(rid));
    g.addEventListener("mouseleave", () => highlightRegion(null));
  });
}

function highlightRegion(regionId) {
  state.activeRegionId = regionId;
  $$("#bbox-svg .bbox-group").forEach((g) => {
    const rid = Number(g.dataset.regionId);
    g.classList.toggle("active", regionId === rid);
    g.classList.toggle("dimmed", regionId !== null && regionId !== rid);
  });
  $$("#regions-list .region-card").forEach((c) => {
    c.classList.toggle("active", Number(c.dataset.regionId) === regionId);
  });
}

$("#toggle-boxes").addEventListener("change", renderBboxesSvg);
$("#toggle-padded").addEventListener("change", renderBboxesSvg);

function renderResult(data) {
  $("#empty-stage").classList.add("hidden");
  $("#results-stage").classList.remove("hidden");

  $("#res-source").textContent = data.source;
  $("#res-meta").textContent =
    `${data.model_label} · ${data.precision.toUpperCase()} · B=${data.num_beams} · ` +
    `${data.image_size.width}×${data.image_size.height}px`;

  const imgEl = $("#res-image");
  imgEl.src = data.original_image;
  imgEl.onload = () => renderBboxesSvg();
  renderBboxesSvg();

  $("#res-global-caption").textContent = data.global_caption;

  const clipPill = $("#res-global-clip");
  if (data.global_clip_score !== null && data.global_clip_score !== undefined) {
    clipPill.textContent = `CLIPScore: ${data.global_clip_score.toFixed(3)}`;
    clipPill.classList.remove("hidden");
    $("#stat-clip").textContent = data.global_clip_score.toFixed(3);
  } else {
    clipPill.classList.add("hidden");
    $("#stat-clip").textContent = "—";
  }

  // Human refs (when viewing a Flickr8k sample)
  const refsWrap = $("#res-human-refs");
  if (data.human_references && data.human_references.length) {
    $("#res-human-refs-list").innerHTML = data.human_references
      .map((c) => `<li>${escHtml(c)}</li>`)
      .join("");
    refsWrap.classList.remove("hidden");
  } else {
    refsWrap.classList.add("hidden");
  }

  // Stats strip & latency bar
  const t = data.timings_ms || {};
  const total = Math.max(t.total || 0.01, 0.01);
  const gMs = t.global_caption || 0;
  const dMs = t.detection || 0;
  const rMs = t.region_caption || 0;

  $("#stat-regions").textContent = data.num_regions;
  $("#stat-latency").textContent = `${total.toFixed(0)} ms`;
  $("#stat-vram").textContent = `${Number(data.peak_vram_mb).toFixed(0)} MiB`;

  $("#lat-global").style.width = `${(gMs / total) * 100}%`;
  $("#lat-detect").style.width = `${(dMs / total) * 100}%`;
  $("#lat-region").style.width = `${(rMs / total) * 100}%`;
  $("#latency-legend").innerHTML = `
    <span><i class="dot" style="background:#38bdf8"></i>Global Caption: <strong>${gMs.toFixed(1)} ms</strong></span>
    <span><i class="dot" style="background:#fbbf24"></i>Faster R-CNN Detect: <strong>${dMs.toFixed(1)} ms</strong></span>
    <span><i class="dot" style="background:#fb7185"></i>Region Captions: <strong>${rMs.toFixed(1)} ms</strong></span>
  `;

  // Region Cards
  $("#region-count-pill").textContent = data.regions.length;
  const listEl = $("#regions-list");
  if (!data.regions.length) {
    listEl.innerHTML = `<div class="hint-text">No objects exceeded confidence threshold &tau;=${data.settings.score_threshold.toFixed(2)}. Lower &tau; to propose more regions.</div>`;
  } else {
    listEl.innerHTML = data.regions
      .map((r, idx) => {
        const color = BOX_COLORS[idx % BOX_COLORS.length];
        const clipTxt =
          r.clip_score !== undefined && r.clip_score !== null
            ? `<span>CLIP: <strong>${r.clip_score.toFixed(3)}</strong></span>`
            : "";
        const relabelBadge =
          r.label_refined && r.original_label
            ? `<span class="relabel-badge" title="CLIP refined COCO label '${escHtml(r.original_label)}' to '${escHtml(r.label)}'">was ${escHtml(r.original_label)}</span>`
            : "";
        return `
          <div class="region-card" data-region-id="${r.region_id}" style="border-left-color:${color}">
            <img class="region-crop" src="${r.crop_thumbnail}" alt="${escHtml(r.label)}" />
            <div class="region-body">
              <div class="region-head">
                <span style="color:${color}">[${r.region_id}] ${escHtml(r.label)}${relabelBadge}</span>
                <span>conf ${r.score.toFixed(2)}</span>
              </div>
              <div class="region-caption">${escHtml(r.caption)}</div>
              <div class="region-meta">
                <span>box [${r.box.join(", ")}]</span>
                ${clipTxt}
              </div>
            </div>
          </div>`;
      })
      .join("");

    listEl.querySelectorAll(".region-card").forEach((card) => {
      const rid = Number(card.dataset.regionId);
      card.addEventListener("mouseenter", () => highlightRegion(rid));
      card.addEventListener("mouseleave", () => highlightRegion(null));
    });
  }

  // Raw JSON (strip huge base64 fields for readability)
  const cleanJson = { ...data };
  delete cleanJson.original_image;
  delete cleanJson.annotated_png;
  cleanJson.regions = (data.regions || []).map(({ crop_thumbnail, ...rest }) => rest);
  $("#raw-json").textContent = JSON.stringify(cleanJson, null, 2);

  // Scroll smoothly so both the annotated image and captions are centered in view
  $("#results-stage").scrollIntoView({ behavior: "smooth", block: "start" });
}

// Download buttons
$("#dl-png-btn").addEventListener("click", () => {
  if (!state.lastResult) return;
  downloadDataUrl(state.lastResult.annotated_png, "scene_annotated.png");
});
$("#dl-json-btn").addEventListener("click", () => {
  if (!state.lastResult) return;
  const cleanJson = { ...state.lastResult };
  delete cleanJson.original_image;
  delete cleanJson.annotated_png;
  cleanJson.regions = (state.lastResult.regions || []).map(({ crop_thumbnail, ...rest }) => rest);
  const blob = new Blob([JSON.stringify(cleanJson, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  downloadDataUrl(url, "scene_result.json");
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});

// ==================== COMPARE MODELS ====================
$("#cmp-file-input").addEventListener("change", (e) => {
  const f = e.target.files[0];
  if (!f) return;
  state.cmpUploadedFile = f;
  $("#cmp-url-input").value = "";
  $("#cmp-selected-info").textContent = `Using uploaded file: ${f.name}`;
});
$("#cmp-url-input").addEventListener("input", () => {
  const v = $("#cmp-url-input").value.trim();
  if (v) {
    state.cmpUploadedFile = null;
    $("#cmp-selected-info").textContent = `Using image URL: ${v}`;
  }
});
$("#cmp-url-input").addEventListener("keydown", (e) => {
  if (e.key === "Enter") runCompare();
});
$("#cmp-sample-idx").addEventListener("input", () => {
  state.cmpUploadedFile = null;
  $("#cmp-url-input").value = "";
  $("#cmp-selected-info").textContent = `Using Flickr8k Test Sample #${$("#cmp-sample-idx").value}`;
});

async function runCompare() {
  const errEl = $("#cmp-error");
  errEl.classList.add("hidden");
  const fd = new FormData();
  const cmpUrl = $("#cmp-url-input").value.trim();
  if (state.cmpUploadedFile) {
    fd.append("file", state.cmpUploadedFile);
  } else if (cmpUrl) {
    fd.append("image_url", cmpUrl);
  } else {
    fd.append("sample_index", $("#cmp-sample-idx").value || "0");
  }
  fd.append("precision", state.precision);
  fd.append("num_beams", $("#ctrl-beams").value);
  fd.append("score_threshold", $("#ctrl-thresh").value);
  fd.append("padding_ratio", $("#ctrl-pad").value);

  showLoading("Running 3 models side-by-side…");
  try {
    const resp = await fetch("/api/compare", { method: "POST", body: fd });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "Comparison failed.");
    renderComparison(data);
  } catch (err) {
    errEl.textContent = err.message;
    errEl.classList.remove("hidden");
  } finally {
    hideLoading();
  }
}

$("#cmp-run-btn").addEventListener("click", runCompare);

function renderComparison(data) {
  $("#cmp-results").classList.remove("hidden");
  $("#cmp-orig-img").src = data.original_image;

  $("#cmp-det-thumbs").innerHTML = data.detections
    .map(
      (d) => `
      <div class="det-thumb">
        <img src="${d.crop_thumbnail}" alt="${escHtml(d.label)}" />
        <div>[${d.region_id}] ${escHtml(d.label)}</div>
      </div>`
    )
    .join("");

  const rw = $("#cmp-refs-wrap");
  if (data.human_references && data.human_references.length) {
    $("#cmp-refs-list").innerHTML = data.human_references.map((c) => `<li>${escHtml(c)}</li>`).join("");
    rw.classList.remove("hidden");
  } else {
    rw.classList.add("hidden");
  }

  const bestClip = Math.max(...data.comparisons.map((c) => c.global_clip_score || 0));
  $("#cmp-cards").innerHTML = data.comparisons
    .map((c) => {
      const isBest = (c.global_clip_score || 0) >= bestClip - 1e-6;
      const regsHtml = c.regions
        .map(
          (r) =>
            `<div><strong>[${r.region_id}] ${escHtml(r.label)}:</strong> ${escHtml(r.caption)}</div>`
        )
        .join("");
      return `
        <div class="cmp-card ${isBest ? "best" : ""}">
          <div class="row-gap" style="justify-content:space-between">
            <strong>${escHtml(c.model_label)}</strong>
            ${c.badge ? `<span class="cmp-badge">${escHtml(c.badge)}</span>` : ""}
          </div>
          <div class="cmp-caption">${escHtml(c.global_caption)}</div>
          <div class="row-gap wrap hint-text">
            <span>CLIP: <strong>${(c.global_clip_score || 0).toFixed(3)}</strong></span>
            <span>Total: <strong>${(c.timings_ms.total || 0).toFixed(0)} ms</strong></span>
            <span>VRAM: <strong>${c.peak_vram_mb.toFixed(0)} MiB</strong></span>
          </div>
          <div class="cmp-regions">${regsHtml || "<em>No detected regions</em>"}</div>
        </div>`;
    })
    .join("");
}

// ==================== FLICKR8K EXPLORER ====================
async function loadExplorer(offset) {
  state.explorerOffset = Math.max(0, offset);
  $("#exp-page-info").textContent = "Loading…";
  const resp = await fetch(`/api/samples?offset=${state.explorerOffset}&limit=${state.explorerLimit}`);
  const data = await resp.json();
  state.explorerTotal = data.total;
  state.explorerLoaded = true;

  const end = Math.min(data.offset + data.items.length, data.total);
  $("#exp-page-info").textContent = `${data.offset + 1}–${end} of ${data.total}`;
  $("#exp-prev").disabled = data.offset <= 0;
  $("#exp-next").disabled = end >= data.total;

  $("#explorer-grid").innerHTML = data.items
    .map(
      (item) => `
      <div class="exp-card">
        <img src="${item.thumbnail}" alt="Sample ${item.index}" loading="lazy" />
        <div class="exp-body">
          <div class="exp-idx">Test #${item.index} &middot; ${item.width}&times;${item.height}</div>
          <div class="exp-cap">${escHtml(item.captions[0] || "")}</div>
          <div class="row-gap">
            <button class="btn btn-primary btn-sm" style="flex:1" data-exp-analyze="${item.index}">Analyze</button>
            <button class="btn btn-ghost btn-sm" data-exp-compare="${item.index}">Compare</button>
          </div>
        </div>
      </div>`
    )
    .join("");

  $$("[data-exp-analyze]").forEach((btn) =>
    btn.addEventListener("click", () => {
      $("#sample-idx-input").value = btn.dataset.expAnalyze;
      setInputMode("sample");
      switchTab("analyze");
      runAnalyze();
    })
  );
  $$("[data-exp-compare]").forEach((btn) =>
    btn.addEventListener("click", () => {
      $("#cmp-sample-idx").value = btn.dataset.expCompare;
      state.cmpUploadedFile = null;
      switchTab("compare");
      runCompare();
    })
  );
}

$("#exp-prev").addEventListener("click", () => loadExplorer(state.explorerOffset - state.explorerLimit));
$("#exp-next").addEventListener("click", () => loadExplorer(state.explorerOffset + state.explorerLimit));

// ==================== BENCHMARKS ====================
function makeTable(headers, rows, highlightFn) {
  return `
    <div class="bench-table-wrap">
      <table class="bench-table">
        <thead><tr>${headers.map((h) => `<th>${escHtml(h)}</th>`).join("")}</tr></thead>
        <tbody>
          ${rows
            .map(
              (r, idx) =>
                `<tr class="${highlightFn && highlightFn(r, idx) ? "highlight-row" : ""}">
                  ${r.map((cell) => `<td>${escHtml(cell)}</td>`).join("")}
                </tr>`
            )
            .join("")}
        </tbody>
      </table>
    </div>`;
}

async function loadBenchmarks() {
  const resp = await fetch("/api/benchmarks");
  const data = await resp.json();
  state.benchmarksLoaded = true;
  const s = data.summary;
  const container = $("#bench-content");

  if (!s) {
    container.innerHTML = `<div class="panel">No benchmark summary found in results/metrics/.</div>`;
    return;
  }

  const modelsTbl = makeTable(
    ["Model", "BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "ROUGE-L", "CIDEr-D", "CLIPScore", "ms/img", "VRAM (MiB)"],
    (s.model_comparison || []).map((m) => [
      m.label,
      m["BLEU-1"].toFixed(4), m["BLEU-2"].toFixed(4), m["BLEU-3"].toFixed(4), m["BLEU-4"].toFixed(4),
      m["ROUGE-L"].toFixed(4), m.CIDEr.toFixed(4), (m.CLIPScore || 0).toFixed(4),
      m.latency_ms_per_img.toFixed(2), m.peak_vram_mb.toFixed(1),
    ]),
    (r) => String(r[0]).includes("Fine-Tuned")
  );

  const precTbl = makeTable(
    ["Precision", "BLEU-4", "CIDEr-D", "ROUGE-L", "CLIPScore", "ms/img", "img/s", "VRAM (MiB)"],
    (s.precision_ablation || []).map((m) => [
      m.label, m["BLEU-4"].toFixed(4), m.CIDEr.toFixed(4), m["ROUGE-L"].toFixed(4),
      (m.CLIPScore || 0).toFixed(4), m.latency_ms_per_img.toFixed(2),
      m.throughput_img_per_sec.toFixed(2), m.peak_vram_mb.toFixed(1),
    ]),
    (r) => String(r[0]).includes("FP16")
  );

  const regTbl = makeTable(
    ["Mode", "Global ms", "Detect ms", "Region ms", "Total ms/img", "ms/Region", "VRAM (MiB)", "Region Speedup"],
    (s.region_inference_benchmark || []).map((r) => [
      r.mode, r.global_ms.toFixed(1), r.detect_ms.toFixed(1), r.region_ms.toFixed(1),
      r.total_ms_per_img.toFixed(1), r.ms_per_region.toFixed(1), r.peak_vram_mb.toFixed(1),
      `${r.region_speedup.toFixed(2)}×`,
    ]),
    (r) => r[0] === "FP16 Batched"
  );

  const figsHtml = (data.figures || [])
    .map(
      (f) => `
      <div class="fig-card" data-fig-url="${escHtml(f.url)}" data-fig-title="${escHtml(f.title)}">
        <img src="${escHtml(f.url)}" alt="${escHtml(f.title)}" loading="lazy" />
        <div class="fig-title">${escHtml(f.title)}</div>
      </div>`
    )
    .join("");

  container.innerHTML = `
    <div class="panel">
      <h2 class="panel-title">Global Captioning — Flickr8k Held-Out Test Split (n=${s.num_test_samples}, ${escHtml(s.device_info.gpu_name)})</h2>
      ${modelsTbl}
    </div>
    <div class="panel">
      <h2 class="panel-title">Precision Ablation (FP32 vs. FP16, n=500)</h2>
      ${precTbl}
    </div>
    <div class="panel">
      <h2 class="panel-title">Dense Region Inference Optimization (60 Images, 207 Regions)</h2>
      ${regTbl}
    </div>
    <div class="panel">
      <h2 class="panel-title">Evaluation Figures &amp; Qualitative Showcase (click to expand)</h2>
      <div class="figures-grid">${figsHtml}</div>
    </div>
  `;

  $$(".fig-card").forEach((card) =>
    card.addEventListener("click", () => {
      $("#lightbox-img").src = card.dataset.figUrl;
      $("#lightbox-caption").textContent = card.dataset.figTitle;
      $("#lightbox").classList.remove("hidden");
    })
  );
}

// Lightbox close
$("#lightbox-close").addEventListener("click", () => $("#lightbox").classList.add("hidden"));
$("#lightbox").addEventListener("click", (e) => {
  if (e.target === $("#lightbox")) $("#lightbox").classList.add("hidden");
});

bootHealth();
