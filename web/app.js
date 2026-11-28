"use strict";
const $ = (id) => document.getElementById(id);
const state = { file: null, run: null, view: "input", busy: false, sliceURL: null, request: 0 };
const names = { input: "Original", restored: "Restored", segmentation: "Segmentation", restoration_uncertainty: "Restoration uncertainty", segmentation_uncertainty: "Segmentation uncertainty" };
function error(message = "") { $("error").textContent = message; $("error").hidden = !message; }
function choose(file) {
  if (state.busy || !file) return;
  error();
  if (!/\.nii(\.gz)?$/i.test(file.name)) { error("Choose a .nii or .nii.gz file."); return; }
  if (file.size === 0 || file.size > 256 * 1024 * 1024) { error("Choose a non-empty file under 256 MB."); return; }
  state.file = file;
  $("file-label").textContent = file.name;
  $("run").disabled = false;
  $("status").textContent = `Selected ${(file.size / 1024 / 1024).toFixed(1)} MB. Ready to run.`;
}
$("scan-file").addEventListener("change", (event) => choose(event.target.files[0]));
for (const name of ["dragenter", "dragover", "dragleave", "drop"]) {
  $("drop-zone").addEventListener(name, (event) => {
    event.preventDefault();
    $("drop-zone").classList.toggle("dragover", name === "dragenter" || name === "dragover");
    if (name === "drop") choose(event.dataTransfer.files[0]);
  });
}
function controls(busy) {
  state.busy = busy;
  $("busy").hidden = !busy;
  $("run").disabled = busy || !state.file;
  $("sample").disabled = busy;
  $("scan-file").disabled = busy;
  for (const id of ["axis", "slice", "download-kind", "download"]) $(id).disabled = busy || !state.run;
  document.querySelectorAll("[data-view]").forEach((button) => { button.disabled = busy || !state.run; });
}
async function processScan(sample) {
  if (state.busy || (!sample && !state.file)) return;
  error(); controls(true);
  $("status").textContent = sample ? "Loading included scan and preparing outputs…" : "Uploading scan and preparing outputs…";
  try {
    const response = await fetch(sample ? "/api/sample" : `/api/analyze?filename=${encodeURIComponent(state.file.name)}`, {
      method: "POST", headers: { "X-UAR-Request": "1", "Content-Type": "application/octet-stream" }, body: sample ? null : state.file
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Processing failed.");
    state.run = data; state.view = "input";
    $("detail-name").textContent = data.name;
    $("detail-shape").textContent = data.shape.join(" × ");
    $("detail-spacing").textContent = `${data.spacing.map((n) => n.toFixed(2)).join(" × ")} mm`;
    $("rest-metric").textContent = data.metrics.mean_restoration_uncertainty.toFixed(4);
    $("seg-metric").textContent = data.metrics.mean_segmentation_uncertainty.toFixed(4);
    $("labels-metric").textContent = data.labels;
    $("empty-state").hidden = true;
    $("status").textContent = "Complete. Placeholder outputs are ready to explore.";
    updateTabs(); resetSlice();
  } catch (exc) { error(exc.message || "Cannot reach the local server. Check that app.py is running."); $("status").textContent = "Scan could not be processed."; }
  finally { controls(false); }
}
$("run").addEventListener("click", () => processScan(false));
$("sample").addEventListener("click", () => processScan(true));
function updateTabs() {
  document.querySelectorAll("[data-view]").forEach((button) => {
    const active = button.dataset.view === state.view;
    button.classList.toggle("active", active); button.setAttribute("aria-pressed", String(active));
  });
}
document.querySelectorAll("[data-view]").forEach((button) => button.addEventListener("click", () => {
  state.view = button.dataset.view; updateTabs(); renderSlice();
}));
function resetSlice() {
  const size = state.run.shape[Number($("axis").value)];
  $("slice").max = size - 1; $("slice").value = Math.floor(size / 2); $("slice-total").textContent = `/ ${size}`;
  renderSlice();
}
$("axis").addEventListener("change", resetSlice);
let timer;
$("slice").addEventListener("input", () => {
  $("slice-number").textContent = Number($("slice").value) + 1;
  clearTimeout(timer); timer = setTimeout(renderSlice, 100);
});
async function renderSlice() {
  if (!state.run) return;
  const request = ++state.request;
  const index = Number($("slice").value), axis = $("axis").value;
  $("slice-number").textContent = index + 1;
  $("viewer-title").textContent = names[state.view];
  $("slice-stamp").textContent = `${names[state.view]} · Axis ${axis} · Slice ${index + 1}`;
  $("viewer-note").textContent = state.view === "input" || state.view === "restored"
    ? "Native voxel axes; not standardized anatomical orientation. Display window uses the scan’s 1st–99th intensity percentiles."
    : "The placeholder pipeline produces all-zero maps. A black slice is expected. Native voxel axes are used.";
  try {
    const response = await fetch(`/api/runs/${state.run.id}/slice?view=${state.view}&axis=${axis}&index=${index}`);
    if (!response.ok) { const data = await response.json(); throw new Error(data.error); }
    const blob = await response.blob();
    if (request !== state.request) return;
    if (state.sliceURL) URL.revokeObjectURL(state.sliceURL);
    state.sliceURL = URL.createObjectURL(blob);
    $("slice-image").src = state.sliceURL;
    $("slice-image").alt = `${names[state.view]} MRI slice ${index + 1}, voxel axis ${axis}`;
    $("slice-image").hidden = false; $("slice-stamp").hidden = false;
  } catch (exc) { if (request === state.request) error(exc.message || "Could not load the slice."); }
}
$("download").addEventListener("click", () => {
  if (!state.run) return;
  const link = document.createElement("a");
  link.href = `/api/runs/${state.run.id}/download?kind=${$("download-kind").value}`;
  link.download = ""; link.click();
});
