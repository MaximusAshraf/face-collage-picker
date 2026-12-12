// Collage Picker — runs entirely in the browser.
// Engine (faces.js + hframe.html) is the same one used in the Together 11 photo wall / photo booth:
//   face-api SSD finds faces, Human aligns them, ArcFace MobileFaceNet gives a 512-number fingerprint.
import { loadNets, loadBitmap, toCanvas, embedCanvases, dist, distFromPct, onModelProgress } from "./faces.js";

const $ = (id) => document.getElementById(id);
const DETECT_SIDE = 1280;       // photos are shrunk to this for face detection only
const BACKGROUND_FRAC = 0.4;    // faces smaller than 40% of the biggest one are not "subjects"
const CROWD_FRAC = 0.25;        // ...but faces >= 25% of the biggest still count towards "crowd"
const IMG_EXT = /\.(jpe?g|png|webp|bmp|gif|avif)$/i;
const TIER_LABEL = [
  "ممتازة + شخص جديد", "ممتازة بس وشوشها اتشافت", "كويسة (مجموعة أكبر/وضوح أقل)", "فيها وش بس مش مثالية", "من غير وش (تعبئة)",
  "شبه صورة تانية (تعبئة أخيرة)",
];

const state = { files: [], infos: new Map(), picked: [], cancel: false, running: false };

// ---------------------------------------------------------------- file picking
const imagesOnly = (list) => [...list].filter((f) => f.type.startsWith("image/") || IMG_EXT.test(f.name));
function setFiles(list) {
  state.files = imagesOnly(list).sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }));
  $("found").textContent = state.files.length ? `لقيت ${state.files.length} صورة` : "مفيش صور في الاختيار ده";
  $("go").disabled = !state.files.length;
}
$("pickDir").onchange = (e) => setFiles(e.target.files);
$("pickFiles").onchange = (e) => setFiles(e.target.files);

async function readEntries(entry, out) {
  if (entry.isFile) { await new Promise((r) => entry.file((f) => { out.push(f); r(); }, r)); return; }
  const reader = entry.createReader();
  for (;;) {
    const batch = await new Promise((res, rej) => reader.readEntries(res, rej));
    if (!batch.length) break;
    for (const e of batch) await readEntries(e, out);
  }
}
const drop = $("drop");
["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", async (e) => {
  const out = [];
  const items = [...(e.dataTransfer.items || [])];
  if (items.length && items[0].webkitGetAsEntry) {
    for (const it of items) { const en = it.webkitGetAsEntry(); if (en) await readEntries(en, out); }
  } else out.push(...e.dataTransfer.files);
  setFiles(out);
});

// ---------------------------------------------------------------- analysis (one pass per photo, cached)
const dimOf = (s) => ({ w: s.naturalWidth || s.width, h: s.naturalHeight || s.height });
const keyOf = (f) => `${f.name}|${f.size}|${f.lastModified}`;

// Laplacian variance of a 128x128 gray version of the face (same measure as the desktop version)
const sharpCanvas = document.createElement("canvas");
sharpCanvas.width = sharpCanvas.height = 128;
function sharpness(src, x, y, w, h) {
  const g = sharpCanvas.getContext("2d", { willReadFrequently: true });
  g.imageSmoothingQuality = "high";
  g.drawImage(src, Math.max(0, x), Math.max(0, y), Math.max(8, w), Math.max(8, h), 0, 0, 128, 128);
  const d = g.getImageData(0, 0, 128, 128).data, gray = new Float32Array(128 * 128);
  for (let i = 0; i < gray.length; i++) gray[i] = 0.299 * d[i * 4] + 0.587 * d[i * 4 + 1] + 0.114 * d[i * 4 + 2];
  let n = 0, sum = 0, sq = 0;
  for (let yy = 1; yy < 127; yy++) for (let xx = 1; xx < 127; xx++) {
    const i = yy * 128 + xx;
    const l = gray[i - 1] + gray[i + 1] + gray[i - 128] + gray[i + 128] - 4 * gray[i];
    sum += l; sq += l * l; n++;
  }
  const mean = sum / n;
  return sq / n - mean * mean;
}

// Square window along the long axis that keeps every subject inside (or null-fit => centred on them)
function squareWindow(W, H, boxes, ref) {
  const s = Math.min(W, H);
  if (!boxes.length) return { x0: Math.floor((W - s) / 2), y0: Math.floor((H - s) / 2), s, fits: true };
  const horiz = W >= H;
  const lo = Math.min(...boxes.map((b) => (horiz ? b.x : b.y)));
  const hi = Math.max(...boxes.map((b) => (horiz ? b.x + b.w : b.y + b.h)));
  const total = horiz ? W : H, pad = 0.15 * ref;
  const start = Math.min(Math.max((lo + hi) / 2 - s / 2, 0), total - s);
  const fits = (lo - pad >= start && hi + pad <= start + s) || (lo >= start && hi <= start + s);
  return horiz ? { x0: Math.floor(start), y0: 0, s, fits } : { x0: 0, y0: Math.floor(start), s, fits };
}

// Near-duplicate fingerprint: 16x16 colour thumbnail, normalised so that a dot product = Pearson correlation.
const fpCanvas = document.createElement("canvas");
fpCanvas.width = fpCanvas.height = 16;
function fingerprint(src) {
  const g = fpCanvas.getContext("2d", { willReadFrequently: true });
  g.imageSmoothingQuality = "high";
  g.drawImage(src, 0, 0, 16, 16);
  const d = g.getImageData(0, 0, 16, 16).data, v = new Float32Array(768);
  for (let i = 0, k = 0; i < 256; i++) { v[k++] = d[i * 4]; v[k++] = d[i * 4 + 1]; v[k++] = d[i * 4 + 2]; }
  let m = 0; for (const x of v) m += x; m /= v.length;
  let n = 0; for (let i = 0; i < v.length; i++) { v[i] -= m; n += v[i] * v[i]; }
  n = Math.sqrt(n) || 1;
  for (let i = 0; i < v.length; i++) v[i] /= n;
  return v;
}
const similarity = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };

async function analyse(file) {
  const info = { file, name: file.name, size: file.size };
  let bmp;
  try { bmp = await loadBitmap(file); } catch { return { ...info, error: "unreadable" }; }
  const { w: W, h: H } = dimOf(bmp);
  const canvas = toCanvas(bmp, DETECT_SIDE);
  if (bmp.close) bmp.close();
  const scale = canvas.width / W, short = Math.min(W, H);
  info.thumb = fingerprint(canvas);
  Object.assign(info, { W, H, short, nFaces: 0, nVisible: 0, nFar: 0, nMain: 0, faceFrac: 0, sharp: 0, maxScore: 0, boxes: [] });

  const f = window.faceapi;
  let dets = [];
  try { dets = await f.detectAllFaces(canvas, new f.SsdMobilenetv1Options({ minConfidence: 0.5, maxResults: 150 })); } catch (e) { console.warn(e); }
  info.nFaces = dets.length;
  if (!dets.length) { info.win = squareWindow(W, H, [], 0); return info; }

  const sizes = dets.map((d) => Math.max(d.box.width, d.box.height) / scale);
  const ref = Math.max(...sizes);
  info.nVisible = sizes.filter((s) => s >= CROWD_FRAC * ref).length;
  info.nFar = sizes.filter((s) => s >= 0.08 * ref).length;
  const main = dets.filter((d, i) => sizes[i] >= BACKGROUND_FRAC * ref);
  info.nMain = main.length;
  info.faceFrac = ref / short;
  info.maxScore = Math.max(...main.map((d) => d.score));
  info.boxes = main.map((d) => ({ x: d.box.x / scale, y: d.box.y / scale, w: d.box.width / scale, h: d.box.height / scale }));
  info.sharp = main.reduce((a, d) => a + sharpness(canvas, d.box.x, d.box.y, d.box.width, d.box.height), 0) / main.length;
  info.win = squareWindow(W, H, info.boxes, ref);
  info.score = 0.5 * Math.min(info.sharp / 400, 1) + 0.3 * Math.min(info.faceFrac / 0.3, 1) + 0.2 * (main.reduce((a, d) => a + d.score, 0) / main.length);
  return info;
}

// ---------------------------------------------------------------- fingerprints for the people in a photo (lazy, from the original pixels)
async function fingerprints(info) {
  if (info.descs) return info.descs;
  const bmp = await loadBitmap(info.file);
  const crops = info.boxes.map((b) => {
    const cx = b.x + b.w / 2, cy = b.y + b.h / 2, sz = Math.max(b.w, b.h) * 1.7;
    const c = document.createElement("canvas"); c.width = c.height = 256;
    const g = c.getContext("2d"); g.imageSmoothingQuality = "high";
    g.drawImage(bmp, cx - sz / 2, cy - sz / 2, sz, sz, 0, 0, 256, 256);
    return c;
  });
  if (bmp.close) bmp.close();
  info.descs = (await embedCanvases(crops)).filter(Boolean);
  return info.descs;
}

// ---------------------------------------------------------------- selection: best first, then fill with the next best until N
async function select(opt, status, infos) {
  const all = infos.filter((i) => !i.error);
  const strict = (i) => i.nMain > 0 && i.short >= opt.minRes && i.nVisible <= opt.maxPeople && i.nFar <= 2 * opt.maxPeople &&
    i.faceFrac * 100 >= opt.minFace && i.maxScore >= 0.9 && i.sharp >= opt.minSharp && i.win.fits;
  const cands = all.filter(strict).sort((a, b) => b.score - a.score);
  const thr = distFromPct(opt.same);
  const known = [];
  const tierOf = new Map();
  let fresh = 0;
  for (let k = 0; k < cands.length; k++) {
    const c = cands[k];
    if (fresh >= opt.target) { tierOf.set(c, 1); continue; }   // already enough perfect photos
    status(`أتأكد من الوشوش الجديدة… ${k + 1}/${cands.length}`, k / cands.length);
    const d = await fingerprints(c);
    if (!d.length) { tierOf.set(c, 3); continue; }             // face model could not confirm a real face
    const isNew = d.filter((x) => !known.length || known.every((y) => dist(x, y) > thr));
    if (isNew.length) { known.push(...isNew); tierOf.set(c, 0); fresh++; } else tierOf.set(c, 1);
    if (k % 3 === 2) await new Promise((r) => setTimeout(r));
  }
  for (const i of all) {
    if (tierOf.has(i)) continue;
    let t;
    if (!i.nFaces) t = 4;
    else if (i.nVisible <= 12 && i.sharp >= opt.minSharp * 0.5 && i.faceFrac >= 0.05) t = 2;
    else t = 3;
    tierOf.set(i, t);
  }
  const rank = (i) => (i.score || 0) - (i.win.fits ? 0 : 0.3);
  const order = all.slice().sort((a, b) => tierOf.get(a) - tierOf.get(b) || rank(b) - rank(a) || b.size - a.size);
  // never take two shots of the same scene while there are other photos to choose from;
  // look-alikes are only used at the very end, if the target still isn't reached
  const dupThr = opt.dup / 100;
  const chosen = [], twins = [];
  for (const i of order) {
    if (chosen.length >= opt.target) break;
    if (chosen.some((c) => similarity(c.info.thumb, i.thumb) >= dupThr)) twins.push({ info: i, tier: 5 });
    else chosen.push({ info: i, tier: tierOf.get(i) });
  }
  const picked = chosen.concat(twins.slice(0, opt.target - chosen.length));
  return { picked, total: all.length, known: known.length, twins: twins.length };
}

// ---------------------------------------------------------------- rendering
async function drawSquare(info, ctx, dx, dy, size) {
  const bmp = await loadBitmap(info.file);
  const { x0, y0, s } = info.win;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(bmp, x0, y0, s, s, dx, dy, size, size);
  if (bmp.close) bmp.close();
}
function layout(n, tile) {
  const cols = Math.ceil(Math.sqrt(n)), rows = Math.ceil(n / cols);
  let T = tile;
  const maxArea = 150e6, maxSide = 16000;
  while ((cols * T) * (rows * T) > maxArea || cols * T > maxSide || rows * T > maxSide) T = Math.floor(T * 0.92);
  return { cols, rows, T };
}
async function renderCollage(picked, tile, status, isCancelled) {
  const n = picked.length, { cols, rows, T } = layout(n, tile);
  const c = document.createElement("canvas"); c.width = cols * T; c.height = rows * T;
  const ctx = c.getContext("2d"); ctx.fillStyle = "#111"; ctx.fillRect(0, 0, c.width, c.height);
  const lastCount = n - (rows - 1) * cols, lastOffset = Math.floor((cols - lastCount) * T / 2);   // centre the short last row
  let done = 0, next = 0;
  async function worker() {
    while (next < n && !isCancelled()) {
      const i = next++;
      const r = Math.floor(i / cols), col = i % cols;
      const dx = col * T + (r === rows - 1 ? lastOffset : 0);
      try { await drawSquare(picked[i].info, ctx, dx, r * T, T); } catch (e) { console.warn("draw failed", picked[i].info.name, e); }
      status(`برسم الكولاج… ${++done}/${n}`, done / n);
    }
  }
  await Promise.all([worker(), worker(), worker(), worker()]);
  return { canvas: c, cols, rows, T };
}

// ---------------------------------------------------------------- tiny ZIP writer (store only)
const crcTable = (() => { const t = new Uint32Array(256); for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; t[n] = c >>> 0; } return t; })();
const crc32 = (u8) => { let c = 0xffffffff; for (let i = 0; i < u8.length; i++) c = crcTable[(c ^ u8[i]) & 255] ^ (c >>> 8); return (c ^ 0xffffffff) >>> 0; };
function makeZip(entries) {   // [{name, data:Uint8Array}]
  const enc = new TextEncoder(), parts = [], central = []; let off = 0;
  for (const e of entries) {
    const name = enc.encode(e.name), crc = crc32(e.data), sz = e.data.length;
    const h = new DataView(new ArrayBuffer(30));
    h.setUint32(0, 0x04034b50, true); h.setUint16(4, 20, true); h.setUint16(6, 0x0800, true); h.setUint16(8, 0, true);
    h.setUint32(14, crc, true); h.setUint32(18, sz, true); h.setUint32(22, sz, true); h.setUint16(26, name.length, true);
    parts.push(h.buffer, name, e.data);
    const ch = new DataView(new ArrayBuffer(46));
    ch.setUint32(0, 0x02014b50, true); ch.setUint16(4, 20, true); ch.setUint16(6, 20, true); ch.setUint16(8, 0x0800, true);
    ch.setUint32(16, crc, true); ch.setUint32(20, sz, true); ch.setUint32(24, sz, true); ch.setUint16(28, name.length, true); ch.setUint32(42, off, true);
    central.push(ch.buffer, name);
    off += 30 + name.length + sz;
  }
  let csz = 0; for (const p of central) csz += p.byteLength;
  const end = new DataView(new ArrayBuffer(22));
  end.setUint32(0, 0x06054b50, true); end.setUint16(8, entries.length, true); end.setUint16(10, entries.length, true);
  end.setUint32(12, csz, true); end.setUint32(16, off, true);
  return new Blob([...parts, ...central, end.buffer], { type: "application/zip" });
}

// ---------------------------------------------------------------- UI glue
function setProgress(text, frac) {
  $("progress").hidden = false;
  $("phase").textContent = text;
  if (frac != null) $("bar").style.width = Math.round(frac * 100) + "%";
}
function options() {
  const n = (id) => Number($(id).value);
  return { target: Math.max(1, n("target")), maxPeople: n("maxPeople"), minFace: n("minFace"), minSharp: n("minSharp"),
    minRes: n("minRes"), same: n("same"), dup: n("dup"), tile: n("tile") };
}
const download = (blob, name) => { const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 4000); };

async function run() {
  if (state.running || !state.files.length) return;
  state.running = true; state.cancel = false;
  $("go").disabled = true; $("stop").hidden = false; $("result").hidden = true;
  const opt = options();
  try {
    onModelProgress((p) => { if (!p.ready) setProgress(`بحمّل نماذج الوشوش… ${p.pct}% (${p.doneMB.toFixed(0)}/${p.totalMB.toFixed(0)}MB)`, p.pct / 100); });
    setProgress("بحمّل نماذج الوشوش…", 0);
    await loadNets(["ssd", "rec"]);

    const todo = state.files.filter((f) => !state.infos.has(keyOf(f)));
    const t0 = performance.now();
    for (let i = 0; i < todo.length; i++) {
      if (state.cancel) throw new Error("cancelled");
      const f = todo[i];
      let info;
      try { info = await analyse(f); } catch (e) { console.warn(f.name, e); info = { file: f, name: f.name, size: f.size, error: String(e) }; }
      state.infos.set(keyOf(f), info);
      const eta = ((performance.now() - t0) / (i + 1)) * (todo.length - i - 1) / 1000;
      setProgress(`بحلّل الصور… ${i + 1}/${todo.length}  (باقي ~${Math.ceil(eta)} ثانية)`, (i + 1) / todo.length);
      if (i % 2) await new Promise((r) => setTimeout(r));
    }
    // only photos from the current selection take part (the cache may hold older ones)
    const sel = await select(opt, setProgress, state.files.map((f) => state.infos.get(keyOf(f))).filter(Boolean));
    state.picked = sel.picked;

    const { canvas, cols, rows, T } = await renderCollage(sel.picked, opt.tile, setProgress, () => state.cancel);
    if (state.cancel) throw new Error("cancelled");
    setProgress("بجهّز الصورة النهائية…", 1);
    const blob = await new Promise((r) => canvas.toBlob(r, "image/jpeg", 0.92));
    state.collageBlob = blob;
    const url = URL.createObjectURL(blob);
    $("preview").src = url; $("dlCollage").href = url;

    const counts = [0, 0, 0, 0, 0, 0];
    sel.picked.forEach((p) => counts[p.tier]++);
    const short = sel.picked.length < opt.target;
    $("summary").textContent = `الكولاج: ${sel.picked.length} صورة (${cols}×${rows} · ${cols * T}×${rows * T}px)` +
      (short ? ` — الفولدر فيه ${sel.total} صورة بس` : "");
    $("tiers").innerHTML = counts.map((c, i) => (c ? `<span>${TIER_LABEL[i]}: <b>${c}</b></span>` : "")).join("") +
      `<span>أشخاص مختلفين اتميّزوا: <b>${sel.known}</b></span>`;
    $("zipStatus").textContent = "";
    $("result").hidden = false;
    setProgress("خلصنا ✅", 1);
  } catch (e) {
    if (String(e.message) === "cancelled") setProgress("اتوقف.", null);
    else { console.error(e); setProgress("حصل خطأ: " + (e.message || e), null); }
  } finally {
    state.running = false; $("go").disabled = false; $("stop").hidden = true;
  }
}
$("go").onclick = run;
$("stop").onclick = () => { state.cancel = true; };

$("dlZip").onclick = async () => {
  if (!state.picked.length) return;
  $("dlZip").disabled = true;
  try {
    const entries = [];
    for (let i = 0; i < state.picked.length; i++) {
      const info = state.picked[i].info, size = Math.min(1024, info.win.s);
      const c = document.createElement("canvas"); c.width = c.height = size;
      await drawSquare(info, c.getContext("2d"), 0, 0, size);
      const blob = await new Promise((r) => c.toBlob(r, "image/jpeg", 0.93));
      entries.push({ name: `${String(i + 1).padStart(4, "0")}_${info.name.replace(/\.[^.]+$/, "")}.jpg`, data: new Uint8Array(await blob.arrayBuffer()) });
      $("zipStatus").textContent = `بجهّز الصور المربعة… ${i + 1}/${state.picked.length}`;
      if (i % 5 === 4) await new Promise((r) => setTimeout(r));
    }
    download(makeZip(entries), "squares.zip");
    $("zipStatus").textContent = "";
  } finally { $("dlZip").disabled = false; }
};
$("dlCsv").onclick = () => {
  const rows = [["rank", "file", "level", "people", "sharpness", "face_size_pct"]];
  state.picked.forEach((p, i) => rows.push([i + 1, p.info.name, TIER_LABEL[p.tier], p.info.nMain, Math.round(p.info.sharp), Math.round(p.info.faceFrac * 100)]));
  download(new Blob(["﻿" + rows.map((r) => r.map((v) => `"${String(v).replace(/"/g, '""')}"`).join(",")).join("\n")], { type: "text/csv" }), "report.csv");
};

window.FCApp = { setFiles, run, state, options };   // handy for testing from the console
