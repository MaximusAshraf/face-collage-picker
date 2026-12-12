// محرك التعرف على الوشوش (بيشتغل كله جوه المتصفح - مجاني ومن غير سيرفر)
//  - كشف وشوش الجروبات (الأدمن): face-api SSD على مربعات متداخلة (مكان الوش بس)
//  - بصمة الوش (الأدمن والزائر): ArcFace MobileFaceNet (+ Human لمحاذاة الوش) جوه iframe مخفي (/hframe.html) → 512 رقم لكل وش
// بيتستخدم في الأدمن (فهرسة صور المعرض) وفي صفحة البحث (سيلفي الزائر).
const FACE_CDN = "https://cdn.jsdelivr.net/npm/@vladmandic/face-api@1.7.13";
export const DESC_LEN = 512;            // طول البصمة (بايت) - ArcFace MobileFaceNet
export const DESC_B64 = 684;            // طولها base64

let libPromise = null, ssdPromise = null, framePromise = null;

function loadScript(src) {
  return new Promise((res, rej) => {
    const s = document.createElement("script");
    s.src = src; s.async = true;
    s.onload = res; s.onerror = () => rej(new Error("مقدرتش أحمّل مكتبة التعرف على الوشوش (تأكد من النت)."));
    document.head.appendChild(s);
  });
}

async function loadFaceApi() {
  if (!libPromise) {
    libPromise = (async () => {
      if (!window.faceapi) await loadScript(FACE_CDN + "/dist/face-api.js");
      const tf = window.faceapi.tf;
      try { await tf.setBackend("webgl"); } catch {}
      try { await tf.ready(); } catch {}
      if (tf.getBackend() !== "webgl") { try { await tf.setBackend("cpu"); await tf.ready(); } catch {} }
      return window.faceapi;
    })();
    libPromise.catch(() => { libPromise = null; });
  }
  return libPromise;
}

// ---------- iframe بتاع Human (نموذج التمييز) ----------
// ---------- تقدّم تحميل النماذج (للأدمن والزائر) ----------
const progressCbs = new Set();
const prog = { frame: { done: 0, total: 30.3e6, text: "" }, ssd: { done: 0, total: 6.9e6, text: "" }, want: { frame: false, ssd: false }, ready: false };
export function onModelProgress(fn) { progressCbs.add(fn); return () => progressCbs.delete(fn); }
export const modelsReady = () => prog.ready;
function emit(text) {
  let d = 0, t = 0;
  if (prog.want.frame) { d += prog.frame.done; t += prog.frame.total; }
  if (prog.want.ssd) { d += prog.ssd.done; t += prog.ssd.total; }
  const pct = t ? Math.min(100, Math.floor(d / t * 100)) : 0;
  const info = { pct, doneMB: d / 1e6, totalMB: t / 1e6, text: text || prog.frame.text || prog.ssd.text, ready: prog.ready };
  progressCbs.forEach((f) => { try { f(info); } catch {} });
}
// تنزيل ملف بتقدّم (بيتخزّن في كاش المتصفح فاستدعاؤه تاني بيبقى فوري)
async function warm(url, expected, onBytes) {
  const resp = await fetch(url);
  if (!resp.ok) throw new Error("فشل تحميل: " + url.split("/").pop());
  const total = Number(resp.headers.get("content-length")) || expected;
  const reader = resp.body.getReader(); let got = 0;
  for (;;) { const { done, value } = await reader.read(); if (done) break; got += value.length; onBytes(Math.min(expected, Math.round(got / total * expected))); }
  onBytes(expected);
}

let frame = null, msgId = 0;
const waiting = new Map();
function ensureFrame() {
  if (frame) return frame;
  frame = document.createElement("iframe");
  frame.src = "hframe.html?v=arc3";
  frame.style.cssText = "position:fixed;width:1px;height:1px;left:-10px;top:-10px;border:0;opacity:0;pointer-events:none";
  frame.setAttribute("aria-hidden", "true");
  document.body.appendChild(frame);
  addEventListener("message", (ev) => {
    if (ev.source !== frame.contentWindow) return;
    const m = ev.data || {};
    if (m.progress) { prog.frame.done = m.progress.done; prog.frame.total = m.progress.total; prog.frame.text = m.progress.text; emit(); return; }
    const w = waiting.get(m.id);
    if (!w) return;
    waiting.delete(m.id);
    m.error ? w.rej(new Error(m.error)) : w.res(m);
  });
  return frame;
}
function callFrame(op, payload, transfer) {
  ensureFrame();
  return new Promise((res, rej) => {
    const id = ++msgId;
    waiting.set(id, { res, rej });
    const send = () => frame.contentWindow.postMessage({ id, op, ...payload }, "*", transfer || []);
    if (frame.contentWindow && frame.dataset.loaded) send();
    else frame.addEventListener("load", () => { frame.dataset.loaded = "1"; send(); }, { once: true });
  });
}

// kinds: ssd (الأدمن: كاشف الجروبات) | rec / tiny (نموذج بصمة الوش - بيتحمّل في الـ iframe)
export async function loadNets(kinds) {
  const jobs = [];
  if (kinds.includes("ssd")) {
    prog.want.ssd = true;
    if (!ssdPromise) {
      ssdPromise = (async () => {
        const parts = [[FACE_CDN + "/dist/face-api.js", 1333441], [FACE_CDN + "/model/ssd_mobilenetv1_model.bin", 5616957]];
        let base = 0;
        prog.ssd.text = "تحميل كاشف وشوش الجروبات";
        for (const [u, size] of parts) { const b0 = base; await warm(u, size, (n) => { prog.ssd.done = b0 + n; emit(); }); base += size; }
        const f = await loadFaceApi();
        await f.nets.ssdMobilenetv1.loadFromUri(FACE_CDN + "/model");
        prog.ssd.done = prog.ssd.total; emit();
      })();
      ssdPromise.catch(() => { ssdPromise = null; });
    }
    jobs.push(ssdPromise);
  }
  if (kinds.includes("rec") || kinds.includes("tiny")) {
    prog.want.frame = true;
    if (!framePromise) {
      framePromise = callFrame("init", {}).then(() => { prog.frame.done = prog.frame.total; });
      framePromise.catch(() => { framePromise = null; });
    }
    jobs.push(framePromise);
  }
  emit();
  await Promise.all(jobs);
  prog.ready = (!prog.want.ssd || !!ssdPromise) && (!prog.want.frame || !!framePromise);
  emit("جاهز");
}

// ---------- صور ----------
export async function loadBitmap(file) {
  try { return await createImageBitmap(file, { imageOrientation: "from-image" }); }
  catch {
    const url = URL.createObjectURL(file);
    try {
      const img = new Image(); img.src = url; await img.decode();
      return img;
    } finally { setTimeout(() => URL.revokeObjectURL(url), 5000); }
  }
}
const dim = (s) => ({ w: s.naturalWidth || s.videoWidth || s.width, h: s.naturalHeight || s.videoHeight || s.height });

export function toCanvas(src, maxSide) {
  const { w, h } = dim(src);
  const k = Math.min(1, maxSide / Math.max(w, h));
  const c = document.createElement("canvas");
  c.width = Math.max(1, Math.round(w * k)); c.height = Math.max(1, Math.round(h * k));
  const g = c.getContext("2d");
  g.imageSmoothingQuality = "high";
  g.drawImage(src, 0, 0, c.width, c.height);
  return c;
}

// بيصغّر الصورة ويضغطها لحد ما تدخل تحت الحد الأقصى (الحجم بالحروف في الـ data URL)
export function encodeJpeg(src, maxSide, quality, maxChars, post) {
  let side = maxSide, q = quality, url = "";
  const draw = (sd) => { const c = toCanvas(src, sd); if (post) post(c); return c; };   // post: ختم/علامة بتتحط على الصورة بعد الرسم
  for (let i = 0; i < 8; i++) {
    const c = draw(side);
    url = c.toDataURL("image/jpeg", q);
    if (url.length <= maxChars) return { url, w: c.width, h: c.height };
    if (q > 0.5) q = Math.max(0.5, q - 0.08); else side = Math.round(side * 0.88);
  }
  const c = draw(side);
  return { url: c.toDataURL("image/jpeg", 0.5), w: c.width, h: c.height };
}

// ---------- بصمات الوشوش (Int8Array طولها 512، متطبّعة: الرقم × 250) ----------
export function packDesc(a) {
  const u8 = new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
  let s = ""; for (let i = 0; i < u8.length; i += 0x8000) s += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000));
  return btoa(s);
}
export function unpackDesc(b64) {
  const s = atob(b64), u = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i);
  return new Int8Array(u.buffer);
}
// المسافة = 1 - cosine (كل ما قلّت كل ما كان أشبه)
export function dist(a, b) {
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
  return 1 - dot / (Math.sqrt(na * nb) || 1);
}
// نسبة تقديرية (مش احتمال حقيقي): تشابه 0.15 = 0% و0.55 = 100% (في التجربة: نفس الشخص 0.40-0.48، ناس تانية أقل من 0.25)
export const pctFromDist = (d) => Math.max(0, Math.min(99, Math.round(((1 - d) - 0.15) / 0.40 * 100)));
export const distFromPct = (p) => 1 - (0.15 + (p / 100) * 0.40);

// بصمات لمجموعة canvases (كل واحد وش مقصوص) → [Int8Array|null]
export async function embedCanvases(canvases) {
  await loadNets(["rec"]);
  const out = [];
  for (let i = 0; i < canvases.length; i += 8) {
    const bitmaps = await Promise.all(canvases.slice(i, i + 8).map((c) => createImageBitmap(c)));
    const r = await callFrame("embedMany", { bitmaps }, bitmaps);
    r.embs.forEach((b) => out.push(b ? new Int8Array(b) : null));
  }
  return out;
}

// ---------- كشف وشوش الجروبات (تقطيع الصورة لمربعات متداخلة عشان الوشوش الصغيرة متضيعش) ----------
export const PRECISION = {
  fast:    { work: 2400, tile: 960, minFace: 40 },
  normal:  { work: 3200, tile: 768, minFace: 32 },
  precise: { work: 4000, tile: 640, minFace: 26 },
  // أقصى دقة: بدون تصغير تقريبًا (لحد 6000px)، مربعات أصغر بتداخل 50%، وحساسية أعلى للوشوش الصغيرة. بطيء جدًا.
  ultra:   { work: 6000, tile: 512, minFace: 20, step: 0.5, conf: 0.4 },
};

function iou(a, b) {
  const x1 = Math.max(a.x, b.x), y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.w, b.x + b.w), y2 = Math.min(a.y + a.h, b.y + b.h);
  const i = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  return i / (a.w * a.h + b.w * b.h - i || 1);
}

// بيرجّع [{ box:{x,y,w,h} (نسب 0..1000), d: Int8Array(512), score }]
export async function detectGroupFaces(src, level = "normal", onProgress) {
  await loadNets(["ssd", "rec"]);
  const f = window.faceapi;
  const P = PRECISION[level] || PRECISION.normal;
  const work = toCanvas(src, P.work);
  const W = work.width, H = work.height;
  const opts = new f.SsdMobilenetv1Options({ minConfidence: P.conf || 0.5, maxResults: 300 });

  // قائمة المناطق: مسح كامل مصغّر (للوشوش الكبيرة) + مربعات متداخلة (للوشوش الصغيرة)
  const regions = [{ x: 0, y: 0, w: W, h: H, coarse: true }];
  if (Math.max(W, H) > P.tile * 1.15) {
    let step = Math.round(P.tile * (P.step || 0.66));
    const count = (st) => Math.ceil(Math.max(1, (W - P.tile) / st) + 1) * Math.ceil(Math.max(1, (H - P.tile) / st) + 1);
    while (count(step) > 420) step = Math.round(step * 1.12);   // سقف لعدد المربعات عشان الصورة الضخمة متاخدش ساعات
    const xs = [], ys = [];
    for (let x = 0; ; x += step) { if (x + P.tile >= W) { xs.push(Math.max(0, W - P.tile)); break; } xs.push(x); }
    for (let y = 0; ; y += step) { if (y + P.tile >= H) { ys.push(Math.max(0, H - P.tile)); break; } ys.push(y); }
    for (const y of ys) for (const x of xs) regions.push({ x, y, w: Math.min(P.tile, W - x), h: Math.min(P.tile, H - y) });
  }

  const found = [];
  const tc = document.createElement("canvas");
  const detectShare = 0.8;   // 80% من الشريط للكشف و20% لحساب البصمات
  for (let i = 0; i < regions.length; i++) {
    const r = regions[i];
    tc.width = r.w; tc.height = r.h;
    tc.getContext("2d").drawImage(work, r.x, r.y, r.w, r.h, 0, 0, r.w, r.h);
    let res = [];
    try { res = await f.detectAllFaces(tc, opts); } catch (e) { console.warn("tile failed", e); }
    for (const it of res) {
      const b = it.box;
      const box = { x: b.x + r.x, y: b.y + r.y, w: b.width, h: b.height };
      if (box.w < P.minFace || box.h < P.minFace) continue;
      // وش مقصوص عند حافة داخلية للمربع: هيتلقط كامل في مربع تاني
      const m = 3;
      const cutL = r.x > 0 && b.x < m, cutT = r.y > 0 && b.y < m;
      const cutR = r.x + r.w < W && b.x + b.width > r.w - m, cutB = r.y + r.h < H && b.y + b.height > r.h - m;
      if (cutL || cutT || cutR || cutB) continue;
      found.push({ box, score: it.score });
    }
    if (onProgress) onProgress((i + 1) / regions.length * detectShare);
    if (i % 4 === 3) await new Promise((r) => setTimeout(r));   // نسيب المتصفح يتنفس
  }

  // شيل المكرر (نفس الوش اتلقط في أكتر من مربع)
  found.sort((a, b) => b.score - a.score);
  const kept = [];
  for (const c of found) {
    const cx = c.box.x + c.box.w / 2, cy = c.box.y + c.box.h / 2;
    const dup = kept.some((k) => iou(k.box, c.box) > 0.3 ||
      (Math.abs(k.box.x + k.box.w / 2 - cx) < 0.35 * Math.min(k.box.w, c.box.w) &&
       Math.abs(k.box.y + k.box.h / 2 - cy) < 0.35 * Math.min(k.box.h, c.box.h)));
    if (!dup) kept.push(c);
  }

  // بصمة كل وش بـ ArcFace: بنقص مربع 1.7× حوالين الوش من الصورة الأصلية. اللي Human مايلاقيش فيه وش (غالبًا كشف غلط) بيتشال.
  const { w: SW, h: SH } = dim(src), kx = SW / W, ky = SH / H;
  const out = [];
  for (let i = 0; i < kept.length; i += 8) {
    const part = kept.slice(i, i + 8), bitmaps = [];
    for (const k of part) {
      const cx = (k.box.x + k.box.w / 2) * kx, cy = (k.box.y + k.box.h / 2) * ky, sz = Math.max(k.box.w * kx, k.box.h * ky) * 1.7;
      const c = document.createElement("canvas"); c.width = c.height = 256;
      const g = c.getContext("2d"); g.imageSmoothingQuality = "high";
      g.drawImage(src, cx - sz / 2, cy - sz / 2, sz, sz, 0, 0, 256, 256);
      bitmaps.push(await createImageBitmap(c));
    }
    const r = await callFrame("embedMany", { bitmaps }, bitmaps);
    part.forEach((k, j) => {
      if (!r.embs[j]) return;
      out.push({
        box: { x: Math.round(k.box.x / W * 1000), y: Math.round(k.box.y / H * 1000), w: Math.round(k.box.w / W * 1000), h: Math.round(k.box.h / H * 1000) },
        d: new Int8Array(r.embs[j]), score: k.score,
      });
    });
    if (onProgress) onProgress(detectShare + Math.min(1, (i + 8) / kept.length) * (1 - detectShare));
  }
  return out;
}

// ---------- سيلفي الزائر: أكبر وش في الصورة ----------
export async function detectSelfie(src) {
  await loadNets(["rec"]);
  const c = toCanvas(src, 720);
  const bmp = await createImageBitmap(c);
  const r = await callFrame("selfie", { bitmap: bmp }, [bmp]);
  return r.emb ? { d: new Int8Array(r.emb), count: r.count } : null;
}
