// LAPI Tunisie : le pipeline photo d'anpr.py, réécrit pour tourner dans le navigateur.
// Mêmes étapes et mêmes réglages : véhicules (YOLO11s) -> plaque dans chaque véhicule (YOLO11n)
// -> découpe avec marge -> gris -> CRNN -> décodage CTC -> règles du format tunisien.
// Différence : seule l'entrée « plaque grise » est lue (anpr.py essaie aussi la plaque redressée
// quand la lecture grise est invalide).
/* global ort */

const TUNIS = "تونس", NT = "نت";
const FIX = { O: "0", Q: "0", D: "0", U: "0", I: "1", L: "1", J: "1", Z: "2", S: "5", G: "6", B: "8" };
const RE_TU = /^(\d{1,3})T(\d{1,4})$/, RE_NT = /^(\d{1,6})N$/;

let S = null;        // sessions ONNX
let META = null;     // meta.json (réglages, version du modèle)

export async function loadModels(base = "models/", onStep = () => {}) {
  META = await (await fetch(base + "meta.json")).json();
  ort.env.wasm.numThreads = Math.min(4, navigator.hardwareConcurrency || 1);
  const opts = { executionProviders: ["wasm"], graphOptimizationLevel: "all" };
  S = {};
  for (const [key, file] of [["crnn", "crnn.onnx"], ["plate", "plate.onnx"], ["vehicle", "vehicle.onnx"]]) {
    onStep(key);
    S[key] = await ort.InferenceSession.create(base + file, opts);
  }
  return META;
}

// ------------------------------------------------------------------ règles (étape 6)
export function clean(text) {
  return String(text || "").replaceAll(TUNIS, "T").replaceAll(NT, "N").toUpperCase().replace(/[^0-9A-Z]/g, "");
}
export function validate(raw) {
  const t = [...clean(raw)].map((c) => FIX[c] || c).join("");
  let m = t.match(RE_TU);
  if (m) return { text: `${m[1]} ${TUNIS} ${m[2]}`, valid: true, type: "TU" };
  m = t.match(RE_NT);
  if (m) return { text: `${m[1]} ${NT}`, valid: true, type: "NT" };
  return { text: t, valid: false, type: "uncertain" };
}
export function label(text) { return clean(text); }
export function cer(pred, truth) {
  let prev = Array.from({ length: truth.length + 1 }, (_, j) => j);
  for (let i = 1; i <= pred.length; i++) {
    const cur = [i];
    for (let j = 1; j <= truth.length; j++)
      cur.push(Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (pred[i - 1] !== truth[j - 1])));
    prev = cur;
  }
  return prev[truth.length] / Math.max(truth.length, 1);
}

// ------------------------------------------------------------------ outils image
// Une image = { w, h, data: Uint8ClampedArray RGBA } (comme ImageData).
export function fromCanvas(canvas) {
  const d = canvas.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, canvas.width, canvas.height);
  return { w: d.width, h: d.height, data: d.data, canvas };
}

function iou(a, b) {
  const x1 = Math.max(a[0], b[0]), y1 = Math.max(a[1], b[1]), x2 = Math.min(a[2], b[2]), y2 = Math.min(a[3], b[3]);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
  return union > 0 ? inter / union : 0;
}

function expand(box, w, h, margin) {        // comme anpr.expand : int() puis bornes de l'image
  const [x1, y1, x2, y2] = box;
  const mx = Math.trunc((x2 - x1) * margin), my = Math.trunc((y2 - y1) * margin);
  return [Math.max(0, x1 - mx), Math.max(0, y1 - my), Math.min(w, x2 + mx), Math.min(h, y2 + my)];
}

// ------------------------------------------------------------------ YOLO (étapes 2 et 3)
const LB = document.createElement("canvas");
LB.width = LB.height = 640;
const LBX = LB.getContext("2d", { willReadFrequently: true });

// Letterbox d'Ultralytics : redimensionner en gardant les proportions, bandes grises (114), centré.
function letterbox(img, rect) {
  const [sx, sy, sw, sh] = rect;
  const r = Math.min(640 / sh, 640 / sw);
  const nw = Math.round(sw * r), nh = Math.round(sh * r);
  const left = Math.round((640 - nw) / 2 - 0.1), top = Math.round((640 - nh) / 2 - 0.1);
  LBX.fillStyle = "rgb(114,114,114)";
  LBX.fillRect(0, 0, 640, 640);
  LBX.imageSmoothingEnabled = true;
  LBX.imageSmoothingQuality = "low";       // bilinéaire, comme cv2.INTER_LINEAR
  LBX.drawImage(img.canvas, sx, sy, sw, sh, left, top, nw, nh);
  const px = LBX.getImageData(0, 0, 640, 640).data;
  const n = 640 * 640, t = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    t[i] = px[4 * i] / 255; t[n + i] = px[4 * i + 1] / 255; t[2 * n + i] = px[4 * i + 2] / 255;
  }
  return { tensor: new ort.Tensor("float32", t, [1, 3, 640, 640]), r, left, top };
}

// Sortie (1, 4 + classes, 8400) -> boîtes dans l'image d'origine, après seuil, filtre de classes et NMS.
async function yolo(session, img, rect, conf, { classes = null, nms = true } = {}) {
  const lb = letterbox(img, rect);
  const out = (await session.run({ [session.inputNames[0]]: lb.tensor }))[session.outputNames[0]];
  const [, rows, n] = out.dims, d = out.data, nc = rows - 4;
  let cand = [];
  for (let i = 0; i < n; i++) {
    let best = 0, cls = 0;
    for (let c = 0; c < nc; c++) {
      const s = d[(4 + c) * n + i];
      if (s > best) { best = s; cls = c; }
    }
    if (best <= conf) continue;
    if (classes && !(cls in classes)) continue;
    const cx = d[i], cy = d[n + i], w = d[2 * n + i], h = d[3 * n + i];
    cand.push({ box: [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], conf: best, cls });
  }
  cand.sort((a, b) => b.conf - a.conf);
  if (nms) {                                          // NMS sans tenir compte de la classe, IoU 0,7
    const keep = [];
    for (const c of cand) if (keep.every((k) => iou(k.box, c.box) <= META.pipeline.iou_nms)) keep.push(c);
    cand = keep.slice(0, 300);
  }
  const [sx, sy, sw, sh] = rect;
  for (const c of cand) {
    const b = c.box;
    c.box = [
      Math.trunc(Math.min(Math.max((b[0] - lb.left) / lb.r, 0), sw) + sx),
      Math.trunc(Math.min(Math.max((b[1] - lb.top) / lb.r, 0), sh) + sy),
      Math.trunc(Math.min(Math.max((b[2] - lb.left) / lb.r, 0), sw) + sx),
      Math.trunc(Math.min(Math.max((b[3] - lb.top) / lb.r, 0), sh) + sy),
    ];
  }
  return cand;
}

async function detectVehicles(img) {
  const v = await yolo(S.vehicle, img, [0, 0, img.w, img.h], META.pipeline.conf_vehicle,
    { classes: META.pipeline.vehicle_classes });
  return v.map((c) => ({ box: c.box, cls: META.pipeline.vehicle_classes[c.cls], conf: c.conf }));
}

async function detectPlate(img, rect) {            // la plaque la plus sûre de la zone, ou null
  const c = await yolo(S.plate, img, rect, META.pipeline.conf_plate, { nms: false });
  return c.length ? { box: c[0].box, conf: c[0].conf } : null;
}

async function findPlates(img) {
  const vehicles = await detectVehicles(img);
  const plates = [];
  for (const v of vehicles) {
    const [x1, y1, x2, y2] = expand(v.box, img.w, img.h, META.pipeline.vehicle_expand);
    if (x2 - x1 < 2 || y2 - y1 < 2) continue;
    const p = await detectPlate(img, [x1, y1, x2 - x1, y2 - y1]);
    if (!p) continue;
    if (plates.some((q) => iou(p.box, q.box) > 0.5)) continue;
    plates.push({ ...p, vehicle: v.cls, source: "vehicle" });
  }
  if (!plates.length) {
    const p = await detectPlate(img, [0, 0, img.w, img.h]);
    if (p) plates.push({ ...p, vehicle: null, source: "whole image" });
  }
  return { vehicles, plates };
}

// ------------------------------------------------------------------ plaque (étapes 4 et 5)
function cropGrey(img, box, margin, clockwise) {
  // découpe avec marge, rotation de 90° si plus haute que large, puis gris (coefficients d'OpenCV)
  const [x1, y1, x2, y2] = expand(box, img.w, img.h, margin);
  let w = x2 - x1, h = y2 - y1;
  const g = new Float32Array(w * h);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const k = 4 * ((y1 + y) * img.w + x1 + x);
      g[y * w + x] = Math.round(0.299 * img.data[k] + 0.587 * img.data[k + 1] + 0.114 * img.data[k + 2]);
    }
  if (h <= w) return { g, w, h, turned: false };
  const r = new Float32Array(w * h);                 // rotation de 90° : nouvelle taille h x w
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++)
      r[clockwise ? x * h + (h - 1 - y) : (w - 1 - x) * h + y] = g[y * w + x];
  [w, h] = [h, w];
  return { g: r, w, h, turned: true };
}

// Redimensionnement séparable comme cv2.resize : INTER_AREA pour réduire, cubique pour agrandir.
function weights(src, dst, mode) {
  const scale = src / dst, W = [];
  for (let i = 0; i < dst; i++) {
    const taps = [];
    if (mode === "area" && scale >= 1) {
      const a = i * scale, b = a + scale;
      for (let s = Math.floor(a); s < Math.ceil(b); s++) {
        const wgt = Math.min(b, s + 1) - Math.max(a, s);
        if (wgt > 1e-9) taps.push([Math.min(s, src - 1), wgt / scale]);
      }
    } else if (mode === "area") {                      // INTER_AREA en agrandissement : bilinéaire
      const f = (i + 0.5) * scale - 0.5, s = Math.floor(f), t = f - s;
      taps.push([Math.min(Math.max(s, 0), src - 1), 1 - t], [Math.min(Math.max(s + 1, 0), src - 1), t]);
    } else {                                           // cubique, a = -0.75 comme OpenCV
      const f = (i + 0.5) * scale - 0.5, s = Math.floor(f), t = f - s, A = -0.75;
      const k = (x) => { x = Math.abs(x);
        return x <= 1 ? ((A + 2) * x - (A + 3)) * x * x + 1 : x < 2 ? ((A * x - 5 * A) * x + 8 * A) * x - 4 * A : 0; };
      for (let m = -1; m <= 2; m++) taps.push([Math.min(Math.max(s + m, 0), src - 1), k(m - t)]);
    }
    W.push(taps);
  }
  return W;
}

function resize(g, w, h, nw, nh, mode) {
  const wx = weights(w, nw, mode), wy = weights(h, nh, mode);
  const tmp = new Float32Array(nw * h), out = new Float32Array(nw * nh);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < nw; x++) { let s = 0; for (const [i, k] of wx[x]) s += g[y * w + i] * k; tmp[y * nw + x] = s; }
  for (let y = 0; y < nh; y++)
    for (let x = 0; x < nw; x++) { let s = 0; for (const [i, k] of wy[y]) s += tmp[i * nw + x] * k; out[y * nw + x] = s; }
  for (let i = 0; i < out.length; i++) out[i] = Math.min(255, Math.max(0, Math.round(out[i])));
  return out;
}

async function readCrnn(grey) {
  const { h: H, w: W, alphabet, blank } = META.crnn;
  const small = resize(grey.g, grey.w, grey.h, W, H, grey.w > W ? "area" : "cubic");
  const x = new Float32Array(H * W);
  for (let i = 0; i < x.length; i++) x[i] = (small[i] / 255 - 0.5) / 0.5;
  const out = (await S.crnn.run({ image: new ort.Tensor("float32", x, [1, 1, H, W]) })).logits;
  const [T, , C] = out.dims, d = out.data;
  let text = "", kept = [], prev = blank;
  for (let t = 0; t < T; t++) {                      // softmax, meilleure classe par colonne, décodage CTC
    let mx = -Infinity, arg = 0;
    for (let c = 0; c < C; c++) if (d[t * C + c] > mx) { mx = d[t * C + c]; arg = c; }
    let z = 0;
    for (let c = 0; c < C; c++) z += Math.exp(d[t * C + c] - mx);
    if (arg !== prev && arg !== blank) { text += alphabet[arg - 1]; kept.push(1 / z); }
    prev = arg;
  }
  const conf = kept.length ? kept.reduce((a, b) => a + b, 0) / kept.length : 0;
  return { raw: text, conf, input: small };
}

async function readPlate(img, box) {
  const [x1, y1, x2, y2] = box;
  const directions = (y2 - y1) > (x2 - x1) ? [true, false] : [true];
  let best = null;
  for (const clockwise of directions) {
    const grey = cropGrey(img, box, META.pipeline.margin, clockwise);
    const r = await readCrnn(grey);
    const v = validate(r.raw);
    const cand = { ...r, ...v, grey, turned: grey.turned };
    // comme (valid, conf) > (best.valid, best.conf) en Python
    if (!best || (cand.valid && !best.valid) || (cand.valid === best.valid && cand.conf > best.conf)) best = cand;
  }
  return best;
}

// ------------------------------------------------------------------ pipeline complet
export async function analyze(img) {
  const t0 = performance.now();
  const { vehicles, plates } = await findPlates(img);
  const t1 = performance.now();
  const results = [];
  for (const p of plates) {
    const [x1, y1, x2, y2] = p.box;
    if (x2 - x1 < 2 || y2 - y1 < 2) continue;
    const cx = (x1 + x2) / 2, cy = (y1 + y2) / 2;
    const veh = vehicles.find((v) => v.cls === p.vehicle && v.box[0] <= cx && cx <= v.box[2] && v.box[1] <= cy && cy <= v.box[3]);
    const r = { vehicle: p.vehicle, vehicle_box: veh ? veh.box : null, plate_box: p.box, plate_conf: p.conf, source: p.source };
    if (Math.min(x2 - x1, y2 - y1) < META.pipeline.min_plate_h)
      Object.assign(r, { raw: "", text: "", valid: false, type: "too small", conf: 0 });
    else Object.assign(r, await readPlate(img, p.box));
    results.push(r);
  }
  const t2 = performance.now();
  return { vehicles, results, main: mainPlate(results), ms: { detect: t1 - t0, read: t2 - t1, total: t2 - t0 } };
}

export function mainPlate(results) {               // d'abord une plaque valide, puis la plus grande
  let best = null;
  const area = (r) => (r.plate_box[2] - r.plate_box[0]) * (r.plate_box[3] - r.plate_box[1]);
  for (const r of results)
    if (!best || r.valid > best.valid || (r.valid === best.valid && area(r) > area(best))) best = r;
  return best;
}

// Charge un fichier image dans un canvas, plus grand côté réduit à 1280 px (comme anpr.load_image).
export async function loadImage(blob) {
  const bmp = await createImageBitmap(blob);
  const s = Math.min(1, META.pipeline.max_side / Math.max(bmp.width, bmp.height));
  const c = document.createElement("canvas");
  c.width = Math.round(bmp.width * s); c.height = Math.round(bmp.height * s);
  const x = c.getContext("2d", { willReadFrequently: true });
  x.imageSmoothingQuality = "high";
  x.drawImage(bmp, 0, 0, c.width, c.height);
  return fromCanvas(c);
}

export function meta() { return META; }
