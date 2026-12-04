// Interface de la version navigateur : charge les modèles, lit une photo, affiche le résultat.
import { analyze, loadImage, loadModels, label } from "./pipeline.js";

const $ = (id) => document.getElementById(id);
const VEHICLE_FR = { car: "voiture", motorcycle: "moto", bus: "bus", truck: "camion" };
let ready = false;

function setStatus(text, state) {
  $("status").className = "status " + (state || "");
  $("status").querySelector("span").textContent = text;
}

async function init() {
  try {
    const names = { crnn: "CRNN", plate: "détecteur de plaque", vehicle: "détecteur de véhicules" };
    const meta = await loadModels("models/", (k) => setStatus(`Chargement : ${names[k]}…`));
    const m = meta.champion_metrics;
    $("model").textContent = `Modèle ${meta.model_version}` + (m
      ? ` · sur 50 photos de test : ${(100 * m.exact_match).toFixed(0)} % de plaques lues entièrement juste, CER ${m.cer.toFixed(3)}`
      : "");
    ready = true;
    setStatus("Prêt", "ok");
  } catch (e) {
    console.error(e);
    setStatus("Erreur de chargement des modèles", "bad");
  }
}

function draw(img, out) {
  const c = $("view");
  c.width = img.w; c.height = img.h;
  const x = c.getContext("2d");
  x.drawImage(img.canvas, 0, 0);
  const t = Math.max(2, img.w / 400);
  x.lineWidth = t;
  x.font = `600 ${Math.max(12, 5 * t)}px "Plex Sans", Arial, sans-serif`;
  for (const v of out.vehicles) {
    x.strokeStyle = "#1e4e8c";
    x.strokeRect(v.box[0], v.box[1], v.box[2] - v.box[0], v.box[3] - v.box[1]);
  }
  for (const r of out.results) {
    const b = r.plate_box, main = r === out.main;
    x.strokeStyle = main ? (r.valid ? "#1f8a46" : "#d08a00") : "#9aa3ad";
    x.lineWidth = main ? t * 1.6 : t;
    x.strokeRect(b[0], b[1], b[2] - b[0], b[3] - b[1]);
  }
}

function greyToCanvas(canvas, g, w, h) {
  canvas.width = w; canvas.height = h;
  const ctx = canvas.getContext("2d"), d = ctx.createImageData(w, h);
  for (let i = 0; i < w * h; i++) { d.data[4 * i] = d.data[4 * i + 1] = d.data[4 * i + 2] = g[i]; d.data[4 * i + 3] = 255; }
  ctx.putImageData(d, 0, 0);
}

function show(img, out) {
  $("result").classList.remove("hidden");
  draw(img, out);
  const r = out.main;
  $("vehicles").textContent = out.vehicles.length
    ? out.vehicles.map((v) => VEHICLE_FR[v.cls] || v.cls).join(", ") : "aucun";
  $("time").textContent = `${(out.ms.total / 1000).toFixed(2)} s (détection ${(out.ms.detect / 1000).toFixed(2)} s)`;
  $("others").textContent = out.results.length > 1 ? `${out.results.length} plaques trouvées ; la plus grande lisible est affichée.` : "";
  if (!r) {
    $("plate").textContent = "—";
    $("verdict").className = "verdict bad";
    $("verdict").textContent = "Aucune plaque trouvée";
    $("conf").textContent = $("where").textContent = "—";
    $("crop").width = $("input").width = 0;
    return;
  }
  // mot arabe isolé (RLI ... PDI) : les chiffres restent de part et d'autre, comme sur la plaque
  const shown = r.valid ? r.text.replace(/(تونس|نت)/, "⁧$1⁩") : (r.text || "illisible");
  $("plate").textContent = shown;
  $("plate").dir = "ltr";                          // ordre de la plaque : 106 تونس 5690
  $("verdict").className = "verdict " + (r.valid ? "ok" : "warn");
  $("verdict").textContent = r.valid ? `Format tunisien valide · ${label(r.text)}`
    : r.type === "too small" ? "Plaque trop petite pour être lue" : "Format invalide : lecture incertaine";
  $("conf").textContent = r.conf ? r.conf.toFixed(2) : "—";
  $("where").textContent = r.source === "vehicle"
    ? `dans le véhicule (${VEHICLE_FR[r.vehicle] || r.vehicle}), fiabilité ${r.plate_conf.toFixed(2)}`
    : `dans toute la photo, fiabilité ${r.plate_conf.toFixed(2)}`;
  if (r.grey) greyToCanvas($("crop"), r.grey.g, r.grey.w, r.grey.h);
  if (r.input) greyToCanvas($("input"), r.input, 128, 32);
}

async function run(file) {
  if (!ready) return;
  setStatus("Analyse…", "busy");
  try {
    const img = await loadImage(file);
    const out = await analyze(img);
    show(img, out);
    setStatus("Prêt", "ok");
  } catch (e) {
    console.error(e);
    setStatus("Image illisible", "bad");
  }
}

$("file").addEventListener("change", (e) => e.target.files[0] && run(e.target.files[0]));
const drop = $("drop");
drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", (e) => {
  e.preventDefault(); drop.classList.remove("over");
  if (e.dataTransfer.files[0]) run(e.dataTransfer.files[0]);
});
init();
