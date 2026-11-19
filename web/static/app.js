// LAPI Tunisie · poste de contrôle : comportement de la page.
// La photo est envoyée au serveur (POST /api/analyze). Chaque contrôle est ajouté au registre de ce poste.

const $ = (id) => document.getElementById(id);
const TUNIS = "تونس", NT = "نت";
const DEFAULTS = { light: "day", sensitivity: "normal", reader: "crnn", anim: "on" };
const SENS = { strict: [0.55, 0.45], normal: [0.4, 0.25], high: [0.25, 0.1] };   // seuils véhicules, plaques
const state = { settings: loadSettings(), current: null, view: "after", register: loadRegister(), stage: 0 };
const fr = (x, d = 2) => Number(x).toFixed(d).replace(".", ",");
const pct = (x) => Math.round(100 * x);
const cap = (s) => (s ? s[0].toUpperCase() + s.slice(1) : s);

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
function toast(msg) {
  const t = $("toast");
  t.textContent = msg;
  t.classList.remove("hidden");
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => t.classList.add("hidden"), 3500);
}

// texte de plaque : HTML (mot arabe isolé, ordre gauche -> droite) et texte simple
function plateHTML(label) {
  let m = /^(\d{1,3})T(\d{1,4})$/.exec(label || "");
  if (m) return `${m[1]}<bdi>${TUNIS}</bdi>${m[2]}`;
  m = /^(\d{1,6})N$/.exec(label || "");
  if (m) return `${m[1]}<bdi>${NT}</bdi>`;
  return esc(label || "—");
}
function plateText(label) {
  let m = /^(\d{1,3})T(\d{1,4})$/.exec(label || "");
  if (m) return `${m[1]} ${TUNIS} ${m[2]}`;
  m = /^(\d{1,6})N$/.exec(label || "");
  return m ? `${m[1]} ${NT}` : label || "";
}
function verdictOf(p) {
  if (p && p.corrected) return { cls: "edited", tag: "Corrigée", icon: "✎", title: "Numéro corrigé par l'agent", sub: `Lecture automatique : ${plateText(p.auto) || "aucune"}.` };
  if (!p) return { cls: "bad", tag: "Non lue", icon: "✕", title: "Aucune plaque détectée", sub: "Reprendre la photo plus près du véhicule." };
  if (!p.valid) return { cls: "bad", tag: "Illisible", icon: "!", title: "Lecture incertaine", sub: "Format non tunisien : vérifier la plaque à l'œil." };
  if (p.conf < 0.85) return { cls: "warn", tag: "À vérifier", icon: "?", title: "Lecture à confirmer", sub: "Format valide, fiabilité moyenne : comparer avec la photo." };
  return { cls: "ok", tag: "Lue", icon: "✓", title: "Plaque lue", sub: "Format tunisien valide." };
}
const mainOf = (d) => (d && d.main !== null ? d.plates[d.main] : null);

// ------------------------------------------------------------ horloge et thème
function tick() {
  const now = new Date();
  $("clock").textContent = now.toLocaleTimeString("fr-FR");
  $("date").textContent = now.toLocaleDateString("fr-FR", { weekday: "long", day: "numeric", month: "long" });
}
tick(); setInterval(tick, 1000);
try { const t = localStorage.getItem("lapi-theme"); if (t) document.documentElement.dataset.theme = t; } catch {}
$("theme").addEventListener("click", () => {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  try { localStorage.setItem("lapi-theme", next); } catch {}
});

// ------------------------------------------------------------ pages
const PAGES = {
  control: ["Contrôle d'un véhicule", "Déposez la photo : le numéro de la plaque s'affiche dans la fiche."],
  register: ["Registre des contrôles", "Tous les contrôles faits sur ce poste."],
  pipeline: ["Fonctionnement du système", "Le traitement d'une photo, étape par étape, avec les outils utilisés."],
  video: ["Contrôle vidéo", "Module en préparation."],
};
function openPage(page) {
  document.querySelectorAll(".nav[data-page]").forEach((x) => x.classList.toggle("is-on", x.dataset.page === page));
  for (const p of Object.keys(PAGES)) $(`page-${p}`).classList.toggle("hidden", p !== page);
  $("page-title").textContent = PAGES[page][0];
  $("page-sub").textContent = PAGES[page][1];
  if (page === "register") renderRegister();
  if (page === "pipeline") renderPipeline();
  window.scrollTo({ top: 0 });
}
document.querySelectorAll("[data-page]").forEach((b) => b.addEventListener("click", () => openPage(b.dataset.page)));
document.querySelectorAll("[data-goto]").forEach((b) => b.addEventListener("click", () => openPage(b.dataset.goto)));
$("see-pipeline").addEventListener("click", () => { state.stage = 5; openPage("pipeline"); });

// ------------------------------------------------------------ réglages (panneau latéral, gardés sur ce poste)
function loadSettings() {
  try { return { ...DEFAULTS, ...JSON.parse(localStorage.getItem("lapi-reglages") || "{}") }; } catch { return { ...DEFAULTS }; }
}
function applySettings() {
  document.querySelectorAll(".choices").forEach((g) =>
    g.querySelectorAll(".choice").forEach((c) => c.classList.toggle("is-on", c.dataset.value === state.settings[g.dataset.setting])));
  try { localStorage.setItem("lapi-reglages", JSON.stringify(state.settings)); } catch {}
}
function drawer(open) {
  $("drawer").classList.toggle("open", open);
  $("drawer").setAttribute("aria-hidden", String(!open));
  $("drawer-bg").classList.toggle("hidden", !open);
}
document.querySelectorAll(".choices").forEach((g) => g.querySelectorAll(".choice").forEach((c) =>
  c.addEventListener("click", () => { state.settings[g.dataset.setting] = c.dataset.value; applySettings(); })));
$("open-settings").addEventListener("click", () => drawer(true));
$("nav-settings").addEventListener("click", () => drawer(true));
$("close-settings").addEventListener("click", () => drawer(false));
$("drawer-bg").addEventListener("click", () => drawer(false));
$("set-done").addEventListener("click", () => { drawer(false); toast("Réglages enregistrés."); });
$("set-reset").addEventListener("click", () => { state.settings = { ...DEFAULTS }; applySettings(); toast("Réglages par défaut rétablis."); });
document.addEventListener("keydown", (e) => { if (e.key === "Escape") drawer(false); });
applySettings();
$("btn-change").classList.add("hidden");

// ------------------------------------------------------------ dépôt de la photo
const drop = $("drop");
for (const id of ["file", "camera"])
  $(id).addEventListener("change", (e) => { if (e.target.files[0]) analyze(e.target.files[0]); e.target.value = ""; });
["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => e.dataTransfer.files[0] && analyze(e.dataTransfer.files[0]));
document.addEventListener("paste", (e) => {
  const f = [...(e.clipboardData?.files || [])].find((x) => x.type.startsWith("image/"));
  if (f) analyze(f);
});
$("btn-change").addEventListener("click", () => $("file").click());

function resultState(which) {
  for (const id of ["r-empty", "r-busy", "r-done"]) $(id).classList.toggle("hidden", id !== which);
}
function newControl() {
  state.current = null;
  $("drop-zone").classList.remove("hidden");
  $("photo-view").classList.add("hidden");
  $("btn-change").classList.add("hidden");
  $("see-pipeline").classList.add("hidden");
  $("r-ref").textContent = "";
  resultState("r-empty");
  openPage("control");
}
$("btn-new").addEventListener("click", newControl);

// ------------------------------------------------------------ analyse
const BUSY = ["Recherche du véhicule", "Localisation de la plaque", "Préparation de la plaque", "Lecture des caractères", "Vérification du format"];

async function analyze(file) {
  if (!/^image\/(jpeg|png|webp)$/.test(file.type)) return toast("Utiliser une photo JPG ou PNG.");
  openPage("control");
  const url = URL.createObjectURL(file);
  $("drop-zone").classList.add("hidden");
  $("photo-view").classList.remove("hidden");
  $("btn-change").classList.remove("hidden");
  $("r-img").src = url;
  $("boxes").innerHTML = "";
  $("view-toggle").classList.add("hidden");
  $("photo-name").textContent = file.name;
  $("photo-meta").textContent = "analyse en cours…";
  $("scan").classList.remove("hidden");
  $("see-pipeline").classList.add("hidden");
  resultState("r-busy");
  $("busy-steps").innerHTML = BUSY.map((b) => `<li><i></i>${b}</li>`).join("");
  const items = [...$("busy-steps").children];
  let k = 0;
  const step = () => items.forEach((li, j) => { li.className = j < k ? "done" : j === k ? "active" : ""; li.querySelector("i").textContent = j < k ? "✓" : ""; });
  step();
  const timer = setInterval(() => { if (k < items.length - 1) { k++; step(); } }, state.settings.light === "night" ? 1400 : 320);

  const [cv, cp] = SENS[state.settings.sensitivity];
  const form = new FormData();
  form.append("file", file);
  form.append("ocr", state.settings.reader);
  form.append("enhance", state.settings.light === "night");
  form.append("conf_vehicle", cv);
  form.append("conf_plate", cp);

  try {
    const res = await fetch("/api/analyze", { method: "POST", body: form });
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || `erreur ${res.status}`);
    const d = await res.json();
    d.url = url; d.when = new Date(); d.ref = nextRef(); d.settings = { ...state.settings };
    k = items.length; step();
    render(d, animOn());
    await addToRegister(d);
  } catch (err) {
    if (!state.current) newControl(); else render(state.current);
    toast("Analyse impossible : " + err.message);
  } finally {
    clearInterval(timer);
    $("scan").classList.add("hidden");
  }
}

function render(d, animate = false) {
  state.current = d;
  const p = mainOf(d), v = verdictOf(p);
  resultState("r-done");
  $("r-done").classList.remove("fade"); void $("r-done").offsetWidth; $("r-done").classList.add("fade");
  $("r-ref").textContent = d.ref;
  const plate = $("r-plate");
  if (p && animate) flapPlate(plate, p.label);
  else if (p) { plate.className = "tnplate"; plate.innerHTML = plateHTML(p.label); }
  else { plate.className = "tnplate none"; plate.textContent = "Aucune plaque"; }
  $("r-status").className = `verdict ${v.cls}`;
  $("r-status").innerHTML = `<p class="stamp">${v.tag}</p><span class="vtext"><b>${v.title}</b><small>${v.sub}</small></span>`;
  if (animate) stampLater(p && p.box ? 1550 : 700);
  const f = (k, val) => `<div><dt>${k}</dt><dd>${val}</dd></div>`;
  $("r-facts").innerHTML =
    f("Date", d.when.toLocaleDateString("fr-FR")) + f("Heure", d.when.toLocaleTimeString("fr-FR"))
    + f("Véhicule", p ? esc(cap(p.vehicle) || "non identifié") : "—") + f("Fiabilité", p && !p.corrected ? pct(p.conf) + " %" : "—")
    + f("Type de plaque", p && p.valid ? (p.type === "TU" ? "Série Tunis (TU)" : "Série NT") : "—") + f("Durée", fr(d.seconds) + " s");
  $("btn-copy").disabled = !p;
  $("btn-fix").lastChild.textContent = p ? "Corriger" : "Saisir";
  $("fix-form").classList.add("hidden");
  $("see-pipeline").classList.toggle("hidden", !d.images.crop);

  $("photo-name").textContent = d.source.name;
  $("photo-meta").textContent = `${d.vehicles.length} véhicule(s) · ${d.plates.filter((x) => x.box).length} plaque(s) · ${fr(d.seconds)} s`;
  $("view-toggle").classList.toggle("hidden", !d.enhance);
  setView(d.enhance ? state.view : "before");
  if (animate && p && p.box) lockOn(p, d);
  renderRecent();
}

// ------------------------------------------------------------ séquence « cible verrouillée »
function animOn() {
  return state.settings.anim === "on" && !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}
const later = (ms, fn) => setTimeout(fn, ms);

// 1-3 : le laser se place sur la plaque, les coins de visée se referment, zoom
function lockOn(p, d) {
  const inner = document.querySelector(".stage-inner");
  inner.querySelectorAll(".lock-laser, .lockon").forEach((x) => x.remove());
  const [x1, y1, x2, y2] = p.box, W = d.source.width, H = d.source.height;
  const L = (100 * x1) / W, T = (100 * y1) / H, Wp = (100 * (x2 - x1)) / W, Hp = (100 * (y2 - y1)) / H;
  const boxes = $("boxes");
  boxes.style.opacity = "0";

  const laser = document.createElement("div");
  laser.className = "lock-laser";
  inner.append(laser);
  const lock = document.createElement("div");
  lock.className = "lockon" + (p.valid ? "" : " bad");
  lock.innerHTML = '<i class="a"></i><i class="b"></i><i class="c"></i><i class="d"></i><span>CIBLE VERROUILLÉE</span>';
  Object.assign(lock.style, { left: "0%", top: "0%", width: "100%", height: "100%" });
  inner.append(lock);
  void lock.offsetWidth;                                       // point de départ appliqué avant la transition
  laser.style.top = `${T + Hp / 2}%`;
  Object.assign(lock.style, { left: `${L}%`, top: `${T}%`, width: `${Wp}%`, height: `${Hp}%` });

  later(750, () => {
    lock.classList.add("is-locked");
    inner.style.transformOrigin = `${L + Wp / 2}% ${T + Hp / 2}%`;
    inner.classList.add("zoom");
  });
  later(1500, () => inner.classList.remove("zoom"));
  later(1950, () => { boxes.style.opacity = "1"; laser.classList.add("gone"); lock.classList.add("gone"); });
  later(2500, () => { laser.remove(); lock.remove(); });
}

// 4 : chiffres qui défilent puis se fixent un par un (tableau d'affichage)
function flapPlate(el, label) {
  el.className = "tnplate";
  el.innerHTML = plateHTML(label);
  const cells = [];
  [...el.childNodes].forEach((node) => {
    if (node.nodeType === Node.TEXT_NODE) {
      const frag = document.createDocumentFragment();
      for (const ch of node.textContent) {
        const c = document.createElement("span");
        c.className = "fl";
        c.dataset.final = ch;
        c.textContent = /\d/.test(ch) ? String(Math.floor(Math.random() * 10)) : ch;
        frag.append(c);
        cells.push(c);
      }
      node.replaceWith(frag);
    } else {
      node.classList.add("fl", "fl-ar");
      cells.push(node);
    }
  });
  const start = performance.now();
  const settle = cells.map((_, k) => 350 + k * 120);
  const timer = setInterval(() => {
    const t = performance.now() - start;
    let pending = 0;
    cells.forEach((c, k) => {
      if (c.classList.contains("set")) return;
      if (t >= settle[k]) {
        if (c.dataset.final !== undefined) c.textContent = c.dataset.final;
        c.classList.add("set");
      } else {
        pending++;
        if (c.dataset.final !== undefined && /\d/.test(c.dataset.final)) c.textContent = String(Math.floor(Math.random() * 10));
      }
    });
    if (!pending) clearInterval(timer);
  }, 45);
}

// 5 : le tampon tombe sur la fiche, qui tremble
function stampLater(ms) {
  const v = $("r-status");
  v.classList.add("pre");
  later(ms, () => {
    v.classList.remove("pre");
    v.classList.add("slam");
    later(260, () => { $("fiche").classList.remove("shake"); void $("fiche").offsetWidth; $("fiche").classList.add("shake"); });
  });
}

// photo (originale ou améliorée) et boîtes, en pourcentage de la taille de l'image
function setView(view) {
  const d = state.current;
  if (!d) return;
  if (d.enhance) state.view = view;
  document.querySelectorAll("#view-toggle button").forEach((b) => b.classList.toggle("is-on", b.dataset.view === view));
  $("r-img").src = d.enhance && view === "after" ? d.images.after : d.url;
  const W = d.source.width, H = d.source.height;
  const box = ([x1, y1, x2, y2], cls, label, delay) =>
    `<div class="box ${cls}" style="left:${(100 * x1) / W}%;top:${(100 * y1) / H}%;width:${(100 * (x2 - x1)) / W}%;height:${(100 * (y2 - y1)) / H}%;animation-delay:${delay}ms"><span class="lbl">${label}</span></div>`;
  $("boxes").innerHTML =
    d.vehicles.map((v, i) => box(v.box, "veh", esc(cap(v.cls)), 60 * i)).join("")
    + d.plates.filter((p) => p.box).map((p, i) => box(p.box, "plt" + (p.valid ? "" : " bad"), esc(p.valid ? plateText(p.label) : "Plaque"), 250 + 60 * i)).join("");
}
document.querySelectorAll("#view-toggle button").forEach((b) => b.addEventListener("click", () => setView(b.dataset.view)));

// ------------------------------------------------------------ copier, imprimer, corriger
$("btn-copy").addEventListener("click", async () => {
  const p = mainOf(state.current);
  if (!p) return;
  try { await navigator.clipboard.writeText(plateText(p.label)); toast("Numéro copié : " + plateText(p.label)); }
  catch { toast("Copie impossible dans ce navigateur."); }
});
$("btn-print").addEventListener("click", () => window.print());
$("btn-fix").addEventListener("click", () => {
  const form = $("fix-form");
  form.classList.toggle("hidden");
  $("fix-err").classList.add("hidden");
  const p = mainOf(state.current);
  $("fix-input").value = p && p.valid ? p.label : "";
  if (!form.classList.contains("hidden")) $("fix-input").focus();
});
$("fix-form").addEventListener("submit", (e) => {
  e.preventDefault();
  const value = $("fix-input").value.toUpperCase().replace(TUNIS, "T").replace(NT, "N").replace(/[^0-9TN]/g, "");
  if (!/^(\d{1,3}T\d{1,4}|\d{1,6}N)$/.test(value)) return $("fix-err").classList.remove("hidden");
  const d = state.current;
  let p = mainOf(d);
  if (!p) {                                              // aucune plaque détectée : saisie manuelle
    p = { label: "", raw: "", valid: false, conf: 0, plate_conf: 0, box: null, vehicle: null, angle: 0, type: "" };
    d.plates.push(p);
    d.main = d.plates.length - 1;
  }
  if (!p.corrected) p.auto = p.label;
  Object.assign(p, { label: value, valid: true, corrected: true, type: value.endsWith("N") ? "NT" : "TU" });
  render(d);
  const r = state.register.find((x) => x.ref === d.ref);
  if (r) { const v = verdictOf(p); Object.assign(r, { label: value, valid: true, status: v.tag, cls: v.cls }); saveRegister(); renderRecent(); }
  toast("Numéro enregistré : " + plateText(value));
});

// ------------------------------------------------------------ registre (gardé dans ce navigateur)
function loadRegister() { try { return JSON.parse(localStorage.getItem("lapi-registre") || "[]"); } catch { return []; } }
function saveRegister() {
  try { localStorage.setItem("lapi-registre", JSON.stringify(state.register)); }
  catch { state.register = state.register.slice(0, 50); try { localStorage.setItem("lapi-registre", JSON.stringify(state.register)); } catch {} }
}
function nextRef() {
  const day = new Date().toISOString().slice(0, 10).replaceAll("-", "");
  return `${day}-${String(state.register.filter((r) => r.ref.startsWith(day)).length + 1).padStart(3, "0")}`;
}
function thumbnail(url) {
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => {
      const c = document.createElement("canvas");
      c.width = 160; c.height = Math.round((160 * img.height) / img.width);
      c.getContext("2d").drawImage(img, 0, 0, c.width, c.height);
      resolve(c.toDataURL("image/jpeg", 0.7));
    };
    img.onerror = () => resolve("");
    img.src = url;
  });
}
async function addToRegister(d) {
  const p = mainOf(d), v = verdictOf(p);
  state.register.unshift({ ref: d.ref, when: d.when.toISOString(), label: p ? p.label : "", valid: !!(p && p.valid),
    conf: p ? p.conf : 0, status: v.tag, cls: v.cls, file: d.source.name, thumb: await thumbnail(d.url) });
  state.register = state.register.slice(0, 200);
  saveRegister(); updateCount(); renderRecent();
}
function updateCount() { $("nav-count").textContent = state.register.length; }
function renderRecent() {
  const last = state.register.slice(0, 4);
  $("recent").innerHTML = last.length ? last.map((r) => `<div class="rc">${r.thumb ? `<img src="${r.thumb}" alt="">` : "<img alt=\"\">"}
      <div class="min-w-0"><b>${esc(plateText(r.label) || "—")}</b><small>${new Date(r.when).toLocaleTimeString("fr-FR")} · <span class="tag ${r.cls}">${esc(r.status)}</span></small></div></div>`).join("")
    : `<div class="recent-empty" style="grid-column:1/-1">Aucun contrôle pour l'instant.</div>`;
}
function renderRegister() {
  const q = $("reg-search").value.trim().toUpperCase().replace(/\s+/g, "").replace(TUNIS, "T");
  const rows = state.register.filter((r) => !q || r.label.toUpperCase().includes(q));
  $("reg-empty").classList.toggle("hidden", rows.length > 0);
  $("reg-empty").textContent = state.register.length ? "Aucun contrôle ne correspond à la recherche." : "Aucun contrôle enregistré.";
  $("reg-body").innerHTML = rows.map((r) => {
    const w = new Date(r.when);
    return `<tr><td class="font-mono text-muted">${esc(r.ref)}</td><td>${w.toLocaleDateString("fr-FR")} · ${w.toLocaleTimeString("fr-FR")}</td>
      <td>${r.thumb ? `<img src="${r.thumb}" alt="">` : ""}</td><td class="pl">${esc(plateText(r.label) || "—")}</td>
      <td><span class="tag ${r.cls}">${esc(r.status)}</span></td><td>${r.label && r.cls !== "edited" ? pct(r.conf) + " %" : "—"}</td>
      <td class="text-muted">${esc(r.file)}</td></tr>`;
  }).join("");
}
$("reg-search").addEventListener("input", renderRegister);
$("reg-export").addEventListener("click", () => {
  if (!state.register.length) return toast("Le registre est vide.");
  const head = ["reference", "date", "heure", "plaque", "statut", "fiabilite", "fichier"];
  const lines = state.register.map((r) => {
    const w = new Date(r.when);
    return [r.ref, w.toLocaleDateString("fr-FR"), w.toLocaleTimeString("fr-FR"), r.label, r.status, r.label ? pct(r.conf) : "", r.file]
      .map((x) => `"${String(x).replaceAll('"', '""')}"`).join(";");
  });
  const blob = new Blob(["﻿" + [head.join(";"), ...lines].join("\n")], { type: "text/csv;charset=utf-8" });
  Object.assign(document.createElement("a"), { href: URL.createObjectURL(blob), download: `registre-controles-${new Date().toISOString().slice(0, 10)}.csv` }).click();
});
$("reg-clear").addEventListener("click", () => {
  if (!state.register.length || !confirm("Vider tout le registre de ce poste ?")) return;
  state.register = []; saveRegister(); updateCount(); renderRegister(); renderRecent();
});

// ------------------------------------------------------------ fonctionnement : le pipeline interactif
const STAGES = [
  { short: "Photo", sub: "entrée", title: "Réception de la photo", tools: ["OpenCV"],
    text: "La photo envoyée par l'agent est lue et réduite pour que son plus grand côté fasse au plus 1 280 pixels. Les détecteurs travaillent de toute façon à 640 pixels : une photo plus grande ne ferait que ralentir.",
    points: ["formats acceptés : JPG, PNG", "réduction à 1 280 px au plus, proportions gardées"],
    live: (d) => ({ imgs: [[d.url, "photo reçue", true]], kv: [["taille", `${d.source.width} × ${d.source.height} px`]] }) },
  { short: "Amélioration", sub: "optionnelle", optional: true, title: "Amélioration de l'image", tools: ["OpenCV", "Non-Local Means", "CLAHE", "correction gamma"],
    text: "Utilisée seulement avec le réglage « Photo difficile ». Trois corrections : le débruitage enlève le grain, CLAHE augmente le contraste région par région sans changer les couleurs, et la correction gamma éclaircit une photo trop sombre.",
    points: ["débruitage Non-Local Means (h = 5)", "CLAHE sur le canal de luminosité (limite 2, tuiles 8 × 8)", "gamma automatique, seulement si la photo est sombre"],
    live: (d) => d.enhance ? { imgs: [[d.images.before, "avant", true], [d.images.after, "après", true]] } : { note: "Non utilisée pour cette photo (réglage « Bonne lumière »)." } },
  { short: "Véhicules", sub: "détection", title: "Détection des véhicules", tools: ["YOLO11s", "Ultralytics", "modèle pré-entraîné COCO"],
    text: "Un détecteur d'objets YOLO11s, déjà entraîné sur le jeu de données COCO, trouve les voitures, motos, bus et camions. Chercher la plaque à l'intérieur d'un véhicule évite de prendre un panneau ou une enseigne pour une plaque.",
    points: ["4 classes gardées : voiture, moto, bus, camion", "seuil de confiance réglé par la « sensibilité »", "si aucun véhicule n'est trouvé, la plaque est cherchée dans toute la photo"],
    live: (d) => ({ imgs: [[d.images.annotated, "véhicules (bleu) et plaques (vert)", true]], kv: d.vehicles.map((v) => [cap(v.cls), pct(v.conf) + " %"]) }) },
  { short: "Plaque", sub: "localisation", title: "Localisation de la plaque", tools: ["YOLO11n", "Ultralytics", "entraîné sur des plaques tunisiennes"],
    text: "Un second détecteur, YOLO11n, a été entraîné pour ce projet sur environ 1 400 photos de plaques tunisiennes. Il cherche la plaque dans la zone de chaque véhicule (agrandie de 5 %), puis la position est ramenée dans la photo entière.",
    points: ["une plaque par véhicule : la plus sûre", "apprentissage par transfert depuis les poids COCO"],
    live: (d, p) => p && d.images.crop ? { imgs: [[d.images.crop, "plaque découpée"]], kv: [["fiabilité", pct(p.plate_conf) + " %"], ["cherchée", p.source === "vehicle" ? "dans le véhicule" : "dans toute la photo"]] } : { note: "Aucune plaque trouvée sur cette photo." } },
  { short: "Préparation", sub: "prétraitement", title: "Préparation de la plaque", tools: ["OpenCV", "Canny + Hough", "CLAHE", "seuil d'Otsu"],
    text: "La plaque est découpée avec une marge de 8 %, tournée de 90° si la photo est couchée, puis passée en niveaux de gris. Son inclinaison est mesurée avec les contours (Canny) et les lignes droites (Hough) pour la redresser.",
    points: ["redressement limité à ± 20°", "versions produites : grise, redressée, contrastée (CLAHE), binaire (Otsu)", "la lecture standard utilise la version grise, qui donne les meilleurs résultats"],
    live: (d, p) => p && d.images.grey ? { imgs: [[d.images.grey, "gris"], [d.images.deskewed, `redressée (${p.angle > 0 ? "+" : ""}${fr(p.angle, 1)}°)`], [d.images.clahe, "contraste (CLAHE)"], [d.images.otsu, "binaire (Otsu)"]] } : { note: "Pas de plaque à préparer." } },
  { short: "Lecture", sub: "OCR", title: "Lecture des caractères", tools: ["CRNN + CTC", "PyTorch", "EasyOCR (alternative)"],
    text: "La lecture standard est un réseau CRNN entraîné pour ce projet sur des plaques tunisiennes : une partie convolutive regarde l'image tranche par tranche, une partie récurrente (BiLSTM) lit les tranches dans les deux sens, et la perte CTC permet d'apprendre sans découper les caractères. Le mot « تونس » est lu directement comme une seule marque.",
    points: ["entrée : plaque grise de 32 × 128 pixels", "décodage : le caractère le plus probable par tranche, sans répétitions ni vides", "lecture alternative : EasyOCR, un lecteur général, gardé pour comparer"],
    live: (d, p) => p && d.images.ocr_input ? { imgs: [[d.images.ocr_input, "image lue"]], kv: [["texte lu", p.raw || "∅"], ["fiabilité", pct(p.conf) + " %"], ["méthode", d.ocr === "crnn" ? "standard (CRNN)" : "alternative (EasyOCR)"]] } : { note: "Pas de lecture." } },
  { short: "Validation", sub: "règles", title: "Vérification du format tunisien", tools: ["expressions régulières", "Python"],
    text: "Le texte lu est comparé aux formats des plaques tunisiennes. Les lettres qui ressemblent à des chiffres sont corrigées (O → 0, S → 5…). Un texte qui ne respecte aucun format est marqué « incertain » : le système n'invente rien.",
    points: ["série Tunis : 1 à 3 chiffres, تونس, 1 à 4 chiffres", "série NT : 1 à 6 chiffres puis نت", "une erreur de chiffre au bon format ne peut pas être détectée : d'où le contrôle visuel de l'agent"],
    live: (d, p) => p ? { kv: [["texte lu", p.raw || "∅"], ["résultat", p.valid ? plateText(p.label) : "format invalide"], ["statut", verdictOf(p).tag]] } : { note: "Pas de texte à vérifier." } },
];

function renderPipeline() {
  const d = state.current, p = mainOf(d);
  $("pl-source").textContent = d ? `Dernière photo : ${d.source.name}` : "Aucune photo analysée";
  $("flow").innerHTML = STAGES.map((s, i) => {
    const status = !d ? "" : s.optional && !d.enhance ? "skip" : (i >= 3 && !p) ? "" : "done";
    return `<li class="${d && status === "done" ? "passed" : ""}"><button class="node ${s.optional ? "optional" : ""} ${status} ${i === state.stage ? "is-on" : ""}" data-i="${i}">
      <span class="k"><i>${i}</i></span><b>${s.short}</b><small>${s.sub}</small></button></li>`;
  }).join("");
  document.querySelectorAll(".node").forEach((n) => n.addEventListener("click", () => { state.stage = +n.dataset.i; renderPipeline(); }));

  const s = STAGES[state.stage];
  $("pl-info").innerHTML = `<div class="pl-title"><span>${state.stage}</span><h3>${s.title}</h3></div>
    <p class="pl-text">${s.text}</p>
    <div class="pl-section"><h4>Outils</h4><div class="toolchips">${s.tools.map((t) => `<span class="toolchip">${t}</span>`).join("")}</div></div>
    <div class="pl-section"><h4>En pratique</h4><ul class="pl-list">${s.points.map((x) => `<li>${x}</li>`).join("")}</ul></div>`;

  let html = "";
  if (!d) html = `<div class="live-empty">Analysez une photo dans <button class="link" data-goto2="control">Contrôle</button> pour voir cette étape sur une vraie photo.</div>`;
  else {
    const live = s.live(d, p);
    if (live.note) html = `<div class="live-empty">${live.note}</div>`;
    if (live.imgs) html += `<div class="live-grid">${live.imgs.filter((x) => x[0]).map(([src, cap2, big]) =>
      `<figure><div class="im ${big ? "big" : ""}"><img src="${src}" alt="${cap2}"></div><figcaption>${cap2}</figcaption></figure>`).join("")}</div>`;
    if (live.kv && live.kv.length) html += `<div class="live-kv">${live.kv.map(([k, v]) => `<span>${k} : <b>${esc(v)}</b></span>`).join("")}</div>`;
  }
  $("pl-live").innerHTML = html;
  document.querySelectorAll("[data-goto2]").forEach((b) => b.addEventListener("click", () => openPage(b.dataset.goto2)));

  $("log-n").textContent = d ? `${d.log.length} lignes` : "";
  $("log").innerHTML = d ? d.log.map((l) => `<div class="${l.level === "info" ? "" : l.level}"><span class="t">${l.t}</span>${esc(l.msg)}</div>`).join("")
    : `<span class="text-muted">Le journal de la dernière analyse s'affichera ici.</span>`;
}

const TOOLS = [
  ["Python", "langage de tout le projet"], ["PyTorch", "entraînement et exécution des réseaux"],
  ["Ultralytics YOLO11", "détection des véhicules et des plaques"], ["OpenCV", "amélioration, découpe et préparation des images"],
  ["CRNN + CTC", "lecture des caractères, entraînée pour ce projet"], ["EasyOCR", "lecture alternative, pour comparer"],
  ["FastAPI", "serveur : reçoit la photo et renvoie le résultat"], ["Tailwind CSS", "mise en forme de cette interface"],
];
$("tools").innerHTML = TOOLS.map(([n, r]) => `<div class="tool"><b>${n}</b><p>${r}</p></div>`).join("");

// ------------------------------------------------------------ démarrage
async function init() {
  updateCount(); renderRecent();
  try {
    const s = await (await fetch("/api/status")).json();
    $("sys").className = "sys ready";
    $("sys-text").textContent = "Système prêt";
    if (s.examples.length) {
      $("examples-wrap").classList.remove("hidden");
      $("examples").innerHTML = s.examples.map((n) =>
        `<button class="ex" data-name="${esc(n)}" title="${esc(n)}"><img src="/static/examples/${encodeURIComponent(n)}" alt=""></button>`).join("");
      document.querySelectorAll(".ex").forEach((el) => el.addEventListener("click", async (e) => {
        e.preventDefault();
        const blob = await (await fetch(`/static/examples/${encodeURIComponent(el.dataset.name)}`)).blob();
        analyze(new File([blob], el.dataset.name, { type: blob.type }));
      }));
    }
  } catch {
    $("sys").className = "sys down";
    $("sys-text").textContent = "Serveur hors ligne";
  }
}
init();
