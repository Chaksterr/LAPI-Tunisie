// LAPI Tunisie · poste de contrôle : comportement de la page.
// La photo est envoyée au serveur (POST /api/analyze). Chaque contrôle est ajouté au registre de ce poste.

const $ = (id) => document.getElementById(id);
const TUNIS = "تونس", NT = "نت";
const DEFAULTS = { light: "day", sensitivity: "normal", reader: "crnn", anim: "on" };
const SENS = { strict: [0.55, 0.45], normal: [0.4, 0.25], high: [0.25, 0.1] };   // seuils véhicules, plaques
const state = { settings: loadSettings(), current: null, view: "after", register: loadRegister(),
  videos: loadVideoRegister(), regTab: "photos", stage: 0 };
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
// texte de plaque dans une ligne (tableaux, listes) : ordre gauche -> droite forcé,
// sinon le navigateur place le mot arabe à la fin ("117 3989 تونس")
function plateInline(label) {
  let m = /^(\d{1,3})T(\d{1,4})$/.exec(label || "");
  if (m) return `<span dir="ltr" class="pl-inline">${m[1]} <bdi>${TUNIS}</bdi> ${m[2]}</span>`;
  m = /^(\d{1,6})N$/.exec(label || "");
  if (m) return `<span dir="ltr" class="pl-inline">${m[1]} <bdi>${NT}</bdi></span>`;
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
// thème : celui choisi sur ce poste, sinon celui du système (clair ou sombre)
{
  let t = null;
  try { t = localStorage.getItem("lapi-theme"); } catch {}
  document.documentElement.dataset.theme = t || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
}
$("theme").addEventListener("click", () => {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  try { localStorage.setItem("lapi-theme", next); } catch {}
});

// ------------------------------------------------------------ pages
// L'onglet Contrôle a deux modes, photo (page-control) et vidéo (page-video), choisis en haut à droite.
const PAGES = {
  control: ["Contrôle par photo", "Déposez la photo : le numéro de la plaque s'affiche dans la fiche."],
  video: ["Contrôle par vidéo", "Déposez une vidéo : chaque véhicule est suivi, et sa plaque est lue sur plusieurs images."],
  register: ["Registre des contrôles", "L'historique des contrôles faits sur ce poste : par photo et par vidéo."],
  pipeline: ["Fonctionnement du système", "Le traitement d'une photo, étape par étape, avec les outils utilisés."],
};
const MODES = ["control", "video"];
let controlMode = "control";
try { if (localStorage.getItem("lapi-mode") === "video") controlMode = "video"; } catch {}

function openPage(page) {
  if (page === "control") page = controlMode;                 // Contrôle : le dernier mode choisi
  const tab = MODES.includes(page) ? "control" : page;
  document.querySelectorAll(".nav[data-page]").forEach((x) => x.classList.toggle("is-on", x.dataset.page === tab));
  for (const p of Object.keys(PAGES)) $(`page-${p}`).classList.toggle("hidden", p !== page);
  $("mode-switch").classList.toggle("hidden", tab !== "control");
  document.querySelectorAll("#mode-switch button").forEach((b) => b.classList.toggle("is-on", b.dataset.mode === page));
  $("page-title").textContent = PAGES[page][0];
  $("page-sub").textContent = PAGES[page][1];
  if (page === "register") { renderRegister(); renderVideoRegister(); }
  if (page === "pipeline") renderPipeline();
  history.replaceState(null, "", `#${HASH_OF[page]}`);       // adresse de la page : lien direct possible
  window.scrollTo({ top: 0 });
}
// liens directs : /#photo, /#video, /#registre, /#registre-videos, /#fonctionnement
const HASH_OF = { control: "photo", video: "video", register: "registre", pipeline: "fonctionnement" };
function openFromHash() {
  const h = location.hash.slice(1);
  if (h === "photo" || h === "video") return setMode(h === "photo" ? "control" : "video");
  if (h.startsWith("registre")) { regTab(h === "registre-videos" ? "videos" : "photos"); return openPage("register"); }
  if (h === "fonctionnement") return openPage("pipeline");
  openPage("control");
}
window.addEventListener("hashchange", openFromHash);
function setMode(mode) {
  controlMode = mode;
  try { localStorage.setItem("lapi-mode", mode); } catch {}
  openPage(mode);
}
document.querySelectorAll("[data-page]").forEach((b) => b.addEventListener("click", () => openPage(b.dataset.page)));
document.querySelectorAll("#mode-switch button").forEach((b) => b.addEventListener("click", () => setMode(b.dataset.mode)));
document.querySelectorAll("[data-goto]").forEach((b) => b.addEventListener("click", () => {
  if (b.dataset.reg) regTab(b.dataset.reg);        // registre : partie photos ou vidéos
  openPage(b.dataset.goto);
}));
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
  setMode("control");
}
$("btn-new").addEventListener("click", newControl);

// ------------------------------------------------------------ analyse
const BUSY = ["Recherche du véhicule", "Localisation de la plaque", "Préparation de la plaque", "Lecture des caractères", "Vérification du format"];

async function analyze(file) {
  if (!/^image\/(jpeg|png|webp)$/.test(file.type)) return toast("Utiliser une photo JPG ou PNG.");
  setMode("control");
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
function updateCount() {
  $("nav-count").textContent = state.register.length + state.videos.length;
  $("reg-n-photos").textContent = state.register.length;
  $("reg-n-videos").textContent = state.videos.length;
}
function renderRecent() {
  const last = state.register.slice(0, 4);
  $("recent").innerHTML = last.length ? last.map((r) => `<div class="rc">${r.thumb ? `<img src="${r.thumb}" alt="">` : "<img alt=\"\">"}
      <div class="min-w-0"><b>${plateInline(r.label)}</b><small>${new Date(r.when).toLocaleTimeString("fr-FR")} · <span class="tag ${r.cls}">${esc(r.status)}</span></small></div></div>`).join("")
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
      <td>${r.thumb ? `<img src="${r.thumb}" alt="">` : ""}</td><td class="pl">${plateInline(r.label)}</td>
      <td><span class="tag ${r.cls}">${esc(r.status)}</span></td><td>${r.label && r.cls !== "edited" ? pct(r.conf) + " %" : "—"}</td>
      <td class="text-muted">${esc(r.file)}</td></tr>`;
  }).join("");
}
$("reg-search").addEventListener("input", renderRegister);
function downloadCSV(name, head, rows) {
  const lines = rows.map((r) => r.map((x) => `"${String(x ?? "").replaceAll('"', '""')}"`).join(";"));
  const blob = new Blob(["﻿" + [head.join(";"), ...lines].join("\n")], { type: "text/csv;charset=utf-8" });
  Object.assign(document.createElement("a"), { href: URL.createObjectURL(blob), download: `${name}-${new Date().toISOString().slice(0, 10)}.csv` }).click();
}
$("reg-export").addEventListener("click", () => {
  if (!state.register.length) return toast("Le registre des photos est vide.");
  downloadCSV("registre-photos", ["reference", "date", "heure", "plaque", "statut", "fiabilite", "fichier"],
    state.register.map((r) => {
      const w = new Date(r.when);
      return [r.ref, w.toLocaleDateString("fr-FR"), w.toLocaleTimeString("fr-FR"), r.label, r.status, r.label ? pct(r.conf) : "", r.file];
    }));
});
$("reg-clear").addEventListener("click", () => {
  if (!state.register.length || !confirm("Vider le registre des photos de ce poste ?")) return;
  state.register = []; saveRegister(); updateCount(); renderRegister(); renderRecent();
});

// ------------------------------------------------------------ registre des vidéos (gardé dans ce navigateur)
// Une ligne par vidéo analysée, avec ses plaques acceptées. La vidéo elle-même n'est pas gardée.
function loadVideoRegister() { try { return JSON.parse(localStorage.getItem("lapi-registre-videos") || "[]"); } catch { return []; } }
function saveVideoRegister() {
  try { localStorage.setItem("lapi-registre-videos", JSON.stringify(state.videos)); }
  catch { state.videos = state.videos.slice(0, 20); try { localStorage.setItem("lapi-registre-videos", JSON.stringify(state.videos)); } catch {} }
}
function addVideoToRegister(j) {
  if (state.videos.some((x) => x.job === j.id)) return false;      // page rechargée : déjà enregistrée
  const list = j.result.vehicles, n = (s) => list.filter((v) => v.status === s).length;
  state.videos.unshift({
    ref: `VID-${j.id.toUpperCase()}`, job: j.id, when: new Date().toISOString(), file: j.name,
    duration: j.meta.duration, stride: j.stride, seconds: j.result.seconds, device: j.result.device,
    vehicles: list.length, accepted: n("acceptée"), uncertain: n("incertaine"),
    plates: list.filter((v) => v.status === "acceptée")
      .map((v) => ({ id: v.id, label: v.label, first: v.first, last: v.last, votes: v.votes, conf: v.conf })),
  });
  state.videos = state.videos.slice(0, 100);
  saveVideoRegister(); updateCount(); renderVideoRegister();
  return true;
}
const normPlate = (s) => s.trim().toUpperCase().replace(/\s+/g, "").replace(TUNIS, "T");
function renderVideoRegister() {
  const q = normPlate($("regv-search").value);
  const rows = state.videos.filter((r) => !q || r.plates.some((p) => p.label.includes(q)));
  $("regv-empty").classList.toggle("hidden", rows.length > 0);
  $("regv-empty").textContent = state.videos.length ? "Aucune vidéo ne contient cette plaque." : "Aucune vidéo enregistrée.";
  $("regv-body").innerHTML = rows.map((r) => {
    const w = new Date(r.when);
    const chips = r.plates.length ? `<div class="chips">${r.plates.map((p) =>
      `<span class="chip${q && p.label.includes(q) ? " hit" : ""}" title="véhicule #${p.id} · ${fmtT(p.first)} → ${fmtT(p.last)} · ${p.votes} votes">${plateInline(p.label)}</span>`).join("")}</div>`
      : `<span class="text-muted">aucune</span>`;
    return `<tr><td class="font-mono text-muted">${esc(r.ref)}</td><td>${w.toLocaleDateString("fr-FR")} · ${w.toLocaleTimeString("fr-FR")}</td>
      <td class="text-muted">${esc(r.file)}</td><td>${fr(r.duration, 1)} s</td>
      <td>${r.vehicles} <span class="text-muted">· ${r.accepted} acceptées</span></td>
      <td class="chips-cell">${chips}</td>
      <td class="text-muted">${fr(r.seconds, 1)} s · ${r.device === "cuda" ? "GPU" : "CPU"} · 1 image sur ${r.stride}</td></tr>`;
  }).join("");
}
$("regv-search").addEventListener("input", renderVideoRegister);
$("regv-export").addEventListener("click", () => {
  if (!state.videos.length) return toast("Le registre des vidéos est vide.");
  const rows = [];
  for (const r of state.videos) {
    const w = new Date(r.when);
    for (const p of r.plates)
      rows.push([r.ref, w.toLocaleDateString("fr-FR"), w.toLocaleTimeString("fr-FR"), r.file, p.label, `#${p.id}`,
        fr(p.first, 2), fr(p.last, 2), p.votes, pct(p.conf)]);
  }
  downloadCSV("registre-videos", ["reference", "date", "heure", "fichier", "plaque", "vehicule", "apparition_s", "disparition_s", "votes", "fiabilite"], rows);
});
$("regv-clear").addEventListener("click", () => {
  if (!state.videos.length || !confirm("Vider le registre des vidéos de ce poste ?")) return;
  state.videos = []; saveVideoRegister(); updateCount(); renderVideoRegister();
});

// les deux parties du registre
function regTab(which) {
  state.regTab = which;
  document.querySelectorAll("#reg-tabs button").forEach((b) => b.classList.toggle("is-on", b.dataset.reg === which));
  $("reg-photos").classList.toggle("hidden", which !== "photos");
  $("reg-videos").classList.toggle("hidden", which !== "videos");
}
document.querySelectorAll("#reg-tabs button").forEach((b) => b.addEventListener("click", () => regTab(b.dataset.reg)));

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
    points: ["entrée : plaque grise de 32 × 128 pixels", "décodage : le caractère le plus probable par tranche, sans répétitions ni vides", "lecture alternative : EasyOCR, un lecteur général, gardé pour comparer", "lecture cloud : Azure AI Vision (Microsoft), en option, pour comparer"],
    live: (d, p) => p && d.images.ocr_input ? { imgs: [[d.images.ocr_input, "image lue"]], kv: [["texte lu", p.raw || "∅"], ["fiabilité", pct(p.conf) + " %"], ["méthode", { crnn: "standard (CRNN)", easyocr: "alternative (EasyOCR)", azure: "cloud (Azure AI Vision)" }[d.ocr] || d.ocr]] } : { note: "Pas de lecture." } },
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
  ["CRNN + CTC", "lecture des caractères, entraînée pour ce projet"], ["EasyOCR", "lecture alternative, pour comparer"], ["Azure AI Vision", "lecture cloud en option, pour comparer"],
  ["FastAPI", "serveur : reçoit la photo et renvoie le résultat"], ["Tailwind CSS", "mise en forme de cette interface"],
];
$("tools").innerHTML = TOOLS.map(([n, r]) => `<div class="tool"><b>${n}</b><p>${r}</p></div>`).join("");

// ------------------------------------------------------------ vidéo
// La vidéo est envoyée au serveur (POST /api/video), qui la traite en arrière-plan.
// La page demande où en est le traitement toutes les 0,6 s, puis affiche la vidéo annotée et le tableau.
const V = { job: null, timer: null, stride: 3, filter: "acceptée" };
const VIDEO_EXT = /\.(mp4|mov|avi|mkv|webm|m4v)$/i;
const V_STATUS = { "acceptée": ["ok", "Acceptée"], "incertaine": ["warn", "Incertaine"], "illisible": ["bad", "Illisible"] };
const fmtT = (s) => `${Math.floor(s / 60)}:${fr(s % 60, 1).padStart(4, "0")}`;

function vState(which) {
  for (const id of ["v-empty", "v-busy", "v-done"]) $(id).classList.toggle("hidden", id !== which);
  $("v-new").classList.toggle("hidden", which !== "v-done");
  $("v-sum-empty").classList.toggle("hidden", which === "v-done");
  $("v-sum").classList.toggle("hidden", which !== "v-done");
  $("v-table-wrap").classList.toggle("hidden", which !== "v-done");
}
function vReset() {
  clearTimeout(V.timer);
  V.job = null;
  $("v-video").removeAttribute("src"); $("v-video").load();
  $("v-ref").textContent = "";
  vState("v-empty");
}

async function vUpload(file) {
  if (!file) return;
  if (!VIDEO_EXT.test(file.name)) return toast("Format non pris en charge : envoyer une vidéo MP4, MOV, AVI, MKV ou WEBM.");
  vState("v-busy");
  $("v-busy-name").textContent = file.name;
  $("v-bar").style.width = "0%";
  $("v-pct").textContent = "Envoi de la vidéo…";
  $("v-eta").textContent = `${fr(file.size / 2 ** 20, 1)} Mo`;
  $("v-live").innerHTML = "";
  const form = new FormData();
  form.append("file", file);
  form.append("stride", V.stride);
  try {
    const res = await fetch("/api/video", { method: "POST", body: form });
    const d = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(d.detail || `erreur ${res.status}`);
    vPoll(d.id);
  } catch (err) {
    toast(`Vidéo refusée : ${err.message}`);
    vState("v-empty");
  }
}

async function vPoll(id) {
  clearTimeout(V.timer);
  let j;
  try {
    const res = await fetch(`/api/video/${id}`);
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || `erreur ${res.status}`);
    j = await res.json();
  } catch (err) {
    toast(`Suivi impossible : ${err.message}`);
    return vReset();
  }
  V.job = j;
  if (j.status === "done") return vShow(j);
  if (j.status === "error") { toast(`Erreur pendant l'analyse : ${j.error}`); return vReset(); }
  if (j.status === "cancelled") { toast("Analyse annulée."); return vReset(); }
  vProgress(j);
  V.timer = setTimeout(() => vPoll(id), 600);
}

function vProgress(j) {
  vState("v-busy");
  $("v-busy-name").textContent = j.name;
  const p = j.progress, total = p.total || j.meta.frames || 1;
  const ratio = Math.min(1, p.frame / total);
  $("v-bar").style.width = `${(100 * ratio).toFixed(1)}%`;
  $("v-pct").textContent = j.status === "queued" ? "En attente…" : `${Math.round(100 * ratio)} %`;
  const left = p.speed > 0 ? (total - p.frame) / j.stride / p.speed : null;
  $("v-eta").textContent = p.phase === "encoding" ? "finalisation de la vidéo annotée…"
    : left !== null && p.frame ? `environ ${Math.ceil(left)} s restantes` : "démarrage des modèles…";
  $("v-live").innerHTML = [
    ["Image", `${p.frame} / ${total}`], ["Vitesse", `${fr(p.speed, 1)} images/s`],
    ["Véhicules suivis", p.vehicles], ["Plaques acceptées", p.accepted],
  ].map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join("");
}

function vShow(j) {
  const r = j.result, m = j.meta, list = r.vehicles;
  const n = (s) => list.filter((v) => v.status === s).length;
  vState("v-done");
  $("v-video").src = `/api/video/${j.id}/annotee.mp4`;
  $("v-name").textContent = j.name;
  $("v-meta").textContent = `${m.width} × ${m.height} · ${fr(m.duration, 1)} s · ${Math.round(m.fps)} images/s`;
  $("v-ref").textContent = `VID-${j.id.toUpperCase()}`;
  $("v-facts").innerHTML = [
    ["Durée de la vidéo", `${fr(m.duration, 1)} s`], ["Images analysées", `${r.frames} (1 sur ${j.stride})`],
    ["Temps d'analyse", `${fr(r.seconds, 1)} s`], ["Vitesse", `${fr(r.speed, 1)} images/s (${r.device === "cuda" ? "GPU" : "CPU"})`],
    ["Véhicules suivis", list.length], ["Plaques acceptées", n("acceptée")],
    ["Incertaines", n("incertaine")], ["Illisibles", n("illisible")],
  ].map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join("");
  $("v-rule-votes").textContent = r.settings.min_votes;
  $("v-rule-conf").textContent = `${pct(r.settings.min_conf)} %`;
  $("v-dl-video").href = `/api/video/${j.id}/annotee.mp4`;
  $("v-dl-video").download = `${j.name.replace(/\.[^.]+$/, "")}-annotee.mp4`;
  $("v-dl-csv").href = `/api/video/${j.id}/vehicules.csv`;
  vTable();
  if (addVideoToRegister(j)) toast(`Vidéo ajoutée au registre (${n("acceptée")} plaques acceptées).`);
}

function vTable() {
  if (!V.job || !V.job.result) return;
  const q = $("v-search").value.trim().toUpperCase().replace(/\s+/g, "").replace(TUNIS, "T");
  const rows = V.job.result.vehicles.filter((v) =>
    (V.filter === "all" || v.status === V.filter) && (!q || (v.label || v.candidate).toUpperCase().includes(q)));
  $("v-table-empty").classList.toggle("hidden", rows.length > 0);
  $("v-table-empty").textContent = q ? "Aucun véhicule ne correspond à la recherche." : "Aucun véhicule dans cette catégorie.";
  $("v-body").innerHTML = rows.map((v) => {
    const [cls, tag] = V_STATUS[v.status];
    const text = v.label ? `<span class="pl">${plateInline(v.label)}</span>`
      : v.candidate ? `<span class="pl cand" title="meilleure lecture, pas assez sûre">${plateInline(v.candidate)} ?</span>` : "—";
    return `<tr><td class="font-mono text-muted">#${v.id}</td>
      <td>${v.crop ? `<img class="v-crop" src="${v.crop}" alt="plaque du véhicule ${v.id}">` : ""}</td>
      <td>${text}</td><td><span class="tag ${cls}">${tag}</span></td>
      <td>${v.votes ? `${v.votes} / ${v.valid_readings}` : "—"}</td>
      <td>${v.conf !== null ? pct(v.conf) + " %" : "—"}</td>
      <td><button class="seek" data-t="${v.first}">${fmtT(v.first)} → ${fmtT(v.last)}</button></td>
      <td class="text-muted">${esc(cap(v.type))}</td></tr>`;
  }).join("");
  document.querySelectorAll(".seek").forEach((b) => b.addEventListener("click", () => {
    const vid = $("v-video");
    vid.currentTime = Number(b.dataset.t);
    vid.play().catch(() => {});
    vid.scrollIntoView({ behavior: "smooth", block: "center" });
  }));
}

$("v-file").addEventListener("change", (e) => { vUpload(e.target.files[0]); e.target.value = ""; });
const vDrop = $("v-drop");
["dragenter", "dragover"].forEach((ev) => vDrop.addEventListener(ev, (e) => { e.preventDefault(); vDrop.classList.add("over"); }));
["dragleave", "drop"].forEach((ev) => vDrop.addEventListener(ev, (e) => { e.preventDefault(); vDrop.classList.remove("over"); }));
vDrop.addEventListener("drop", (e) => vUpload(e.dataTransfer.files[0]));
document.querySelectorAll("#v-stride button").forEach((b) => b.addEventListener("click", () => {
  V.stride = Number(b.dataset.stride);
  document.querySelectorAll("#v-stride button").forEach((x) => x.classList.toggle("is-on", x === b));
}));
document.querySelectorAll("#v-filter button").forEach((b) => b.addEventListener("click", () => {
  V.filter = b.dataset.f;
  document.querySelectorAll("#v-filter button").forEach((x) => x.classList.toggle("is-on", x === b));
  vTable();
}));
$("v-search").addEventListener("input", vTable);
$("v-cancel").addEventListener("click", async () => {
  if (!V.job) return vReset();
  $("v-pct").textContent = "Annulation…";
  await fetch(`/api/video/${V.job.id}/cancel`, { method: "POST" }).catch(() => {});
});
$("v-new").addEventListener("click", vReset);

// ------------------------------------------------------------ démarrage
async function init() {
  updateCount(); renderRecent();
  openFromHash();                                 // la page demandée dans l'adresse, sinon le contrôle (dernier mode)
  try {
    const s = await (await fetch("/api/status")).json();
    $("sys").className = "sys ready";
    $("sys-text").textContent = `Système prêt · ${s.device === "cuda" ? "GPU" : "CPU"}`;
    if (s.video_job) vPoll(s.video_job);          // page rechargée : on retrouve la dernière vidéo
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
