"""LAPI Tunisie : serveur du site web (FastAPI).

Lancer depuis la racine du dépôt :

    uvicorn web.server:app --port 8000

puis ouvrir http://localhost:8000

Le serveur charge les modèles une seule fois, reçoit une photo, appelle
anpr.run_image (le même code que celui évalué) et renvoie le résultat en JSON.
La page (web/static/) ne fait que l'affichage.
"""
import base64
import sys
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent.parent          # racine du dépôt
STATIC = Path(__file__).resolve().parent / "static"
MODELS_DIR = ROOT / "models"
sys.path.insert(0, str(ROOT))
import anpr  # noqa: E402

# scores mesurés dans le notebook anpr-evaluation (50 photos de test étiquetées)
MEASURED = {"crnn": {"exact": 88.0, "cer": 0.025}, "easyocr": {"exact": 50.0, "cer": 0.242},
            "detection": "50 / 50"}
VEHICLE_FR = {"car": "voiture", "motorcycle": "moto", "bus": "bus", "truck": "camion", None: None}
INPUT_FR = {"grey": "plaque grise", "deskewed": "plaque redressée", "filtered": "plaque filtrée (CLAHE)",
            "otsu": "plaque binarisée (Otsu)", None: None}

LOCK = threading.Lock()          # un seul calcul à la fois : les modèles ne sont pas partagés entre threads


@asynccontextmanager
async def lifespan(app):
    # chargement des modèles au démarrage ; yolo11s.pt est téléchargé dans models/ la première fois
    anpr.load_models(str(MODELS_DIR / "plate_detector.pt"), str(MODELS_DIR / "crnn.pth"),
                     vehicle_model_path=str(MODELS_DIR / "yolo11s.pt"), use_easyocr=False)
    yield


app = FastAPI(title="LAPI Tunisie", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


def load_easyocr():
    """EasyOCR n'est chargé qu'à la première demande (lourd, et moins bon que le CRNN)."""
    if anpr.MODELS["easyocr"] is None:
        import easyocr
        anpr.MODELS["easyocr"] = easyocr.Reader(["en"], gpu=(anpr.DEVICE == "cuda"), verbose=False)


def to_b64(img, max_w=1280):
    """Image OpenCV (BGR ou gris) -> data URL JPEG, pour l'afficher directement dans la page."""
    if img is None or img.size == 0:
        return None
    if img.shape[1] > max_w:
        s = max_w / img.shape[1]
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode() if ok else None


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/status")
def status():
    """État du système, affiché en haut de la page."""
    crnn = anpr.MODELS.get("crnn_info") or {}
    examples = sorted(p.name for p in (STATIC / "examples").glob("*")
                      if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    return {"device": anpr.DEVICE, "crnn_epoch": crnn.get("epoch"), "crnn_val_exact": crnn.get("val_exact"),
            "easyocr_loaded": anpr.MODELS["easyocr"] is not None, "measured": MEASURED, "examples": examples,
            # dernier traitement vidéo : la page le retrouve si elle est rechargée
            "video_job": next(reversed(JOBS), None)}


@app.post("/api/analyze")
def analyze(file: UploadFile = File(...), ocr: str = Form("crnn"), enhance: bool = Form(False),
            conf_vehicle: float = Form(0.4), conf_plate: float = Form(0.25)):
    """Analyse une photo : véhicules, plaques, lecture, règles. Renvoie tout ce que la page affiche."""
    if ocr not in ("crnn", "easyocr", "azure"):
        raise HTTPException(400, "ocr doit valoir 'crnn', 'easyocr' ou 'azure'")
    if ocr == "azure":
        try:
            anpr.load_azure()
        except ImportError:
            raise HTTPException(503, "lecture Azure : installer azure-ai-vision-imageanalysis et python-dotenv")
        except RuntimeError as e:
            raise HTTPException(503, f"lecture Azure : {e}")
    if video_running():
        raise HTTPException(409, "une vidéo est en cours d'analyse : réessayer quand elle sera terminée")
    img = cv2.imdecode(np.frombuffer(file.file.read(), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "fichier illisible : envoyer une image JPG ou PNG")

    # même réduction que dans le pipeline (plus grand côté : 1280 px)
    scale = min(1.0, anpr.MAX_SIDE / max(img.shape[:2]))
    if scale < 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    log = []
    def note(msg, level="info"):
        log.append({"t": datetime.now().strftime("%H:%M:%S"), "msg": msg, "level": level})

    note(f"source reçue : {file.filename} ({img.shape[1]} x {img.shape[0]} px)")
    with LOCK:
        if ocr == "easyocr":
            load_easyocr()
        start = time.time()
        try:
            scene, vehicles, results = anpr.run_image(img, ocr=ocr, enhance=enhance,
                                                      conf_vehicle=conf_vehicle, conf_plate=conf_plate)
        except Exception as e:
            if ocr != "azure":
                raise
            # clé refusée, quota dépassé, pas d'Internet... : message clair au lieu d'une erreur 500
            raise HTTPException(502, f"lecture Azure impossible : {getattr(e, 'message', None) or e}")
        seconds = time.time() - start
    main = anpr.main_plate(results)

    # journal des étapes
    if enhance:
        note("étape 1 · amélioration de l'image (débruitage, CLAHE, gamma)")
    note(f"étape 2 · {len(vehicles)} véhicule(s) détecté(s)"
         + (" : " + ", ".join(f"{VEHICLE_FR.get(v['cls'], v['cls'])} {v['conf']:.2f}" for v in vehicles) if vehicles else ""))
    for r in results:
        where = (f"dans le véhicule ({VEHICLE_FR.get(r['vehicle'], r['vehicle'])})" if r["source"] == "vehicle"
                 else "dans toute la photo (aucun véhicule)")
        note(f"étape 3 · plaque localisée {where}, fiabilité {r['plate_conf']:.2f}")
        if r["type"] == "too small":
            note("étape 4 · plaque trop petite pour être lue", "error")
            continue
        s = r["steps"]
        note(f"étape 4 · découpe {s['crop'].shape[1]} x {s['crop'].shape[0]} px, angle {s['angle']:+.1f}°"
             + (", tournée de 90°" if s["turned_90"] else ""))
        note(f"étape 5 · lecture des caractères sur la {INPUT_FR.get(r['input'], r['input'])} → "
             f"« {anpr.clean(r['raw'])} » (fiabilité {r['conf']:.2f})")
        note("étape 6 · " + (f"format tunisien valide ({r['type']})" if r["valid"]
                             else "format invalide → lecture incertaine"), "ok" if r["valid"] else "error")
    if not results:
        note("aucune plaque trouvée", "error")
    note(f"analyse terminée en {seconds:.2f} s")

    # plaques
    plates = []
    for r in results:
        plates.append({
            "label": anpr.label(r["text"]) if r["valid"] else r["text"],
            "raw": anpr.clean(r["raw"]),
            "valid": r["valid"], "type": r["type"], "conf": round(float(r["conf"]), 3),
            "plate_conf": round(float(r["plate_conf"]), 3), "box": r["plate_box"],
            "vehicle": VEHICLE_FR.get(r["vehicle"], r["vehicle"]), "source": r["source"],
            "input": INPUT_FR.get(r["input"], r["input"]),
            "angle": round(float(r["steps"]["angle"]), 1) if r.get("steps") else 0.0,
        })

    # images : photo annotée, étapes de la plaque principale, avant / après
    boxes = [{"box": r["plate_box"], "conf": r["plate_conf"]} for r in results]
    images = {"annotated": to_b64(anpr.draw(scene, vehicles, boxes))}
    if enhance:
        images["before"] = to_b64(img)
        images["after"] = to_b64(scene)
    if main is not None and main.get("steps") is not None:
        s = main["steps"]
        if main["vehicle_box"]:
            x1, y1, x2, y2 = main["vehicle_box"]
            images["vehicle"] = to_b64(scene[y1:y2, x1:x2])
        images["crop"] = to_b64(s["crop"])
        images["deskewed"] = to_b64(s["deskewed"])
        images["ocr_input"] = to_b64(s[main["input"] or "grey"])
        images["grey"] = to_b64(s["grey"])
        images["clahe"] = to_b64(s["clahe"])
        images["otsu"] = to_b64(s["otsu"])

    return {
        "source": {"name": file.filename, "width": img.shape[1], "height": img.shape[0]},
        "seconds": round(seconds, 3), "device": anpr.DEVICE, "ocr": ocr, "enhance": enhance,
        "vehicles": [{"cls": VEHICLE_FR.get(v["cls"], v["cls"]), "conf": round(v["conf"], 3), "box": v["box"]}
                     for v in vehicles],
        "plates": plates, "main": results.index(main) if main is not None else None,
        "images": images, "log": log,
    }


# ============================================================ vidéo
# Une vidéo prend de quelques secondes à quelques minutes : elle est traitée dans un thread,
# et la page demande régulièrement où en est le traitement (GET /api/video/{id}).
# Un seul traitement à la fois (même verrou que les photos : les modèles ne sont pas partagés).
VIDEO_DIR = ROOT / "data" / "videos" / "web"         # data/videos/ est ignoré par git
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
VIDEO_MAX_MB = 500
VIDEO_MAX_S = 300                                    # 5 minutes au plus : au-delà, couper un extrait
JOBS = {}


class Cancelled(Exception):
    pass


def video_running():
    return any(j["status"] in ("queued", "running") for j in JOBS.values())


def video_public(job):
    """Ce que la page reçoit sur un traitement (sans les chemins de fichiers)."""
    keys = ("id", "status", "name", "meta", "stride", "progress", "result", "error")
    return {k: job.get(k) for k in keys}


def clean_old_videos(keep):
    """Ne garde sur le disque que le traitement en cours : les vidéos sont lourdes.
    On parcourt le dossier lui-même (et pas seulement JOBS), pour supprimer aussi
    les traitements faits avant un redémarrage du serveur."""
    import shutil
    for jid in list(JOBS):
        if jid != keep and JOBS[jid]["status"] not in ("queued", "running"):
            del JOBS[jid]
    for folder in VIDEO_DIR.iterdir():
        if folder.is_dir() and folder.name not in JOBS:
            shutil.rmtree(folder, ignore_errors=True)


def run_video_job(job):
    def on_progress(info):
        if job["cancel"]:
            raise Cancelled()
        job["progress"] = info

    with LOCK:
        if job["cancel"]:
            job["status"] = "cancelled"
            return
        job["status"] = "running"
        try:
            res = anpr.run_video(job["src"], out_video=job["dir"] / "annotee.mp4",
                                 out_csv=job["dir"] / "vehicules.csv", stride=job["stride"],
                                 progress=False, on_progress=on_progress, keep_crops=True)
        except Cancelled:
            job["status"] = "cancelled"
            return
        except Exception as e:                       # erreur affichée dans la page
            job["status"], job["error"] = "error", str(e)
            return
        finally:
            job["src"].unlink(missing_ok=True)       # la vidéo d'origine n'est plus utile

    vehicles = []
    for r in res["vehicles"]:
        vehicles.append({
            "id": r["id"], "type": VEHICLE_FR.get(r["type"], r["type"]), "status": r["status"],
            "label": r["label"], "candidate": r["candidate"], "votes": r["votes"],
            "valid_readings": r["valid_readings"], "readings": r["readings"],
            "conf": r["conf"], "first": r["first_s"], "last": r["last_s"],
            "crop": to_b64(r["crop"], max_w=260) if r.get("crop") is not None else None,
        })
    job["result"] = {
        "vehicles": vehicles, "seconds": round(res["seconds"], 1), "frames": res["frames"],
        "speed": round(res["frames"] / max(res["seconds"], 1e-9), 1), "device": anpr.DEVICE,
        "settings": {"min_votes": anpr.MIN_VOTES, "min_conf": anpr.MIN_VOTE_CONF, "stop_votes": anpr.STOP_VOTES},
    }
    job["status"] = "done"


@app.post("/api/video")
def video_upload(file: UploadFile = File(...), stride: int = Form(anpr.VIDEO_STRIDE)):
    """Reçoit une vidéo, vérifie qu'elle est lisible, puis lance son traitement en arrière-plan."""
    import shutil
    import uuid
    if video_running():
        raise HTTPException(409, "une vidéo est déjà en cours d'analyse")
    ext = Path(file.filename or "").suffix.lower()
    if ext not in VIDEO_EXT:
        raise HTTPException(400, "format non pris en charge : envoyer une vidéo MP4, MOV, AVI, MKV ou WEBM")
    if not 1 <= stride <= 10:
        raise HTTPException(400, "stride doit être compris entre 1 et 10")

    jid = uuid.uuid4().hex[:8]
    folder = VIDEO_DIR / jid
    folder.mkdir(parents=True, exist_ok=True)
    src = folder / f"source{ext}"
    with open(src, "wb") as out:
        shutil.copyfileobj(file.file, out, length=4 << 20)
    if src.stat().st_size > VIDEO_MAX_MB << 20:
        shutil.rmtree(folder, ignore_errors=True)
        raise HTTPException(413, f"vidéo trop lourde (plus de {VIDEO_MAX_MB} Mo)")

    cap = cv2.VideoCapture(str(src))
    ok, _ = cap.read()
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    meta = {"width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": round(fps, 2), "frames": frames, "duration": round(frames / fps, 1),
            "size_mb": round(src.stat().st_size / 2**20, 1)}
    cap.release()
    if not ok:
        shutil.rmtree(folder, ignore_errors=True)
        raise HTTPException(400, "vidéo illisible")
    if meta["duration"] > VIDEO_MAX_S:
        shutil.rmtree(folder, ignore_errors=True)
        raise HTTPException(400, f"vidéo trop longue ({meta['duration']:.0f} s) : "
                                 f"couper un extrait de {VIDEO_MAX_S // 60} minutes au plus")

    job = {"id": jid, "status": "queued", "name": file.filename, "meta": meta, "stride": stride,
           "progress": {"frame": 0, "total": frames, "processed": 0, "speed": 0, "vehicles": 0, "accepted": 0},
           "result": None, "error": None, "cancel": False, "dir": folder, "src": src}
    JOBS[jid] = job
    clean_old_videos(keep=jid)
    threading.Thread(target=run_video_job, args=(job,), daemon=True).start()
    return video_public(job)


def get_job(jid):
    if jid not in JOBS:
        raise HTTPException(404, "traitement inconnu (le serveur a peut-être redémarré)")
    return JOBS[jid]


@app.get("/api/video/{jid}")
def video_status(jid: str):
    return video_public(get_job(jid))


@app.post("/api/video/{jid}/cancel")
def video_cancel(jid: str):
    job = get_job(jid)
    job["cancel"] = True
    return {"ok": True}


@app.get("/api/video/{jid}/annotee.mp4")
def video_file(jid: str):
    job = get_job(jid)
    if job["status"] != "done":
        raise HTTPException(409, "traitement pas encore terminé")
    return FileResponse(job["dir"] / "annotee.mp4", media_type="video/mp4")


@app.get("/api/video/{jid}/vehicules.csv")
def video_csv(jid: str):
    job = get_job(jid)
    if job["status"] != "done":
        raise HTTPException(409, "traitement pas encore terminé")
    return FileResponse(job["dir"] / "vehicules.csv", media_type="text/csv",
                        filename=f"video-{Path(job['name']).stem}-vehicules.csv")
