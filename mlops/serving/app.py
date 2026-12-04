"""Étape « Servir » + « Surveiller » : l'application de la démo, sans la modifier, avec en plus
  - les modèles champion téléchargés depuis le Hugging Face Hub (tag `champion`) ;
  - une route /health ;
  - l'envoi de métriques à Datadog (directement par l'API : pas d'agent, ce qui
    convient à un Hugging Face Space, qui n'a qu'un seul conteneur).

web/server.py et anpr.py ne sont pas modifiés : ce fichier les importe et les enveloppe.

En local (depuis mlops/) :
    LAPI_MODEL_SOURCE=hub uv run uvicorn serving.app:app --port 7860
Variables d'environnement :
    LAPI_MODEL_SOURCE   hub (modèles champion du Hub) ou local (../models, par défaut)
    LAPI_ENV            étiquette env des métriques (local, space...)
    DD_API_KEY, DD_SITE clés Datadog ; sans clé, aucune métrique n'est envoyée
"""
import hashlib
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path


def find_root():
    """Dossier qui contient anpr.py : la racine du dépôt en local, /home/user/app dans le Space."""
    for parent in Path(__file__).resolve().parents:
        if (parent / "anpr.py").exists():
            return parent
    raise RuntimeError("anpr.py introuvable")


ROOT = find_root()
sys.path.insert(0, str(ROOT))
try:                                              # clés locales (mlops/.env) ; dans le Space : secrets
    from dotenv import load_dotenv
    load_dotenv(ROOT / "mlops" / ".env")
except ImportError:
    pass

import anpr
import web.server as demo

REGISTRY = {"crnn_repo": os.getenv("LAPI_CRNN_REPO", "Chakster/lapi-tunisie-crnn"),
            "detector_repo": os.getenv("LAPI_DETECTOR_REPO", "Chakster/lapi-tunisie-plate-detector"),
            "tag": os.getenv("LAPI_CHAMPION_TAG", "champion")}
SOURCE = os.getenv("LAPI_MODEL_SOURCE", "local")
MODEL = {"source": SOURCE, "version": None, "metrics": None}


# ------------------------------------------------------------------ modèles champion
def fetch_champion(target):
    """Télécharge crnn.pth, plate_detector.pt et metrics.json au tag champion dans target/."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import HfHubHTTPError
    target.mkdir(parents=True, exist_ok=True)
    tag = REGISTRY["tag"]
    shutil.copy(hf_hub_download(REGISTRY["crnn_repo"], "crnn.pth", revision=tag), target / "crnn.pth")
    shutil.copy(hf_hub_download(REGISTRY["detector_repo"], "plate_detector.pt", revision=tag),
                target / "plate_detector.pt")
    try:
        report = json.loads(Path(hf_hub_download(REGISTRY["crnn_repo"], "metrics.json", revision=tag)).read_text())
    except HfHubHTTPError:                        # champion publié avant metrics.json
        report = None
    if (ROOT / "models" / "yolo11s.pt").exists():  # sinon Ultralytics le télécharge au démarrage
        shutil.copy(ROOT / "models" / "yolo11s.pt", target / "yolo11s.pt")
    return report


def short_md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()[:8]


if SOURCE == "hub":
    # mlops/champion_models en local, /home/user/app/champion_models dans le Space
    models_dir = Path(os.getenv("LAPI_MODELS_DIR", Path(__file__).resolve().parent.parent / "champion_models"))
    report = fetch_champion(models_dir)
    demo.MODELS_DIR = models_dir                  # lu par le lifespan de web/server.py au démarrage
    MODEL["metrics"] = report["metrics"] if report else None
    if report:                                    # scores affichés par la page : ceux du champion
        demo.MEASURED["crnn"] = {"exact": round(100 * report["metrics"]["exact_match"], 1),
                                 "cer": report["metrics"]["cer"]}
MODEL["version"] = short_md5(demo.MODELS_DIR / "crnn.pth")


# ------------------------------------------------------------------ Datadog
class Metrics:
    """Métriques envoyées à Datadog toutes les 10 s. Jamais de texte de plaque ni d'image."""

    def __init__(self):
        key = os.getenv("DD_API_KEY")
        self.enabled = bool(key)
        if not self.enabled:
            print("Datadog : DD_API_KEY absent, métriques désactivées")
            return
        from datadog import ThreadStats, initialize
        initialize(api_key=key, api_host=f"https://api.{os.getenv('DD_SITE', 'datadoghq.com')}")
        self.stats = ThreadStats(constant_tags=[f"env:{os.getenv('LAPI_ENV', 'local')}", "service:lapi-tunisie",
                                                f"model_version:{MODEL['version']}",
                                                f"model_source:{MODEL['source']}"])
        self.stats.start(flush_interval=10)

    def histogram(self, name, value, tags=None):
        if self.enabled:
            self.stats.histogram(name, value, tags=tags)

    def increment(self, name, value=1, tags=None):
        if self.enabled:
            self.stats.increment(name, value, tags=tags)

    def gauge(self, name, value, tags=None):
        if self.enabled:
            self.stats.gauge(name, value, tags=tags)


METRICS = Metrics()
_run_image, _run_video = anpr.run_image, anpr.run_video


def run_image(img, ocr="crnn", *args, **kwargs):
    """anpr.run_image + mesures (web/server.py appelle anpr.run_image : il passe par ici)."""
    start = time.time()
    scene, vehicles, results = _run_image(img, ocr, *args, **kwargs)
    tags = [f"ocr:{ocr}"]
    METRICS.histogram("lapi.photo.latency", time.time() - start, tags)
    METRICS.increment("lapi.photo.count", tags=tags)
    METRICS.histogram("lapi.photo.vehicles", len(vehicles), tags)
    if not results:
        METRICS.increment("lapi.photo.no_plate", tags=tags)
    main = anpr.main_plate(results)
    if main is not None:
        METRICS.increment("lapi.plate.read", tags=tags)
        METRICS.histogram("lapi.plate.confidence", float(main["conf"]), tags)
        METRICS.histogram("lapi.plate.detector_confidence", float(main["plate_conf"]), tags)
        if not main["valid"]:
            METRICS.increment("lapi.plate.invalid_format", tags=tags)
    return scene, vehicles, results


def run_video(*args, **kwargs):
    start = time.time()
    res = _run_video(*args, **kwargs)
    rows = res["vehicles"]
    METRICS.histogram("lapi.video.latency", time.time() - start)
    METRICS.histogram("lapi.video.fps", res["frames"] / max(res["seconds"], 1e-9))
    METRICS.histogram("lapi.video.vehicles", len(rows))
    METRICS.histogram("lapi.video.accepted", sum(r["status"] == "acceptée" for r in rows))
    return res


anpr.run_image, anpr.run_video = run_image, run_video

# ------------------------------------------------------------------ app
app = demo.app
STARTED = time.time()


@app.middleware("http")
async def count_requests(request, call_next):
    start = time.time()
    response = await call_next(request)
    path = request.url.path
    if path.startswith("/api/"):
        route = "/api/video" if path.startswith("/api/video") else path
        tags = [f"route:{route}", f"status:{response.status_code // 100}xx"]
        METRICS.increment("lapi.http.requests", tags=tags)
        METRICS.histogram("lapi.http.latency", time.time() - start, tags)
        if response.status_code >= 500:
            METRICS.increment("lapi.http.errors", tags=tags)
    return response


@app.get("/health")
def health():
    """État du service : modèles chargés, version du champion, appareil."""
    loaded = all(anpr.MODELS[k] is not None for k in ("vehicle", "plate", "crnn"))
    return {"status": "ok" if loaded else "starting", "models_loaded": loaded, "model_source": MODEL["source"],
            "model_version": MODEL["version"], "champion_metrics": MODEL["metrics"], "device": anpr.DEVICE,
            "datadog": METRICS.enabled, "uptime_s": round(time.time() - STARTED)}


def _heartbeat():
    while True:                                   # « le service tourne » pour les alertes Datadog
        METRICS.gauge("lapi.up", 1)
        time.sleep(30)


threading.Thread(target=_heartbeat, daemon=True).start()
