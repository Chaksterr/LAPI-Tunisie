"""Outils partagés par les scripts MLOps : chemins, réglages, clés, MLflow, import d'anpr.

La partie MLOps ne modifie jamais la démo : elle importe ../anpr.py et lit ../models/.
"""
import hashlib
import os
import sys
from pathlib import Path

import yaml

MLOPS = Path(__file__).resolve().parents[1]      # dossier mlops/ (ce fichier est dans mlops/pipeline/)
ROOT = MLOPS.parent                              # racine du dépôt (la démo)
OUTPUTS = MLOPS / "outputs"                      # sorties des scripts (ignorées par git)
CANDIDATE_DIR = OUTPUTS / "models"               # modèles fraîchement entraînés
DEMO_MODELS = ROOT / "models"                    # modèles actuels de la démo (lecture seule)
MODEL_FILES = {"crnn": "crnn.pth", "detector": "plate_detector.pt", "vehicle": "yolo11s.pt"}


def load_env():
    """Charge mlops/.env (clés Hugging Face, Datadog, MLflow) s'il existe."""
    from dotenv import load_dotenv
    load_dotenv(MLOPS / ".env")


def load_params(path=MLOPS / "params.yaml"):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def data_path(relative):
    """Chemin de params.yaml (relatif à mlops/) -> chemin absolu."""
    return (MLOPS / relative).resolve()


def import_anpr():
    """Importe le pipeline de la démo (../anpr.py), sans le copier ni le modifier."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import anpr
    return anpr


def apply_pipeline_params(anpr, pipeline):
    """Applique la marge de params.yaml. run_image() appelle read_plate() sans marge,
    donc on change la valeur par défaut de read_plate dans ce processus seulement
    (le fichier anpr.py n'est pas modifié)."""
    defaults = list(anpr.read_plate.__defaults__)          # (ocr, variants, margin)
    defaults[-1] = float(pipeline["margin"])
    anpr.read_plate.__defaults__ = tuple(defaults)


def model_paths(models_dir=None):
    """Chemin de chaque modèle : d'abord models_dir (candidat), sinon ../models (démo)."""
    paths = {}
    base = Path(models_dir) if models_dir else None
    if base is not None and not base.is_absolute():
        base = MLOPS / base                          # relatif au dossier mlops/
    for key, name in MODEL_FILES.items():
        candidate = base / name if base else None
        paths[key] = candidate if candidate and candidate.exists() else DEMO_MODELS / name
    return paths


def file_md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def folder_md5(files):
    """Empreinte d'un ensemble de fichiers (nom + contenu) : la « version » des données."""
    h = hashlib.md5()
    for p in sorted(Path(f) for f in files):
        h.update(p.name.encode())
        h.update(file_md5(p).encode())
    return h.hexdigest()


def tracking_uri():
    """URI MLflow ; une base SQLite relative est rangée dans mlops/, d'où qu'on lance le script."""
    uri = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    prefix = "sqlite:///"
    if uri.startswith(prefix) and not uri[len(prefix):].startswith("/"):
        uri = prefix + str(MLOPS / uri[len(prefix):])
    return uri


def setup_mlflow(experiment):
    import mlflow
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    uri = tracking_uri()
    os.environ["MLFLOW_TRACKING_URI"] = uri          # même base pour les callbacks d'Ultralytics
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment)
    return mlflow
