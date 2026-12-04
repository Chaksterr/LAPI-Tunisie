"""Application servie (serving/app.py) : démarrage, /health, analyse d'une photo.

Charge les vrais modèles de ../models (yolo11s.pt est téléchargé s'il manque) ;
aucune métrique n'est envoyée (DD_API_KEY vide, voir conftest.py).
"""
import cv2
import numpy as np
import pytest
from common import DEMO_MODELS
from fastapi.testclient import TestClient

pytestmark = pytest.mark.skipif(not (DEMO_MODELS / "crnn.pth").exists(), reason="modèles absents")


@pytest.fixture(scope="module")
def client():
    from serving.app import app
    with TestClient(app) as c:              # le with déclenche le chargement des modèles
        yield c


def test_health(client):
    r = client.get("/health").json()
    assert r["status"] == "ok" and r["models_loaded"]
    assert r["model_source"] == "local" and len(r["model_version"]) == 8
    assert r["datadog"] is False


def test_status_route_still_works(client):
    assert client.get("/api/status").status_code == 200


def test_analyze_photo_without_plate(client):
    _, jpg = cv2.imencode(".jpg", np.full((480, 640, 3), 127, np.uint8))
    r = client.post("/api/analyze", files={"file": ("gris.jpg", jpg.tobytes(), "image/jpeg")},
                    data={"ocr": "crnn"})
    assert r.status_code == 200
    body = r.json()
    assert body["plates"] == [] and body["main"] is None


def test_analyze_rejects_bad_file(client):
    r = client.post("/api/analyze", files={"file": ("x.jpg", b"pas une image", "image/jpeg")})
    assert r.status_code == 400
