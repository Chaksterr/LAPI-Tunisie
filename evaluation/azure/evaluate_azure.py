"""Évaluation du lecteur Azure AI Vision sur les 50 photos de test, en local.

Même méthode que la cellule 12 du notebook 05-anpr-evaluation (pipeline complet, plaque
principale, exact match et CER) ; le CRNN est relancé dans les mêmes conditions pour comparer.
La pause imposée par le quota gratuit d'Azure (20 appels par minute) n'est pas comptée dans le temps.

    python evaluation/azure/evaluate_azure.py <dossier des photos de test Kaggle>

Les photos viennent du jeu Kaggle « Tunisian Licensed Plates » (dossier dataset/test).
L'endpoint et la clé Azure sont lus dans le fichier .env (voir .env.example).
"""
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import anpr  # noqa: E402

TEST_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/kaggle-plates/ds/dataset/test"
OUT = Path(__file__).resolve().parent

slept = [0.0]
_sleep = time.sleep
def counting_sleep(s):
    slept[0] += s
    _sleep(s)
time.sleep = counting_sleep

anpr.load_models(str(ROOT / "models/plate_detector.pt"), str(ROOT / "models/crnn.pth"),
                 str(ROOT / "models/yolo11s.pt"), use_easyocr=False)
labels = pd.read_csv(ROOT / "labels/test_labels.csv", dtype=str).fillna("")
labels["truth"] = labels["plate_text"].map(anpr.clean)

rows = []
for ocr in ["crnn", "azure"]:
    for f, truth in zip(labels["file"], labels["truth"]):
        path = str(TEST_DIR / f)
        img, scale = anpr.load_image(path)
        gt = [int(v * scale) for v in anpr.read_box(path)]
        slept[0] = 0.0
        start = time.time()
        _, _, results = anpr.run_image(img, ocr=ocr)
        seconds = time.time() - start - slept[0]
        r = anpr.main_plate(results)
        pred = (anpr.label(r["text"]) if r["valid"] else r["text"]) if r else ""
        rows.append({"file": f, "ocr": ocr, "truth": truth, "raw": anpr.clean(r["raw"]) if r else "",
                     "prediction": pred, "valid": bool(r and r["valid"]), "correct": pred == truth,
                     "cer": anpr.cer(pred, truth), "seconds": round(seconds, 3),
                     "iou": anpr.iou(r["plate_box"], gt) if r else 0.0})
        print(ocr, f, truth, pred, "OK" if pred == truth else "--", flush=True)

reads = pd.DataFrame(rows)
wide = reads.pivot(index=["file", "truth"], columns="ocr", values=["prediction", "correct"])
wide.columns = [f"{v}_{o}" for v, o in wide.columns]
wide.reset_index().to_csv(OUT / "predictions_test50.csv", index=False)

summary = []
for ocr, sub in reads.groupby("ocr", sort=False):
    c = sub["correct"]
    summary.append({"ocr": {"crnn": "CRNN", "azure": "Azure AI Vision"}[ocr], "n": len(sub),
                    "exact_match_pct": round(100 * c.mean(), 1), "cer": round(sub["cer"].mean(), 3),
                    "valid_format_pct": round(100 * sub["valid"].mean(), 1),
                    "wrong_but_valid_pct": round(100 * (sub["valid"] & ~c).mean(), 1),
                    "ms_per_photo": round(1000 * sub["seconds"].mean(), 1),
                    "right_zone": int((sub["iou"] >= 0.5).sum())})
summary = pd.DataFrame(summary)
summary.to_csv(OUT / "azure_comparison.csv", index=False)
print(summary.to_string(index=False))
