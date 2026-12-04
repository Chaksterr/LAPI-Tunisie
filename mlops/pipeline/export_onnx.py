"""Étape « Publier l'app (version navigateur) » : convertit les modèles champion en ONNX.

Le Space statique (gratuit) n'a pas de serveur : les modèles tournent dans le navigateur
du visiteur avec ONNX Runtime Web. Ce script :
  1. prend les modèles champion sur le Hub (ou ../models avec --source local) ;
  2. les exporte en ONNX : vehicle.onnx (YOLO11s), plate.onnx (YOLO11n), crnn.onnx ;
  3. vérifie que les versions ONNX donnent les mêmes sorties que PyTorch ;
  4. écrit meta.json (réglages du pipeline, version et scores du champion).

Sortie : outputs/onnx/

    uv run python pipeline/export_onnx.py
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from common import DEMO_MODELS, OUTPUTS, file_md5, import_anpr, load_env, load_params

OUT = OUTPUTS / "onnx"


def champion_files(registry):
    """Télécharge les modèles du tag champion et leur metrics.json."""
    from huggingface_hub import hf_hub_download
    tag = registry["champion_tag"]
    crnn = hf_hub_download(registry["crnn_repo"], "crnn.pth", revision=tag)
    plate = hf_hub_download(registry["detector_repo"], "plate_detector.pt", revision=tag)
    report = json.loads(Path(hf_hub_download(registry["crnn_repo"], "metrics.json", revision=tag)).read_text())
    return crnn, plate, report


def export_yolo(src, name):
    """YOLO (.pt) -> ONNX 640 x 640, sortie (1, 4 + classes, 8400) comme Ultralytics."""
    from ultralytics import YOLO
    pt = OUT / f"{name}.pt"
    shutil.copy(src, pt)
    onnx_path = YOLO(str(pt)).export(format="onnx", imgsz=640, opset=17, simplify=True, dynamic=False)
    pt.unlink()
    return OUT / f"{name}.onnx" if str(onnx_path).endswith(f"{name}.onnx") else onnx_path


def check_yolo(pt_path, onnx_path, image):
    """Même boîte la plus sûre avec PyTorch et ONNX sur une photo de test."""
    from ultralytics import YOLO
    # sur CPU : sinon Ultralytics essaie d'installer onnxruntime-gpu
    a = YOLO(str(pt_path)).predict(image, conf=0.25, device="cpu", verbose=False)[0].boxes.cpu()
    b = YOLO(str(onnx_path), task="detect").predict(image, conf=0.25, device="cpu", verbose=False)[0].boxes.cpu()
    if len(a) == 0 and len(b) == 0:
        return 0.0
    ba, bb = a.xyxy[a.conf.argmax()].numpy(), b.xyxy[b.conf.argmax()].numpy()
    return float(np.abs(ba - bb).max())


def export_crnn(anpr, path):
    model, info = anpr.load_crnn(path, "cpu")
    x = torch.randn(1, 1, anpr.CRNN_H, anpr.CRNN_W)
    out = OUT / "crnn.onnx"
    torch.onnx.export(model, x, str(out), input_names=["image"], output_names=["logits"], opset_version=17,
                      dynamo=False)
    import onnxruntime as ort
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    diffs = []
    for _ in range(5):
        x = torch.rand(1, 1, anpr.CRNN_H, anpr.CRNN_W) * 2 - 1
        with torch.no_grad():
            ref = model(x).numpy()
        diffs.append(float(np.abs(sess.run(None, {"image": x.numpy()})[0] - ref).max()))
    return out, info, max(diffs)


def main():
    ap = argparse.ArgumentParser(description="Exporte les modèles champion en ONNX pour le navigateur.")
    ap.add_argument("--source", choices=["hub", "local"], default="hub")
    args = ap.parse_args()

    load_env()
    params = load_params()
    anpr = import_anpr()
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)

    if args.source == "hub":
        crnn_pt, plate_pt, report = champion_files(params["registry"])
    else:
        crnn_pt, plate_pt = DEMO_MODELS / "crnn.pth", DEMO_MODELS / "plate_detector.pt"
        report = json.loads((OUTPUTS / "metrics.json").read_text()) if (OUTPUTS / "metrics.json").exists() else None
    vehicle_pt = DEMO_MODELS / "yolo11s.pt"
    if not vehicle_pt.exists():                 # comme la démo : Ultralytics le télécharge à ce chemin
        from ultralytics import YOLO
        YOLO(str(vehicle_pt))

    print("Export YOLO11s (véhicules)...")
    vehicle_onnx = export_yolo(vehicle_pt, "vehicle")
    print("Export YOLO11n (plaque)...")
    plate_onnx = export_yolo(plate_pt, "plate")
    print("Export CRNN...")
    _, crnn_info, crnn_diff = export_crnn(anpr, crnn_pt)

    checks = {"crnn_max_abs_diff": crnn_diff}
    photos = sorted((OUTPUTS.parent / params["data"]["kaggle_dir"]).resolve().glob("test/*.jpg"))
    if photos:                                  # pas de photos de test dans la CI : seul le CRNN est vérifié
        checks["vehicle_box_max_px_diff"] = check_yolo(vehicle_pt, vehicle_onnx, str(photos[0]))
        checks["plate_box_max_px_diff"] = check_yolo(plate_pt, plate_onnx, str(photos[0]))
    print("Vérification PyTorch / ONNX :", json.dumps(checks))
    assert checks["crnn_max_abs_diff"] < 1e-3, "le CRNN ONNX ne donne pas les mêmes sorties"
    assert checks.get("plate_box_max_px_diff", 0) < 2, "le détecteur ONNX ne donne pas la même boîte"

    p = params["pipeline"]
    meta = {
        "pipeline": {"max_side": anpr.MAX_SIDE, "conf_vehicle": p["conf_vehicle"], "conf_plate": p["conf_plate"],
                     "margin": p["margin"], "vehicle_expand": 0.05, "min_plate_h": anpr.MIN_PLATE_H,
                     "imgsz": 640, "iou_nms": 0.7, "vehicle_classes": {str(k): v for k, v in anpr.VEHICLES.items()}},
        "crnn": {"alphabet": anpr.CRNN_ALPHABET, "blank": anpr.CRNN_BLANK, "h": anpr.CRNN_H, "w": anpr.CRNN_W,
                 "epoch": crnn_info.get("epoch"), "val_exact": crnn_info.get("val_exact")},
        "model_version": file_md5(crnn_pt)[:8],
        "source": args.source,
        "champion_metrics": report["metrics"] if report else None,
        "checks": checks,
        "files": {f.name: round(f.stat().st_size / 2**20, 1) for f in sorted(OUT.glob("*.onnx"))},
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(meta["files"], indent=2))
    print(f"Écrit dans {OUT}")


if __name__ == "__main__":
    main()
