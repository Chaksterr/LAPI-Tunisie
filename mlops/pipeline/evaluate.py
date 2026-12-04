"""Étape « Tester » : le pipeline complet lit les 50 photos de test étiquetées.

Même méthode que le notebook 05 et evaluation/azure/evaluate_azure.py (plaque principale,
exact match, CER). Résultats : outputs/metrics.json, outputs/predictions.csv et un run MLflow.

    uv run python pipeline/evaluate.py                         # modèles actuels de la démo (../models)
    uv run python pipeline/evaluate.py --models-dir outputs/models   # modèles fraîchement entraînés
"""
import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from common import (
    OUTPUTS,
    apply_pipeline_params,
    data_path,
    file_md5,
    folder_md5,
    import_anpr,
    load_env,
    load_params,
    model_paths,
    setup_mlflow,
)


def evaluate(anpr, test_dir, labels, pipeline):
    """Une ligne par photo : vérité, lecture, juste ou non, CER, temps, IoU de la plaque."""
    rows = []
    for f, truth in zip(labels["file"], labels["truth"]):
        path = str(test_dir / f)
        img, scale = anpr.load_image(path)
        gt_box = [int(v * scale) for v in anpr.read_box(path)]
        start = time.time()
        _, _, results = anpr.run_image(img, ocr=pipeline["ocr"], conf_vehicle=pipeline["conf_vehicle"],
                                       conf_plate=pipeline["conf_plate"])
        seconds = time.time() - start
        r = anpr.main_plate(results)
        pred = (anpr.label(r["text"]) if r["valid"] else r["text"]) if r else ""
        rows.append({"file": f, "truth": truth, "prediction": pred, "valid": bool(r and r["valid"]),
                     "correct": pred == truth, "cer": anpr.cer(pred, truth),
                     "confidence": round(float(r["conf"]), 3) if r else 0.0,
                     "seconds": round(seconds, 3), "iou": anpr.iou(r["plate_box"], gt_box) if r else 0.0})
        print(f"{f:>10}  {truth:>10}  {pred:>10}  {'OK' if pred == truth else '--'}", flush=True)
    return pd.DataFrame(rows)


def summarize(reads):
    c = reads["correct"]
    return {"n": len(reads),
            "exact_match": round(float(c.mean()), 4),
            "cer": round(float(reads["cer"].mean()), 4),
            "valid_format": round(float(reads["valid"].mean()), 4),
            "wrong_but_valid": round(float((reads["valid"] & ~c).mean()), 4),
            "plate_found": round(float((reads["iou"] >= 0.5).mean()), 4),
            "ms_per_photo": round(1000 * float(reads["seconds"].mean()), 1)}


def main():
    ap = argparse.ArgumentParser(description="Évaluation du pipeline sur les 50 photos de test.")
    ap.add_argument("--models-dir", default=None,
                    help="dossier des modèles candidats ; un modèle absent est pris dans ../models")
    ap.add_argument("--run-name", default=None)
    args = ap.parse_args()

    load_env()
    params = load_params()
    pipeline, data = params["pipeline"], params["data"]
    test_dir = data_path(data["kaggle_dir"]) / "test"
    labels_csv = data_path(data["test_labels"])

    anpr = import_anpr()
    apply_pipeline_params(anpr, pipeline)
    paths = model_paths(args.models_dir)
    anpr.load_models(str(paths["detector"]), str(paths["crnn"]), str(paths["vehicle"]), use_easyocr=False)

    labels = pd.read_csv(labels_csv, dtype=str).fillna("")
    labels["truth"] = labels["plate_text"].map(anpr.clean)
    images = [test_dir / f for f in labels["file"]]
    missing = [p.name for p in images if not p.exists()]
    if missing:
        raise SystemExit(f"photos de test introuvables dans {test_dir} : {missing[:5]}...")

    mlflow = setup_mlflow("lapi-evaluation")
    with mlflow.start_run(run_name=args.run_name or f"eval-{datetime.now():%Y%m%d-%H%M}") as run:
        reads = evaluate(anpr, test_dir, labels, pipeline)
        metrics = summarize(reads)

        versions = {"crnn_md5": file_md5(paths["crnn"]), "detector_md5": file_md5(paths["detector"]),
                    "test_data_md5": folder_md5(images + [labels_csv])}
        mlflow.log_params({**{f"pipeline.{k}": v for k, v in pipeline.items()},
                           "crnn_path": str(paths["crnn"]), "detector_path": str(paths["detector"]),
                           "device": anpr.DEVICE, **versions})
        mlflow.log_metrics(metrics)

        OUTPUTS.mkdir(parents=True, exist_ok=True)
        reads.to_csv(OUTPUTS / "predictions.csv", index=False)
        report = {"metrics": metrics, "versions": versions, "pipeline": pipeline,
                  "models": {k: str(v) for k, v in paths.items()}, "mlflow_run_id": run.info.run_id,
                  "evaluated_at": datetime.now(UTC).isoformat(timespec="seconds")}
        (OUTPUTS / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(OUTPUTS / "predictions.csv"))
        mlflow.log_artifact(str(OUTPUTS / "metrics.json"))

    print("\n" + json.dumps(metrics, indent=2))
    print(f"\nÉcrit : {Path(OUTPUTS / 'metrics.json').relative_to(OUTPUTS.parent)} | run MLflow {run.info.run_id}")


if __name__ == "__main__":
    main()
