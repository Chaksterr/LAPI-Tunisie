"""Étape « Entraîner » : fine-tuning de YOLO11n sur les plaques (repris du notebook 02).

À lancer après prepare_data.py, sur la RTX 4060. Suivi dans MLflow (expérience
lapi-detector) : réglages, courbes par epoch (callback MLflow d'Ultralytics),
score sur le test, poids. Le meilleur modèle est copié dans outputs/models/plate_detector.pt,
puis évalué par : uv run python pipeline/evaluate.py --models-dir outputs/models

    uv run python pipeline/train_detector.py
"""
import json
import os
import shutil

from common import CANDIDATE_DIR, OUTPUTS, load_env, load_params, setup_mlflow

YOLO_DIR = OUTPUTS / "yolo"


def main():
    load_env()
    p = load_params()["detector"]
    manifest = json.loads((YOLO_DIR / "manifest.json").read_text())

    mlflow = setup_mlflow("lapi-detector")
    # Ultralytics journalise dans le run déjà ouvert et le laisse ouvert pour la suite
    os.environ["MLFLOW_EXPERIMENT_NAME"] = "lapi-detector"
    os.environ["MLFLOW_KEEP_RUN_ACTIVE"] = "True"

    from ultralytics import YOLO
    with mlflow.start_run(run_name="yolo11n-plates"):
        mlflow.log_params({f"detector.{k}": v for k, v in p.items()})
        mlflow.log_params({"data_md5": manifest["data_md5"], **{f"n_{k}": v for k, v in manifest["counts"].items()}})

        model = YOLO(p["base_model"])
        model.train(data=str(YOLO_DIR / "plates.yaml"), epochs=p["epochs"], imgsz=p["imgsz"], batch=p["batch"],
                    patience=p["patience"], seed=p["seed"], project=str(OUTPUTS / "runs"), name="detector",
                    exist_ok=True)

        best_path = OUTPUTS / "runs" / "detector" / "weights" / "best.pt"
        best = YOLO(str(best_path))
        m = best.val(data=str(YOLO_DIR / "plates.yaml"), split="test", imgsz=p["imgsz"],
                     project=str(OUTPUTS / "runs"), name="detector_test", exist_ok=True)
        test = {"test_precision": float(m.box.mp), "test_recall": float(m.box.mr),
                "test_mAP50": float(m.box.map50), "test_mAP50_95": float(m.box.map)}
        mlflow.log_metrics(test)

        CANDIDATE_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy(best_path, CANDIDATE_DIR / "plate_detector.pt")
        mlflow.log_artifact(str(CANDIDATE_DIR / "plate_detector.pt"), "model")
        results_csv = OUTPUTS / "runs" / "detector" / "results.csv"
        if results_csv.exists():
            mlflow.log_artifact(str(results_csv))

    print(json.dumps(test, indent=2))
    print(f"Candidat : {CANDIDATE_DIR / 'plate_detector.pt'}")


if __name__ == "__main__":
    main()
