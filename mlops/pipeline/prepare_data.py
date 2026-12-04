"""Étape « Préparer » : photos annotées -> jeu YOLO (repris du notebook 02).

- Kaggle (Pascal VOC, dataset/train et dataset/test) : doublons retirés par MD5,
  10 % de train gardés pour la validation (seed 42), test inchangé.
- Zindi (optionnel) : license_plates_detection_train.csv + images, ajoutées au train.

Sortie : outputs/yolo/ (images/, labels/, plates.yaml) et outputs/yolo/manifest.json
(nombre d'images et empreinte des données, enregistrés ensuite dans MLflow).

    uv run python pipeline/prepare_data.py
"""
import glob
import hashlib
import json
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import pandas as pd
from common import OUTPUTS, data_path, folder_md5, load_params

OUT = OUTPUTS / "yolo"


def to_yolo(box, img_w, img_h):
    x1, y1, x2, y2 = box
    return f"0 {(x1 + x2) / 2 / img_w:.6f} {(y1 + y2) / 2 / img_h:.6f} {(x2 - x1) / img_w:.6f} {(y2 - y1) / img_h:.6f}"


def read_boxes(xml_path):
    boxes = []
    for obj in ET.parse(xml_path).getroot().iter("object"):
        b = obj.find("bndbox")
        boxes.append([int(float(b.find(k).text)) for k in ["xmin", "ymin", "xmax", "ymax"]])
    return boxes


def add(src, split, name, boxes):
    img = cv2.imread(str(src))
    if img is None:
        print("image illisible, ignorée :", src)
        return False
    h, w = img.shape[:2]
    shutil.copy(src, OUT / "images" / split / f"{name}.jpg")
    (OUT / "labels" / split / f"{name}.txt").write_text("\n".join(to_yolo(b, w, h) for b in boxes))
    return True


def main():
    params = load_params()
    det, data = params["detector"], params["data"]
    kaggle = data_path(data["kaggle_dir"])
    zindi = data_path(data["zindi_detection_dir"])

    if OUT.exists():
        shutil.rmtree(OUT)
    for split in ["train", "val", "test"]:
        (OUT / "images" / split).mkdir(parents=True)
        (OUT / "labels" / split).mkdir(parents=True)

    # Kaggle : doublons retirés (même contenu = même MD5), puis découpage train / val
    seen, train_files = set(), []
    all_train = sorted(glob.glob(str(kaggle / "train" / "*.jpg")))
    for path in all_train:
        md5 = hashlib.md5(Path(path).read_bytes()).hexdigest()
        if md5 not in seen:
            seen.add(md5)
            train_files.append(path)
    random.seed(det["seed"])
    random.shuffle(train_files)
    n_val = int(len(train_files) * det["val_share"])
    val_files, train_files = train_files[:n_val], train_files[n_val:]
    test_files = sorted(glob.glob(str(kaggle / "test" / "*.jpg")))

    sources = []
    for split, files in [("train", train_files), ("val", val_files), ("test", test_files)]:
        for path in files:
            if add(path, split, f"k_{Path(path).stem}", read_boxes(path[:-4] + ".xml")):
                sources += [path, path[:-4] + ".xml"]

    # Zindi (optionnel) : 900 photos de plus pour l'entraînement
    zindi_csv = zindi / "license_plates_detection_train.csv"
    n_zindi = 0
    if zindi_csv.exists():
        rows = pd.read_csv(zindi_csv)
        img_dir = zindi / "license_plates_detection_train"
        for r in rows.itertuples():
            src = img_dir / r.img_id
            if add(src, "train", f"z_{Path(r.img_id).stem}", [(r.xmin, r.ymin, r.xmax, r.ymax)]):
                n_zindi += 1
                sources.append(src)
        sources.append(zindi_csv)
    else:
        print(f"Zindi absent ({zindi_csv}) : entraînement sur Kaggle seulement")

    (OUT / "plates.yaml").write_text(
        f"path: {OUT}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: plate\n")
    counts = {s: len(list((OUT / "images" / s).glob("*.jpg"))) for s in ["train", "val", "test"]}
    manifest = {"counts": counts, "kaggle_duplicates_removed": len(all_train) - len(seen),
                "zindi_images": n_zindi, "data_md5": folder_md5(sources)}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
