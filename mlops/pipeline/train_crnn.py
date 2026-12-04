"""Étape « Entraîner » : CRNN + perte CTC sur les découpes Zindi (repris du notebook 03).

Données : data.zindi_ocr_dir de params.yaml, avec license_plates_recognition_train.csv
et le dossier d'images du même nom. Les plaques NT, sur deux lignes ou verticales sont
écartées (le CRNN lit une seule ligne). Le découpage train / validation se fait par
numéro de plaque : une même plaque n'est jamais dans les deux.

Le modèle (CRNN, prepare, greedy_decode, cer) vient de ../anpr.py : c'est exactement
celui que l'application utilise. Suivi dans MLflow (expérience lapi-crnn).
Sortie : outputs/models/crnn.pth, puis : uv run python pipeline/evaluate.py --models-dir outputs/models

    uv run python pipeline/train_crnn.py
"""
import random
import time

import cv2
import numpy as np
import pandas as pd
import torch
from common import CANDIDATE_DIR, OUTPUTS, data_path, folder_md5, import_anpr, load_env, load_params, setup_mlflow
from torch import nn
from torch.utils.data import DataLoader, Dataset

anpr = import_anpr()
ALPHABET, BLANK = anpr.CRNN_ALPHABET, anpr.CRNN_BLANK
CHAR2IDX = {c: i + 1 for i, c in enumerate(ALPHABET)}
TWO_LINE = ["607.jpg", "95.jpg", "477.jpg", "345.jpg", "825.jpg", "278.jpg", "193.jpg", "576.jpg"]
VERTICAL = ["320.jpg"]


def augment(grey, rng):
    """Marge, rotation ±5°, perspective, luminosité, flou, bruit (comme le notebook 03)."""
    g = grey
    h, w = g.shape
    t, b = (int(rng.uniform(-0.03, 0.10) * h) for _ in range(2))
    left, right = (int(rng.uniform(-0.03, 0.10) * w) for _ in range(2))
    g = cv2.copyMakeBorder(g, max(t, 0), max(b, 0), max(left, 0), max(right, 0), cv2.BORDER_REPLICATE)
    H, W = g.shape
    g = g[max(-t, 0): H - max(-b, 0), max(-left, 0): W - max(-right, 0)]
    h, w = g.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-5, 5), 1.0)
    g = cv2.warpAffine(g, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = src + np.float32(rng.uniform(-0.04, 0.04, (4, 2)) * [w, h])
    g = cv2.warpPerspective(g, cv2.getPerspectiveTransform(src, dst), (w, h), borderMode=cv2.BORDER_REPLICATE)
    g = g.astype(np.float32) * rng.uniform(0.7, 1.3) + rng.uniform(-25, 25)
    if rng.random() < 1 / 3:
        k = int(rng.choice([3, 5]))
        g = cv2.GaussianBlur(g, (k, k), 0)
    if rng.random() < 1 / 3:
        g = g + rng.normal(0, rng.uniform(3, 12), g.shape)
    return np.clip(g, 0, 255).astype(np.uint8)


class PlateDataset(Dataset):
    def __init__(self, df, images, train=False, aug_prob=0.7, seed=42):
        self.files, self.texts, self.images = list(df["file"]), list(df["text"]), images
        self.train, self.aug_prob, self.augment_on = train, aug_prob, False
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        grey = self.images[self.files[i]]
        if self.train and self.augment_on and self.rng.random() < self.aug_prob:
            grey = augment(grey, self.rng)
        target = torch.tensor([CHAR2IDX[c] for c in self.texts[i]], dtype=torch.long)
        return anpr.prepare(grey), target, len(target), self.texts[i], self.files[i]


def collate(batch):
    imgs, targets, lengths, texts, files = zip(*batch)
    return torch.stack(imgs), torch.cat(targets), torch.tensor(lengths, dtype=torch.long), list(texts), list(files)


CTC = nn.CTCLoss(blank=BLANK, zero_infinity=True)


def ctc_loss(logits, targets, target_lengths):
    input_lengths = torch.full((logits.shape[1],), logits.shape[0], dtype=torch.long)
    return CTC(logits.log_softmax(2), targets, input_lengths, target_lengths)


@torch.no_grad()
def run_validation(model, loader, device):
    model.eval()
    total, n, rows = 0.0, 0, []
    for x, y, lengths, texts, files in loader:
        logits = model(x.to(device))
        total += ctc_loss(logits.float().cpu(), y, lengths).item() * len(texts)
        n += len(texts)
        for f, t, (p, c) in zip(files, texts, anpr.greedy_decode(logits)):
            rows.append({"file": f, "truth": t, "pred": p, "conf": round(c, 3), "correct": p == t,
                         "cer": anpr.cer(p, t)})
    df = pd.DataFrame(rows)
    return {"loss": total / n, "exact": float(df["correct"].mean()), "cer": float(df["cer"].mean())}, df


def load_data(ocr_dir):
    csv = ocr_dir / "license_plates_recognition_train.csv"
    if not csv.exists():
        raise SystemExit(f"Données Zindi introuvables : {csv} (voir data.zindi_ocr_dir dans params.yaml)")
    img_dir = ocr_dir / "license_plates_recognition_train"
    labels = pd.read_csv(csv, dtype=str)
    labels.columns = ["file", "text"]
    labels["text"] = labels["text"].str.strip()
    left_out = labels["text"].str.contains("N") | labels["file"].isin(TWO_LINE + VERTICAL)
    data = labels[~left_out].reset_index(drop=True)
    images = {f: cv2.imread(str(img_dir / f), cv2.IMREAD_GRAYSCALE) for f in data["file"]}
    unknown = set("".join(data["text"])) - set(ALPHABET)
    assert not unknown, f"caractères hors alphabet : {unknown}"
    return data, images, folder_md5([csv] + [img_dir / f for f in data["file"]])


def main():
    load_env()
    params = load_params()
    p = params["crnn"]
    random.seed(p["seed"])
    np.random.seed(p["seed"])
    torch.manual_seed(p["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data, images, data_md5 = load_data(data_path(params["data"]["zindi_ocr_dir"]))
    texts = sorted(data["text"].unique())
    random.Random(p["seed"]).shuffle(texts)
    val_texts = set(texts[: round(p["val_share"] * len(texts))])
    train_df, val_df = data[~data["text"].isin(val_texts)], data[data["text"].isin(val_texts)]

    train_set = PlateDataset(train_df, images, train=True, aug_prob=p["aug_prob"], seed=p["seed"])
    train_loader = DataLoader(train_set, batch_size=p["batch"], shuffle=True, collate_fn=collate)
    val_loader = DataLoader(PlateDataset(val_df, images), batch_size=64, shuffle=False, collate_fn=collate)

    model = anpr.CRNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=p["lr"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=10)
    CANDIDATE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = CANDIDATE_DIR / "crnn.pth"

    mlflow = setup_mlflow("lapi-crnn")
    with mlflow.start_run(run_name="crnn-ctc"):
        mlflow.log_params({**{f"crnn.{k}": v for k, v in p.items()}, "data_md5": data_md5,
                           "n_train": len(train_df), "n_val": len(val_df), "device": str(device)})
        best, best_epoch, best_loss, best_loss_epoch = (-1.0, 0.0), 0, float("inf"), 0
        for epoch in range(1, p["epochs"] + 1):
            start = time.time()
            train_set.augment_on = epoch > p["warmup_epochs"]
            model.train()
            total, n = 0.0, 0
            for x, y, lengths, texts_, _ in train_loader:
                loss = ctc_loss(model(x.to(device)).float().cpu(), y, lengths)
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                total += loss.item() * len(texts_)
                n += len(texts_)

            val, preds = run_validation(model, val_loader, device)
            scheduler.step(val["loss"])
            if val["loss"] < best_loss:
                best_loss, best_loss_epoch = val["loss"], epoch
            lr = optimizer.param_groups[0]["lr"]
            mlflow.log_metrics({"train_loss": total / n, "val_loss": val["loss"], "val_exact": val["exact"],
                                "val_cer": val["cer"], "lr": lr}, step=epoch)

            improved = (val["exact"], -val["cer"]) > best
            if improved:
                best, best_epoch = (val["exact"], -val["cer"]), epoch
                torch.save({"state_dict": model.state_dict(), "alphabet": ALPHABET, "img_h": anpr.CRNN_H,
                            "img_w": anpr.CRNN_W, "epoch": epoch, "val_exact": val["exact"],
                            "val_cer": val["cer"]}, out_path)
                preds.to_csv(OUTPUTS / "crnn_val_predictions.csv", index=False)
            print(f"{epoch:3d} | train {total / n:.3f} | val {val['loss']:.3f} | exact {val['exact']:6.1%} "
                  f"| CER {val['cer']:.3f} | {time.time() - start:4.1f} s {'*' if improved else ''}", flush=True)
            if epoch > p["warmup_epochs"] and epoch - max(best_epoch, best_loss_epoch) >= p["patience"]:
                print(f"Pas de progrès depuis {p['patience']} epochs : arrêt.")
                break

        mlflow.log_metrics({"best_epoch": best_epoch, "best_val_exact": best[0], "best_val_cer": -best[1]})
        mlflow.log_artifact(str(out_path), "model")
        mlflow.log_artifact(str(OUTPUTS / "crnn_val_predictions.csv"))

    print(f"Meilleure epoch {best_epoch} : exact {best[0]:.1%}, CER {-best[1]:.3f} -> {out_path}")


if __name__ == "__main__":
    main()
