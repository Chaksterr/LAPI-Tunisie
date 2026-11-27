"""LAPI Tunisie : lecture automatique des plaques d'immatriculation tunisiennes.

Fonctions du pipeline, reprises du notebook anpr-pipeline, pour être utilisées
par le notebook anpr-evaluation et par l'application.

    import anpr
    anpr.load_models("plate_detector.pt", "crnn.pth")
    img, _ = anpr.load_image("photo.jpg")
    scene, vehicles, results = anpr.run_image(img, ocr="crnn")
    r = anpr.main_plate(results)          # r["text"] -> "117 تونس 3989"

Étapes : 1. amélioration de l'image (option), 2. véhicules (YOLO11s),
3. plaque (YOLO11n entraîné), 4. prétraitement de la plaque,
5. lecture (EasyOCR, CRNN ou Azure AI Vision), 6. règles du format tunisien.
"""
import re
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import torch
import torch.nn as nn

# Modèles chargés une seule fois par load_models()
MODELS = {"vehicle": None, "plate": None, "easyocr": None, "crnn": None, "crnn_info": None, "azure": None}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_models(plate_model_path, crnn_path=None, vehicle_model_path="yolo11s.pt",
                use_easyocr=True, device=DEVICE):
    """Charge les modèles. crnn_path=None : seul EasyOCR est disponible."""
    from ultralytics import YOLO
    MODELS["vehicle"] = YOLO(vehicle_model_path)
    MODELS["plate"] = YOLO(plate_model_path)
    if use_easyocr:
        import easyocr
        MODELS["easyocr"] = easyocr.Reader(["en"], gpu=(device == "cuda"), verbose=False)
    if crnn_path:
        MODELS["crnn"], MODELS["crnn_info"] = load_crnn(crnn_path, device)
    return MODELS


# ------------------------------------------------------------------ outils
MAX_SIDE = 1280


def load_image(path, max_side=MAX_SIDE):
    """Lit une image et la réduit pour que son plus grand côté fasse au plus max_side px."""
    img = cv2.imread(path)
    scale = min(1.0, max_side / max(img.shape[:2]))
    if scale < 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return img, scale


def read_box(jpg_path):
    """Boîte annotée de la plaque (fichier XML Pascal VOC à côté de l'image)."""
    b = ET.parse(jpg_path[:-4] + ".xml").getroot().find("object/bndbox")
    return [int(float(b.find(k).text)) for k in ["xmin", "ymin", "xmax", "ymax"]]


def iou(a, b):
    """Recouvrement de deux boîtes : 0 = aucun, 1 = identiques."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0


def rgb(img):
    """BGR (OpenCV) vers RGB (matplotlib, Streamlit)."""
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def brightness(img):
    """Niveau de gris moyen, de 0 (noir) à 255 (blanc)."""
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean()


# ------------------------------------------------------------------ étape 1 : amélioration de l'image
def denoise(img, h=5):
    """Débruitage Non-Local Means (lent : environ 1,6 s sur une photo 1024 x 630)."""
    return cv2.fastNlMeansDenoisingColored(img, None, h, h, 7, 21)


def clahe_lab(img, clip=2.0, tile=8):
    """CLAHE sur le canal L (luminosité) : contraste local sans changer les couleurs."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def choose_gamma(img, target=100):
    """Gamma qui amène la luminosité moyenne vers target (1 si la photo est déjà assez claire)."""
    m = max(brightness(img), 1)
    if m >= target:
        return 1.0
    return float(min(2.0, np.log(m / 255) / np.log(target / 255)))


def adjust_gamma(img, gamma=None):
    """Correction gamma (gamma > 1 éclaircit)."""
    if gamma is None:
        gamma = choose_gamma(img)
    table = ((np.arange(256) / 255) ** (1 / gamma) * 255).astype("uint8")
    return cv2.LUT(img, table)


def enhance_scene(img, denoise_h=5, clip=2.0):
    """Étape 1 complète : débruitage, CLAHE, gamma automatique."""
    out = denoise(img, denoise_h)
    out = clahe_lab(out, clip)
    out = adjust_gamma(out)
    return out


# ------------------------------------------------------------------ étapes 2 et 3 : véhicules et plaques
VEHICLES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def detect_vehicles(img, conf=0.4):
    """Véhicules (voiture, moto, bus, camion) avec YOLO11s pré-entraîné sur COCO."""
    r = MODELS["vehicle"].predict(img, classes=list(VEHICLES), conf=conf, agnostic_nms=True, verbose=False)[0]
    vehicles = []
    for box, c, p in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
        vehicles.append({"box": [int(v) for v in box], "cls": VEHICLES[int(c)], "conf": p})
    return vehicles


def detect_plate(img, conf=0.25):
    """La plaque la plus sûre de l'image avec le YOLO11n entraîné, ou None."""
    r = MODELS["plate"].predict(img, conf=conf, verbose=False)[0]
    if len(r.boxes) == 0:
        return None
    i = int(r.boxes.conf.argmax())
    return {"box": [int(v) for v in r.boxes.xyxy[i].tolist()], "conf": float(r.boxes.conf[i])}


def expand(box, shape, margin=0.05):
    """Agrandit une boîte de margin (part de sa taille) de chaque côté, sans sortir de l'image."""
    x1, y1, x2, y2 = box
    mx, my = int((x2 - x1) * margin), int((y2 - y1) * margin)
    return [max(0, x1 - mx), max(0, y1 - my), min(shape[1], x2 + mx), min(shape[0], y2 + my)]


def find_plates(img, conf_vehicle=0.4, conf_plate=0.25):
    """Étapes 2 et 3 : une plaque cherchée dans chaque véhicule, sinon dans toute la photo."""
    vehicles = detect_vehicles(img, conf_vehicle)
    plates = []
    for v in vehicles:
        x1, y1, x2, y2 = expand(v["box"], img.shape)
        p = detect_plate(img[y1:y2, x1:x2], conf_plate)
        if p is None:
            continue
        b = p["box"]
        p["box"] = [b[0] + x1, b[1] + y1, b[2] + x1, b[3] + y1]
        if any(iou(p["box"], q["box"]) > 0.5 for q in plates):
            continue
        p.update({"vehicle": v["cls"], "source": "vehicle"})
        plates.append(p)

    if not plates:
        p = detect_plate(img, conf_plate)
        if p is not None:
            p.update({"vehicle": None, "source": "whole image"})
            plates.append(p)
    return vehicles, plates


def draw(img, vehicles=(), plates=()):
    """Dessine les boîtes des véhicules (bleu) et des plaques (vert)."""
    out = img.copy()
    t = max(2, img.shape[1] // 400)
    for v in vehicles:
        x1, y1, x2, y2 = v["box"]
        cv2.rectangle(out, (x1, y1), (x2, y2), (255, 128, 0), t)
        cv2.putText(out, f"{v['cls']} {v['conf']:.2f}", (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, t * 0.35, (255, 128, 0), t)
    for p in plates:
        x1, y1, x2, y2 = p["box"]
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), t)
        cv2.putText(out, f"plaque {p['conf']:.2f}", (x1, y2 + 12 * t),
                    cv2.FONT_HERSHEY_SIMPLEX, t * 0.35, (0, 255, 0), t)
    return out


# ------------------------------------------------------------------ étape 4 : prétraitement de la plaque
MARGIN = 0.08
MAX_ANGLE = 20
PLATE_H = 64


def crop_with_margin(img, box, margin=MARGIN):
    """Découpe la plaque avec une marge autour."""
    x1, y1, x2, y2 = expand(box, img.shape, margin)
    return img[y1:y2, x1:x2].copy()


def make_horizontal(crop, clockwise=True):
    """Tourne de 90° une découpe plus haute que large (photo prise couchée)."""
    h, w = crop.shape[:2]
    if h <= w:
        return crop, False
    code = cv2.ROTATE_90_CLOCKWISE if clockwise else cv2.ROTATE_90_COUNTERCLOCKWISE
    return cv2.rotate(crop, code), True


def skew_angle(grey, max_angle=MAX_ANGLE, work_h=128):
    """Angle de la plaque (Canny + Hough), médiane pondérée par la longueur des segments."""
    # travailler sur une copie de 128 px de haut : les petites plaques donnent trop peu de points de contour
    s = work_h / grey.shape[0]
    grey = cv2.resize(grey, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    grey = cv2.GaussianBlur(grey, (3, 3), 0)
    med = float(np.median(grey))
    edges = cv2.Canny(grey, int(max(0, 0.66 * med)), int(min(255, 1.33 * med + 1)))
    w = grey.shape[1]
    lines = cv2.HoughLinesP(edges, 1, np.pi / 360, threshold=max(20, w // 8),
                            minLineLength=max(20, w // 4), maxLineGap=max(5, w // 30))
    if lines is None:
        return 0.0
    angles, lengths = [], []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        a = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        if a > 90:
            a -= 180
        if a < -90:
            a += 180
        if abs(a) < 30:
            angles.append(a)
            lengths.append(np.hypot(x2 - x1, y2 - y1))
    if not angles:
        return 0.0
    # les longs segments (bord de la plaque) comptent plus
    order = np.argsort(angles)
    a, c = np.array(angles)[order], np.cumsum(np.array(lengths)[order])
    return float(np.clip(a[np.searchsorted(c, c[-1] / 2)], -max_angle, max_angle))


def rotate(img, angle):
    """Rotation autour du centre, bords recopiés."""
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def resize_height(img, height=PLATE_H):
    """Redimensionne à une hauteur fixe en gardant les proportions."""
    h, w = img.shape[:2]
    interp = cv2.INTER_CUBIC if h < height else cv2.INTER_AREA
    return cv2.resize(img, (max(1, round(w * height / h)), height), interpolation=interp)


def binarize(grey):
    """Seuils d'Otsu et adaptatif, texte noir sur fond blanc."""
    _, otsu = cv2.threshold(grey, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if otsu.mean() < 127:                 # surtout noir : texte clair sur une plaque sombre
        grey, otsu = 255 - grey, 255 - otsu
    adaptive = cv2.adaptiveThreshold(grey, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 10)
    return otsu, adaptive


def preprocess_steps(img, box=None, clockwise=True, margin=MARGIN):
    """Étape 4 : toutes les versions de la plaque (découpe, gris, redressée, CLAHE, filtrée, binaires)."""
    s = {"crop": crop_with_margin(img, box, margin) if box is not None else img.copy()}
    s["upright"], s["turned_90"] = make_horizontal(s["crop"], clockwise)
    g = s["upright"] if s["upright"].ndim == 2 else cv2.cvtColor(s["upright"], cv2.COLOR_BGR2GRAY)
    s["grey"] = g
    s["angle"] = skew_angle(g)
    s["deskewed"] = rotate(g, s["angle"]) if s["angle"] else g
    s["resized"] = resize_height(s["deskewed"])
    s["clahe"] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(s["resized"])
    s["filtered"] = cv2.bilateralFilter(s["clahe"], 5, 50, 50)
    s["otsu"], s["adaptive"] = binarize(s["filtered"])
    return s


# ------------------------------------------------------------------ étape 5a : EasyOCR
OCR_ORDER = ["filtered", "otsu"]       # les deux meilleures entrées sur 150 plaques Zindi


def read_easyocr(plate):
    """EasyOCR (chiffres seulement) ; le T est placé dans le plus grand écart entre les groupes."""
    padded = cv2.copyMakeBorder(plate, 8, 8, 8, 8, cv2.BORDER_REPLICATE)
    found = MODELS["easyocr"].readtext(padded, allowlist="0123456789", detail=1, paragraph=False, width_ths=0.05)
    chunks = sorted((min(p[0] for p in b), max(p[0] for p in b), t, c) for b, t, c in found if t.strip())
    if not chunks:
        return "", 0.0
    if len(chunks) >= 3:
        W = padded.shape[1]
        sides = [c for c in chunks if not 0.35 * W < (c[0] + c[1]) / 2 < 0.65 * W]
        if len(sides) >= 2:
            chunks = sides
    conf = float(np.mean([c[3] for c in chunks]))
    if len(chunks) == 1:
        return chunks[0][2], conf
    gaps = [chunks[i + 1][0] - chunks[i][1] for i in range(len(chunks) - 1)]
    k = int(np.argmax(gaps)) + 1
    left = "".join(c[2] for c in chunks[:k])
    right = "".join(c[2] for c in chunks[k:])
    return f"{left}T{right}", conf



# ------------------------------------------------------------------ étape 5c : Azure AI Vision (comparaison)
AZURE_ORDER = ["grey"]                 # un seul appel par plaque : le quota gratuit est de 5 000 par mois
AZURE_MIN_SIDE = 50                    # Azure refuse les images de moins de 50 pixels
AZURE_PAUSE = 3.1                      # niveau gratuit F0 : 20 appels par minute au plus


def load_azure():
    """Client Azure AI Vision ; l'endpoint et la clé sont lus dans le fichier .env."""
    if MODELS["azure"] is None:
        import os
        from dotenv import load_dotenv
        from azure.ai.vision.imageanalysis import ImageAnalysisClient
        from azure.core.credentials import AzureKeyCredential
        load_dotenv()
        endpoint, key = os.environ.get("AZURE_VISION_ENDPOINT"), os.environ.get("AZURE_VISION_KEY")
        if not endpoint or not key:
            raise RuntimeError("AZURE_VISION_ENDPOINT et AZURE_VISION_KEY manquent dans le fichier .env")
        MODELS["azure"] = ImageAnalysisClient(endpoint, AzureKeyCredential(key))
    return MODELS["azure"]


def read_azure(plate):
    """OCR Azure AI Vision (Read) sur une plaque ; même sortie que read_easyocr : (texte, confiance).
    Les groupes de chiffres sont lus de gauche à droite ; le mot تونس est remplacé par T."""
    import time
    from azure.ai.vision.imageanalysis.models import VisualFeatures
    client = load_azure()
    h, w = plate.shape[:2]
    scale = max(1.0, 2 * AZURE_MIN_SIDE / h)
    big = cv2.resize(plate, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
    big = cv2.copyMakeBorder(big, 20, 20, 20, 20, cv2.BORDER_REPLICATE)
    jpg = cv2.imencode(".jpg", big)[1].tobytes()
    wait = AZURE_PAUSE - (time.time() - MODELS.get("azure_last", 0))
    if wait > 0:                       # attend seulement si l'appel précédent est trop récent
        time.sleep(wait)
    MODELS["azure_last"] = time.time()
    res = client.analyze(image_data=jpg, visual_features=[VisualFeatures.READ])
    words = [wd for b in (res.read.blocks if res.read else []) for l in b.lines for wd in l.words]
    groups = [("".join(ch for ch in wd.text if ch.isdigit()), wd) for wd in words]
    groups = [(d, wd) for d, wd in groups if d]
    if not groups:
        return "", 0.0
    groups.sort(key=lambda g: min(pt.x for pt in g[1].bounding_polygon))
    conf = float(np.mean([wd.confidence for _, wd in groups]))
    if len(groups) == 1:
        return groups[0][0], conf
    return f"{groups[0][0]}T{groups[-1][0]}", conf

# ------------------------------------------------------------------ étape 5b : CRNN
CRNN_ALPHABET = "0123456789T"
CRNN_BLANK = 0
CRNN_H, CRNN_W = 32, 128
CRNN_IDX2CHAR = {i + 1: c for i, c in enumerate(CRNN_ALPHABET)}
CRNN_ORDER = ["grey", "deskewed"]      # la plaque grise sans redressement est la mieux lue


def conv(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, 1, 1, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class CRNN(nn.Module):
    """CNN (7 convolutions) + 2 BiLSTM + couche linéaire : 31 colonnes x 12 classes."""

    def __init__(self, num_classes=len(CRNN_ALPHABET) + 1, hidden=128):
        super().__init__()
        self.cnn = nn.Sequential(
            conv(1, 32), nn.MaxPool2d(2, 2),
            conv(32, 64), nn.MaxPool2d(2, 2),
            conv(64, 128), conv(128, 128), nn.MaxPool2d((2, 1), (2, 1)),
            conv(128, 256), conv(256, 256), nn.MaxPool2d((2, 1), (2, 1)),
            nn.Conv2d(256, 256, 2, 1, 0, bias=False), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
        )
        self.rnn = nn.LSTM(256, hidden, num_layers=2, bidirectional=True, dropout=0.2)
        self.fc = nn.Linear(2 * hidden, num_classes)

    def forward(self, x):                     # (lot, 1, 32, 128)
        f = self.cnn(x).squeeze(2).permute(2, 0, 1)
        f, _ = self.rnn(f)
        return self.fc(f)                     # (31, lot, 12)


def prepare(grey):
    """Entrée du CRNN : gris, 32 x 128, valeurs dans [-1, 1] (comme à l'entraînement)."""
    interp = cv2.INTER_AREA if grey.shape[1] > CRNN_W else cv2.INTER_CUBIC
    x = cv2.resize(grey, (CRNN_W, CRNN_H), interpolation=interp)
    x = (x.astype(np.float32) / 255.0 - 0.5) / 0.5
    return torch.from_numpy(x).unsqueeze(0)


def greedy_decode(logits):
    """Décodage CTC glouton : argmax par colonne, fusion des répétitions, retrait des vides."""
    conf, idx = logits.softmax(2).max(2)
    idx, conf = idx.T.cpu().numpy(), conf.T.cpu().numpy()
    results = []
    for seq, cs in zip(idx, conf):
        chars, kept, prev = [], [], CRNN_BLANK
        for k, c in zip(seq, cs):
            if k != prev and k != CRNN_BLANK:
                chars.append(CRNN_IDX2CHAR[int(k)])
                kept.append(c)
            prev = k
        results.append(("".join(chars), float(np.mean(kept)) if kept else 0.0))
    return results


def load_crnn(path, device="cpu"):
    """Charge crnn.pth ; renvoie le modèle et les informations de l'entraînement."""
    ckpt = torch.load(path, map_location=device)
    model = CRNN(num_classes=len(ckpt["alphabet"]) + 1).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, {k: v for k, v in ckpt.items() if k != "state_dict"}


@torch.no_grad()
def read_crnn(plate, model=None):
    """Lit une plaque (couleur ou gris, n'importe quelle taille) : (texte, confiance)."""
    model = model or MODELS["crnn"]
    device = next(model.parameters()).device
    grey = plate if plate.ndim == 2 else cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
    return greedy_decode(model(prepare(grey).unsqueeze(0).to(device)))[0]


# ------------------------------------------------------------------ étape 6 : règles
TUNIS, NT = "تونس", "نت"
FIX = {"O": "0", "Q": "0", "D": "0", "U": "0", "I": "1", "L": "1", "J": "1",
       "Z": "2", "S": "5", "G": "6", "B": "8"}
RE_TU = re.compile(r"^(\d{1,3})T(\d{1,4})$")
RE_NT = re.compile(r"^(\d{1,6})N$")


def clean(text):
    """Mots arabes vers T / N, majuscules, seulement chiffres et lettres."""
    text = str(text or "").replace(TUNIS, "T").replace(NT, "N").upper()
    return re.sub(r"[^0-9A-Z]", "", text)


def fix_confusions(text):
    """Lettres qui ressemblent à des chiffres (O -> 0, S -> 5, ...)."""
    return "".join(FIX.get(ch, ch) for ch in text)


def validate(text):
    """(texte affiché, valide, type) ; un texte sans format valide est « uncertain »."""
    text = fix_confusions(clean(text))
    m = RE_TU.match(text)
    if m:
        return f"{m.group(1)} {TUNIS} {m.group(2)}", True, "TU"
    m = RE_NT.match(text)
    if m:
        return f"{m.group(1)} {NT}", True, "NT"
    return text, False, "uncertain"


def label(text):
    """Retour au format des annotations : "117 تونس 3989" -> "117T3989"."""
    return clean(text)


# ------------------------------------------------------------------ pipeline complet
MIN_PLATE_H = 12


def read_plate(img, box, ocr="crnn", variants=None, margin=MARGIN):
    """Étapes 4 à 6 sur une plaque : essaie les entrées de variants (et les deux sens de rotation
    pour une découpe verticale), garde la lecture valide la plus sûre."""
    if variants is None:
        variants = {"easyocr": OCR_ORDER, "azure": AZURE_ORDER}.get(ocr, CRNN_ORDER)
    x1, y1, x2, y2 = box
    directions = [True, False] if (y2 - y1) > (x2 - x1) else [True]
    best = None
    for clockwise in directions:
        s = preprocess_steps(img, box, clockwise, margin)
        for variant in variants:
            reader = {"easyocr": read_easyocr, "azure": read_azure}.get(ocr, read_crnn)
            raw, conf = reader(s[variant])
            text, valid, kind = validate(raw)
            cand = {"steps": s, "input": variant, "raw": raw, "text": text,
                    "valid": valid, "type": kind, "conf": conf}
            if best is None or (valid, conf) > (best["valid"], best["conf"]):
                best = cand
            if valid:
                break
    return best


def best_reading(img, box, ocr="easyocr"):
    """Même chose que read_plate avec les réglages du pipeline (nom gardé du notebook)."""
    return read_plate(img, box, ocr)


def run_image(img, ocr="crnn", enhance=False, conf_vehicle=0.4, conf_plate=0.25):
    """Pipeline complet sur une photo BGR : (scène, véhicules, une lecture par plaque)."""
    if ocr not in ("easyocr", "crnn", "azure"):
        raise ValueError("ocr doit valoir 'easyocr', 'crnn' ou 'azure'")
    if ocr == "azure":
        load_azure()
    if MODELS[ocr] is None:
        raise ValueError(f"modèle {ocr} non chargé : appeler load_models()")
    scene = enhance_scene(img) if enhance else img
    vehicles, plates = find_plates(scene, conf_vehicle, conf_plate)
    results = []
    for p in plates:
        x1, y1, x2, y2 = p["box"]
        if x2 - x1 < 2 or y2 - y1 < 2:                # boîte vide (rare) : rien à lire
            continue
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        veh = next((v for v in vehicles if v["cls"] == p["vehicle"]
                    and v["box"][0] <= cx <= v["box"][2] and v["box"][1] <= cy <= v["box"][3]), None)
        r = {"vehicle": p["vehicle"], "vehicle_box": veh["box"] if veh else None,
             "plate_box": p["box"], "plate_conf": p["conf"], "source": p["source"]}
        if min(x2 - x1, y2 - y1) < MIN_PLATE_H:
            r.update({"steps": preprocess_steps(scene, p["box"]), "input": None, "raw": "", "text": "",
                      "valid": False, "type": "too small", "conf": 0.0})
        else:
            r.update(read_plate(scene, p["box"], ocr))
        results.append(r)
    return scene, vehicles, results


def main_plate(results):
    """La plaque de la photo : d'abord une plaque valide, puis la plus grande."""
    if not results:
        return None
    area = lambda r: (r["plate_box"][2] - r["plate_box"][0]) * (r["plate_box"][3] - r["plate_box"][1])
    return max(results, key=lambda r: (r["valid"], area(r)))


# ------------------------------------------------------------------ mesures
def levenshtein(a, b):
    """Nombre minimal d'insertions, suppressions et remplacements pour passer de a à b."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(pred, truth):
    """Taux d'erreur par caractère : modifications nécessaires / longueur de la vérité."""
    return levenshtein(pred, truth) / max(len(truth), 1)


# ------------------------------------------------------------------ vidéo
# Le pipeline image est réutilisé tel quel. La vidéo ajoute deux choses :
#   - le suivi : chaque véhicule garde le même identifiant d'une image à l'autre (ByteTrack) ;
#   - le vote : les lectures d'un même véhicule donnent une seule plaque finale.
VIDEO_STRIDE = 3        # une image traitée sur 3 (20 images/s pour une vidéo à 60 images/s)
MIN_VOTES = 3           # plaque acceptée : au moins 3 lectures identiques...
MIN_VOTE_CONF = 0.9     # ... avec une confiance moyenne d'au moins 0,9 (sinon « ? »)
STOP_VOTES = 20         # plaque sûre : 20 votes et au moins 80 % des lectures valides,
STOP_SHARE = 0.8        # on arrête alors de la lire (on continue de suivre le véhicule)


def ascii_plate(text):
    """OpenCV ne dessine pas l'arabe : "117 تونس 3989" -> "117 TN 3989"."""
    return str(text).replace(TUNIS, "TN").replace(NT, "NT")


def new_tracker_model():
    """Un YOLO11s neuf pour chaque vidéo : son suivi repart de zéro, et le modèle
    MODELS["vehicle"] des photos n'est pas modifié."""
    from ultralytics import YOLO
    return YOLO(getattr(MODELS["vehicle"], "ckpt_path", None) or "yolo11s.pt")


def track_vehicles(model, img, conf=0.4):
    """Comme detect_vehicles, avec en plus un identifiant stable par véhicule (ByteTrack)."""
    r = model.track(img, classes=list(VEHICLES), conf=conf, agnostic_nms=True, persist=True,
                    tracker="bytetrack.yaml", verbose=False)[0]
    if r.boxes.id is None:
        return []
    return [{"id": int(i), "box": [int(v) for v in b], "cls": VEHICLES[int(c)], "conf": float(p)}
            for b, i, c, p in zip(r.boxes.xyxy.tolist(), r.boxes.id.tolist(),
                                  r.boxes.cls.tolist(), r.boxes.conf.tolist())]


def read_vehicle_plate(img, vehicle_box, conf_plate=0.25, ocr="crnn"):
    """Étapes 3 à 6 pour un véhicule : plaque cherchée dans sa boîte, puis lue et validée.
    None si aucune plaque ; "text" absent si la plaque est trop petite pour être lue."""
    x1, y1, x2, y2 = expand(vehicle_box, img.shape)
    p = detect_plate(img[y1:y2, x1:x2], conf_plate)
    if p is None:
        return None
    b = p["box"]
    box = [b[0] + x1, b[1] + y1, b[2] + x1, b[3] + y1]
    w, h = box[2] - box[0], box[3] - box[1]
    out = {"box": box, "plate_conf": p["conf"], "area": w * h}
    if min(w, h) >= MIN_PLATE_H:
        r = read_plate(img, box, ocr)
        out.update({"text": r["text"], "valid": r["valid"], "conf": float(r["conf"])})
    return out


def vote(readings):
    """Plaque finale d'un véhicule : parmi les lectures valides, le texte dont la somme des
    confiances est la plus grande. None s'il n'y a aucune lecture valide.
    "accepted" : assez de votes et assez sûrs pour être affichée ;
    "sure" : assez de votes concordants pour arrêter de lire cette plaque."""
    scores, counts = {}, {}
    for r in readings:
        if r["valid"]:
            scores[r["text"]] = scores.get(r["text"], 0.0) + r["conf"]
            counts[r["text"]] = counts.get(r["text"], 0) + 1
    if not scores:
        return None
    text = max(scores, key=scores.get)
    votes, valid = counts[text], sum(counts.values())
    conf = scores[text] / votes
    accepted = votes >= MIN_VOTES and conf >= MIN_VOTE_CONF
    return {"text": text, "votes": votes, "valid_readings": valid, "conf": conf,
            "accepted": accepted,
            "sure": accepted and votes >= STOP_VOTES and votes / valid >= STOP_SHARE}


def draw_video_frame(img, items, t):
    """Une image de la vidéo annotée : véhicule (vert si sa plaque est acceptée, orange sinon),
    plaque (jaune), et au-dessus du véhicule son identifiant et la plaque votée (ou « ? »)."""
    out = img.copy()
    th = max(2, img.shape[1] // 640)
    scale = img.shape[1] / 1600
    for v, p, best in items:
        if best and not best["accepted"]:
            best = None
        colour = (60, 200, 60) if best else (0, 160, 255)
        x1, y1, x2, y2 = v["box"]
        cv2.rectangle(out, (x1, y1), (x2, y2), colour, th)
        if p:
            px1, py1, px2, py2 = p["box"]
            cv2.rectangle(out, (px1, py1), (px2, py2), (0, 230, 255), th)
        text = f"#{v['id']} " + (f"{ascii_plate(best['text'])}  ({best['votes']}/{best['valid_readings']})"
                                 if best else "?")
        (tw, tht), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, th)
        ty = max(tht + base + 4, y1 - 6)
        cv2.rectangle(out, (x1, ty - tht - base - 4), (x1 + tw + 8, ty + 2), colour, -1)
        cv2.putText(out, text, (x1 + 4, ty - base), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th)
    cv2.putText(out, f"{t:6.2f} s", (12, int(40 * scale) + 12), cv2.FONT_HERSHEY_SIMPLEX,
                scale, (255, 255, 255), th)
    return out


def run_video(path, out_video=None, out_csv=None, stride=VIDEO_STRIDE, ocr="crnn",
              conf_vehicle=0.4, conf_plate=0.25, progress=True, on_progress=None, keep_crops=False):
    """Pipeline vidéo : suivi des véhicules, lecture de leur plaque sur plusieurs images,
    vote. Renvoie une ligne par véhicule ; écrit si demandé la vidéo annotée et le CSV.

    on_progress(info) : appelée toutes les 10 images traitées (pour l'application web) ;
    une exception levée dans on_progress arrête le traitement (annulation).
    keep_crops : ajoute à chaque ligne "crop", l'image de la plaque votée (la plus grande)."""
    import time
    if MODELS[ocr] is None:
        raise ValueError(f"modèle {ocr} non chargé : appeler load_models()")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"vidéo illisible : {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    model = new_tracker_model()
    tracks, writer, tmp_video = {}, None, None
    index, processed, start = -1, 0, time.time()

    def report():
        return {"frame": index + 1, "total": total, "processed": processed,
                "speed": processed / max(time.time() - start, 1e-9), "vehicles": len(tracks),
                "accepted": sum(1 for tr in tracks.values() if tr["best"] and tr["best"]["accepted"])}

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            index += 1
            if index % stride:
                continue
            t = index / fps
            # Les véhicules sont cherchés sur l'image réduite (comme pour les photos),
            # les plaques sur l'image en pleine résolution, pour lire le plus de détails possible.
            scale = min(1.0, MAX_SIDE / max(frame.shape[:2]))
            small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else frame
            items = []
            for v in track_vehicles(model, small, conf_vehicle):
                v["box"] = [int(c / scale) for c in v["box"]]
                tr = tracks.setdefault(v["id"], {"cls": v["cls"], "first": t, "frames": 0, "readings": [],
                                                 "best": None, "crops": {}})
                tr["last"], tr["frames"] = t, tr["frames"] + 1
                p = None
                if not (tr["best"] and tr["best"]["sure"]):     # plaque déjà sûre : plus besoin de la lire
                    p = read_vehicle_plate(frame, v["box"], conf_plate, ocr)
                    if p and "text" in p:
                        tr["readings"].append({**p, "frame": index, "time": t})
                        tr["best"] = vote(tr["readings"])
                        # la plus grande image de chaque texte lu, pour montrer la plaque votée
                        if keep_crops and p["valid"] and p["area"] > tr["crops"].get(p["text"], (0, None))[0]:
                            tr["crops"][p["text"]] = (p["area"], crop_with_margin(frame, p["box"]).copy())
                items.append((v, p, tr["best"]))
            processed += 1

            if out_video:
                if writer is None:
                    tmp_video = str(out_video) + ".tmp.mp4"
                    writer = cv2.VideoWriter(tmp_video, cv2.VideoWriter_fourcc(*"mp4v"), fps / stride,
                                             (frame.shape[1], frame.shape[0]))
                writer.write(draw_video_frame(frame, items, t))
            if on_progress and processed % 10 == 0:
                on_progress(report())
            if progress and processed % 50 == 0:
                done = f"{index + 1}/{total}" if total else str(index + 1)
                print(f"  image {done}  ·  {processed / (time.time() - start):.1f} images traitées/s"
                      f"  ·  {len(tracks)} véhicules", flush=True)
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    elapsed = time.time() - start
    if writer is not None:
        if on_progress:
            on_progress({**report(), "phase": "encoding"})      # réencodage de la vidéo annotée
        _finish_video(tmp_video, out_video)
    if on_progress:
        on_progress({**report(), "frame": total or index + 1})

    rows = []
    for tid, tr in sorted(tracks.items(), key=lambda kv: kv[1]["first"]):
        best = tr["best"]
        ok = bool(best and best["accepted"])
        biggest = max(tr["readings"], key=lambda r: r["area"]) if tr["readings"] else None
        rows.append({
            "id": tid, "type": tr["cls"],
            # acceptée : plaque affichée ; incertaine : des lectures valides mais pas assez ;
            # illisible : aucune lecture valide
            "status": "acceptée" if ok else ("incertaine" if best else "illisible"),
            "plate": best["text"] if ok else "",
            "label": label(best["text"]) if ok else "",
            "candidate": label(best["text"]) if best else "",
            "votes": best["votes"] if best else 0,
            "valid_readings": best["valid_readings"] if best else 0,
            "readings": len(tr["readings"]),
            "conf": round(best["conf"], 3) if best else None,
            # référence pour l'évaluation : la lecture sur l'image où la plaque est la plus grande
            "single_frame": label(biggest["text"]) if biggest else "",
            "single_frame_valid": biggest["valid"] if biggest else False,
            "first_s": round(tr["first"], 2), "last_s": round(tr["last"], 2), "frames": tr["frames"],
        })
        if keep_crops:
            rows[-1]["crop"] = tr["crops"].get(best["text"], (0, None))[1] if best else None
    if out_csv:
        import pandas as pd
        pd.DataFrame(rows).drop(columns=["crop"], errors="ignore").to_csv(out_csv, index=False, encoding="utf-8-sig")
    if progress:
        print(f"{processed} images traitées en {elapsed:.1f} s ({processed / max(elapsed, 1e-9):.1f} images/s), "
              f"{len(rows)} véhicules : {sum(r['status'] == 'acceptée' for r in rows)} plaques acceptées, "
              f"{sum(r['status'] == 'incertaine' for r in rows)} incertaines, "
              f"{sum(r['status'] == 'illisible' for r in rows)} illisibles")
    return {"vehicles": rows, "frames": processed, "seconds": elapsed, "fps": fps, "stride": stride}


def _finish_video(tmp_video, out_video):
    """Réencode en H.264 (AVC) pour que la vidéo annotée lise dans un navigateur.

    Cherche d'abord un ffmpeg système, sinon utilise le binaire fourni par
    imageio-ffmpeg (dépendance de base). Le codec mp4v produit par OpenCV n'est
    en effet pas supporté par Chrome, Edge, Safari ou Opera.
    """
    import os
    import shutil
    import subprocess

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        try:
            import imageio_ffmpeg
            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError:
            ffmpeg = None
    if not ffmpeg:
        raise RuntimeError(
            "Aucun encodeur H.264 disponible : installer ffmpeg ou lancer avec `uv sync` "
            "(imageio-ffmpeg fournit un binaire portable)."
        )

    done = subprocess.run([ffmpeg, "-v", "error", "-y", "-i", tmp_video, "-c:v", "libx264",
                           "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_video)])
    if done.returncode != 0:
        raise RuntimeError(f"Réencodage H.264 impossible (ffmpeg a retourné {done.returncode})")
    os.remove(tmp_video)


if __name__ == "__main__":
    # python anpr.py data/videos/extrait.mp4 [--stride 3]
    import argparse
    from pathlib import Path
    ap = argparse.ArgumentParser(description="Lecture des plaques sur une vidéo.")
    ap.add_argument("video")
    ap.add_argument("--stride", type=int, default=VIDEO_STRIDE, help="une image traitée sur N")
    ap.add_argument("--out", default=None, help="dossier de sortie (par défaut : celui de la vidéo)")
    args = ap.parse_args()
    src = Path(args.video)
    out_dir = Path(args.out) if args.out else src.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    here = Path(__file__).parent / "models"
    load_models(str(here / "plate_detector.pt"), str(here / "crnn.pth"), str(here / "yolo11s.pt"),
                use_easyocr=False)
    print(f"appareil : {DEVICE}")
    run_video(src, out_video=out_dir / f"{src.stem}_annote.mp4", out_csv=out_dir / f"{src.stem}.csv",
              stride=args.stride)
