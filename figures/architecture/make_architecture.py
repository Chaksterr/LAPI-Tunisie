"""Generates figures/architecture/architecture.svg from test photo 13.jpg (Kaggle test set).

    python figures/architecture/make_architecture.py

Needs the Kaggle photos in data/kaggle-plates/ds/dataset/test (see evaluation/azure/evaluate_azure.py).
The PNG version is a 2x screenshot of the SVG, for the report and slides.
"""
import sys, base64
sys.path.insert(0, '.')
import cv2, anpr

anpr.load_models("models/plate_detector.pt", "models/crnn.pth", "models/yolo11s.pt", use_easyocr=False)
img, _ = anpr.load_image("data/kaggle-plates/ds/dataset/test/13.jpg")
_, _, res = anpr.run_image(img)
r = anpr.main_plate(res); s = r["steps"]
vx1, vy1, vx2, vy2 = r["vehicle_box"]; px1, py1, px2, py2 = r["plate_box"]
ACC = (235, 99, 37)  # BGR of #2563eb

def b64(im, w, q=84):
    h = int(im.shape[0] * w / im.shape[1])
    im = cv2.resize(im, (w * 2, h * 2), interpolation=cv2.INTER_AREA)
    return "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, q])[1]).decode(), h

veh = img.copy(); cv2.rectangle(veh, (vx1, vy1), (vx2, vy2), ACC, 4)
vc = img[vy1:vy2, vx1:vx2].copy(); cv2.rectangle(vc, (px1 - vx1, py1 - vy1), (px2 - vx1, py2 - vy1), ACC, 4)
grey = s["grey"] if s["grey"].ndim == 3 else cv2.cvtColor(s["grey"], cv2.COLOR_GRAY2BGR)
grey = cv2.resize(grey, (128, 32), interpolation=cv2.INTER_AREA)

I_in, h_in = b64(img, 190)
I_veh, h_veh = b64(veh, 190)
I_vc, h_vc = b64(vc, 170)
I_crop, h_crop = b64(s["crop"], 130)
I_grey, h_grey = b64(grey, 128)

FONTS = "web/static/vendor/fonts/"
def face(family, file, weight):
    data = base64.b64encode(open(FONTS + file, "rb").read()).decode()
    return (f'@font-face {{ font-family: "{family}"; font-weight: {weight}; '
            f'src: url(data:font/woff2;base64,{data}) format("woff2"); }}')
FACES = "\n".join([
    face("IBM Plex Sans", "ibm-plex-sans-latin-400-normal.woff2", 400),
    face("IBM Plex Sans", "ibm-plex-sans-latin-600-normal.woff2", 600),
    face("IBM Plex Sans", "ibm-plex-sans-latin-700-normal.woff2", 700),
    face("IBM Plex Sans Arabic", "ibm-plex-sans-arabic-arabic-500-normal.woff2", 400),
    face("IBM Plex Sans Arabic", "ibm-plex-sans-arabic-arabic-700-normal.woff2", 700),
    face("IBM Plex Mono", "ibm-plex-mono-latin-400-normal.woff2", 400),
])

W, H = 1700, 640
Y0 = 150  # top of the image row
o = []
a = o.append
a(f'''<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 62 {W} {H - 62}" width="{W}" height="{H - 62}" font-family="'IBM Plex Sans', 'IBM Plex Sans Arabic', sans-serif">
<title>LAPI Tunisie: system architecture</title>
<defs>
  <marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="#1f2937"/></marker>
  <marker id="g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="#9ca3af"/></marker>
  <style>
{FACES}
    text {{ fill: #111827; }}
    .h  {{ font-size: 15px; font-weight: 600; }}
    .b  {{ font-size: 13px; }}
    .m  {{ font-size: 12px; fill: #6b7280; }}
    .sec {{ font-size: 12px; font-weight: 600; letter-spacing: .14em; fill: #6b7280; }}
    .mono {{ font-family: "IBM Plex Mono", monospace; font-size: 14px; }}
    .ln {{ stroke: #1f2937; stroke-width: 1.4; fill: none; }}
    .gl {{ stroke: #9ca3af; stroke-width: 1.3; fill: none; stroke-dasharray: 5 4; }}
    .frame {{ fill: none; stroke: #d1d5db; stroke-width: 1; }}
    .tr {{ fill: #eff6ff; stroke: #2563eb; stroke-width: 1.3; }}
    .pt {{ fill: #f9fafb; stroke: #6b7280; stroke-width: 1.1; }}
    .op {{ fill: #ffffff; stroke: #9ca3af; stroke-width: 1.1; stroke-dasharray: 5 4; }}
  </style>
</defs>
<rect y="62" width="{W}" height="{H - 62}" fill="#ffffff"/>
''')

# section headers (line + label)
def section(x1, x2, label):
    a(f'<text class="sec" x="{x1}" y="92">{label}</text>')
    a(f'<path d="M{x1} 104H{x2}" stroke="#d1d5db" stroke-width="1"/>')
section(40, 230, "INPUT")
section(270, 690, "1 · DETECTION")
section(730, 880, "2 · NORMALIZATION")
section(920, 1400, "3 · RECOGNITION")
section(1440, 1660, "4 · VALIDATION")

def img_block(x, y, w, h, href, title, l1, l2, cls):
    a(f'<image x="{x}" y="{y}" width="{w}" height="{h}" href="{href}" xlink:href="{href}" preserveAspectRatio="none"/>')
    a(f'<rect class="frame" x="{x}" y="{y}" width="{w}" height="{h}"/>')
    ty = Y0 + 150
    a(f'<rect class="{cls}" x="{x}" y="{ty}" width="{w}" height="62" rx="3"/>')
    a(f'<text class="h" x="{x + 12}" y="{ty + 22}">{title}</text>')
    a(f'<text class="b" x="{x + 12}" y="{ty + 40}">{l1}</text>')
    a(f'<text class="m" x="{x + 12}" y="{ty + 55}">{l2}</text>')

# input
a(f'<image x="40" y="{Y0}" width="190" height="{h_in}" href="{I_in}" xlink:href="{I_in}" preserveAspectRatio="none"/>')
a(f'<rect class="frame" x="40" y="{Y0}" width="190" height="{h_in}"/>')
a(f'<text class="h" x="40" y="{Y0 + h_in + 24}">Photo or video frame</text>')
a(f'<text class="m" x="40" y="{Y0 + h_in + 42}">resized to 1,280 px max</text>')

img_block(270, Y0, 190, h_veh, I_veh, "Vehicle detection", "YOLO11s", "pre-trained on COCO", "pt")
img_block(500, Y0, 190 if False else 170, h_vc, I_vc, "Plate detection", "YOLO11n", "fine-tuned, mAP50 0.995", "tr")
# keep plate detection box the same width as its image (170) -> adjust x range
# normalization
nx = 735
a(f'<image x="{nx}" y="{Y0}" width="130" height="{h_crop}" href="{I_crop}" xlink:href="{I_crop}" preserveAspectRatio="none"/>')
a(f'<rect class="frame" x="{nx}" y="{Y0}" width="130" height="{h_crop}"/>')
gy = Y0 + h_crop + 34
a(f'<path class="ln" d="M{nx + 65} {Y0 + h_crop + 6}V{gy - 6}" marker-end="url(#a)"/>')
a(f'<image x="{nx + 1}" y="{gy}" width="128" height="32" href="{I_grey}" xlink:href="{I_grey}" preserveAspectRatio="none"/>')
a(f'<rect class="frame" x="{nx + 1}" y="{gy}" width="128" height="32"/>')
a(f'<rect class="pt" x="730" y="{Y0 + 150}" width="150" height="62" rx="3"/>')
a(f'<text class="h" x="742" y="{Y0 + 172}">Plate crop</text>')
a(f'<text class="b" x="742" y="{Y0 + 190}">grey, 32 × 128</text>')
a(f'<text class="m" x="742" y="{Y0 + 205}">deskew if needed</text>')

# recognition: CRNN schematic
cy = Y0 + 50
rx = 925
# CNN slabs
cx = rx + 12
for i, hh in enumerate([72, 60, 48, 36, 28]):
    a(f'<rect class="tr" x="{cx + i * 17}" y="{cy - hh / 2}" width="12" height="{hh}" rx="1"/>')
a(f'<text class="m" x="{cx + 40}" y="{cy - 46}" text-anchor="middle">CNN</text>')
a(f'<path class="ln" d="M{cx + 86} {cy}H{cx + 106}" marker-end="url(#a)"/>')
# feature sequence
sx = cx + 112
for i in range(8):
    a(f'<rect x="{sx + i * 9}" y="{cy - 20}" width="6" height="40" fill="#e5e7eb" stroke="#6b7280" stroke-width=".8"/>')
a(f'<text class="m" x="{sx + 34}" y="{cy - 46}" text-anchor="middle">sequence</text>')
a(f'<path class="ln" d="M{sx + 76} {cy}H{sx + 96}" marker-end="url(#a)"/>')
# BiLSTM
bx = sx + 102
a(f'<rect class="tr" x="{bx}" y="{cy - 28}" width="70" height="56" rx="3"/>')
a(f'<path class="ln" d="M{bx + 12} {cy - 9}H{bx + 58}" marker-end="url(#a)"/>')
a(f'<path class="ln" d="M{bx + 58} {cy + 9}H{bx + 12}" marker-end="url(#a)"/>')
a(f'<text class="m" x="{bx + 35}" y="{cy - 46}" text-anchor="middle">BiLSTM ×2</text>')
a(f'<path class="ln" d="M{bx + 74} {cy}H{bx + 94}" marker-end="url(#a)"/>')
# CTC
tx = bx + 100
a(f'<rect class="tr" x="{tx}" y="{cy - 18}" width="56" height="36" rx="3"/>')
a(f'<text class="b" x="{tx + 28}" y="{cy + 5}" text-anchor="middle">CTC</text>')
a(f'<text class="m" x="{tx + 28}" y="{cy - 46}" text-anchor="middle">decoding</text>')
rec_end = tx + 56
a(f'<rect class="tr" x="920" y="{Y0 + 150}" width="{rec_end - 920}" height="62" rx="3"/>')
a(f'<text class="h" x="932" y="{Y0 + 172}">Character reading · CRNN</text>')
a(f'<text class="b" x="932" y="{Y0 + 190}">trained from scratch with the CTC loss</text>')
a(f'<text class="m" x="932" y="{Y0 + 205}">12 classes: blank, digits 0–9 and T (تونس)</text>')
a(f'<text class="mono" x="{(rec_end + 1440) / 2}" y="{cy - 10}" text-anchor="middle">106T5690</text>')
a(f'<path class="ln" d="M{rec_end + 4} {cy}H1436" marker-end="url(#a)"/>')

# validation + result plate
a(f'<rect x="1450" y="{cy - 24}" width="200" height="48" rx="5" fill="#111827"/>')
a(f'<rect x="1454" y="{cy - 20}" width="192" height="40" rx="3" fill="none" stroke="#f9fafb" stroke-width="1.2"/>')
a(f'<text x="1466" y="{cy + 8}" font-size="22" font-weight="700" style="fill:#ffffff">106</text>')
a(f'<text x="1546" y="{cy + 7}" text-anchor="middle" font-size="17" font-weight="700" style="fill:#ffffff">تونس</text>')
a(f'<text x="1636" y="{cy + 8}" text-anchor="end" font-size="22" font-weight="700" style="fill:#ffffff">5690</text>')
a(f'<text class="m" x="1550" y="{cy + 48}" text-anchor="middle">valid format · confidence 0.99</text>')
a(f'<rect class="pt" x="1440" y="{Y0 + 150}" width="220" height="62" rx="3"/>')
a(f'<text class="h" x="1452" y="{Y0 + 172}">Tunisian format check</text>')
a(f'<text class="b" x="1452" y="{Y0 + 190}">regular expressions</text>')
a(f'<text class="m" x="1452" y="{Y0 + 205}">otherwise: marked uncertain</text>')

# main flow arrows between image row columns
a(f'<path class="ln" d="M{nx + 132} {gy + 16}H{nx + 160}V{cy}H{cx - 4}" marker-end="url(#a)"/>')
for x1, x2 in [(232, 266), (462, 496), (672, 731)]:
    a(f'<path class="ln" d="M{x1} {cy}H{x2}" marker-end="url(#a)"/>')

# ---- bottom: video mode + alternative readers
by = 470
a(f'<text class="sec" x="40" y="{by - 28}">VIDEO MODE</text>')
a(f'<path d="M40 {by - 16}H1060" stroke="#d1d5db" stroke-width="1"/>')
steps = [("Frame sampling", "1 frame in 3"), ("Tracking", "ByteTrack, one ID per vehicle"),
         ("Steps 1–4", "on each tracked vehicle"), ("Vote per vehicle", "≥ 3 equal readings, conf ≥ 0.9"),
         ("Output", "annotated video + CSV")]
bw, gap = 186, 23
for i, (t, sub) in enumerate(steps):
    x = 40 + i * (bw + gap)
    cls = "tr" if i == 1 and False else "pt"
    a(f'<rect class="{cls}" x="{x}" y="{by}" width="{bw}" height="56" rx="3"/>')
    a(f'<text class="h" x="{x + 12}" y="{by + 23}">{t}</text>')
    a(f'<text class="m" x="{x + 12}" y="{by + 42}">{sub}</text>')
    if i:
        a(f'<path class="ln" d="M{x - gap + 2} {by + 28}H{x - 3}" marker-end="url(#a)"/>')
sx3 = 40 + 2 * (bw + gap) + bw / 2
a(f'<path class="gl" d="M{sx3} {by - 2}V{Y0 + 218}" marker-end="url(#g)"/>')

a(f'<text class="sec" x="1120" y="{by - 28}">OTHER READERS · COMPARISON ONLY</text>')
a(f'<path d="M1120 {by - 16}H1660" stroke="#d1d5db" stroke-width="1"/>')
a(f'<rect class="op" x="1120" y="{by}" width="260" height="56" rx="3"/>')
a(f'<text class="h" x="1132" y="{by + 23}">EasyOCR</text>')
a(f'<text class="m" x="1132" y="{by + 42}">general OCR, offline · 50 % exact</text>')
a(f'<rect class="op" x="1400" y="{by}" width="260" height="56" rx="3"/>')
a(f'<text class="h" x="1412" y="{by + 23}">Azure AI Vision</text>')
a(f'<text class="m" x="1412" y="{by + 42}">cloud OCR, API key in .env · 84 % exact</text>')
a(f'<path class="gl" d="M1118 {by + 28}H1095V{Y0 + 218}" marker-end="url(#g)"/>')
a(f'<text class="m" x="1105" y="{by - 62}">can replace the CRNN (88 % exact)</text>')

# legend
ly = 590
a(f'<path d="M40 {ly - 20}H1660" stroke="#e5e7eb" stroke-width="1"/>')
items = [("tr", "trained for this project"), ("pt", "pre-trained or rule-based"), ("op", "optional, for comparison")]
x = 40
for cls, t in items:
    a(f'<rect class="{cls}" x="{x}" y="{ly}" width="22" height="14" rx="2"/>')
    a(f'<text class="m" x="{x + 30}" y="{ly + 11}">{t}</text>')
    x += 250
a(f'<path class="gl" d="M{x} {ly + 7}H{x + 30}" marker-end="url(#g)"/>')
a(f'<text class="m" x="{x + 40}" y="{ly + 11}">uses the same steps</text>')
a(f'<text class="m" x="1660" y="{ly + 11}" text-anchor="end">Example: test photo 13.jpg, read correctly. Accuracy on the 50 hand-labeled test photos.</text>')
a('</svg>\n')
open("figures/architecture/architecture.svg", "w").write("\n".join(o))
