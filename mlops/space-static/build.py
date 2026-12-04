"""Étape « Publier l'app » (gratuite) : assemble le Space statique, et le publie si demandé.

Un Space statique est gratuit : pas de serveur, les modèles ONNX (pipeline/export_onnx.py)
tournent dans le navigateur du visiteur.

    uv run python pipeline/export_onnx.py              # modèles champion -> outputs/onnx/
    uv run python space-static/build.py                # assemble outputs/space-static/
    uv run python space-static/build.py --bench        # + 50 photos de test (bench/bench.html, local seulement)
    uv run python -m http.server 8000 -d outputs/space-static   # test : http://localhost:8000
    uv run python space-static/build.py --push --yes   # publie sur le Space (sans le banc de test)
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from common import OUTPUTS, ROOT, data_path, load_env, load_params

SRC = Path(__file__).resolve().parent
OUT = OUTPUTS / "space-static"
ONNX = OUTPUTS / "onnx"
FONTS = ["ibm-plex-sans-latin-400-normal.woff2", "ibm-plex-sans-latin-600-normal.woff2",
         "ibm-plex-sans-latin-700-normal.woff2", "ibm-plex-mono-latin-600-normal.woff2",
         "ibm-plex-sans-arabic-arabic-700-normal.woff2"]


def assemble(bench):
    if not (ONNX / "meta.json").exists():
        raise SystemExit("Modèles ONNX absents : lancer d'abord pipeline/export_onnx.py")
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    for name in ["index.html", "app.js", "pipeline.js", "style.css", "README.md"]:
        shutil.copy(SRC / name, OUT / name)
    shutil.copy(ROOT / "web" / "static" / "logo.svg", OUT / "logo.svg")
    (OUT / "fonts").mkdir()
    for f in FONTS:
        shutil.copy(ROOT / "web" / "static" / "vendor" / "fonts" / f, OUT / "fonts" / f)
    shutil.copytree(ONNX, OUT / "models")

    if bench:                                   # banc de test : jamais publié (photos du jeu de test)
        import pandas as pd
        params = load_params()
        test_dir = data_path(params["data"]["kaggle_dir"]) / "test"
        labels = pd.read_csv(data_path(params["data"]["test_labels"]), dtype=str).fillna("")
        b = OUT / "bench"
        (b / "photos").mkdir(parents=True)
        shutil.copy(SRC / "bench" / "bench.html", b / "bench.html")
        rows = []
        for f, t in zip(labels["file"], labels["plate_text"]):
            shutil.copy(test_dir / f, b / "photos" / f)
            rows.append({"file": f, "truth": "".join(c for c in t.upper() if c.isalnum())})
        (b / "labels.json").write_text(json.dumps(rows))
    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()) / 2**20
    print(f"Space statique assemblé dans {OUT} ({size:.0f} Mo)")


def push(repo):
    from huggingface_hub import HfApi
    api = HfApi(token=os.getenv("HF_TOKEN"))
    api.create_repo(repo, repo_type="space", space_sdk="static", exist_ok=True)
    commit = api.upload_folder(repo_id=repo, repo_type="space", folder_path=str(OUT), ignore_patterns=["bench/*"],
                               delete_patterns=["*"], commit_message="Mise à jour de l'application (navigateur)")
    owner, name = repo.split("/")
    print(f"Publié : {commit.commit_url}")
    print(f"Application : https://{owner.lower()}-{name.lower().replace('_', '-')}.static.hf.space "
          f"(page du Space : https://huggingface.co/spaces/{repo})")


def main():
    ap = argparse.ArgumentParser(description="Assemble (et publie) le Space statique.")
    ap.add_argument("--bench", action="store_true", help="ajouter le banc de test local (50 photos)")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--yes", action="store_true", help="confirmer la publication")
    args = ap.parse_args()
    load_env()
    assemble(bench=args.bench and not args.push)
    if args.push:
        if not args.yes:
            raise SystemExit("Publication : ajouter --yes pour confirmer.")
        push(load_params()["registry"]["space_repo"])


if __name__ == "__main__":
    main()
