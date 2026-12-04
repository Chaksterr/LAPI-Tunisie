"""Étape « Champion » : publie sur le Hugging Face Hub les modèles acceptés par le gate.

Les deux model repos (registry dans params.yaml) servent de registre :
  - les fichiers du modèle et son metrics.json sont envoyés (un commit) ;
  - le tag `champion` est déplacé sur ce commit (l'app charge toujours ce tag) ;
  - un tag de version daté (v20261204-1530) garde l'historique.

Par sécurité, rien n'est publié sans --yes : sans l'option, le script montre ce qu'il ferait.

    uv run python pipeline/register.py          # simulation
    uv run python pipeline/register.py --yes    # publication
"""
import argparse
import json
import os
from datetime import datetime
from pathlib import Path

from common import OUTPUTS, load_env, load_params, setup_mlflow


def publish(api, repo, files, tag, version, message):
    """Envoie les fichiers, puis pose le tag champion et le tag de version sur ce commit."""
    for local, remote in files:
        commit = api.upload_file(path_or_fileobj=str(local), path_in_repo=remote, repo_id=repo,
                                 commit_message=message)
    sha = commit.oid
    refs = api.list_repo_refs(repo)
    if any(t.name == tag for t in refs.tags):
        api.delete_tag(repo, tag=tag)
    api.create_tag(repo, tag=tag, revision=sha, tag_message=message)
    api.create_tag(repo, tag=version, revision=sha, tag_message=message, exist_ok=True)
    return sha


def main():
    ap = argparse.ArgumentParser(description="Publie le nouveau champion sur le Hugging Face Hub.")
    ap.add_argument("--yes", action="store_true", help="publier pour de vrai (sinon : simulation)")
    args = ap.parse_args()

    load_env()
    params = load_params()
    reg = params["registry"]
    gate = json.loads((OUTPUTS / "gate.json").read_text(encoding="utf-8"))
    report = json.loads((OUTPUTS / "metrics.json").read_text(encoding="utf-8"))

    if not gate["passed"]:
        raise SystemExit("Le gate n'est pas passé (outputs/gate.json) : rien à publier.")

    models = {k: Path(v) for k, v in report["models"].items()}
    metrics_file = OUTPUTS / "metrics.json"
    version = f"v{datetime.now():%Y%m%d-%H%M}"
    m = report["metrics"]
    message = f"champion {version} : exact {m['exact_match']:.1%}, CER {m['cer']:.4f}"
    plan = {reg["crnn_repo"]: [(models["crnn"], "crnn.pth"), (metrics_file, "metrics.json")],
            reg["detector_repo"]: [(models["detector"], "plate_detector.pt"), (metrics_file, "metrics.json")]}

    print(message)
    for repo, files in plan.items():
        print(f"  {repo}: " + ", ".join(f"{loc} -> {rem}" for loc, rem in files)
              + f"  | tags : {reg['champion_tag']}, {version}")
    if not args.yes:
        print("\nSimulation : relancer avec --yes pour publier.")
        return

    from huggingface_hub import HfApi
    api = HfApi(token=os.getenv("HF_TOKEN"))
    shas = {repo: publish(api, repo, files, reg["champion_tag"], version, message) for repo, files in plan.items()}

    mlflow = setup_mlflow("lapi-evaluation")
    if report.get("mlflow_run_id"):
        with mlflow.start_run(run_id=report["mlflow_run_id"]):
            mlflow.set_tags({"champion": version, **{f"hf_commit.{r.split('/')[-1]}": s for r, s in shas.items()}})
    print("\nPublié :", ", ".join(f"{r}@{s[:8]}" for r, s in shas.items()))
    print(f"Le tag « {reg['champion_tag']} » pointe sur ces commits ; redémarrer le Space pour les charger.")


if __name__ == "__main__":
    main()
