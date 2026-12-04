"""Étape « Garder le meilleur » : le quality gate.

Un modèle passe si :
  1. il atteint les seuils de params.yaml (exact match et CER) ;
  2. il fait mieux que le champion actuel publié sur Hugging Face (s'il y en a un).

Lit outputs/metrics.json (écrit par evaluate.py), écrit outputs/gate.json.
Code de sortie : 0 = accepté, 1 = refusé (utile dans la CI).

    uv run python pipeline/gate.py
"""
import json
import sys

from common import OUTPUTS, load_env, load_params


def decide(metrics, gate, champion=None):
    """Décision pure (testée dans tests/test_gate.py).

    metrics, champion : {"exact_match": float, "cer": float}
    Renvoie {"passed": bool, "reasons": [...]}.
    """
    reasons = []
    if metrics["exact_match"] < gate["min_exact"]:
        reasons.append(f"exact match {metrics['exact_match']:.1%} < seuil {gate['min_exact']:.0%}")
    if metrics["cer"] > gate["max_cer"]:
        reasons.append(f"CER {metrics['cer']:.4f} > seuil {gate['max_cer']}")
    if champion is not None:
        new, old = (metrics["exact_match"], -metrics["cer"]), (champion["exact_match"], -champion["cer"])
        if new <= old:
            reasons.append(f"pas mieux que le champion (exact {champion['exact_match']:.1%}, "
                           f"CER {champion['cer']:.4f})")
    return {"passed": not reasons, "reasons": reasons}


def champion_report(repo, tag):
    """metrics.json du champion publié sur le Hub, ou None s'il n'y en a pas encore."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import HfHubHTTPError
    try:
        path = hf_hub_download(repo, "metrics.json", revision=tag)
    except HfHubHTTPError:                  # pas de tag champion ou pas de metrics.json : premier cycle
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main():
    load_env()
    params = load_params()
    report = json.loads((OUTPUTS / "metrics.json").read_text(encoding="utf-8"))
    metrics = report["metrics"]

    champion = champion_report(params["registry"]["crnn_repo"], params["registry"]["champion_tag"])
    same_models = bool(champion) and champion.get("versions", {}).get("crnn_md5") == report["versions"]["crnn_md5"] \
        and champion.get("versions", {}).get("detector_md5") == report["versions"]["detector_md5"]

    if same_models:
        result = {"passed": False, "already_champion": True,
                  "reasons": ["ces modèles sont déjà le champion : rien à publier"]}
    else:
        result = decide(metrics, params["gate"], champion["metrics"] if champion else None)
        result["already_champion"] = False
    result.update({"metrics": metrics, "champion_metrics": champion["metrics"] if champion else None,
                   "mlflow_run_id": report.get("mlflow_run_id")})
    (OUTPUTS / "gate.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(f"exact match {metrics['exact_match']:.1%} | CER {metrics['cer']:.4f}")
    print("champion actuel :", "aucun (premier cycle)" if not champion else
          f"exact {champion['metrics']['exact_match']:.1%}, CER {champion['metrics']['cer']:.4f}")
    if result["passed"]:
        print("GATE : ACCEPTÉ, le modèle peut devenir champion (register.py)")
    else:
        print("GATE : REFUSÉ")
        for r in result["reasons"]:
            print("  -", r)

    from mlflow.exceptions import MlflowException
    try:                                    # la décision est aussi notée dans le run MLflow
        from common import setup_mlflow
        mlflow = setup_mlflow("lapi-evaluation")
        if result["mlflow_run_id"]:
            with mlflow.start_run(run_id=result["mlflow_run_id"]):
                mlflow.set_tag("gate", "passed" if result["passed"] else "failed")
    except MlflowException as e:
        print("(tag MLflow non écrit :", e, ")")

    sys.exit(0 if result["passed"] or result["already_champion"] else 1)


if __name__ == "__main__":
    main()
