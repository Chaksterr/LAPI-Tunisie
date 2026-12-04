"""Quality gate : seuils de params.yaml et comparaison avec le champion."""
from common import load_params
from gate import decide

GATE = {"min_exact": 0.88, "max_cer": 0.025}


def test_params_file_has_gate():
    gate = load_params()["gate"]
    assert 0 < gate["min_exact"] <= 1 and gate["max_cer"] >= 0


def test_pass_first_cycle():
    assert decide({"exact_match": 0.88, "cer": 0.025}, GATE)["passed"]


def test_fail_below_threshold():
    r = decide({"exact_match": 0.86, "cer": 0.02}, GATE)
    assert not r["passed"] and "exact match" in r["reasons"][0]


def test_fail_cer_too_high():
    assert not decide({"exact_match": 0.9, "cer": 0.03}, GATE)["passed"]


def test_must_beat_champion():
    champion = {"exact_match": 0.88, "cer": 0.025}
    assert decide({"exact_match": 0.94, "cer": 0.02}, GATE, champion)["passed"]
    assert decide({"exact_match": 0.88, "cer": 0.020}, GATE, champion)["passed"]      # même score, moins d'erreurs
    assert not decide({"exact_match": 0.88, "cer": 0.025}, GATE, champion)["passed"]  # égalité : on garde l'ancien
    assert not decide({"exact_match": 0.90, "cer": 0.02}, GATE, {"exact_match": 0.92, "cer": 0.01})["passed"]
