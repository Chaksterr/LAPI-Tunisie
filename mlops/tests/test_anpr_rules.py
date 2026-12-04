"""Règles du pipeline (anpr.py) : format tunisien, nettoyage, CER, décodage CTC."""
import anpr
import numpy as np
import torch


def test_validate_tunisian_plate():
    text, valid, kind = anpr.validate("106T5690")
    assert valid and kind == "TU"
    assert text == f"106 {anpr.TUNIS} 5690"


def test_validate_arabic_word_and_confusions():
    # le mot arabe devient T, O devient 0, S devient 5
    text, valid, _ = anpr.validate(f"1O6 {anpr.TUNIS} S690")
    assert valid and anpr.label(text) == "106T5690"


def test_validate_nt_plate():
    assert anpr.validate("12345N")[1:] == (True, "NT")


def test_validate_rejects_bad_format():
    assert anpr.validate("12345")[1:] == (False, "uncertain")
    assert anpr.validate("")[1] is False


def test_clean():
    assert anpr.clean(f" 117 {anpr.TUNIS} 3989 ") == "117T3989"
    assert anpr.clean(None) == ""


def test_cer():
    assert anpr.cer("123T4567", "123T4567") == 0
    assert anpr.cer("128T4567", "123T4567") == 1 / 8
    assert anpr.cer("", "12") == 1


def test_greedy_decode_merges_repeats_and_blanks():
    # colonnes : blank, 1, 1, blank, 2 -> "12" (indices : chiffre d = d + 1, T = 11)
    seq = [0, 2, 2, 0, 3]
    logits = torch.full((len(seq), 1, 12), -10.0)
    for t, k in enumerate(seq):
        logits[t, 0, k] = 10.0
    text, conf = anpr.greedy_decode(logits)[0]
    assert text == "12"
    assert 0.99 < conf <= 1.0


def test_crnn_output_shape():
    model = anpr.CRNN().eval()
    with torch.no_grad():
        out = model(anpr.prepare(np.zeros((40, 160), np.uint8)).unsqueeze(0))
    assert tuple(out.shape) == (31, 1, len(anpr.CRNN_ALPHABET) + 1)
