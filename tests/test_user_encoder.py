"""The browser's copy of the recommender must give the same answers as the PyTorch model it came from."""
import json

import numpy as np

from lumen import user_encoder
from lumen.config import DEMO


def test_matches_pytorch_on_saved_cases(lumen):
    cases = json.loads((DEMO / "parity.json").read_text(encoding="utf-8"))["cases"]
    assert len(cases) >= 5
    for case in cases:
        user = user_encoder.user_vector(lumen.encoder, lumen.vectors[case["clicks"]])
        assert np.abs(user - np.array(case["user"])).max() < 1e-4
        assert list(np.argsort(-(lumen.vectors @ user))[:10]) == case["top10"]


def test_empty_history_still_gives_a_taste(lumen):
    user = user_encoder.user_vector(lumen.encoder, np.zeros((0, lumen.vectors.shape[1])))
    assert user.shape == (lumen.vectors.shape[1],) and np.isfinite(user).all()


def test_save_and_load_round_trip(tmp_path, lumen):
    user_encoder.save(lumen.encoder, tmp_path / "w.bin", tmp_path / "w.json")
    again = user_encoder.load(tmp_path / "w.bin", tmp_path / "w.json")
    assert all(np.array_equal(lumen.encoder[k], again[k]) for k in lumen.encoder)
