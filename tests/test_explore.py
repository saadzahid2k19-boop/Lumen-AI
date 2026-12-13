import numpy as np

from lumen.explore import build_feed


def test_feed_mixes_in_other_topics():
    scores = np.arange(30, 0, -1).astype(float)  # item 0 is the best
    cats = np.array([1] * 20 + [2] * 10)
    feed, explored = build_feed(scores, cats, {1}, 0.2, np.random.default_rng(0))
    assert len(feed) == 10 and len(explored) == 2
    assert all(cats[i] == 2 for i in explored)
    assert feed[0] == 0  # the top pick still leads


def test_fills_up_when_there_is_nothing_new():
    scores = np.arange(15, 0, -1).astype(float)
    feed, _ = build_feed(scores, np.ones(15, dtype=int), {1}, 0.3, np.random.default_rng(0), size=12)
    assert len(feed) == 12 and len(set(feed)) == 12
