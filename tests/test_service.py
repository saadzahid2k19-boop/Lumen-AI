import pytest

from lumen.service import Unavailable


def sports(lumen, n=5):
    return [i for i, a in enumerate(lumen.articles) if a["topic"] == "sports"][:n]


def test_feed_has_the_size_asked_and_skips_what_was_read(lumen):
    clicks = sports(lumen)
    feed = lumen.feed(clicks, explore=0.2, size=10, seed=0)
    ids = [s["i"] for s in feed["stories"]]
    assert len(ids) == 10 and len(set(ids)) == 10
    assert not set(ids) & set(clicks)


def test_exploration_share(lumen):
    clicks = sports(lumen)
    assert sum(s["explored"] for s in lumen.feed(clicks, explore=0.0, seed=0)["stories"]) == 0
    explored = [s for s in lumen.feed(clicks, explore=0.3, seed=0)["stories"] if s["explored"]]
    assert len(explored) == 3
    assert all(s["topic"] != "sports" for s in explored)  # explored stories come from topics not read


def test_sports_reader_mostly_gets_sports(lumen):
    feed = lumen.feed(sports(lumen, 10), explore=0.0, seed=0)
    assert sum(s["topic"] == "sports" for s in feed["stories"]) >= 6


def test_because_points_at_a_clicked_story(lumen):
    clicks = sports(lumen)
    for s in lumen.feed(clicks, explore=0.0)["stories"]:
        assert s["because"] in clicks


def test_empty_history_works(lumen):
    feed = lumen.feed([], explore=0.2, seed=1)
    assert len(feed["stories"]) == 10 and all(s["because"] is None for s in feed["stories"])


def test_bad_input(lumen):
    with pytest.raises(ValueError):
        lumen.feed([len(lumen.articles)])
    with pytest.raises(ValueError):
        lumen.feed([1], explore=0.9)
    with pytest.raises(ValueError):
        lumen.article(-1)
    with pytest.raises(ValueError):
        lumen.search("a")


def test_search_finds_words(lumen):
    hits = lumen.search("Trump", k=5)["stories"]
    assert hits and all("trump" in (h["post"] + h["title"] + h["lede"]).lower() for h in hits)


def test_overview_adds_up(lumen):
    o = lumen.overview()
    assert o["stories"] == len(lumen.articles) == sum(o["topics"].values())
    assert o["rewritten"] <= o["clickbait_flagged"]


def test_clickbait_needs_the_trained_model(lumen):
    with pytest.raises(Unavailable):
        lumen.clickbait("You won't believe what happened next")


def test_rewrite_uses_gemini_and_the_article(lumen, fake_gemini):
    out = lumen.rewrite("This town did something amazing", "The council voted on Tuesday to add bus lanes.")
    assert out["rewrite"] == "Council approves new bus lanes on Main Street"  # quotes stripped
    assert "bus lanes" in fake_gemini[0]["prompt"] and "ONLY facts" in fake_gemini[0]["system"]
