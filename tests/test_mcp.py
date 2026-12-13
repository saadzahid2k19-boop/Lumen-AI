import asyncio

import mcp_server


def test_tools_are_listed():
    tools = asyncio.run(mcp_server.server.list_tools())
    names = {t.name for t in tools}
    assert {"get_feed", "check_headline", "rewrite_headline", "search_articles", "get_article"} <= names


def test_feed_tool():
    out = mcp_server.get_feed([0, 1, 2], explore=0.2, size=5)
    assert len(out["stories"]) == 5


def test_errors_come_back_as_messages():
    assert "error" in mcp_server.get_article(10 ** 6)
    assert "error" in mcp_server.check_headline("You won't believe this")  # no trained model in the tests
