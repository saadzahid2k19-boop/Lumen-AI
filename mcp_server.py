"""Lumen AI as an MCP server: lets an AI assistant (Claude Desktop, or any app that speaks the Model Context
Protocol) use Lumen's tools: get a personal news feed, check a headline for clickbait, rewrite it plainly, and
search the stories. It uses the same code as the web API (lumen/service.py).

Run:  python mcp_server.py   (talks over standard input/output, which is how desktop AI apps start MCP servers).
To add it to Claude Desktop, see "MCP server" in the README.
"""
from lumen.service import Lumen, Unavailable
from lumen import gemini

try:
    from mcp.server.mcpserver import MCPServer  # mcp 2.x
except ImportError:  # mcp 1.x called it FastMCP
    from mcp.server.fastmcp import FastMCP as MCPServer

server = MCPServer("Lumen AI", instructions=(
    "Lumen AI is a news reader built like Artifact. Stories are numbered; get_feed recommends stories from the "
    "numbers of stories someone clicked. check_headline scores clickbait (0 to 1); rewrite_headline writes a "
    "plain headline from the article. Clickbait scores are a model's estimate, not a fact about the story."))
_lumen = None


def lumen():
    global _lumen
    if _lumen is None:
        _lumen = Lumen()
    return _lumen


def _safe(function, *args):
    try:
        return function(*args)
    except (ValueError, Unavailable, gemini.GeminiError) as problem:
        return {"error": str(problem)}


@server.tool()
def get_feed(clicked_story_numbers: list[int], explore: float = 0.2, size: int = 10) -> dict:
    """A personal news feed. clicked_story_numbers: stories the reader clicked, oldest first (can be empty).
    explore: share of the feed (0 to 0.5) kept for topics they don't usually read. Each story says whether it was
    explored and which clicked story it is most like ("because")."""
    return _safe(lumen().feed, clicked_story_numbers, explore, max(1, min(size, 50)))


@server.tool()
def check_headline(headline: str) -> dict:
    """How clickbait a headline is, from 0 (plain) to 1 (heavy clickbait), with a verdict at 0.5."""
    return _safe(lumen().clickbait, headline)


@server.tool()
def rewrite_headline(headline: str, article_text: str = "") -> dict:
    """Rewrite a headline as a plain, informative one using only facts from the article text (Gemini)."""
    return _safe(lumen().rewrite, headline, article_text)


@server.tool()
def search_articles(query: str, limit: int = 10) -> dict:
    """Find stories by words. Returns story numbers, headlines, topics and clickbait scores."""
    return _safe(lumen().search, query, max(1, min(limit, 50)))


@server.tool()
def get_article(story_number: int) -> dict:
    """One story: the post, the article title, the start of the article, topic, clickbait score and rewrite."""
    return _safe(lumen().article, story_number)


if __name__ == "__main__":
    server.run()
