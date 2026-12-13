"""The recommender, written in PyTorch. Its shape follows NRMS (Microsoft's news recommender for MIND) and what
Artifact described: a transformer reads the user's history and works out what they're into.

News encoder   each headline's 384 numbers (from bge-small) plus its topic -> a 256-number article vector
User encoder   self-attention over the user's last 50 clicks (each click looks at the others, so the model can
               see "this person reads Premier League and transfer news"), then attention pooling picks the
               clicks that matter most -> one 256-number user vector
Score          user vector . article vector: higher = more likely to be clicked
"""
import torch
from torch import nn


class AttentionPool(nn.Module):
    """Learns which items in a list matter most, and averages them with those weights."""

    def __init__(self, dim, hidden=128):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(dim, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, x, mask):  # x: [batch, items, dim]; mask: True where an item is padding
        weights = self.score(x).squeeze(-1).masked_fill(mask, float("-inf"))
        return (torch.softmax(weights, dim=-1).unsqueeze(-1) * x).sum(1)


class Recommender(nn.Module):
    def __init__(self, title_vectors, news_category, categories, dim=256, heads=8, dropout=0.2):
        super().__init__()
        self.register_buffer("titles", torch.as_tensor(title_vectors))         # frozen headline numbers
        self.register_buffer("news_category", torch.as_tensor(news_category))
        self.category = nn.Embedding(categories + 1, 32, padding_idx=0)
        self.news = nn.Sequential(nn.Linear(title_vectors.shape[1] + 32, dim), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(dim, dim))
        self.start = nn.Parameter(torch.zeros(1, 1, dim))  # always present, so an empty history still works
        self.attention = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.pool = AttentionPool(dim)

    def title_vectors(self, ids):
        return self.titles[ids]

    def encode_news(self, ids):
        return self.news(torch.cat([self.title_vectors(ids), self.category(self.news_category[ids])], dim=-1))

    def encode_user(self, history):  # history: [batch, 50] article numbers, 0 = none
        return self.user_from_vectors(self.encode_news(history), history == 0)

    def user_from_vectors(self, clicks, empty):
        """The user encoder on its own: clicks [batch, n, 256] article vectors, empty [batch, n] True = no click.
        Split out so it can be copied into the web page and run in the visitor's browser."""
        x = torch.cat([self.start.expand(len(clicks), -1, -1), clicks], dim=1)
        mask = torch.cat([torch.zeros_like(empty[:, :1]), empty], dim=1)  # the start token is never hidden
        attended, _ = self.attention(x, x, x, key_padding_mask=mask)
        return self.pool(self.norm(x + attended), mask)

    def forward(self, history, candidates):  # candidates: [batch, k]
        user = self.encode_user(history)
        return (self.encode_news(candidates) * user.unsqueeze(1)).sum(-1)


class FineTunedRecommender(Recommender):
    """The same recommender, but the headline model itself (bge-small) keeps learning during training
    ("fine-tuning"), so it learns what matters for clicks, not just what a headline means. Only its top layers
    learn (the rest stay frozen), which keeps it fast enough for the laptop GPU."""

    def __init__(self, text_model, token_ids, token_mask, news_category, categories, train_layers=4, **kwargs):
        dim = text_model.config.hidden_size
        super().__init__(torch.zeros(1, dim), news_category, categories, **kwargs)
        self.text = text_model
        self.register_buffer("token_ids", token_ids)
        self.register_buffer("token_mask", token_mask)
        total = text_model.config.num_hidden_layers
        learning = [f"encoder.layer.{i}." for i in range(total - train_layers, total)]
        for name, p in self.text.named_parameters():
            p.requires_grad = any(part in name for part in learning)
        self.cache = None  # filled with every headline's vector when testing, so it isn't recomputed per user

    def text_vectors(self, ids):
        mask = self.token_mask[ids]
        length = int(mask.sum(1).max())
        out = self.text(input_ids=self.token_ids[ids][:, :length], attention_mask=mask[:, :length])
        return torch.nn.functional.normalize(out.last_hidden_state[:, 0], dim=-1)

    def title_vectors(self, ids):
        if self.cache is not None:
            return self.cache[ids]
        unique, where = torch.unique(ids.reshape(-1), return_inverse=True)  # each headline encoded once per batch
        return self.text_vectors(unique)[where].reshape(*ids.shape, -1)

    @torch.no_grad()
    def fill_cache(self, batch=1024):
        self.cache = None
        ids = torch.arange(len(self.token_ids), device=self.token_ids.device)
        self.cache = torch.cat([self.text_vectors(ids[i:i + batch]).float() for i in range(0, len(ids), batch)])
