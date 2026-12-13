"""Turning every headline into a list of 384 numbers with a small pretrained language model (bge-small, the same
model Zen AI searches with). Headlines about similar things get similar numbers. Done once on the GPU and saved."""
import numpy as np
import torch

from lumen.config import DATA

TEXT_MODEL = "BAAI/bge-small-en-v1.5"
CACHE = DATA / "cache"


def local_copy(name):
    """The model's folder on this laptop if it was downloaded before, else its Hugging Face name. Loading from the
    folder means no questions to Hugging Face's website at all (it sometimes refuses with "429 Too Many Requests")."""
    try:
        from huggingface_hub import snapshot_download
        return snapshot_download(name, local_files_only=True)
    except Exception:
        return name


def load_text_model(device):
    from transformers import AutoModel, AutoTokenizer
    where = local_copy(TEXT_MODEL)
    tokenizer = AutoTokenizer.from_pretrained(where)
    model = AutoModel.from_pretrained(where).to(device)
    return tokenizer, model


@torch.no_grad()
def embed_titles(texts, device, batch=512):
    path = CACHE / f"titles_{TEXT_MODEL.split('/')[-1]}_{len(texts)}.npy"
    if path.exists():
        return np.load(path)
    tokenizer, model = load_text_model(device)
    model.eval()
    out = []
    for i in range(0, len(texts), batch):
        tokens = tokenizer(texts[i:i + batch], padding=True, truncation=True, max_length=48, return_tensors="pt").to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            cls = model(**tokens).last_hidden_state[:, 0]  # bge uses the first token as the summary
        out.append(torch.nn.functional.normalize(cls.float(), dim=-1).cpu().numpy())
    vectors = np.concatenate(out).astype(np.float32)
    vectors = np.concatenate([np.zeros((1, vectors.shape[1]), dtype=np.float32), vectors])  # row 0 = "no article"
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(path, vectors)
    return vectors
