"""The recommender's user encoder written again with plain numpy, the same maths the web page runs in JavaScript.

Why: the online demo is a static page (free hosting, no server), so the visitor's browser works out their taste
itself. The article vectors are worked out once on the laptop; only this small part (about 330,000 numbers) has to
run in the browser. Writing it in numpy first lets us check it gives the same answer as PyTorch before porting it.

Steps (one person, n clicks, each click a 256-number article vector):
1. put a learned "start" vector in front of the clicks
2. self-attention, 8 heads: every click looks at every other click
3. add the input back and normalise (LayerNorm)
4. attention pooling: score each position, softmax, weighted average -> the user's 256-number taste vector
Score for an article = taste vector . article vector.
"""
import json

import numpy as np

HEADS = 8
# names in the PyTorch model -> names in the exported file
WEIGHTS = {"start": "start", "attention.in_proj_weight": "in_w", "attention.in_proj_bias": "in_b",
           "attention.out_proj.weight": "out_w", "attention.out_proj.bias": "out_b", "norm.weight": "ln_w",
           "norm.bias": "ln_b", "pool.score.0.weight": "pool1_w", "pool.score.0.bias": "pool1_b",
           "pool.score.2.weight": "pool2_w", "pool.score.2.bias": "pool2_b"}


def from_state(state):
    """Pull the user-encoder weights out of a PyTorch state dict, as float32 numpy arrays."""
    out = {}
    for torch_name, name in WEIGHTS.items():
        w = state[torch_name].detach().float().cpu().numpy()
        out[name] = (w.reshape(-1) if name == "start" else w).astype(np.float32)
    return out


def save(weights, bin_path, manifest_path):
    """One binary file of float32 numbers plus a small JSON map of where each weight starts and its shape."""
    manifest, offset, parts = {"heads": HEADS, "dtype": "float32", "tensors": {}}, 0, []
    for name, w in weights.items():
        manifest["tensors"][name] = {"offset": offset, "shape": list(w.shape)}
        parts.append(np.ascontiguousarray(w, dtype="<f4").reshape(-1))
        offset += w.size
    np.concatenate(parts).tofile(bin_path)
    manifest["numbers"] = offset
    manifest_path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")


def load(bin_path, manifest_path):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    flat = np.fromfile(bin_path, dtype="<f4")
    return {n: flat[t["offset"]:t["offset"] + int(np.prod(t["shape"]))].reshape(t["shape"])
            for n, t in manifest["tensors"].items()}


def _softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def user_vector(w, clicks):
    """clicks: [n, 256] vectors of the articles this person clicked, oldest first (n can be 0)."""
    d = w["start"].shape[0]
    x = np.concatenate([w["start"][None, :], np.asarray(clicks, dtype=np.float32).reshape(-1, d)])
    qkv = x @ w["in_w"].T + w["in_b"]
    q, k, v = qkv[:, :d], qkv[:, d:2 * d], qkv[:, 2 * d:]
    hd = d // HEADS
    heads = []
    for h in range(HEADS):
        s = slice(h * hd, (h + 1) * hd)
        att = _softmax(q[:, s] @ k[:, s].T / np.sqrt(hd))
        heads.append(att @ v[:, s])
    attended = np.concatenate(heads, axis=1) @ w["out_w"].T + w["out_b"]
    y = x + attended
    mean, var = y.mean(-1, keepdims=True), y.var(-1, keepdims=True)
    y = (y - mean) / np.sqrt(var + 1e-5) * w["ln_w"] + w["ln_b"]
    scores = (np.tanh(y @ w["pool1_w"].T + w["pool1_b"]) @ w["pool2_w"].T + w["pool2_b"])[:, 0]
    return _softmax(scores) @ y
