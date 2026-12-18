"""Векторизация текста на этом компьютере. Модель загружает только prepare.py."""
from functools import lru_cache
from pathlib import Path

MODEL = Path(__file__).resolve().parent / "model" / "e5"
COLLECTION = "history_e5_small_v1"
MARKER = MODEL.parents[1] / "storage" / "e5.ready"


@lru_cache(maxsize=1)
def model():
    import torch
    from transformers import AutoModel, AutoTokenizer

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    net = AutoModel.from_pretrained(MODEL, local_files_only=True).eval().to(device)
    return tokenizer, net, device


def encode(texts, *, query=False):
    """E5 различает вопрос и документ по префиксу, в том числе на русском."""
    import torch

    tokenizer, net, device = model()
    prefix = "query: " if query else "passage: "
    inputs = tokenizer(
        [prefix + text for text in texts],
        padding=True, truncation=True, max_length=512, return_tensors="pt"
    ).to(device)
    with torch.inference_mode():
        hidden = net(**inputs).last_hidden_state
        # Усредняем только токены исходного текста, без заполнителей.
        mask = inputs["attention_mask"].unsqueeze(-1)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
        return torch.nn.functional.normalize(pooled, dim=1).cpu().tolist()

