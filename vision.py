"""CLIP работает локально. Изображения в Yandex AI не передаются."""

import os
from functools import lru_cache

import numpy as np
from PIL import Image, ImageOps

from core import BUILDINGS, DATA, ROOT, STYLES, collection

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def photo(file):
    with Image.open(file) as im:
        if im.width * im.height > 25000000:
            raise ValueError("Слишком большое разрешение. Допустимо до 25 Мп.")
        return ImageOps.exif_transpose(im).convert("RGB")


@lru_cache(maxsize=1)
def model():
    import torch
    from transformers import CLIPModel, CLIPProcessor

    path = ROOT / "model" / "0_CLIPModel"
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    net = CLIPModel.from_pretrained(path, local_files_only=True).eval().to(device)
    processor = CLIPProcessor.from_pretrained(path, local_files_only=True)
    return net, processor, device


def encode(items):
    import torch

    net, processor, device = model()
    with torch.inference_mode():
        if isinstance(items[0], str):
            inputs = processor(text=items, return_tensors="pt", padding=True).to(device)
            out = net.get_text_features(**inputs)
        else:
            inputs = processor(images=items, return_tensors="pt").to(device)
            out = net.get_image_features(**inputs)
        vectors = getattr(out, "pooler_output", out)
        return torch.nn.functional.normalize(vectors, dim=-1).cpu().numpy()


@lru_cache(maxsize=1)
def prompts():
    return encode(["a photo of " + s["prompt"] for s in STYLES.values()])


def index_images():
    # Последнее фото каждого объекта отложено для независимой проверки.
    db = collection("facades")
    paths = [(key, p["path"]) for key, b in BUILDINGS.items() for p in b["photos"][:-1]]
    for i in range(0, len(paths), 16):
        batch = paths[i : i + 16]
        vectors = encode([photo(DATA / p) for _, p in batch])
        db.upsert(
            ids=[p for _, p in batch],
            embeddings=vectors.tolist(),
            metadatas=[{"key": k} for k, _ in batch],
        )
        print(f"CLIP {i + len(batch)}/{len(paths)}", flush=True)
    obsolete = set(db.get(include=[])["ids"]) - {p for _, p in paths}
    if obsolete:
        db.delete(ids=list(obsolete))


def recognize(vector):
    db = collection("facades")
    if not db.count():
        raise ValueError("Сначала выполните python prepare.py")
    rows = db.query(query_embeddings=[vector.tolist()], n_results=min(30, db.count()))
    matches = []
    seen = set()
    for path, meta, distance in zip(
        rows["ids"][0], rows["metadatas"][0], rows["distances"][0]
    ):
        k = meta["key"]
        if k not in seen:
            matches.append(dict(key=k, path=path, score=round(1 - float(distance), 4)))
            seen.add(k)
        if len(matches) == 3:
            break
    style = list(STYLES.values())[int(np.argmax(prompts() @ vector))]["name"]
    return matches, style


def confident(matches):
    # Если бот не уверен, пользователь сам выбирает здание.
    return (
        len(matches) > 1
        and matches[0]["score"] >= 0.76
        and matches[0]["score"] - matches[1]["score"] >= 0.035
    )
