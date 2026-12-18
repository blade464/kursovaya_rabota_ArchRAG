"""Загрузка моделей и локальная индексация текстов и изображений."""
import argparse
import hashlib

import requests

import embeddings
from core import ROOT, DOCS, collection

E5 = "intfloat/multilingual-e5-small/resolve/614241f622f53c4eeff9890bdc4f31cfecc418b3"
CLIP = "sentence-transformers/clip-ViT-B-32/resolve/main/0_CLIPModel"


def download(repo, folder, files, sha):
    folder.mkdir(exist_ok=True, parents=True)
    for name in (*files, "model.safetensors"):
        file = folder / name
        target = file if file.exists() else file.with_suffix(".tmp")
        if not file.exists():
            url = f"https://huggingface.co/{repo}/{name}"
            with requests.get(url, stream=True, timeout=90) as r, target.open("wb") as out:
                r.raise_for_status()
                for chunk in r.iter_content(1024 * 256):
                    out.write(chunk)
        if name.endswith("safetensors"):
            with target.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                    raise ValueError(f"Контрольная сумма файла {target} не совпала")
        if target != file:
            target.replace(file)


def index_text():
    download(
        E5, embeddings.MODEL,
        ("config.json", "tokenizer_config.json", "special_tokens_map.json", "tokenizer.json"),
        "1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477",
    )
    embeddings.MARKER.unlink(missing_ok=True)
    db = collection(embeddings.COLLECTION)
    old = db.get(include=["documents"])
    known = dict(zip(old["ids"], old["documents"]))
    changed = [key for key, text in DOCS.items() if known.get(key) != text]
    # Пересчитываем только новые и изменённые фрагменты.
    for i in range(0, len(changed), 16):
        keys = changed[i:i+16]
        docs = [DOCS[k] for k in keys]
        db.upsert(ids=keys, documents=docs, embeddings=embeddings.encode(docs))
        print(f"E5 {i+len(keys)}/{len(changed)}", flush=True)
    extra = list(known.keys() - DOCS.keys())
    if extra:
        db.delete(ids=extra)
    if db.count() != len(DOCS):
        raise RuntimeError("Индекс текстов неполный")
    embeddings.MARKER.touch()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", action="store_true", help="Обновить только локальный индекс E5")
    if not parser.parse_args().text:
        from vision import index_images

        download(
            CLIP, ROOT / "model" / "0_CLIPModel",
            ("config.json", "merges.txt", "preprocessor_config.json",
             "special_tokens_map.json", "tokenizer_config.json", "vocab.json"),
            "99d28a652e6ec46629ab7047a0ac82c69b1fe11e0ce672c43af65d3a9a3fc05d",
        )
        index_images()
    index_text()
