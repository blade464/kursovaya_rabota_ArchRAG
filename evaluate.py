"""Воспроизводимые эксперименты. Запуск без флагов не требует сети."""

import argparse
import csv
import json
from time import perf_counter

from core import BUILDINGS, DATA, ROOT, READY, generate, search, collection
from vision import photo, encode, recognize, confident, prompts

REPORT = ROOT / "reports"
REPORT.mkdir(exist_ok=True)
QUESTIONS = [
    ("01", "Кто был архитектором Исаакиевского собора?"),
    ("09", "В какие годы строили Эйфелеву башню?"),
    ("03", "Какой стиль у Зимнего дворца?"),
    ("16", "Когда был построен Колизей?"),
    ("35", "Кто работал над Саграда Фамилия?"),
    ("38", "Кто спроектировал музей Гуггенхайма в Бильбао?"),
    ("39", "В каком городе находится Тадж-Махал?"),
    ("31", "Сколько времени строили Кёльнский собор?"),
    ("43", "Кто проектировал Сиднейский оперный театр?"),
    ("36", "Кто перестраивал Дом Бальо?"),
]


def compare():
    if not READY:
        raise SystemExit("Заполните .env")
    with (REPORT / "comparison.csv").open("w", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["Вопрос", "Режим", "Ответ", "Секунды", "Фрагменты", "Правильность 0/1"]
        )
        for _, q in QUESTIONS:
            for rag in (False, True):
                start = perf_counter()
                hits = search(q)[0] if rag else None
                response = generate(q, hits)
                writer.writerow(
                    [
                        q,
                        "RAG" if rag else "Без базы",
                        response,
                        round(perf_counter() - start, 2),
                        hits,
                        "",
                    ]
                )
                file.flush()


def local():
    prompts()
    ids = set(collection("facades").get(include=[])["ids"])
    rows = []
    for k, b in BUILDINGS.items():
        path = b["photos"][-1]["path"]
        assert path not in ids
        start = perf_counter()
        matches, style = recognize(encode([photo(DATA / path)])[0])
        elapsed = round(perf_counter() - start, 3)
        keys = [m["key"] for m in matches]
        rows.append(
            dict(
                file=path,
                actual=b["name"],
                prediction=BUILDINGS[keys[0]]["name"],
                score=matches[0]["score"],
                top1=int(k == keys[0]),
                top3=int(k in keys),
                accepted=int(confident(matches)),
                category=b["style"],
                predicted_category=style,
                style_ok=int(style == b["style"]),
                seconds=elapsed,
            )
        )
    with (REPORT / "photos.csv").open("w", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        k: sum(r[k] for r in rows) for k in ("top1", "top3", "style_ok", "accepted")
    }
    summary.update(
        test=len(rows),
        index=len(ids),
        accepted_correct=sum(r["accepted"] * r["top1"] for r in rows),
        mean_seconds=round(sum(r["seconds"] for r in rows) / len(rows), 3),
        text_ok=sum(search(q)[0][0].split(":")[0] == k for k, q in QUESTIONS),
        text_total=len(QUESTIONS),
    )
    (REPORT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--yandex", action="store_true", help="20 платных запросов генерации"
    )
    compare() if parser.parse_args().yandex else local()
