"""Сравнение исходного корпуса и подготовленного одной и той же моделью.

Команда: python pipeline.py
Исходный data/corpus.jsonl не перезаписывается.
Повторно скачать Викитеку: python pipeline.py --fetch
"""

import argparse
import json
from pathlib import Path

from sentence_transformers import SentenceTransformer

from kb.corpus import SHA256, fetch, load_documents, load_questions, root_of
from kb.evaluate import SPLITS, measure
from kb.transform import Budget, articles, build

ROOT = root_of(Path(__file__))


def line(name, split, result):
    e5 = result["metrics"]["e5"]["doc"][split]
    lexical = result["metrics"]["bm25"]["doc"][split]
    fused = result["metrics"]["rrf60"]["doc"][split]
    return (
        f"| {name} | {split} | {e5['n']} | {e5['r3']:.4f} | {e5['r5']:.4f} | {e5['mrr']:.4f} "
        f"| {lexical['r5']:.4f} | {fused['r5']:.4f} | {e5['complete5']:.4f} |"
    )


def misses(rows):
    if not rows:
        return "нет"
    blocks = []
    for row in rows:
        absent = [doc_id for doc_id in row["gold"] if doc_id not in row["top5"]]
        blocks.append(f"- {row['id']} ({row['kind']}): {', '.join(absent)}. Топ-5: {', '.join(row['top5'])}")
    return "\n".join(blocks)


def write_report(path, baseline, prepared, passages):
    cited = sum(1 for passage in passages if passage["cites"])
    rows = "\n".join(
        line(name, split, result)
        for name, result in (("исходный", baseline), ("подготовленный", prepared))
        for split in SPLITS
    )
    text = f"""# Baseline и подготовленный корпус

Одна модель на обоих корпусах: multilingual-e5-small, BM25 по исходным словам, RRF с k=60. Меняется только корпус. Исходные статьи остаются в data/corpus.jsonl, куски пишутся в data/transformed.jsonl ({len(passages)} кусков, со справкой: {cited}).

Балл статьи — максимум балла её кусков. «Все в топ-5» — доля вопросов, где в топ-5 есть все нужные статьи.

| Корпус | Срез | n | e5 R@3 | e5 R@5 | e5 MRR | BM25 R@5 | RRF R@5 | e5 все в топ-5 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
{rows}

## Промахи e5

Исходный корпус:

{misses(baseline["misses"])}

Подготовленный корпус:

{misses(prepared["misses"])}
"""
    path.write_text(text, encoding="utf-8")
    return text


def main():
    parser = argparse.ArgumentParser(description="Сравнить исходный корпус и подготовленный")
    parser.add_argument("--fetch", action="store_true", help="скачать Викитеку и сверить хеш")
    args = parser.parse_args()
    if args.fetch:
        fetch(ROOT)

    documents = load_documents(ROOT)
    questions = load_questions(ROOT)
    model = SentenceTransformer("intfloat/multilingual-e5-small")
    budget = Budget(model.tokenizer)
    original = articles(documents)
    prepared_passages = build(documents, budget, alias=True, cite=True)
    print(f"документов: {len(documents)}, вопросов: {len(questions)}, хеш {SHA256[:12]}")
    print(f"исходный: {len(original)} статей, подготовленный: {len(prepared_passages)} кусков")

    baseline = measure(original, questions, model)
    prepared = measure(prepared_passages, questions, model)

    data = ROOT / "data"
    payload = "\n".join(json.dumps(row, ensure_ascii=False) for row in prepared_passages) + "\n"
    (data / "transformed.jsonl").write_text(payload, encoding="utf-8")
    report = write_report(data / "report.md", baseline, prepared, prepared_passages)
    print(report)
    (data / "metrics.json").write_text(
        json.dumps({"baseline": baseline["metrics"], "prepared": prepared["metrics"]}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
