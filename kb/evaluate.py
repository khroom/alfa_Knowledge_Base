import numpy as np

from kb.textutil import bm25, tokens

RRF_K = 60
_VECTORS = {}
METHODS = ("e5", "bm25", "rrf60")
SPLITS = ("all", "single", "two")


def embed(model, lines):
    fresh = [line for line in dict.fromkeys(lines) if line not in _VECTORS]
    if fresh:
        vectors = model.encode(fresh, normalize_embeddings=True, show_progress_bar=False, batch_size=32)
        for line, vector in zip(fresh, vectors):
            _VECTORS[line] = vector
    return np.vstack([_VECTORS[line] for line in lines])


def doc_rank(scores, passages):
    best, first = {}, {}
    for index, passage in enumerate(passages):
        doc_id, value = passage["doc"], float(scores[index])
        if doc_id not in best or value > best[doc_id]:
            best[doc_id] = value
            first.setdefault(doc_id, index)
    return sorted(best, key=lambda doc_id: (-best[doc_id], first[doc_id]))


def rrf(left, right, k=RRF_K):
    score, seen = {}, {}
    for order in (left, right):
        for place, item in enumerate(order, 1):
            score[item] = score.get(item, 0.0) + 1.0 / (k + place)
            seen.setdefault(item, len(seen))
    return sorted(score, key=lambda item: (-score[item], seen[item]))


def _ranks(order, question):
    ranks = []
    for evidence in question["evidence"]:
        found = next((place for place, doc_id in enumerate(order, 1) if doc_id == evidence["doc"]), None)
        ranks.append(found or 10**9)
    return ranks


def _pack(ranks):
    worst = max(ranks)
    return {
        "r3": sum(rank <= 3 for rank in ranks) / len(ranks),
        "r5": sum(rank <= 5 for rank in ranks) / len(ranks),
        "mrr": 1 / min(ranks),
        "complete5": float(worst <= 5),
    }


def _mean(rows, field):
    return round(sum(row[field] for row in rows) / len(rows), 4)


def _summarize(rows):
    summary = {}
    for split in SPLITS:
        chosen = rows if split == "all" else [row for row in rows if row["kind"] == split]
        summary[split] = {"n": len(chosen), **{field: _mean(chosen, field) for field in ("r3", "r5", "mrr", "complete5")}}
    return summary


def measure(passages, questions, model):
    dense = embed(model, [f"passage: {passage['text']}" for passage in passages])
    queries = embed(model, [f"query: {question['question']}" for question in questions])
    matrix = queries @ dense.T
    lexical_index = bm25([tokens(passage["text"]) for passage in passages])
    buckets = {method: [] for method in METHODS}
    misses = []

    for index, question in enumerate(questions):
        lexical = lexical_index(tokens(question["question"]))
        orders = {
            "e5": doc_rank(matrix[index], passages),
            "bm25": doc_rank(lexical, passages),
        }
        orders["rrf60"] = rrf(orders["e5"], orders["bm25"])
        meta = {"id": question["id"], "kind": question["kind"]}
        for method, order in orders.items():
            buckets[method].append({**meta, **_pack(_ranks(order, question))})
        if buckets["e5"][-1]["complete5"] < 1:
            misses.append({
                "id": question["id"],
                "kind": question["kind"],
                "gold": [item["doc"] for item in question["evidence"]],
                "top5": orders["e5"][:5],
            })

    return {
        "n_passages": len(passages),
        "metrics": {method: {"doc": _summarize(rows)} for method, rows in buckets.items()},
        "misses": misses,
    }
