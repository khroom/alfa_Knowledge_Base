import math
import re
from collections import Counter

TOKEN = re.compile(r"[0-9]+(?:[.,][0-9]+)?|[a-zа-яё]+", re.IGNORECASE)
SENT = re.compile(r"(?<=[.!?])\s+(?=[А-ЯA-Z«])")


def tokens(text):
    return [token.lower().replace("ё", "е") for token in TOKEN.findall(text)]


def bm25(corpus, k1=1.5, b=0.75):
    count = len(corpus)
    lengths = [len(doc) for doc in corpus]
    average = sum(lengths) / count
    frequencies = [Counter(doc) for doc in corpus]
    df = Counter(term for counted in frequencies for term in counted)
    idf = {
        term: math.log(1 + (count - freq + 0.5) / (freq + 0.5))
        for term, freq in df.items()
    }

    def score(query):
        weights = Counter(query)
        scored = []
        for counted, length in zip(frequencies, lengths):
            scale = k1 * (1 - b + b * length / average)
            total = 0.0
            for term, times in weights.items():
                frequency = counted.get(term, 0)
                if frequency:
                    total += idf[term] * frequency * (k1 + 1) / (frequency + scale) * times
            scored.append(total)
        return scored

    return score


def units(text):
    blocks = []
    for block in re.split(r"\n+", text):
        block = block.strip()
        if not block:
            continue
        blocks.extend(part.strip() for part in SENT.split(block) if part.strip())
    return blocks
