import re

from kb.textutil import tokens, units

# Сколько токенов оставить под «passage: » и специальные токены e5-small (лимит 512).
BUDGET = 496
OVERLAP_TOKENS = 96

PART = re.compile(r"(?m)^(\d+(?:\.\d+)?)\. ")

# Внешние акты корпуса. Внутренние отсылки 353-ФЗ не разворачиваются: своя статья и так в индексе.
LAW_MARK = (
    ("gk/", "Гражданск"),
    ("zhk/", "Жилищн"),
    ("tk/", "Трудов"),
    ("229-fz/", "229-ФЗ"),
    ("161-fz/", "161-ФЗ"),
    ("102-fz/", "102-ФЗ"),
    ("1032-1/", "1032-1"),
)

# Строка для поиска. В норму не подменяется: определение остаётся дословным.
ALIASES = {
    "353-fz/art-3": "Поисковый синоним: потребительский кредит здесь же называется потребкредит.",
    "353-fz/art-6.1": "Поисковый синоним: льготный период по такому договору называют ипотечными каникулами.",
    "353-fz/art-6.1-1": "Поисковый синоним: льготный период по такому договору называют ипотечными каникулами.",
}


class Budget:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def count(self, text):
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def encoded_passage(self, text):
        return self.count("passage: " + text)

    def windows(self, text, room):
        encoded = self.tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        offsets = encoded["offset_mapping"]
        if hasattr(offsets, "tolist"):
            offsets = offsets.tolist()
        if offsets and isinstance(offsets[0], list) and offsets and isinstance(offsets[0][0], list):
            offsets = offsets[0]
        if not offsets or len(offsets) <= room:
            return [text.strip()]
        pieces = []
        start = 0
        total = len(offsets)
        while start < total:
            end = min(total, start + room)
            piece = text[offsets[start][0]:offsets[end - 1][1]].strip()
            if piece:
                pieces.append(piece)
            if end == total:
                break
            start = max(start + 1, end - OVERLAP_TOKENS)
        return pieces


def chunk_body(body, budget, room):
    if budget.count(body) <= room:
        return [body]
    blocks = units(body)
    if not blocks:
        return budget.windows(body, room)
    pieces = []
    index = 0
    while index < len(blocks):
        block = blocks[index]
        if budget.count(block) > room:
            pieces.extend(budget.windows(block, room))
            index += 1
            continue
        taken = 0
        end = index
        while end < len(blocks):
            weight = budget.count(blocks[end])
            if weight > room or taken + weight > room:
                break
            taken += weight
            end += 1
        if end == index:
            end = index + 1
        pieces.append("\n".join(blocks[index:end]))
        if end >= len(blocks):
            break
        index = max(index + 1, end - 1)
    return pieces


def parts_of(text):
    marks = list(PART.finditer(text))
    if not marks:
        return [(None, text.strip())]
    found = []
    for index, mark in enumerate(marks):
        end = marks[index + 1].start() if index + 1 < len(marks) else len(text)
        found.append((mark.group(1), text[mark.start():end].strip()))
    return found


def header(document, part):
    article = document["id"].split("art-", 1)[1]
    part_bit = f", часть {part}" if part else ""
    title = document["title"]
    if len(title) > 180:
        title = title[:180].rsplit(" ", 1)[0]
    return f"{document['id']}{part_bit}. {title}"


def law_mark(doc_id):
    for prefix, mark in LAW_MARK:
        if doc_id.startswith(prefix):
            return mark
    return None


def cited_ids(text, parent, documents):
    found = []
    for document in documents:
        doc_id = document["id"]
        if doc_id == parent or doc_id.startswith("353-fz/"):
            continue
        mark = law_mark(doc_id)
        article = doc_id.split("art-", 1)[1]
        if mark == "1032-1":
            if "1032-1" in text:
                found.append(doc_id)
            continue
        if mark is None:
            continue
        number = re.escape(article)
        pattern = (
            rf"(?<!\d){number}\b.{{0,180}}{re.escape(mark)}"
            rf"|{re.escape(mark)}.{{0,80}}(?<!\d){number}\b"
        )
        if re.search(pattern, text, re.I | re.S):
            found.append(doc_id)
    return found


def focus(source, target, budget, room):
    if room < 40:
        return ""
    if budget.count(target) <= room:
        return target
    blocks = units(target)
    if not blocks:
        return budget.windows(target, room)[0]
    shared = set(tokens(source))
    center = max(
        range(len(blocks)),
        key=lambda index: (len(set(tokens(blocks[index])) & shared), -index),
    )
    if budget.count(blocks[center]) > room:
        return budget.windows(blocks[center], room)[0]
    left = right = center
    used = budget.count(blocks[center])
    growing = True
    while growing:
        growing = False
        if left > 0 and used + budget.count(blocks[left - 1]) <= room:
            left -= 1
            used += budget.count(blocks[left])
            growing = True
        if right + 1 < len(blocks) and used + budget.count(blocks[right + 1]) <= room:
            right += 1
            used += budget.count(blocks[right])
            growing = True
    return "\n".join(blocks[left:right + 1])


def articles(documents):
    return [
        {
            "id": document["id"],
            "doc": document["id"],
            "title": document["title"],
            "text": document["text"],
            "cites": [],
        }
        for document in documents
    ]


def build(documents, budget, alias, cite):
    by_id = {document["id"]: document for document in documents}
    passages = []
    for document in documents:
        note = ALIASES.get(document["id"], "") if alias else ""
        for part, body in parts_of(document["text"]):
            head = header(document, part)
            room = BUDGET - budget.count(head) - 2
            if room < 80:
                head = f"{document['id']}" + (f", часть {part}" if part else "")
                room = BUDGET - budget.count(head) - 2
            prefix = f"{note}\n" if note else ""
            piece_room = room - (budget.count(prefix) if prefix else 0)
            for number, piece in enumerate(chunk_body(body, budget, max(piece_room, 80)), 1):
                text = f"{head}\n{prefix}{piece}".strip()
                guard = 0
                while budget.encoded_passage(text) > 512 and guard < 8:
                    piece = budget.windows(piece, max(40, budget.count(piece) - 48))[0]
                    text = f"{head}\n{prefix}{piece}".strip()
                    guard += 1
                attached = []
                if cite:
                    for doc_id in cited_ids(piece, document["id"], documents):
                        left = 512 - budget.encoded_passage(text) - 8
                        excerpt = focus(piece, by_id[doc_id]["text"], budget, left)
                        if not excerpt:
                            continue
                        addition = f"\n\nСправка по отсылке, документ {doc_id}:\n{excerpt}"
                        if budget.encoded_passage(text + addition) <= 512:
                            text += addition
                            attached.append(doc_id)
                passages.append({
                    "id": f"{document['id']}#{part or 0}-{number}",
                    "doc": document["id"],
                    "title": document["title"],
                    "text": text,
                    "cites": attached,
                })
    return passages
