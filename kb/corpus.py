import hashlib
import json
import re
from html.parser import HTMLParser
from pathlib import Path
from urllib.request import Request, urlopen

# Хеш data/corpus.jsonl, на котором собраны вопросы. Другой текст — другой экзамен.
SHA256 = "b642695e392380630c9851b9205e286ed48a60863357cc4b6029ee5ecd7d2ff0"

HEADING = re.compile(r"Статья\s+(\d+(?:\.\d+)?(?:-\d+)?)\.\s+[^\n]*\[править\]")
BLOCK = {"p", "div", "li", "tr", "td", "th", "br", "h1", "h2", "h3", "h4", "h5", "h6"}


class Text(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts, self.skip = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style"}:
            self.skip += 1
        if tag in BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in {"script", "style"} and self.skip:
            self.skip -= 1

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def root_of(start):
    start = Path(start).resolve()
    for candidate in (start, *start.parents):
        if (candidate / "data" / "corpus.jsonl").is_file():
            return candidate
    raise SystemExit("data/corpus.jsonl не найден")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_documents(root):
    path = Path(root) / "data" / "corpus.jsonl"
    actual = digest(path)
    if actual != SHA256:
        raise SystemExit(
            "контрольная сумма corpus.jsonl не совпала\n"
            f"ожидалась {SHA256}\n"
            f"получена   {actual}"
        )
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def load_questions(root):
    path = Path(root) / "data" / "questions.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _page(oldid):
    url = f"https://ru.wikisource.org/w/api.php?action=parse&prop=text&format=json&oldid={oldid}"
    request = Request(url, headers={"User-Agent": "alfa-kb-corpus/1.0"})
    with urlopen(request, timeout=120) as response:
        html = json.load(response)["parse"]["text"]["*"]
    parser = Text()
    parser.feed(html)
    text = "".join(parser.parts)
    marks = list(HEADING.finditer(text))
    found = {}
    for index, mark in enumerate(marks):
        end = marks[index + 1].start() if index + 1 < len(marks) else len(text)
        body = text[mark.start():end].replace("[править]", "")
        found[mark.group(1)] = re.sub(r"\n{3,}", "\n\n", body).strip()
    return found


def fetch(root):
    """Скачать статьи с Викитеки и заменить корпус только если хеш совпал."""
    root = Path(root)
    sources = json.loads((root / "data" / "sources.json").read_text(encoding="utf-8"))
    rows = []
    for source in sources:
        found = _page(source["oldid"])
        if "keep" in source:
            chosen = [(item["article"], item.get("part")) for item in source["keep"]]
        else:
            skip = set(source.get("skip", []))
            chosen = [(number, None) for number in found if number not in skip]
        for number, part in chosen:
            body = found.get(number)
            if not body:
                continue
            fragment = body
            if part:
                match = re.search(rf"(?ms)^{part}\. .*?(?=^\d+\. |\Z)", body)
                if not match:
                    continue
                fragment = match.group(0).strip()
            rows.append({
                "id": f"{source['id']}/art-{number}",
                "title": body.split("\n", 1)[0],
                "text": fragment,
                "source": source["page"],
                "revision": source["oldid"],
            })
    payload = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n"
    actual = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    if actual != SHA256:
        raise SystemExit(
            "скачанный корпус не совпал с закреплённым хешем, файл не перезаписан\n"
            f"ожидалась {SHA256}\n"
            f"получена   {actual}"
        )
    path = root / "data" / "corpus.jsonl"
    path.write_text(payload, encoding="utf-8")
    return rows
