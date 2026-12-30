import json
import re

from config import settings


def build_pattern(terms):
    ordered = sorted(terms, key=len, reverse=True)
    return re.compile(r"(?<!\w)(?:([Aa])n? (\"?))?(" + "|".join(map(re.escape, ordered)) + r")(?!\w)")


def replace(match, terms):
    article, quote, term = match.groups()
    new = terms[term]
    if not article:
        return new
    vowel = new[0].lower() in "aeiou" and not new.startswith("Uni")
    return f"{article}{'n' if vowel else ''} {quote}{new}"


def main():
    terms = json.loads(settings.terms_map.read_text(encoding="utf-8"))
    pattern = build_pattern(terms)
    sources = sorted(settings.raw_dir.glob("*.md"))
    if not sources:
        raise SystemExit("нет исходных страниц в data/raw")
    settings.kb_dir.mkdir(exist_ok=True)
    for old in settings.kb_dir.glob("*.md"):
        old.unlink()
    total = 0
    for path in sources:
        source = path.read_text(encoding="utf-8").replace("’", "'")
        text, count = pattern.subn(lambda m: replace(m, terms), source)
        if pattern.search(text):
            left = sorted({m.group(3) for m in pattern.finditer(text)})
            print(f"{path.name}: остались исходные термины {left}")
        title = text.splitlines()[0].removeprefix("# ")
        name = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")
        (settings.kb_dir / f"{name}.md").write_text(text, encoding="utf-8")
        total += count
    print(f"документов: {len(list(settings.kb_dir.glob('*.md')))}, замен: {total}")


if __name__ == "__main__":
    main()
