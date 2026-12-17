import re
import unicodedata

DROP = re.compile(
    r"\A\s*(?:title|abstract)\s*:|^[ \t]*[-•>]+[ \t]+|[*#`_~]+", re.IGNORECASE | re.MULTILINE
)
PLAIN = str.maketrans("‘’‚‛“”„‟‐‑‒–—―−", "''''\"\"\"\"-------")


def normalise(text: str) -> tuple[str, list[int]]:
    dropped = set()
    for match in DROP.finditer(text):
        dropped.update(range(*match.span()))
    out, index = [], []
    for i, char in enumerate(text):
        if i in dropped:
            continue
        for c in unicodedata.normalize("NFKC", char).translate(PLAIN):
            if c.isspace():
                if not out or out[-1] == " ":
                    continue
                c = " "
            out.append(c)
            index.append(i)
    if out and out[-1] == " ":
        out.pop()
        index.pop()
    return "".join(out), index
