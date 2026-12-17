import argparse
import json
import re
import threading
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from string import Template
from urllib.parse import parse_qs

from detector.model import explain, thresholds_path
from detector.verdict import MIN_WORDS, verdict

HOST = "127.0.0.1"
MAX_CHARS = 20_000
MAX_BODY = MAX_CHARS * 12 * 2 + 100
THRESHOLDS = thresholds_path()
LABELS = {"likely_human": "Likely human", "likely_ai": "Likely AI", "unsure": "Unsure"}
LOCK = threading.Lock()

PAGE = Template("""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AI text detector (demo)</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#fff;color:#1b1b1b;font:13px/1.5 ui-monospace,"SF Mono",Menlo,Consolas,monospace}
h1,h2,h3{font-family:Georgia,"Times New Roman",serif;font-weight:500}
a,button,textarea,summary{outline-offset:2px}
:focus-visible{outline:2px solid #e8590c}
.top{display:flex;flex-wrap:wrap;align-items:center;gap:10px;padding:12px 18px;
border-bottom:1px solid #d9d7d0}
.top h1{font-size:22px;margin:0}
.pill{border:1px solid #d9d7d0;border-radius:12px;padding:1px 9px;font-size:11px}
.pill:before{content:"";display:inline-block;width:6px;height:6px;border-radius:50%;
background:#e8590c;margin-right:5px}
.muted{color:#6b6962}
.grid{display:grid;gap:0;border-bottom:1px solid #d9d7d0}
.g3{grid-template-columns:1fr 1.15fr 1.15fr}
.g2{grid-template-columns:1fr 1fr}
.col{padding:14px 16px;border-right:1px solid #d9d7d0;min-width:0}
.grid>.col:last-child{border-right:0}
.hd{display:flex;justify-content:space-between;align-items:baseline;gap:8px;
border-bottom:1px solid #1b1b1b;margin:0 0 8px;padding-bottom:3px}
.hd h2{font-size:16px;margin:0}
.hd small{color:#6b6962;font-size:11px}
.ora{border:1.5px solid #e8590c;border-radius:5px;padding:8px 10px;margin-bottom:8px;
background:#fffaf5}
.ora.dash{border-style:dashed}
.lead{font:500 16px Georgia,serif}
.tag{display:inline-block;border:1px solid #e8590c;color:#b8470a;border-radius:3px;
padding:0 5px;font-size:11px;margin-top:3px}
.row{display:flex;justify-content:space-between;gap:8px;border-bottom:1px solid #ecebe6;
padding:3px 0}
.row span:first-child{color:#6b6962}
.bar{height:6px;background:#ecebe6;margin:1px 0 5px}
.bar i{display:block;height:6px}
.gauge{position:relative;height:8px;margin:12px 0 3px}
.pin{position:absolute;top:-4px;width:3px;height:16px;background:#1b1b1b}
.gl{display:flex;justify-content:space-between;font-size:11px;color:#6b6962}
.full{padding:14px 16px;border-bottom:1px solid #d9d7d0}
.map{white-space:pre-wrap;overflow-wrap:anywhere;font:14px/2.05 Georgia,serif}
.map span{padding:1px;border-radius:2px}
.ai{border-bottom:2px solid #b45309}
.human{border-bottom:2px dotted #1d4ed8}
textarea{width:100%;font:inherit;padding:6px;border:1px solid #d9d7d0;border-radius:0;
resize:vertical}
label,summary{display:block;margin-bottom:3px;color:#6b6962}
summary{cursor:pointer}
button{font:inherit;background:#e8590c;color:#fff;border:0;padding:6px 16px;margin-top:8px;
cursor:pointer}
button:hover{background:#c2410c}
svg text{font-family:ui-monospace,Consolas,monospace}
.zone{font:italic 10px Georgia,serif}
.lab{font-size:9px;font-weight:700;fill:#1b1b1b}
.ax{font-size:9px;fill:#6b6962}
.note{padding:14px 16px}
.note h2{font-size:16px;margin:0 0 4px}
.note ul{margin:0;padding-left:18px}
[role=alert]{margin:0;padding:8px 10px;border:1.5px solid #b91c1c;color:#7f1d1d}
@media (max-width:900px){.g3,.g2{grid-template-columns:1fr}
.col{border-right:0;border-bottom:1px solid #d9d7d0}}
</style></head><body>
<div class="top"><h1>AI text detector</h1><span class="pill">Local demo</span>
<span class="muted">runs on this computer, nothing saved</span></div>
<form method="post" action="/"><div class="grid g2">
<div class="col"><div class="hd"><h2>Text</h2><small>up to $max_chars characters</small></div>
<label for="text">Paste English text</label>
<textarea id="text" aria-describedby="wait" name="text" rows="9" maxlength="$max_chars" required>
$text</textarea><button type="submit">Check</button>
<p class="muted" id="wait">Long texts can take up to a minute. Wait for the page to reload.</p></div>
<div class="col"><div class="hd"><h2>Second text</h2><small>optional, to compare two</small></div>
<label for="second">Paste a second text to overlay both charts</label>
<textarea id="second" name="second" rows="9" maxlength="$max_chars">
$second</textarea></div></div></form>
$result
<section class="note"><h2>Limitations</h2><ul>
<li>This is a signal, not proof. Do not use it to accuse anyone.</li>
<li>English only. Texts under $min_words words are always unsure.</li>
<li>Human writing can be flagged as AI, especially formal, formulaic or non-native English.</li>
<li>AI text can pass as human, especially after editing or paraphrasing, or from a model
unlike those used in training.</li>
<li>Word colours show what a small language model found predictable or surprising. They are
scaled within this text only, so strong colour does not mean a strong verdict.</li>
<li>The text stays on this computer and is not saved.</li>
</ul></section>
</body></html>
""")


def alert(message: str) -> str:
    return "<p role='alert'>" + escape(message) + "</p>"


def panel(title: str, caption: str, body: str) -> str:
    return (
        '<section class="col"><div class="hd"><h2>' + title + "</h2><small>" + caption
        + "</small></div>" + body + "</section>"
    )


def load_bins() -> list[dict]:
    try:
        bins = json.loads(THRESHOLDS.read_text(encoding="utf-8"))["bins"]
        for b in bins:
            float(b["t_human"]), float(b["t_ai"]), int(b["min_words"])
            if b["max_words"] is not None:
                int(b["max_words"])
    except (OSError, ValueError, KeyError, TypeError):
        return []
    return bins


def bin_for(n_words: int, bins: list[dict]) -> dict | None:
    for b in bins:
        top = b["max_words"]
        if int(b["min_words"]) <= n_words and (top is None or n_words <= int(top)):
            return b
    return None


def mark(word: str, score: float, peak: float) -> str:
    if not score:
        return word
    strength = abs(score) / peak
    side, towards, rgb = (
        ("ai", "AI", "234,138,0") if score > 0 else ("human", "human", "59,130,246")
    )
    alpha = str(round(0.55 * strength, 2))
    title = "pulls towards " + towards + " (" + str(round(100 * strength)) + "% of the strongest)"
    span = '<span class="' + side + '" style="background:rgba(' + rgb + "," + alpha + ')"'
    return span + ' title="' + title + '">' + word + "</span>"


def word_scores(text: str, tokens: list[dict]) -> tuple[list[tuple[int, int]], list[float]]:
    spans = [m.span() for m in re.finditer(r"\S+", text)]
    scores = [0.0] * len(spans)
    word = 0
    for token in tokens:
        while word < len(spans) and spans[word][1] <= token["start"]:
            word += 1
        if word == len(spans):
            break
        scores[word] += token["contribution"]
    return spans, scores


def heatmap(text: str, tokens: list[dict]) -> str:
    spans, scores = word_scores(text, tokens)
    peak = max(map(abs, scores), default=0) or 1
    out, last = [], 0
    for (start, end), score in zip(spans, scores):
        out.append(escape(text[last:start]))
        out.append(mark(escape(text[start:end]), score, peak))
        last = end
    out.append(escape(text[last:]))
    return "".join(out)


def ranked(text: str, tokens: list[dict], sign: int, colour: str) -> str:
    spans, scores = word_scores(text, tokens)
    peak = max(map(abs, scores), default=0) or 1
    order = sorted(range(len(spans)), key=lambda i: -sign * scores[i])
    rows = []
    for i in order[:5]:
        if scores[i] * sign <= 0:
            break
        share = round(100 * abs(scores[i]) / peak)
        word = escape(text[spans[i][0] : spans[i][1]])
        rows.append(
            f'<div class="row"><span>{word}</span><span>{share}%</span></div>'
            f'<div class="bar"><i style="width:{share}%;background:{colour}"></i></div>'
        )
    return "".join(rows) or '<p class="muted">None.</p>'


def dot_chart(
    series: list[tuple[list[float], list[str], list[str]]],
    caption: str,
    stems: bool = False,
) -> str:
    sizes = sorted(abs(score) for scores, _, _ in series for score in scores)
    if not sizes:
        return ""
    cap = sizes[int(0.95 * (len(sizes) - 1))] or sizes[-1] or 1
    back = [
        '<rect x="30" y="10" width="660" height="110" fill="#fdf6ec"/>',
        '<rect x="30" y="120" width="660" height="110" fill="#eff4fd"/>',
    ]
    back += [
        f'<line x1="30" x2="690" y1="{y}" y2="{y}" stroke="#e8e6df"/>' for y in (47, 83, 157, 193)
    ]
    dots, extras = [], []
    for n, (scores, words, colours) in enumerate(series):
        step = 660 / max(len(scores) - 1, 1)
        radius = min(max(step * 0.45, 2), 5)
        ys = [120 - 95 * max(-1.0, min(1.0, score / cap)) for score in scores]
        for i, (score, word, colour, y) in enumerate(zip(scores, words, colours, ys)):
            towards = "AI" if score > 0 else "human"
            fill = colour if n == 0 else "none"
            x = 30 + i * step
            if stems:
                extras.append(
                    f'<line x1="{x:.1f}" x2="{x:.1f}" y1="120" y2="{y:.1f}" '
                    f'stroke="{colour}" stroke-opacity="0.35"/>'
                )
            dots.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius:.1f}" fill="{fill}" '
                f'stroke="{colour}" opacity="0.75">'
                f"<title>{escape(word + ' (towards ' + towards + ')')}</title></circle>"
            )
        if stems:
            placed = []
            for i in sorted(range(len(scores)), key=lambda i: -abs(scores[i]))[:3]:
                x = 30 + i * step
                label = escape(words[i][:14])
                above = scores[i] > 0
                ly = max(ys[i] - 10, 22) if above else min(ys[i] + 18, 226)
                while any(abs(x - px) < 80 and abs(ly - py) < 11 for px, py in placed):
                    ly -= 12
                placed.append((x, ly))
                anchor = "end" if x > 600 else "start" if x < 90 else "middle"
                extras.append(
                    f'<text x="{x:.1f}" y="{ly:.1f}" text-anchor="{anchor}" class="lab">{label}</text>'
                )
    return (
        '<svg viewBox="0 0 720 240" width="100%" role="img" '
        'aria-label="Each token above the line pulls towards AI, below towards human">'
        + "".join(back)
        + '<line x1="30" y1="120" x2="690" y2="120" stroke="#1b1b1b"/>'
        '<text x="36" y="26" class="zone" fill="#92400e">towards AI</text>'
        '<text x="36" y="222" class="zone" fill="#1e3a8a">towards human</text>'
        '<text x="30" y="238" class="ax">start</text>'
        '<text x="690" y="238" class="ax" text-anchor="end">end of text</text>'
        + "".join(extras)
        + "".join(dots)
        + '</svg><p class="muted">Each dot is a token, the piece of text the model reads. '
        "Point at a dot to see it. " + caption + "</p>"
    )


def words_of(text: str, tokens: list[dict]) -> list[str]:
    return [text[t["start"] : t["end"]].strip() for t in tokens]


def token_chart(text: str, tokens: list[dict]) -> str:
    scores = [t["contribution"] for t in tokens]
    colours = ["#b45309" if score > 0 else "#1d4ed8" for score in scores]
    return dot_chart(
        [(scores, words_of(text, tokens), colours)],
        "Heights compare tokens within this text only.",
        stems=True,
    )


def lane(top: int, title: str, series: tuple, cap: float, colour: str) -> str:
    scores, words = series
    n = len(scores)
    step = 660 / max(n - 1, 1)
    radius = min(max(step * 0.45, 1.5), 3.5)
    mid = top + 70
    out = [
        f'<rect x="30" y="{top}" width="660" height="70" fill="#fdf6ec"/>',
        f'<rect x="30" y="{mid}" width="660" height="70" fill="#eff4fd"/>',
        f'<line x1="30" y1="{mid}" x2="690" y2="{mid}" stroke="#1b1b1b"/>',
        f'<text x="30" y="{top - 3}" class="zone" fill="#1b1b1b">{title}</text>',
    ]
    for i, (score, word) in enumerate(zip(scores, words)):
        y = mid - 62 * max(-1.0, min(1.0, score / cap))
        towards = "AI" if score > 0 else "human"
        out.append(
            f'<circle cx="{30 + i * step:.1f}" cy="{y:.1f}" r="{radius:.1f}" fill="{colour}" '
            f'opacity="0.45"><title>{escape(word + " (towards " + towards + ")")}</title></circle>'
        )
    return "".join(out)


def compare_chart(results: list[tuple[str, list[dict]]]) -> str:
    data = [
        ([t["contribution"] * len(tokens) for t in tokens], words_of(text, tokens))
        for text, tokens in results
    ]
    sizes = sorted(abs(s) for scores, _ in data for s in scores)
    if not sizes:
        return ""
    cap = sizes[int(0.95 * (len(sizes) - 1))] or sizes[-1] or 1
    colours = ("#0f766e", "#7e22ce")
    smooth = []
    for scores, _ in data:
        w = max(3, len(scores) // 25)
        smooth.append(
            [
                sum(scores[max(0, i - w) : i + w + 1]) / len(scores[max(0, i - w) : i + w + 1])
                for i in range(len(scores))
            ]
        )
    peak = max((abs(v) for line in smooth for v in line), default=0) or 1
    out = [
        lane(10, "Text 1: each dot a token, above the line towards AI", data[0], cap, colours[0]),
        lane(170, "Text 2: each dot a token, above the line towards AI", data[1], cap, colours[1]),
        '<rect x="30" y="330" width="660" height="70" fill="#fdf6ec"/>',
        '<rect x="30" y="400" width="660" height="70" fill="#eff4fd"/>',
        '<line x1="30" y1="400" x2="690" y2="400" stroke="#1b1b1b"/>',
        '<text x="30" y="327" class="zone" fill="#1b1b1b">Both texts, smoothed</text>',
    ]
    for n, line in enumerate(smooth):
        step = 660 / max(len(line) - 1, 1)
        points = " ".join(f"{30 + i * step:.1f},{400 - 62 * v / peak:.1f}" for i, v in enumerate(line))
        dash = "" if n == 0 else ' stroke-dasharray="7 4"'
        out.append(
            f'<polyline points="{points}" fill="none" stroke="{colours[n]}" '
            f'stroke-width="2.2" stroke-linejoin="round"{dash}/>'
        )
    out += [
        '<text x="30" y="488" class="ax">start</text>',
        '<text x="690" y="488" class="ax" text-anchor="end">end of text</text>',
    ]
    return (
        '<svg viewBox="0 0 720 495" width="100%" role="img" '
        'aria-label="Token pull for text 1 and text 2, then both smoothed lines together">'
        + "".join(out)
        + '</svg><p class="muted">Top two panels: one dot per token, same height scale, each text '
        "stretched to the same width. Bottom panel: moving averages on one scale, "
        '<strong style="color:#0f766e">solid green: text 1</strong>, '
        '<strong style="color:#7e22ce">dashed purple: text 2</strong>.</p>'
    )


def gauge(p_ai: float, found: dict | None) -> str:
    low, high = (
        (100 * float(found["t_human"]), 100 * float(found["t_ai"])) if found else (0, 100)
    )
    back = (
        "linear-gradient(90deg,#c9d7f7 0 " + f"{low:.0f}%,#e7e5de {low:.0f}% {high:.0f}%,"
        + f"#f9cf9f {high:.0f}%)"
    )
    pin = f"{max(0.0, min(100.0, 100 * p_ai)):.1f}"
    return (
        f'<div class="gauge" style="background:{back}">'
        f'<div class="pin" style="left:{pin}%"></div></div>'
        '<div class="gl"><span>human</span><span>unsure</span><span>AI</span></div>'
    )


def check(text: str) -> tuple[str, list[dict] | None]:
    n_words = len(text.split())
    if not n_words:
        return alert("Paste some text first."), None
    if len(text) > MAX_CHARS:
        return alert("Too long: the limit is " + str(MAX_CHARS) + " characters."), None
    try:
        with LOCK:
            found = explain(text)
    except (OSError, ValueError, RuntimeError) as error:
        print("model error:", repr(error), flush=True)
        return alert("The model is not available. See the server console."), None
    bins = load_bins()
    chosen = bin_for(n_words, bins)
    label = LABELS[verdict(found["p_ai"], n_words, bins)]
    tags = f'<span class="tag">p(AI) {found["p_ai"]:.2f}</span> <span class="tag">{n_words} words</span>'
    out = [
        '<div class="ora"><span class="lead">Result: ', label, "</span><br>", tags, "</div>",
        gauge(found["p_ai"], chosen),
    ]
    if not bins:
        out.append(
            "<p><strong>The detector is not calibrated</strong>, "
            "so it cannot say likely human or likely AI yet.</p>"
        )
    if n_words < MIN_WORDS:
        out += ["<p>Under ", str(MIN_WORDS), " words there is too little to judge.</p>"]
    rows = [("Words", str(n_words)), ("Tokens", str(len(found["tokens"])))]
    if chosen:
        rows += [
            ("Human below", f'{float(chosen["t_human"]):.2f}'),
            ("AI above", f'{float(chosen["t_ai"]):.2f}'),
        ]
    out.append(
        "".join(f'<div class="row"><span>{k}</span><span>{v}</span></div>' for k, v in rows)
    )
    return "".join(out), found["tokens"]


def word_signals(text: str, tokens: list[dict]) -> str:
    return (
        '<p><span class="ai">orange, solid line: towards AI</span> &nbsp; '
        '<span class="human">blue, dotted line: towards human</span></p>'
        '<div class="map">' + heatmap(text, tokens) + "</div>"
    )


def pulls(text: str, tokens: list[dict]) -> str:
    return (
        "<h3>Towards AI</h3>" + ranked(text, tokens, 1, "#d97706")
        + "<h3>Towards human</h3>" + ranked(text, tokens, -1, "#2563eb")
    )


def analyse(text: str) -> str:
    summary, tokens = check(text)
    if tokens is None:
        return '<div class="full">' + summary + "</div>"
    return (
        '<div class="grid g3">'
        + panel("Verdict", "this text", summary)
        + panel("Strongest words", "top 5 each way", pulls(text, tokens))
        + panel("Word signals", "heatmap", word_signals(text, tokens))
        + "</div>"
        + '<div class="full"><div class="hd"><h2>Token by token</h2>'
        "<small>scaled within this text</small></div>" + token_chart(text, tokens) + "</div>"
    )


def compare(first: str, second: str) -> str:
    texts = (first, second)
    checked = [check(t) for t in texts]
    out = '<div class="grid g2">' + "".join(
        panel(f"Text {n}", "verdict", summary) for n, (summary, _) in enumerate(checked, 1)
    ) + "</div>"
    found = [(t, tokens) for t, (_, tokens) in zip(texts, checked) if tokens is not None]
    if len(found) == 2:
        out += (
            '<div class="full"><div class="hd"><h2>Both texts</h2>'
            "<small>same height scale</small></div>" + compare_chart(found) + "</div>"
            '<div class="grid g2">'
            + "".join(
                panel(f"Text {n} words", "heatmap", word_signals(t, tokens))
                for n, (t, tokens) in enumerate(found, 1)
            )
            + "</div>"
        )
    return out


def render(text: str = "", result: str = "", second: str = "") -> str:
    return PAGE.substitute(
        text=escape(text),
        second=escape(second),
        result=result,
        max_chars=MAX_CHARS,
        min_words=MIN_WORDS,
    )


class Handler(BaseHTTPRequestHandler):
    timeout = 30

    def reply(self, status: int, body: str) -> None:
        data = body.encode("utf-8", "replace")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; "
            "frame-ancestors 'none'",
        )
        self.end_headers()
        self.wfile.write(data)

    def allowed(self) -> bool:
        port = str(self.server.server_address[1])
        hosts = {HOST + ":" + port, "localhost:" + port}
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in hosts and (
            origin in (None, "null") or origin.removeprefix("http://") in hosts
        )

    def do_GET(self) -> None:
        if not self.allowed():
            self.reply(403, "Forbidden")
        elif self.path != "/":
            self.reply(404, "Not found")
        else:
            self.reply(200, render())

    def do_POST(self) -> None:
        if not self.allowed():
            return self.reply(403, "Forbidden")
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            return self.reply(411, "Length required")
        if not 0 <= length <= MAX_BODY:
            self.close_connection = True
            return self.reply(413, render(result=alert("Input is too large.")))
        form = parse_qs(self.rfile.read(length).decode("utf-8", "replace"))
        text, second = (
            form.get(name, [""])[0].replace("\r\n", "\n") for name in ("text", "second")
        )
        result = compare(text, second) if second.strip() else analyse(text)
        self.reply(200, render(text[:MAX_CHARS], result, second[:MAX_CHARS]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    port = parser.parse_args().port
    server = ThreadingHTTPServer((HOST, port), Handler)
    from detector.model import lm

    print("Loading the models. The first time this downloads about 520 MB.", flush=True)
    try:
        lm.load()
    except (OSError, ValueError, RuntimeError) as error:
        print("Could not load the models:", repr(error), flush=True)
    print("http://" + HOST + ":" + str(server.server_address[1]) + "/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
