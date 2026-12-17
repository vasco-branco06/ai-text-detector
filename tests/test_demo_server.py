import importlib.util
import json
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pytest

spec = importlib.util.spec_from_file_location(
    "demo_server", Path(__file__).resolve().parents[1] / "app" / "server.py"
)
demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo)

LONG = "word " * 120


@pytest.fixture(autouse=True)
def fake_model(monkeypatch, tmp_path):
    monkeypatch.setattr(
        demo,
        "explain",
        lambda text: {"p_ai": 0.99, "tokens": [{"start": 0, "end": 1, "contribution": 1.0}]},
    )
    monkeypatch.setattr(demo, "THRESHOLDS", tmp_path / "thresholds.json")


def calibrate():
    bins = [{"min_words": 100, "max_words": None, "t_human": 0.2, "t_ai": 0.9}]
    demo.THRESHOLDS.write_text(json.dumps({"bins": bins}), encoding="utf-8")


def test_missing_or_broken_thresholds_give_no_verdict():
    for content in (None, "{half", '{"bins": [{}]}'):
        if content:
            demo.THRESHOLDS.write_text(content, encoding="utf-8")
        page = demo.analyse(LONG)
        assert "not calibrated" in page and "Result: Unsure" in page


def test_calibrated_verdict_and_short_text():
    calibrate()
    assert "Result: Likely AI" in demo.analyse(LONG)
    assert "Result: Unsure" in demo.analyse("too short")


def test_heatmap_escapes_and_sums_per_word():
    tokens = [
        {"start": 0, "end": 2, "contribution": 2.0},
        {"start": 2, "end": 8, "contribution": -1.0},
        {"start": 10, "end": 11, "contribution": -1.0},
    ]
    html = demo.heatmap("<script>\n\nb", tokens)
    assert "<script>" not in html and "&lt;script&gt;" in html
    assert html.count('class="ai"') == 1 and html.count('class="human"') == 1


def test_token_chart_has_one_dot_per_token_on_the_right_side_and_escapes():
    tokens = [
        {"start": 0, "end": 3, "contribution": 1.0},
        {"start": 3, "end": 7, "contribution": -1.0},
    ]
    chart = demo.token_chart("One <b>", tokens)
    assert chart.count("<circle") == 2 and "<b>" not in chart
    assert 'cy="25.0"' in chart and 'cy="215.0"' in chart
    assert demo.token_chart("", []) == ""


def test_compare_shows_two_verdicts_and_one_chart():
    calibrate()
    page = demo.compare(LONG, "<b>short</b>")
    assert "Text 1" in page and "Text 2" in page and "<b>" not in page
    assert page.count("Result:") == 2 and page.count("<svg") == 1
    assert demo.compare(LONG, "x" * (demo.MAX_CHARS + 1)).count("<svg") == 0


def test_http_limits_and_escaping():
    server = ThreadingHTTPServer((demo.HOST, 0), demo.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://{demo.HOST}:{server.server_address[1]}/"
    try:
        body = urlencode({"text": "</textarea><img src=x>"}).encode()
        page = urlopen(Request(url, body), timeout=10).read().decode()
        assert "<img" not in page
        for request, status in (
            (Request(url, b"x" * (demo.MAX_BODY + 1)), 413),
            (Request(url, headers={"Host": "evil.example"}), 403),
            (Request(url, body, {"Origin": "http://evil.example"}), 403),
        ):
            with pytest.raises((HTTPError, ConnectionError)) as caught:
                urlopen(request, timeout=10)
            assert getattr(caught.value, "code", status) == status
    finally:
        server.shutdown()
        server.server_close()
